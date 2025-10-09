#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
통합 torqued.py (개선본)
- 버킷 유효성 판단 버그 수정(AND -> OR)
- HB(하트비트) 중복 로깅 방지
- dict 순서 의존 제거
- 필터 업데이트/예외 보호 강화
- 수집 가드 로직 가독성/안정성 개선
"""

import os
import sys
import time
import signal
import numpy as np
from collections import deque, defaultdict

import cereal.messaging as messaging
from cereal import car, log
from common.params import Params
from common.realtime import Priority, config_realtime_process, DT_MDL
from common.filter_simple import FirstOrderFilter
from selfdrive.swaglog import cloudlog
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY

# =========================
# 설정 상수(도심 친화 완화)
# =========================
HISTORY = 5  # secs
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 4000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600

MIN_VEL = 5.0            # m/s (≈18 km/h)
FRICTION_FACTOR = 1.35   # 마찰 과대 추정 완화
FACTOR_SANITY = 0.6      # latAccelFactor 허용폭(±60%)
FRICTION_SANITY = 0.6    # friction 허용폭(±60%)
STEER_MIN_THRESHOLD = 0.010
MIN_FILTER_DECAY = 40
MAX_FILTER_DECAY = 250
LAT_ACC_THRESHOLD = 3.0
LAT_ACC_MIN = 0.10

# 버킷 경계/최소포인트(좌→우 대칭)
STEER_BUCKET_BOUNDS = [
  (-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0),
  (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)
]
MIN_BUCKET_POINTS = np.array([100, 300, 500, 500, 500, 500, 300, 100])

MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2  # secs

VERSION = 1  # bump to invalidate old caches


def slope2rot(slope):
  s2 = slope * slope
  inv = 1.0 / np.sqrt(s2 + 1.0)
  sin = np.sqrt(s2) * inv
  cos = inv
  return np.array([[cos, -sin], [sin, cos]])


class NPQueue:
  def __init__(self, maxlen, rowsize):
    self.maxlen = maxlen
    self.arr = np.empty((0, rowsize))

  def __len__(self):
    return len(self.arr)

  def append(self, pt):
    if len(self.arr) < self.maxlen:
      self.arr = np.append(self.arr, [pt], axis=0)
    else:
      self.arr[:-1] = self.arr[1:]
      self.arr[-1] = pt


class PointBuckets:
  def __init__(self, x_bounds, min_points, min_points_total):
    self.x_bounds = list(x_bounds)
    self.buckets = {b: NPQueue(maxlen=POINTS_PER_BUCKET, rowsize=3) for b in self.x_bounds}
    self.buckets_min_points = {b: int(mp) for b, mp in zip(self.x_bounds, min_points)}
    self.min_points_total = int(min_points_total)

  def bucket_lengths(self):
    # 키 순서 고정: self.x_bounds 순회
    return [len(self.buckets[b]) for b in self.x_bounds]

  def __len__(self):
    return sum(self.bucket_lengths())

  def is_valid(self):
    # 총점 또는 각 버킷 최소점수 충족 둘 중 하나면 valid
    total_ok = (self.__len__() >= self.min_points_total)
    bucket_ok = all(len(self.buckets[b]) >= self.buckets_min_points[b] for b in self.x_bounds)
    return total_ok or bucket_ok

  def show_bucket_status(self):
    lines = []
    for (low, high), cur in zip(self.x_bounds, self.bucket_lengths()):
      tgt = self.buckets_min_points[(low, high)]
      status = "(ok)" if cur >= tgt else "(need)"
      lines.append(f"[{low:.2f}~{high:.2f}] cur:{cur} / tgt:{tgt} {status}")
    return " | ".join(lines)

  def add_point(self, x, y):
    for bound_min, bound_max in self.x_bounds:
      if bound_min <= x < bound_max:
        self.buckets[(bound_min, bound_max)].append([x, 1.0, y])
        break

  def get_points(self, num_points=None):
    if self.__len__() == 0:
      return np.empty((0, 3))
    points = np.vstack([self.buckets[b].arr for b in self.x_bounds if len(self.buckets[b]) > 0])
    if num_points is None or len(points) <= num_points:
      return points
    idx = np.random.choice(np.arange(len(points)), num_points, replace=False)
    return points[idx]

  def load_points(self, points):
    for x, y in points:
      self.add_point(x, y)


class TorqueEstimator:
  def __init__(self, CP, decimated=False):
    self.hist_len = int(HISTORY / DT_MDL)
    self.lag = CP.steerActuatorDelay + .2

    if decimated:
      self.min_bucket_points = (MIN_BUCKET_POINTS / 10).astype(int)
      self.min_points_total = MIN_POINTS_TOTAL_QLOG
      self.fit_points = FIT_POINTS_TOTAL_QLOG
    else:
      self.min_bucket_points = MIN_BUCKET_POINTS
      self.min_points_total = MIN_POINTS_TOTAL
      self.fit_points = FIT_POINTS_TOTAL

    self.offline_friction = 0.0
    self.offline_latAccelFactor = 0.0
    self.resets = 0.0

    if CP.lateralTuning.which() == 'torque':
      self.offline_friction = float(CP.lateralTuning.torque.friction)
      # 기본 latAccelFactor 20% 상향
      self.offline_latAccelFactor = float(CP.lateralTuning.torque.latAccelFactor) * 1.2

    self._init_logger()
    self._last_hb_ts = 0  # HB 스로틀링

    self.reset()

    initial_params = {
      'latAccelFactor': self.offline_latAccelFactor,
      'latAccelOffset': 0.0,
      'frictionCoefficient': self.offline_friction,
      'points': []
    }
    self.decay = MIN_FILTER_DECAY
    self.min_lataccel_factor = (1.0 - FACTOR_SANITY) * self.offline_latAccelFactor
    self.max_lataccel_factor = (1.0 + FACTOR_SANITY) * self.offline_latAccelFactor
    self.min_friction = (1.0 - FRICTION_SANITY) * self.offline_friction
    self.max_friction = (1.0 + FRICTION_SANITY) * self.offline_friction

    # try to restore cached params
    try:
      params = Params()
      params_cache = params.get("LiveTorqueCarParams")
      torque_cache = params.get("LiveTorqueParameters")
      if params_cache is not None and torque_cache is not None:
        cache_ltp = log.Event.from_bytes(torque_cache).liveTorqueParameters
        cache_CP = car.CarParams.from_bytes(params_cache)
        if self.get_restore_key(cache_CP, cache_ltp.version) == self.get_restore_key(CP, VERSION):
          if cache_ltp.liveValid:
            initial_params.update({
              'latAccelFactor': float(cache_ltp.latAccelFactorFiltered),
              'latAccelOffset': float(cache_ltp.latAccelOffsetFiltered),
              'frictionCoefficient': float(cache_ltp.frictionCoefficientFiltered),
            })
          if hasattr(cache_ltp, 'points') and len(cache_ltp.points) > 0:
            initial_params['points'] = cache_ltp.points
            self.filtered_points.load_points(initial_params['points'])
          self.decay = float(cache_ltp.decay)
          cloudlog.info("[LTP] restored torque params from cache")
    except Exception:
      cloudlog.exception("failed to restore cached torque params")
      try:
        params.remove("LiveTorqueCarParams"); params.remove("LiveTorqueParameters")
      except Exception:
        pass

    # 3개 필터 생성
    self.filtered_params = {
      'latAccelFactor': FirstOrderFilter(initial_params['latAccelFactor'], self.decay, DT_MDL),
      'latAccelOffset': FirstOrderFilter(initial_params['latAccelOffset'], self.decay, DT_MDL),
      'frictionCoefficient': FirstOrderFilter(initial_params['frictionCoefficient'], self.decay, DT_MDL),
    }

    self.bucket_str = ""

  def _init_logger(self):
    self._log_dir = os.environ.get('LTP_LOG_DIR', '/data/openpilot/ltp_logs')
    self._log_cols = [
      't','topic','vEgo','steer','yaw_rate','roll','lateral_acc',
      'active_all','override_any','added','points_total',
      'latAF_f','latAO_f','fric_f','liveValid'
    ]
    self._log_fh = None
    try:
      os.makedirs(self._log_dir, exist_ok=True)
      ts = time.strftime('%Y%m%d_%H%M%S', time.localtime())
      self._log_path = os.path.join(self._log_dir, f'ltp_{ts}.csv')
      self._log_fh = open(self._log_path, 'w', buffering=1)
      self._log_fh.write(','.join(self._log_cols) + '\n'); self._log_fh.flush()
      cloudlog.info(f"[LTP] CSV logging → {self._log_path}")
    except Exception as e:
      cloudlog.exception(f'LTP log init failed: {e}')

  def get_restore_key(self, CP, version):
    a = b = None
    if CP.lateralTuning.which() == 'torque':
      a = CP.lateralTuning.torque.friction
      b = CP.lateralTuning.torque.latAccelFactor
    return (CP.carFingerprint, CP.lateralTuning.which(), a, b, version)

  def reset(self):
    self.resets += 1.0
    self.invalid_values_tracker = 0.0
    self.decay = MIN_FILTER_DECAY
    self.raw_points = defaultdict(lambda: deque(maxlen=self.hist_len))
    self.filtered_points = PointBuckets(
      x_bounds=STEER_BUCKET_BOUNDS,
      min_points=self.min_bucket_points,
      min_points_total=self.min_points_total
    )

  # ===== 추정/업데이트 =====
  def estimate_params(self):
    """
    TLS(SVD) 기반 추정, 단 샘플 부족/특이행렬 시 OLS로 폴백
    반환: (latAccelFactor=slope, latAccelOffset=offset, frictionCoefficient)
    """
    points = self.filtered_points.get_points(self.fit_points)
    if points is None or len(points) < 3:
      return (np.nan, np.nan, np.nan)

    try:
      m, n = points.shape  # 기대형상: (N,3) with [steer, 1.0, lat_acc]
      X = points[:, 0]
      W = points[:, 1]
      Y = points[:, 2]

      use_tls = m >= 3
      if use_tls:
        # TLS: SVD on points (m x 3) → U(m x k), S(k), Vh(k x 3), k=min(m,3)
        U, S, Vh = np.linalg.svd(points, full_matrices=False)
        # k가 3 이상이어야 Vh.T[:,2] 접근 가능
        if Vh.shape[0] >= 3:
          denom = Vh.T[2, 2]
          if abs(denom) > 1e-9:
            slope, offset = -Vh.T[0:2, 2] / denom
            # TLS 잔차를 이용한 friction
            _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
            friction_coeff = np.std(spread) * FRICTION_FACTOR
            return float(slope), float(offset), float(friction_coeff)
        # 여기 오면 차원/특이성 문제 → OLS 폴백

      # OLS(가중치 지원): y = a*x + b
      A = np.vstack([X, np.ones_like(X)]).T
      # 가중치가 전부 1.0이면 일반 OLS, 아니면 가중 OLS
      if np.any(np.isfinite(W)) and not np.allclose(W, 1.0):
        sqrtw = np.sqrt(np.clip(W, 1e-6, None))
        Aw = A * sqrtw[:, None]
        Yw = Y * sqrtw
        slope, offset = np.linalg.lstsq(Aw, Yw, rcond=None)[0]
      else:
        slope, offset = np.linalg.lstsq(A, Y, rcond=None)[0]

      denom = np.sqrt(slope * slope + 1.0)
      spread = (slope * X - Y + offset) / max(denom, 1e-6)
      friction_coeff = np.std(spread) * FRICTION_FACTOR

    except Exception as e:
      cloudlog.exception(f"Error computing live torque params (safe): {e}")
      slope = offset = friction_coeff = np.nan

    return float(slope), float(offset), float(friction_coeff)


  def update_params(self, params):
    # 서서히 decay 상향(응답성 → 안정성)
    self.decay = float(min(self.decay + DT_MDL, MAX_FILTER_DECAY))
    for param, value in params.items():
      if param in self.filtered_params and value is not None and not np.isnan(value):
        try:
          self.filtered_params[param].update(float(value))
          # 구현체 차이 보호
          try:
            self.filtered_params[param].update_alpha(self.decay)
          except Exception:
            if hasattr(self.filtered_params[param], "k"):
              self.filtered_params[param].k = self.decay
        except Exception:
          pass

  def is_sane(self, latAccelFactor, latAccelOffset, friction):
    if any([val is None or np.isnan(val) for val in [latAccelFactor, latAccelOffset, friction]]):
      return False
    return (self.max_friction >= friction >= self.min_friction) and \
           (self.max_lataccel_factor >= latAccelFactor >= self.min_lataccel_factor)

  # ===== CSV =====
  def _log_row(self, row: dict):
    fh = getattr(self, "_log_fh", None)
    if not fh:
      return
    try:
      vals = [row.get(k, "") for k in self._log_cols]
      fh.write(",".join(str(v) for v in vals) + "\n")
    except Exception as e:
      try:
        cloudlog.exception(f"LTP log write failed: {e}")
      except Exception:
        print("LTP log write failed:", e)

  # ===== 입력 처리 =====
  def handle_log(self, t, which, msg):
    if which == "carControl":
      self.raw_points["carControl_t"].append(t + self.lag)
      self.raw_points["steer_torque"].append(-msg.actuatorsOutput.steer)
      self.raw_points["lkas_enable"].append(bool(msg.latActive))

    elif which == "carState":
      self.raw_points["carState_t"].append(t + self.lag)
      self.raw_points["vego"].append(msg.vEgo)
      self.raw_points["steer_override"].append(msg.steeringPressed)

    elif which == "liveLocationKalman":
      # 데이터가 충분할 때만 계산
      if len(self.raw_points['steer_torque']) == self.hist_len:
        yaw_rate = msg.angularVelocityCalibrated.value[2]
        roll = msg.orientationNED.value[0]
        lkas_en = bool(self.raw_points["lkas_enable"][-1]) if len(self.raw_points.get("lkas_enable", [])) else False

        # 최근 MIN_ENGAGE_BUFFER 구간 인터폴레이션
        t_grid = np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL)
        steer_override = np.interp(t_grid, self.raw_points['carState_t'], self.raw_points['steer_override']).astype(bool)
        vego = float(np.interp(t, self.raw_points['carState_t'], self.raw_points['vego']))
        steer = float(np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque']))
        lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)

        # 수집 가드
        added_flag = 0
        if (not bool(np.any(steer_override))) and (vego > MIN_VEL) and \
           (abs(steer) > STEER_MIN_THRESHOLD) and \
           (LAT_ACC_MIN <= abs(lateral_acc) <= LAT_ACC_THRESHOLD):
          self.filtered_points.add_point(steer, lateral_acc)
          added_flag = 1

        # 파라미터 추정/필터 갱신
        latAF, latAO, fric = self.estimate_params()
        live_valid = (len(self.filtered_points) >= self.min_points_total) or self.is_sane(latAF, latAO, fric)
        if not np.isnan(latAF):
          self.update_params({'latAccelFactor': latAF, 'latAccelOffset': latAO, 'frictionCoefficient': fric})

        self.bucket_str = self.filtered_points.show_bucket_status()

        # 항상 로깅 1줄
        self._log_row({
          't': time.time(), 'topic': 'LLK', 'vEgo': abs(vego * 3.6), 'steer': steer,
          'yaw_rate': yaw_rate, 'roll': roll, 'lateral_acc': lateral_acc,
          'active_all': int(lkas_en),
          'override_any': int(np.any(steer_override)), 'added': added_flag,
          'points_total': len(self.filtered_points),
          'latAF_f': self.filtered_params['latAccelFactor'].x,
          'latAO_f': self.filtered_params['latAccelOffset'].x,
          'fric_f': self.filtered_params['frictionCoefficient'].x,
          'liveValid': int(live_valid),
        })

      # HB(1Hz) 스로틀: 같은 초에 중복 로그 방지
      now_sec = int(time.time())
      if now_sec != getattr(self, "_last_hb_ts", 0) and getattr(self, "_log_fh", None):
        self._last_hb_ts = now_sec
        self._log_row({
          't': time.time(), 'topic': 'HB', 'vEgo': '', 'steer': '',
          'yaw_rate': '', 'roll': '', 'lateral_acc': '',
          'active_all': '', 'override_any': '', 'added': '',
          'points_total': len(self.filtered_points),
          'latAF_f': self.filtered_params['latAccelFactor'].x,
          'latAO_f': self.filtered_params['latAccelOffset'].x,
          'fric_f': self.filtered_params['frictionCoefficient'].x,
          'liveValid': '',
        })

  # ===== 메시지 작성 =====
  def get_msg(self, valid=True, with_points=False):
    msg = messaging.new_message('liveTorqueParameters')
    msg.valid = valid
    ltp = msg.liveTorqueParameters
    ltp.version = VERSION

    if self.filtered_points.is_valid():
      latAF, latAO, fric = self.estimate_params()
      ltp.latAccelFactorRaw = float(latAF)
      ltp.latAccelOffsetRaw = float(latAO)
      ltp.frictionCoefficientRaw = float(fric)

      if self.is_sane(latAF, latAO, fric) or len(self.filtered_points) >= self.min_points_total:
        ltp.liveValid = True
        self.update_params({'latAccelFactor': latAF, 'latAccelOffset': latAO, 'frictionCoefficient': fric})
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
      else:
        cloudlog.exception("Live torque parameters are outside acceptable bounds.")
        ltp.liveValid = False
        self.invalid_values_tracker += 1.0
        if self.invalid_values_tracker > MAX_INVALID_THRESHOLD and len(self.filtered_points) < self.min_points_total:
          self.reset()
    else:
      ltp.liveValid = False

    if with_points:
      pts = self.filtered_points.get_points()
      if pts is not None and len(pts) > 0:
        ltp.points = pts[:, [0, 2]].tolist()

    ltp.latAccelFactorFiltered = float(self.filtered_params['latAccelFactor'].x)
    ltp.latAccelOffsetFiltered = float(self.filtered_params['latAccelOffset'].x)
    ltp.frictionCoefficientFiltered = float(self.filtered_params['frictionCoefficient'].x)
    ltp.totalBucketPoints = len(self.filtered_points)
    ltp.bucketPoints = self.filtered_points.show_bucket_status()
    ltp.decay = float(self.decay)
    ltp.maxResets = float(self.resets)
    return msg


def main(sm=None, pm=None):
  config_realtime_process(2, Priority.CTRL_LOW)

  if sm is None:
    sm = messaging.SubMaster(['carControl', 'carState', 'liveLocationKalman'], poll=['liveLocationKalman'])
  if pm is None:
    pm = messaging.PubMaster(['liveTorqueParameters'])

  params = Params()
  CP = car.CarParams.from_bytes(params.get("CarParams", block=True))
  estimator = TorqueEstimator(CP)

  def cache_params(sig, frame):
    signal.signal(sig, signal.SIG_DFL)
    cloudlog.warning("caching torque params")

    params = Params()
    params.put("LiveTorqueCarParams", CP.as_builder().to_bytes())

    msg = estimator.get_msg(with_points=True)
    params.put("LiveTorqueParameters", msg.to_bytes())
    sys.exit(0)

  if "REPLAY" not in os.environ:
    try:
      signal.signal(signal.SIGINT, cache_params)
    except Exception:
      pass

  while True:
    sm.update()
    for which in sm.updated.keys():
      if sm.updated[which]:
        t = sm.logMonoTime[which] * 1e-9
        estimator.handle_log(t, which, sm[which])

    # 4Hz 전송 (SubMaster frame 기준)
    if sm.frame % 5 == 0:
      pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))


if __name__ == "__main__":
  main()
