#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
통합 torqued.py (완전본)
- 라이브 토크 추정(버킷 수집 → SVD 기반 추정)
- CSV 로깅 확실화(헤더 즉시 flush, 항상 로깅, HB 지원)
- 수집 가드 완화(도심/저속/미세조향 반영)
- 존재하지 않는 메서드 호출 교체(estimate_params / is_sane / update_params)
- 퍼블리시는 main() 4Hz 루프에 일원화(handle_log 내 전송 제거)

⚠️ 스키마 주의: liveTorqueParameters 필드명은 로컬 빌드에 맞게 사용 중입니다.
"""

import os
import sys
import time
import signal
import numpy as np
import csv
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

MIN_VEL = 5.0  # m/s (≈18 km/h). 도심/저속 구간 커버 확대
FRICTION_FACTOR = 1.35  # 마찰 과대 추정 완화
FACTOR_SANITY = 0.6     # latAccelFactor 허용폭 확대(±60%)
FRICTION_SANITY = 0.6   # friction 허용폭 확대(±60%)
STEER_MIN_THRESHOLD = 0.010
MIN_FILTER_DECAY = 40      # 필터 초기가속 약간 상향
MAX_FILTER_DECAY = 250
LAT_ACC_THRESHOLD = 3.0     # 상한 완화
LAT_ACC_MIN = 0.10          # 하한 추가: 직진 노이즈 컷

STEER_BUCKET_BOUNDS = [
  (-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0),
  (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)
]
MIN_BUCKET_POINTS = np.array([100, 300, 500, 500, 500, 500, 300, 100])

MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2  # secs

VERSION = 1  # bump this to invalidate old parameter caches


def slope2rot(slope):
  sin = np.sqrt(slope**2 / (slope**2 + 1))
  cos = np.sqrt(1 / (slope**2 + 1))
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
    self.x_bounds = x_bounds
    self.buckets = {bounds: NPQueue(maxlen=POINTS_PER_BUCKET, rowsize=3) for bounds in x_bounds}
    self.buckets_min_points = {bounds: min_point for bounds, min_point in zip(x_bounds, min_points)}
    self.min_points_total = min_points_total

  def bucket_lengths(self):
    return [len(v) for v in self.buckets.values()]

  def __len__(self):
    return sum(self.bucket_lengths())

  def is_valid(self):
    bucket_check = all(len(v) >= min_pts for v, min_pts in zip(self.buckets.values(), self.buckets_min_points.values()))
    total_check = self.__len__() >= self.min_points_total
    if self.__len__() >= self.min_points_total:
      return True
    return bucket_check and total_check

  def show_bucket_status(self):
    lines = []
    for (low, high), cur, tgt in zip(self.x_bounds, self.bucket_lengths(), self.buckets_min_points.values()):
      status = "(success)" if cur >= tgt else "(fail)"
      lines.append(f"[{low:.2f}~{high:.2f}] cur:{cur} tgt:{tgt} {status}\n")
    return "".join(lines)

  def add_point(self, x, y):
    for bound_min, bound_max in self.x_bounds:
      if (x >= bound_min) and (x < bound_max):
        self.buckets[(bound_min, bound_max)].append([x, 1.0, y])
        break

  def get_points(self, num_points=None):
    points = np.vstack([x.arr for x in self.buckets.values()]) if len(self) > 0 else np.empty((0,3))
    if num_points is None:
      return points
    if len(points) == 0:
      return points
    return points[np.random.choice(np.arange(len(points)), min(len(points), num_points), replace=False)]

  def load_points(self, points):
    for x, y in points:
      self.add_point(x, y)


class TorqueEstimator:
  def __init__(self, CP, decimated=False):
    self.hist_len = int(HISTORY / DT_MDL)
    self.lag = CP.steerActuatorDelay + .2   # from controlsd

    if decimated:
      self.min_bucket_points = MIN_BUCKET_POINTS / 10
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
      self.offline_friction = CP.lateralTuning.torque.friction
      # 기본 latAccelFactor 20% 강화
      self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor * 1.2

    self.reset()

    # --- Real-drive CSV logger ---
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
      self._log_fh.write(','.join(self._log_cols) + '\n')
      self._log_fh.flush()  # 헤더 즉시 기록 보장
      cloudlog.info(f"[LTP] CSV logging → {self._log_path}")
    except Exception as e:
      cloudlog.exception(f'LTP log init failed: {e}')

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
              'latAccelFactor': cache_ltp.latAccelFactorFiltered,
              'latAccelOffset': cache_ltp.latAccelOffsetFiltered,
              'frictionCoefficient': cache_ltp.frictionCoefficientFiltered,
            })
          if hasattr(cache_ltp, 'points') and len(cache_ltp.points) > 0:
            initial_params['points'] = cache_ltp.points
            self.filtered_points.load_points(initial_params['points'])
          self.decay = cache_ltp.decay
          cloudlog.info("[LTP] restored torque params from cache")
    except Exception:
      cloudlog.exception("failed to restore cached torque params")
      try:
        params.remove("LiveTorqueCarParams"); params.remove("LiveTorqueParameters")
      except Exception:
        pass

    # 필터(3개 키만) 생성
    self.filtered_params = {
      'latAccelFactor': FirstOrderFilter(initial_params['latAccelFactor'], self.decay, DT_MDL),
      'latAccelOffset': FirstOrderFilter(initial_params['latAccelOffset'], self.decay, DT_MDL),
      'frictionCoefficient': FirstOrderFilter(initial_params['frictionCoefficient'], self.decay, DT_MDL),
    }

    self.bucket_str = ""

  def get_restore_key(self, CP, version):
    a, b = None, None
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
      min_points=MIN_BUCKET_POINTS,
      min_points_total=MIN_POINTS_TOTAL
    )

  # ===== 추정/업데이트 =====
  def estimate_params(self):
    points = self.filtered_points.get_points(self.fit_points)
    if points is None or len(points) == 0:
      return (np.nan, np.nan, np.nan)
    try:
      _, _, v = np.linalg.svd(points, full_matrices=False)
      slope, offset = -v.T[0:2, 2] / v.T[2, 2]
      _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
      friction_coeff = np.std(spread) * FRICTION_FACTOR
    except np.linalg.LinAlgError as e:
      cloudlog.exception(f"Error computing live torque params: {e}")
      slope = offset = friction_coeff = np.nan
    return slope, offset, friction_coeff

  def update_params(self, params):
    self.decay = min(self.decay + DT_MDL, MAX_FILTER_DECAY)
    for param, value in params.items():
      if param in self.filtered_params:
        self.filtered_params[param].update(value)
        # 구현체에 따라 update_alpha가 없을 수 있어 보호
        try:
          self.filtered_params[param].update_alpha(self.decay)
        except Exception:
          try:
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
    if not getattr(self, "_log_fh", None):
      return
    try:
      vals = [row.get(k, "") for k in self._log_cols]
      line = ",".join(str(v) for v in vals) + "\n"
      self._log_fh.write(line)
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
      if len(self.raw_points['steer_torque']) == self.hist_len:
        yaw_rate = msg.angularVelocityCalibrated.value[2]
        roll = msg.orientationNED.value[0]
        current_lkas_enable = False
        if len(self.raw_points.get("lkas_enable", [])) > 0:
          current_lkas_enable = self.raw_points["lkas_enable"][-1]

        # 최근 MIN_ENGAGE_BUFFER 구간 인터폴레이션
        steer_override = np.interp(
          np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
          self.raw_points['carState_t'],
          self.raw_points['steer_override']
        ).astype(bool)
        vego = np.interp(t, self.raw_points['carState_t'], self.raw_points['vego'])
        steer = np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque'])
        lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)

        # 포인트 수집 가드
        added_flag = 0
        if (not any(steer_override)) and (vego > MIN_VEL) and \
                (abs(steer) > STEER_MIN_THRESHOLD) and \
                (LAT_ACC_MIN <= abs(lateral_acc) <= LAT_ACC_THRESHOLD):
          self.filtered_points.add_point(float(steer), float(lateral_acc))
          added_flag = 1

        # 파라미터 적합/필터 갱신
        latAF, latAO, fric = self.estimate_params()
        live_valid = (len(self.filtered_points) >= MIN_POINTS_TOTAL) or self.is_sane(latAF, latAO, fric)
        if not np.isnan(latAF):
          self.update_params({'latAccelFactor': latAF, 'latAccelOffset': latAO, 'frictionCoefficient': fric})

        # 버킷 상태 문자열(사람 읽기용)
        self.bucket_str = self.filtered_points.show_bucket_status()

        # 배열 → 스칼라 (TypeError 방지)
        override_any_flag = int(np.any(steer_override))

        # ★ 항상 한 줄 로깅 (added=0/1로 상태만 표시)
        self._log_row({
          't': time.time(), 'topic': 'LLK', 'vEgo': abs(vego * 3.6), 'steer': steer,
          'yaw_rate': yaw_rate, 'roll': roll, 'lateral_acc': lateral_acc,
          'active_all': int(current_lkas_enable),
          'override_any': override_any_flag, 'added': added_flag,
          'points_total': len(self.filtered_points),
          'latAF_f': self.filtered_params['latAccelFactor'].x,
          'latAO_f': self.filtered_params['latAccelOffset'].x,
          'fric_f': self.filtered_params['frictionCoefficient'].x,
          'liveValid': int(live_valid),
        })

      # 1초 하트비트(HB): 토픽 지연/미기동 구분용
      if int(time.time()) % 1 == 0 and getattr(self, "_log_fh", None):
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

  # ===== 메시지 작성/전송 =====
  def get_msg(self, valid=True, with_points=False):
    msg = messaging.new_message('liveTorqueParameters')
    msg.valid = valid
    liveTorqueParameters = msg.liveTorqueParameters
    liveTorqueParameters.version = VERSION

    if self.filtered_points.is_valid():
      latAccelFactor, latAccelOffset, friction_coeff = self.estimate_params()
      liveTorqueParameters.latAccelFactorRaw = float(latAccelFactor)
      liveTorqueParameters.latAccelOffsetRaw = float(latAccelOffset)
      liveTorqueParameters.frictionCoefficientRaw = float(friction_coeff)

      if self.is_sane(latAccelFactor, latAccelOffset, friction_coeff) or len(self.filtered_points) >= MIN_POINTS_TOTAL:
        liveTorqueParameters.liveValid = True
        self.update_params({'latAccelFactor': latAccelFactor,
                            'latAccelOffset': latAccelOffset,
                            'frictionCoefficient': friction_coeff})
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
      else:
        cloudlog.exception("Live torque parameters are outside acceptable bounds.")
        liveTorqueParameters.liveValid = False
        self.invalid_values_tracker += 1.0
        if self.invalid_values_tracker > MAX_INVALID_THRESHOLD and len(self.filtered_points) < MIN_POINTS_TOTAL:
          self.reset()
    else:
      liveTorqueParameters.liveValid = False

    if with_points:
      pts = self.filtered_points.get_points()
      if pts is not None and len(pts) > 0:
        liveTorqueParameters.points = pts[:, [0, 2]].tolist()

    liveTorqueParameters.latAccelFactorFiltered = float(self.filtered_params['latAccelFactor'].x)
    liveTorqueParameters.latAccelOffsetFiltered = float(self.filtered_params['latAccelOffset'].x)
    liveTorqueParameters.frictionCoefficientFiltered = float(self.filtered_params['frictionCoefficient'].x)
    liveTorqueParameters.totalBucketPoints = len(self.filtered_points)
    liveTorqueParameters.bucketPoints = self.filtered_points.show_bucket_status()
    liveTorqueParameters.decay = self.decay
    liveTorqueParameters.maxResets = self.resets
    return msg

  def publish(self, valid: bool):
    msg = self.get_msg(valid=valid)
    try:
      # 퍼블리시는 main() 루프에서 호출하는 것을 권장
      pass
    except Exception as e:
      cloudlog.exception(f"[LTP] publish error: {e}")


# ============== 엔트리포인트 ==============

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
    signal.signal(signal.SIGINT, cache_params)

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
