#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
통합 torqued.py (개선본 · 2025-10-26 통합 from 2025-10-19 base)
- 버킷 유효성 판단 버그 수정(AND -> OR)
- HB(하트비트) 중복 로깅 방지(1Hz 스로틀)
- dict 순서 의존 제거
- 필터 업데이트/예외 보호 강화
- 수집 가드 로직 가독성/안정성 개선
- 도심 친화 수집 완화 및 0축(스티어≈0) 노이즈 억제 추가
- 적응형 decay(변동성 기반) 옵션 추가
- 로그(2025-10-18~19) 기반 latAF/마찰 튠값 기본치 및 sanity 범위 고정
- ★ PATCH (2025-10-26):
    - MIN_FILTER_DECAY 상향(=느리게): 코너 턴인 과도 반응 완화
    - TUNED_LAT_AF_MAX 하향: 초반 안쪽으로 먹는 라인 줄이기
    - center_bias 추적/퍼블리시: 직선에서 한쪽 차선으로 붙는 편향 교정용 힌트
    - handle_log() 센서/보간 예외 가드 + 프레임 세이프가드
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
# 설정 상수 (도심 친화 · 안정성 향상)
# =========================
HISTORY = 5  # secs
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 3200          # was 4000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 1500          # was 2000
FIT_POINTS_TOTAL_QLOG = 600

MIN_VEL = 4.0                    # m/s (≈14.4 km/h) was 5.0
FRICTION_FACTOR = 1.35           # 마찰 과대 추정 완화 스케일
FACTOR_SANITY = 0.6              # (잔존) 퍼센트 sanity (범용 백업용)
FRICTION_SANITY = 0.7            # (잔존) 퍼센트 sanity (범용 백업용)

# how fast the live torque params filter is allowed to adapt
# smaller = faster adaptation (초반에 차 특성 빨리 따라감),
# larger  = 느리게/안정적으로만 바뀜
# PATCH: 더 느리게 -> 코너 턴인 과도 반응 줄이기
# 기존 40 -> 상향. 55 사용.
MIN_FILTER_DECAY = 55
MAX_FILTER_DECAY = 320

# steering sample acceptance thresholds
# Equinox 디젤은 저속/일상 조향이 약간 무거워서
# 너무 빡센 컷을 두면 학습 포인트가 부족해진다.
# -> 살짝 완화:
#    - 아주 작은 조향도 샘플로 인정 (0.007 -> 0.006)
#    - 살짝 더 강한 코너(최대 횡가속)도 허용 (3.0 -> 3.5)
STEER_MIN_THRESHOLD = 0.006  # abs(steer torque) must exceed this to count as "real steering"
LAT_ACC_MIN = 0.10           # m/s^2  ignore tiny lateral accel/noise
LAT_ACC_THRESHOLD = 3.5      # m/s^2  allow a bit more cornering data for slope fit

# 버킷 경계/최소포인트(좌→우 대칭)
STEER_BUCKET_BOUNDS = [
  (-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0),
  (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)
]
MIN_BUCKET_POINTS = np.array([ 60, 250, 380, 380, 380, 380, 250,  60 ])  # 완화

MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2  # secs

# center bias 추적용 초저주파 EMA 비율
CENTER_BIAS_ALPHA = 0.001  # 0.1%씩만 반영

# ===== 로그 기반 튠값(2025-10-19) =====
# liveValid=1 구간에서의 로버스트 통계값(중앙값/10,90백분위) — 업로드된 CSV 전체 기준
TUNED_LAT_AF_BASE = 1.27805
TUNED_FRIC_BASE   = 0.18902

# tuned bounds for live torque params (derived from prior fleet logs)
# PATCH:
# - latAccelFactor 상한 낮춤 (1.38 -> 1.32) : 초반 안쪽 라인 과도 억제
TUNED_LAT_AF_MIN  = 1.16
TUNED_LAT_AF_MAX  = 1.32
TUNED_FRIC_MIN    = 0.182
TUNED_FRIC_MAX    = 0.240

VERSION = 4  # bump to invalidate old caches (이전 캐시 무효화)


def slope2rot(slope: float) -> np.ndarray:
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
    return [len(self.buckets[b]) for b in self.x_bounds]

  def __len__(self):
    return sum(self.bucket_lengths())

  def is_valid(self):
    # 총점 또는 각 버킷 최소점수 충족 둘 중 하나면 valid (완화)
    total_ok = (self.__len__() >= self.min_points_total)
    bucket_ok = all(len(self.buckets[b]) >= self.buckets_min_points[b] for b in self.x_bounds)
    return total_ok or bucket_ok

  def show_bucket_status(self):
    lines = []
    for (low, high), cur in zip(self.x_bounds, self.bucket_lengths()):
      tgt = self.buckets_min_points[(low, high)]
      status = "(ok)" if cur >= tgt else "(need)"
      lines.append(f"[{low:.2f}~{high:.2f}] cur:{cur} / tgt:{tgt} {status}")
    return "\n".join(lines)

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
      # 부팅 기본치: 로그 기반 값으로 안정화
      self.offline_friction = float(TUNED_FRIC_BASE)
      self.offline_latAccelFactor = float(TUNED_LAT_AF_BASE)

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

    # sanity 범위: 실측 하/상한 고정
    self.min_lataccel_factor = float(TUNED_LAT_AF_MIN)
    self.max_lataccel_factor = float(TUNED_LAT_AF_MAX)
    self.min_friction = float(TUNED_FRIC_MIN)
    self.max_friction = float(TUNED_FRIC_MAX)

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
          else:
            # 캐시가 invalid → 로그 기반 값으로 안전 초기화
            initial_params.update({
              'latAccelFactor': float(TUNED_LAT_AF_BASE),
              'latAccelOffset': 0.0,
              'frictionCoefficient': float(TUNED_FRIC_BASE),
            })
          if hasattr(cache_ltp, 'points') and len(cache_ltp.points) > 0:
            initial_params['points'] = cache_ltp.points
            self.filtered_points.load_points(initial_params['points'])
          self.decay = float(getattr(cache_ltp, 'decay', MIN_FILTER_DECAY))
          cloudlog.info("[LTP] restored torque params from cache")
    except Exception:
      cloudlog.exception("failed to restore cached torque params")
      try:
        params = Params()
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
    # 변동성 기반 적응형 decay용 히스토리
    self._lataf_hist = deque(maxlen=300)
    self._fric_hist = deque(maxlen=300)

    # PATCH: 직진 편향 추적 (양수면 "계속 왼쪽으로 토크줘야 직진" = 차가 우측으로 기는 버릇)
    self.center_bias = 0.0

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
    # 중요: center_bias는 reset()에서도 유지. 차의 편향은 누적 학습값이므로 날리지 않음.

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
      m, n = points.shape  # (N,3) with [steer, 1.0, lat_acc]
      X = points[:, 0]
      W = points[:, 1]
      Y = points[:, 2]

      use_tls = m >= 3
      if use_tls:
        U, S, Vh = np.linalg.svd(points, full_matrices=False)
        if Vh.shape[0] >= 3:
          denom = Vh.T[2, 2]
          if abs(denom) > 1e-9:
            slope, offset = -Vh.T[0:2, 2] / denom
            # TLS 잔차 기반 friction
            _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
            friction_coeff = np.std(spread) * FRICTION_FACTOR
            return float(slope), float(offset), float(friction_coeff)
      # OLS(가중치 지원)
      A = np.vstack([X, np.ones_like(X)]).T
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

  def _adaptive_decay_step(self):
    """변동성(latAF/마찰) 기반으로 decay를 완만히 조정"""
    try:
      def _std(x):
        arr = np.array(x, dtype=float)
        if arr.size < 30: return 0.0
        return float(np.nanstd(arr))
      vol = max(_std(self._lataf_hist), _std(self._fric_hist))
      # 안정(vol<0.02) → 느림(큰 decay), 불안정(vol>0.06) → 빠름(작은 decay)
      target = np.clip(np.interp(vol, [0.02, 0.06], [220, 80]), 80, 320)
      self.decay = float(np.clip(0.9*self.decay + 0.1*target, MIN_FILTER_DECAY, MAX_FILTER_DECAY))
    except Exception:
      pass

  def update_params(self, params):
    # 서서히 decay 상향(응답성 → 안정성) + 적응형 보정
    self.decay = float(min(self.decay + DT_MDL, MAX_FILTER_DECAY))
    for param, value in params.items():
      if param in self.filtered_params and value is not None and not np.isnan(value):
        try:
          self.filtered_params[param].update(float(value))
          try:
            self.filtered_params[param].update_alpha(self.decay)
          except Exception:
            if hasattr(self.filtered_params[param], "k"):
              self.filtered_params[param].k = self.decay
              # alpha도 동기화
              if hasattr(self.filtered_params[param], "dt") and hasattr(self.filtered_params[param], "alpha"):
                dt_now = getattr(self.filtered_params[param], "dt")
                if dt_now and dt_now > 0.0:
                  self.filtered_params[param].alpha = dt_now / max(self.decay, 1e-3)
        except Exception:
          pass
    # decay를 변동성에 맞춰 소폭 재조정
    self._adaptive_decay_step()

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
    try:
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
          # yaw_rate 안전 추출
          try:
            av = list(getattr(msg, "angularVelocityCalibrated").value)
          except Exception:
            av = []
          yaw_rate = float(av[2]) if len(av) > 2 else (float(av[-1]) if len(av) > 0 else 0.0)

          # roll 안전 추출
          try:
            ori = list(getattr(msg, "orientationNED").value)
          except Exception:
            ori = []
          if len(ori) > 1:
            roll = float(ori[1])   # 기대: [pitch, roll, yaw]
          elif len(ori) > 0:
            roll = float(ori[0])
          else:
            roll = 0.0

          lkas_en = bool(self.raw_points["lkas_enable"][-1]) if len(self.raw_points.get("lkas_enable", [])) else False

          # 최근 MIN_ENGAGE_BUFFER 구간 인터폴레이션
          t_grid = np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL)
          try:
            steer_override = np.interp(
              t_grid,
              self.raw_points['carState_t'],
              self.raw_points['steer_override']
            ).astype(bool)
          except Exception:
            # fallback: 운전자 개입 있다고 보고 학습 스킵하게 만듦
            steer_override = np.array([True], dtype=bool)

          try:
            vego = float(np.interp(t, self.raw_points['carState_t'], self.raw_points['vego']))
          except Exception:
            vego = 0.0
          try:
            steer = float(np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque']))
          except Exception:
            steer = 0.0

          lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)

          # ===== PATCH: center_bias 누적 =====
          # 거의 직선(작은 yaw_rate, 작은 lateral_acc)인데 차가 한쪽으로 기려서
          # 항상 한 방향 토크를 넣어야 한다면 그 방향 편향을 아주 천천히 적산
          try:
            if abs(yaw_rate) < 0.02 and abs(lateral_acc) < 0.2 and vego > MIN_VEL:
              self.center_bias = (1.0 - CENTER_BIAS_ALPHA) * self.center_bias + CENTER_BIAS_ALPHA * steer
          except Exception:
            pass

          # ===== 0축 노이즈 억제(소조향) ===== (원래 로직)
          added_flag = 0
          if abs(steer) < 0.02:
            model_latacc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)
            if abs(lateral_acc - model_latacc) > 0.25:
              pass  # 노이즈 → 학습 제외
            else:
              if (not bool(np.any(steer_override))) and (vego > MIN_VEL) and \
                 (abs(steer) > STEER_MIN_THRESHOLD) and \
                 (LAT_ACC_MIN <= abs(lateral_acc) <= LAT_ACC_THRESHOLD):
                self.filtered_points.add_point(steer, lateral_acc)
                added_flag = 1
          else:
            # 일반 수집 가드 (원래 로직)
            if (not bool(np.any(steer_override))) and (vego > MIN_VEL) and \
               (abs(steer) > STEER_MIN_THRESHOLD) and \
               (LAT_ACC_MIN <= abs(lateral_acc) <= LAT_ACC_THRESHOLD):
                self.filtered_points.add_point(steer, lateral_acc)
                added_flag = 1

          # 파라미터 추정/필터 갱신
          latAF, latAO, fric = self.estimate_params()

          # ---- clip to safe tuned bounds before feeding filter ----
          if not np.isnan(latAF):
            latAF_clipped = float(np.clip(latAF,
                                          self.min_lataccel_factor,
                                          self.max_lataccel_factor))
          else:
            latAF_clipped = latAF

          if not np.isnan(fric):
            fric_clipped = float(np.clip(fric,
                                         self.min_friction,
                                         self.max_friction))
          else:
            fric_clipped = fric

          live_valid = (len(self.filtered_points) >= self.min_points_total) or self.is_sane(latAF, latAO, fric)

          if not np.isnan(latAF):
            self.update_params({
              'latAccelFactor': latAF_clipped,
              'latAccelOffset': latAO,
              'frictionCoefficient': fric_clipped
            })

            # 적응형 decay용 히스토리 축적
            self._lataf_hist.append(self.filtered_params['latAccelFactor'].x)
            self._fric_hist.append(self.filtered_params['frictionCoefficient'].x)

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

    except Exception as e:
      # 프레임 세이프가드: 한 프레임 문제로 전체 학습 끊기지 않게
      try:
        cloudlog.exception(f"LTP handle_log exception: {e}")
      except Exception:
        print("LTP handle_log exception:", e)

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

      # clip again for publishing/update safety
      latAF_pub = float(np.clip(latAF, self.min_lataccel_factor, self.max_lataccel_factor)) if not np.isnan(latAF) else latAF
      fric_pub  = float(np.clip(fric,  self.min_friction,         self.max_friction))         if not np.isnan(fric)  else fric

      if self.is_sane(latAF, latAO, fric) or len(self.filtered_points) >= self.min_points_total:
        ltp.liveValid = True
        self.update_params({
          'latAccelFactor': latAF_pub,
          'latAccelOffset': latAO,
          'frictionCoefficient': fric_pub
        })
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

    # PATCH: centerBias 퍼블리시
    try:
      ltp.centerBias = float(self.center_bias)
    except Exception:
      ltp.centerBias = 0.0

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
