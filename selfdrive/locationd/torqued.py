#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
더 안전한 실시간 토크 추정기(Anchor Defaults 적용)
- MIN_VEL 중복 문제 해결 + 단위 명확화
- 더 안전한 PointBuckets.is_valid 로직
- latAccelOffset에 대한 온전성 경계 추가
- 직선 폴백 샘플링 완화(편향 감소)
- SVD를 중심으로 한 광범위한 예외 처리
- 더 강력한 페일세이프 + 더 명확한 로그
- (업데이트) 직선 샘플링이 더 엄격해짐(abs(latAcc)<0.2 & 5% -> 1%)
- (업데이트) 초기 적응 속도 향상, 안정화 속도 저하(감쇠 스케줄)
- (업데이트) 충분한 포인트가 수집되면 온전성 범위 좁아짐
- (수정) 'points'에 대해 filtered_params가 더 이상 생성되지 않음
- (수정) 데시메이션된 min_bucket_points가 int(min 1)임
- (수정) enough_points가 self.min_points_total을 일관되게 사용함
- (안전) 초기 타임라인 오류를 방지하기 위한 interp 가드
- (Anchor) 기본 latAccelFactor=2.4, friction=0.175  ← 변경
- (Weighted) 코너 데이터 가중치 상향, 직선 데이터 가중치 하향

[통합 개선]
- 직선 전용 버킷 추가(느슨한 yaw_rate<0.05, |latAcc|<0.3)
- 속도 기반 가변 반영(저속10%/중속20%/고속30%), warm-up 30초 동안 2배
- EMA(α=0.1) 기반 세션 간 누적 저장/복원

[버그픽스 추가]
- 정지/파킹 시 파라미터 **동결**(vEgo<0.3m/s + 2초 홀드)
- 추정값 NaN/비정상 시 **필터 업데이트 금지 및 안전값으로 대체**
- Raw/Filtered 필드는 항상 **숫자**로 채움(null 방지)
- 포인트 **디시메이션**으로 버킷 급증 억제
- 수동조향/비활성/정지 시 포인트 수집 차단 강화

[응답성 패치]
- 코너 전용 속도 임계 하향(30→20km/h)
- 곡선에서 이득(latAccelFactor) **빠르게↑**, 직선 복원 시 **느리게↓** (비대칭 적응)
- 코너 포인트 채택 확률 소폭 상향(12%→18%)
- 워밍업 중 직선 블렌딩 상한 완화(0.6→0.45)

코너에서 너무 공격적으로 느껴지면 CURVE_UP_FAST_MULT를 0.35 → 0.45로 올리면 상승 속도가 완만해져.
LAT_ACCEL_FACTOR_ANCHOR를 2.4 → 2.6~2.8로 소폭 올려 시작점을 앞당겨봐. (상한 클램프가 있으니 폭주는 없음)
"""

import os
import sys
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

# -----------------------------
# 이쿼녹스 토크 디폴트값 (요청값)
# -----------------------------
LAT_ACCEL_FACTOR_ANCHOR = 2.8   # 2.6 → 2.8 (초기 반응 앞당김)
FRICTION_ANCHOR = 0.175

# -----------------------------
# Tunables
# -----------------------------
HISTORY = 5  # secs
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 2000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600

# Velocity thresholds (m/s). 10 km/h ≈ 2.78 m/s
MIN_VEL_MS = 8.33           # 30 km/h (직선/기본 임계 유지)
MIN_VEL_CURVE_MS = 5.56     # ✅ 20 km/h (코너 전용 임계)
FREEZE_UPDATE_MS = 5.56     # ✅ 20 km/h (이하에서는 필터 업데이트 동결)
PARK_VEL_MS = 0.30          # 정지/파킹 판정
FREEZE_AFTER_STOP_S = 2.0   # 정지 후 추가 홀드

# Sample decimation (버킷 폭증 억제)
CORNER_KEEP_PROB = 0.18     # ✅ 코너 포인트 채택 확률(12% → 18%)
STRAIGHT_KEEP_PROB = 0.02   # 직선 포인트 채택 확률(2%)

FRICTION_FACTOR = 1.5   # ~85% of data coverage
FACTOR_SANITY = 0.3     # latAccelFactor sanity band ±30%
FRICTION_SANITY = 0.5   # friction sanity band ±50%
OFFSET_SANITY_ABS = 0.5 # |latAccelOffset| ≤ 0.5 (empirical safe bound)

STEER_MIN_THRESHOLD = 0.02
MIN_FILTER_DECAY = 20           # 50 → 20, 필터 반응 속도 증가
MAX_FILTER_DECAY = 250
LAT_ACC_THRESHOLD = 3.0  # absolute lateral acceleration limit (m/s^2)

# steer bucket ranges (코너용)
STEER_BUCKET_BOUNDS = [
  (-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0.0),
  (0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)
]
MIN_BUCKET_POINTS = np.array([100, 300, 500, 500, 500, 500, 300, 100])

# 직선 전용 버킷 (steer≈0 영역만 사용)
STRAIGHT_BUCKET_BOUNDS = [(0.0, 0.1)]
MIN_BUCKET_POINTS_STRAIGHT = np.array([200])

# 직선 판별 파라미터(학습 속도 우선 → 느슨)
STRAIGHT_YAW_RATE_MAX = 0.05  # rad/s (≈2.9°/s)
STRAIGHT_LATACC_MAX = 0.3     # m/s^2

# warm-up
WARMUP_SECS = 30.0  # 시동 후 30초
EMA_ALPHA = 0.1     # 세션 간 누적 비율

# ✅ 비대칭 적응(곡선 즉응성 향상)
CURVE_YAWRATE_MIN = 0.05      # 곡률 감지 최소 요레이트(rad/s)
CURVE_UP_FAST_MULT = 0.45       # 0.35 → 0.45, 상승 시 반응 완만화
CURVE_DOWN_SLOW_MULT = 1.5      # 하강 시 느리게 유지
STRAIGHT_WARMUP_MAX_W = 0.45  # 워밍업 중 직선 블렌딩 상한(기존 0.6)

MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2  # secs

VERSION = 6  # bump: 30km/h 이상에서만 수집/업데이트 + 기본값 변경

def slope2rot(slope):
  sin = np.sqrt(slope**2 / (slope**2 + 1))
  cos = np.sqrt(1 / (slope**2 + 1))
  return np.array([[cos, -sin], [sin, cos]])

def merge_with_cache(old_val, new_val, alpha=EMA_ALPHA):
  if old_val is None or np.isnan(old_val):
    return new_val
  if new_val is None or np.isnan(new_val):
    return old_val
  return (1.0 - alpha) * float(old_val) + alpha * float(new_val)

def _finite(val):
  return val is not None and np.isfinite(val)

def _sanitize_num(val, fallback):
  return float(val) if _finite(val) else float(fallback)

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
    self.buckets_min_points = {bounds: int(min_point) for bounds, min_point in zip(x_bounds, min_points)}
    self.min_points_total = int(min_points_total)

  def bucket_lengths(self):
    return [len(v) for v in self.buckets.values()]

  def __len__(self):
    return sum(self.bucket_lengths())

  def is_valid(self):
    # Allow either: (a) total points enough, or (b) each bucket has enough
    bucket_check = all(len(v) >= min_pts for v, min_pts in zip(self.buckets.values(), self.buckets_min_points.values()))
    total_check = self.__len__() >= self.min_points_total
    return total_check or bucket_check

  def show_bucket_status(self):
    lines = []
    for (low, high), cur, tgt in zip(self.x_bounds, self.bucket_lengths(), self.buckets_min_points.values()):
      status = "(success)" if cur >= tgt else "(fail)"
      lines.append(f"[{low:.2f}~{high:.2f}] cur:{cur} tgt:{tgt} {status}\n")
    return "".join(lines)

  def add_point(self, x, y, times: int = 1):
    times = max(1, min(3, int(times)))  # duplicate the point to emulate weight
    for bound_min, bound_max in self.x_bounds:
      if (x >= bound_min) and (x < bound_max):
        for _ in range(times):
          self.buckets[(bound_min, bound_max)].append([x, 1.0, y])
        break

  def get_points(self, num_points=None):
    points = np.vstack([x.arr for x in self.buckets.values()]) if len(self) > 0 else np.empty((0, 3))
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
    self.lag = CP.steerActuatorDelay + 0.2   # from controlsd

    if decimated:
      self.min_bucket_points = np.maximum((MIN_BUCKET_POINTS // 10), 1).astype(int)
      self.min_points_total = MIN_POINTS_TOTAL_QLOG
      self.fit_points = FIT_POINTS_TOTAL_QLOG
      self.min_bucket_points_straight = np.maximum((MIN_BUCKET_POINTS_STRAIGHT // 10), 1).astype(int)
      self.min_points_total_straight = max(int(MIN_POINTS_TOTAL_QLOG * 0.3), 100)
    else:
      self.min_bucket_points = MIN_BUCKET_POINTS
      self.min_points_total = MIN_POINTS_TOTAL
      self.fit_points = FIT_POINTS_TOTAL
      self.min_bucket_points_straight = MIN_BUCKET_POINTS_STRAIGHT
      self.min_points_total_straight = max(int(MIN_POINTS_TOTAL * 0.3), 200)

      # Anchor defaults (고정)
      self.offline_latAccelFactor = LAT_ACCEL_FACTOR_ANCHOR
      self.offline_friction = FRICTION_ANCHOR
      self.resets = 0  # 카운터는 float 대신 int

      # 기타 내부 상태
      self.points = []
      self.is_valid = False

    # CP의 torque 값 채택: 버그 방지를 위한 sanity gate
    if CP.lateralTuning.which() == 'torque':
      try:
        fric_cp = float(CP.lateralTuning.torque.friction)
        fact_cp = float(CP.lateralTuning.torque.latAccelFactor)
        # 너무 작은 기본값(예: 0.05 / 2.0)이면 무시하고 앵커 유지
        if np.isfinite(fric_cp) and np.isfinite(fact_cp) and (fact_cp > 0.5) and (fric_cp > 0.08):
          self.offline_friction = fric_cp
          self.offline_latAccelFactor = fact_cp
        else:
          cloudlog.warning(f"torque estimator: CP torque values out of sanity (latAccelFactor={fact_cp}, friction={fric_cp}); using anchors")
      except Exception:
        cloudlog.warning("torque estimator: failed to read CP torque tuning; using anchors")

    # state for blending/warm-up
    self.start_time = None
    self.last_vego = None
    self.last_yaw_rate = None
    self.last_time = None
    self.last_is_frozen = False
    self.stop_freeze_until = 0.0

    self.reset()

    initial_params = {
      'latAccelFactor': self.offline_latAccelFactor,
      'latAccelOffset': 0.0,
      'frictionCoefficient': self.offline_friction,
    }
    initial_points = []
    self.decay = MIN_FILTER_DECAY

    # sanity bands (base) — anchors 기준
    self.min_lataccel_factor = (1.0 - FACTOR_SANITY) * self.offline_latAccelFactor
    self.max_lataccel_factor = (1.0 + FACTOR_SANITY) * self.offline_latAccelFactor
    self.min_friction = (1.0 - FRICTION_SANITY) * self.offline_friction
    self.max_friction = (1.0 + FRICTION_SANITY) * self.offline_friction
    self.max_offset_abs = OFFSET_SANITY_ABS

    # try to restore cached params (EMA merge)
    params = Params()
    params_cache = params.get("LiveTorqueCarParams")
    torque_cache = params.get("LiveTorqueParameters")
    if params_cache is not None and torque_cache is not None:
      try:
        cache_ltp = log.Event.from_bytes(torque_cache).liveTorqueParameters
        cache_CP = car.CarParams.from_bytes(params_cache)
        if self.get_restore_key(cache_CP, cache_ltp.version) == self.get_restore_key(CP, VERSION):
          if cache_ltp.liveValid:
            initial_params = {
              'latAccelFactor': merge_with_cache(self.offline_latAccelFactor, cache_ltp.latAccelFactorFiltered),
              'latAccelOffset': merge_with_cache(0.0, cache_ltp.latAccelOffsetFiltered),
              'frictionCoefficient': merge_with_cache(self.offline_friction, cache_ltp.frictionCoefficientFiltered)
            }
          initial_points = cache_ltp.points
          self.decay = cache_ltp.decay
          self.corner_points.load_points(initial_points)
          cloudlog.info("restored torque params from EMA cache")
      except Exception:
        cloudlog.exception("failed to restore cached torque params")
        try:
          params.remove("LiveTorqueCarParams")
          params.remove("LiveTorqueParameters")
        except Exception as e:
          cloudlog.warning(f"torque cache remove error: {e}")

    self.filtered_params = {
      'latAccelFactor': FirstOrderFilter(initial_params['latAccelFactor'], self.decay, DT_MDL),
      'latAccelOffset': FirstOrderFilter(initial_params['latAccelOffset'], self.decay, DT_MDL),
      'frictionCoefficient': FirstOrderFilter(initial_params['frictionCoefficient'], self.decay, DT_MDL),
    }

  def straight_weight(self, vego: float, yaw_rate: float, t: float) -> float:
    if yaw_rate is None or abs(yaw_rate) > STRAIGHT_YAW_RATE_MAX:
      return 0.0
    if vego is None:
      return 0.0

    if vego < 15.0:
      w = 0.1
    elif vego < 30.0:
      w = 0.2
    else:
      w = 0.3

    if (self.start_time is not None) and (t - self.start_time < WARMUP_SECS):
      w *= 2.0

    # ✅ 워밍업 중 직선 가중 상한 완화
    return float(max(0.0, min(STRAIGHT_WARMUP_MAX_W, w)))

  def get_restore_key(self, CP, version):
    # 캐시 키는 차량/튜닝종류/버전 위주로 구성 (CP 내부 수치 변동에 덜 민감)
    which = CP.lateralTuning.which()
    return (CP.carFingerprint, which, version)

  def reset(self):
    self.resets += 1.0
    self.invalid_values_tracker = 0.0
    self.decay = MIN_FILTER_DECAY
    self.raw_points = defaultdict(lambda: deque(maxlen=self.hist_len))
    # 코너/직선 버킷 분리
    self.corner_points = PointBuckets(
      x_bounds=STEER_BUCKET_BOUNDS,
      min_points=self.min_bucket_points,
      min_points_total=self.min_points_total,
    )
    self.straight_points = PointBuckets(
      x_bounds=STRAIGHT_BUCKET_BOUNDS,
      min_points=self.min_bucket_points_straight,
      min_points_total=self.min_points_total_straight,
    )

  def _estimate_params_from_points(self, points):
    if points is None or len(points) < 8:
      return np.nan, np.nan, np.nan
    try:
      if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"unexpected points shape: {points.shape}")
      _, _, v = np.linalg.svd(points, full_matrices=False)
      if v.shape[0] < 3 or v.shape[1] < 3:
        raise IndexError("SVD output has unexpected shape for TLS")
      slope, offset = -v.T[0:2, 2] / v.T[2, 2]
      _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
      friction_coeff = float(np.std(spread) * FRICTION_FACTOR)
      if not np.isfinite(friction_coeff) or friction_coeff < 0.0:
        friction_coeff = np.nan
    except (np.linalg.LinAlgError, IndexError, ValueError) as e:
      cloudlog.exception(f"Error computing live torque params: {e}")
      slope = offset = friction_coeff = np.nan
    return float(slope), float(offset), float(friction_coeff)

  def estimate_params_corner(self):
    points = self.corner_points.get_points(self.fit_points)
    return self._estimate_params_from_points(points)

  def estimate_params_straight(self):
    points = self.straight_points.get_points(min(self.fit_points // 2, 800))
    slope, offset, _ = self._estimate_params_from_points(points)
    return float(slope), float(offset)

  def _update_decay(self):
    if self.decay < 100:
      self.decay = min(self.decay + 3 * DT_MDL, 100)
    else:
      self.decay = min(self.decay + DT_MDL, MAX_FILTER_DECAY)

  def update_params(self, params):
    """✅ 곡선에서 이득↑ 빠르게 / ↓ 느리게 적용하는 비대칭 적응"""
    self._update_decay()
    base_decay = self.decay

    # 현재 주행 상황(곡률) 읽기
    yaw = abs(self.last_yaw_rate) if self.last_yaw_rate is not None else 0.0
    v   = self.last_vego if self.last_vego is not None else 0.0
    curve_active = (v > MIN_VEL_CURVE_MS) and (yaw > CURVE_YAWRATE_MIN)

    for param, value in params.items():
      if not _finite(value):
        continue

      cur = self.filtered_params[param].x
      decay_use = base_decay

      # ✅ 곡선에서 latAccelFactor는 빠르게↑, 느리게↓
      if param == 'latAccelFactor' and curve_active:
        if value > cur:  # 상승: 반응 빠르게
          decay_use = max(MIN_FILTER_DECAY * CURVE_UP_FAST_MULT, base_decay * CURVE_UP_FAST_MULT)
        elif value < cur:  # 하강: 천천히
          decay_use = min(MAX_FILTER_DECAY, base_decay * CURVE_DOWN_SLOW_MULT)

      # 업데이트 순서: 알파(감쇠) 먼저 설정 후 값 반영
      self.filtered_params[param].update_alpha(decay_use)
      self.filtered_params[param].update(value)

  def _dynamic_bands(self):
    if len(self.corner_points) > 1.5 * self.min_points_total:
      factor_band = FACTOR_SANITY * 0.5
      friction_band = FRICTION_SANITY * 0.5
    else:
      factor_band = FACTOR_SANITY
      friction_band = FRICTION_SANITY

    min_factor = (1.0 - factor_band) * self.offline_latAccelFactor
    max_factor = (1.0 + factor_band) * self.offline_latAccelFactor
    min_fric   = (1.0 - friction_band) * self.offline_friction
    max_fric   = (1.0 + friction_band) * self.offline_friction
    return min_factor, max_factor, min_fric, max_fric

  def _coerce_params(self, latFactor, latOffset, friction):
    # NaN/None → 필터값/오프라인 기본값으로 대체 후 클램프
    curF = _sanitize_num(self.filtered_params['latAccelFactor'].x, self.offline_latAccelFactor)
    curO = _sanitize_num(self.filtered_params['latAccelOffset'].x, 0.0)
    curR = _sanitize_num(self.filtered_params['frictionCoefficient'].x, self.offline_friction)

    min_factor, max_factor, min_fric, max_fric = self._dynamic_bands()

    latF = np.clip(_sanitize_num(latFactor, curF), min_factor, max_factor)
    latO = np.clip(_sanitize_num(latOffset, curO), -self.max_offset_abs, self.max_offset_abs)
    fric = np.clip(_sanitize_num(friction, curR), min_fric, max_fric)
    return float(latF), float(latO), float(fric)

  def _freeze_check(self, t, vego):
    # vEgo 낮으면 동결 타이머 연장
    if vego is not None and vego < PARK_VEL_MS:
      self.stop_freeze_until = max(self.stop_freeze_until, t + FREEZE_AFTER_STOP_S)
    self.last_is_frozen = (t < self.stop_freeze_until)
    return self.last_is_frozen

  def is_sane(self, latF, latO, fric):
    minF, maxF, minR, maxR = self._dynamic_bands()
    return (
      _finite(latF) and _finite(latO) and _finite(fric) and
      (minF <= latF <= maxF) and (-self.max_offset_abs <= latO <= self.max_offset_abs) and
      (minR <= fric <= maxR)
    )

  def handle_log(self, t, which, msg):
    if self.start_time is None:
      self.start_time = t

    if which == "carControl":
      self.raw_points["carControl_t"].append(t + self.lag)
      self.raw_points["steer_torque"].append(-msg.actuatorsOutput.steer)
      self.raw_points["active"].append(msg.latActive)

    elif which == "carState":
      self.raw_points["carState_t"].append(t + self.lag)
      self.raw_points["vego"].append(msg.vEgo)
      self.raw_points["steer_override"].append(msg.steeringPressed)

    elif which == "liveLocationKalman":
      if len(self.raw_points['steer_torque']) == self.hist_len:
        yaw_rate = msg.angularVelocityCalibrated.value[2]
        roll = msg.orientationNED.value[0]
        self.last_yaw_rate = float(yaw_rate)
        self.last_time = float(t)

        # Guards for interp (early times)
        if len(self.raw_points['carState_t']) >= 2 and len(self.raw_points['steer_override']) >= 2:
          steer_override = np.interp(
            np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
            self.raw_points['carState_t'],
            self.raw_points['steer_override']
          ).astype(bool)
        else:
          steer_override = np.array([False], dtype=bool)

        if len(self.raw_points['carState_t']) >= 2 and len(self.raw_points['vego']) >= 2:
          vego = float(np.interp(t, self.raw_points['carState_t'], self.raw_points['vego']))
          self.last_vego = vego
        else:
          return

        if len(self.raw_points['carControl_t']) >= 2 and len(self.raw_points['steer_torque']) >= 2:
          steer = float(np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque']))
        else:
          return

        # 정지/파킹 동결 플래그 갱신
        is_frozen = self._freeze_check(t, vego)

        lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)

        # relaxed thresholds for data collection
        min_steer = 0.005
        max_latacc = LAT_ACC_THRESHOLD + 1.0

        # === 코너 데이터 수집 (✅ 20 km/h부터) ===
        if (not any(steer_override)) and (vego > MIN_VEL_CURVE_MS) and (abs(steer) > min_steer) and (abs(lateral_acc) <= max_latacc) and (not is_frozen):
          # 디시메이션: 확률적으로 채택
          if np.random.random() < CORNER_KEEP_PROB:
            if abs(lateral_acc) < 0.3:
              times = 1
            elif abs(lateral_acc) > 1.2:
              times = 2  # 과도한 중복 축소
            elif abs(lateral_acc) > 0.8:
              times = 2
            else:
              times = 1
            self.corner_points.add_point(float(steer), float(lateral_acc), times=times)

        # === 직선 전용 버킷 수집 (직선은 종전 30km/h 유지) ===
        if (abs(steer) <= min_steer) and (vego > MIN_VEL_MS) and (abs(lateral_acc) < STRAIGHT_LATACC_MAX) and (not any(steer_override)) and (not is_frozen):
          w = self.straight_weight(vego, yaw_rate, t)
          if w > 0.0 and (np.random.random() < STRAIGHT_KEEP_PROB):
            times = max(1, min(2, int(round(w * 10.0 / 4.0))))  # 0~0.6 → 1~2
            self.straight_points.add_point(0.0, float(lateral_acc), times=times)

  def get_msg(self, valid=True, with_points=False):
    msg = messaging.new_message('liveTorqueParameters')
    msg.valid = valid
    liveTorqueParameters = msg.liveTorqueParameters
    liveTorqueParameters.version = VERSION

    # 기본 출력(안전) 초기화: 항상 숫자
    curF = _sanitize_num(self.filtered_params['latAccelFactor'].x, self.offline_latAccelFactor)
    curO = _sanitize_num(self.filtered_params['latAccelOffset'].x, 0.0)
    curR = _sanitize_num(self.filtered_params['frictionCoefficient'].x, self.offline_friction)

    # 기본값으로 Raw 채워두고 필요 시 갱신 (null 방지)
    liveTorqueParameters.latAccelFactorRaw = float(curF)
    liveTorqueParameters.latAccelOffsetRaw = float(curO)
    liveTorqueParameters.frictionCoefficientRaw = float(curR)

    # ✅ 20km/h 미만에서는 필터 업데이트(라이브 튜닝) 동결
    freeze_update = self.last_is_frozen or (self.last_vego is not None and self.last_vego < FREEZE_UPDATE_MS)

    if self.corner_points.is_valid():
      # 1차 추정(코너)
      latFactor_c, latOffset_c, friction_c = self.estimate_params_corner()

      # 2차 보완(직선)
      latFactor_s, latOffset_s = np.nan, np.nan
      use_straight = len(self.straight_points) >= self.min_points_total_straight
      if use_straight:
        latFactor_s, latOffset_s = self.estimate_params_straight()

      w = self.straight_weight(self.last_vego, self.last_yaw_rate, self.last_time) if use_straight else 0.0
      if not np.isfinite(latFactor_s):
        w = 0.0

      latFactor_blend = (1.0 - w) * latFactor_c + w * latFactor_s if np.isfinite(latFactor_c) else latFactor_c
      latOffset_blend = (1.0 - w) * latOffset_c + w * latOffset_s if np.isfinite(latOffset_c) and np.isfinite(latOffset_s) else latOffset_c
      friction_use = friction_c  # 마찰은 코너 기반

      # Raw 갱신(가능하면)
      if _finite(latFactor_blend): liveTorqueParameters.latAccelFactorRaw = float(latFactor_blend)
      if _finite(latOffset_blend): liveTorqueParameters.latAccelOffsetRaw = float(latOffset_blend)
      if _finite(friction_use):    liveTorqueParameters.frictionCoefficientRaw = float(friction_use)

      sane = self.is_sane(latFactor_blend, latOffset_blend, friction_use)
      enough_points = len(self.corner_points) >= self.min_points_total

      # 업데이트에 사용할 값(클램프/대체)
      latF_use, latO_use, fric_use = self._coerce_params(latFactor_blend, latOffset_blend, friction_use)

      if sane or enough_points:
        if not sane and enough_points:
          cloudlog.warning("live torque: forcing liveValid=True (enough points) with clamped params")
        liveTorqueParameters.liveValid = True

        # 정지/파킹 동결 시 필터 업데이트 금지
        if not freeze_update:
          self.update_params(
            {
              'latAccelFactor': latF_use,
              'latAccelOffset': latO_use,
              'frictionCoefficient': fric_use,
            }
          )
        else:
          cloudlog.info("live torque: params frozen due to low speed/parking")
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
      else:
        cloudlog.warning(
          f"live torque: params outside acceptable bounds; marking invalid "
          f"(latAccelFactor={latFactor_blend}, offset={latOffset_blend}, friction={fric_use})"
        )
        liveTorqueParameters.liveValid = False
        self.invalid_values_tracker += 1.0
        if self.invalid_values_tracker > MAX_INVALID_THRESHOLD and len(self.corner_points) < self.min_points_total:
          self.reset()
        if self.invalid_values_tracker > (3 * MAX_INVALID_THRESHOLD):
          cloudlog.warning("live torque: sustained invalid values; hard reset")
          self.reset()
    else:
      # 유효 포인트 부족 시에도 Raw/Filtered는 숫자로 유지
      liveTorqueParameters.liveValid = False

    if with_points:
      pts_corner = self.corner_points.get_points()
      pts_straight = self.straight_points.get_points()
      pts = np.vstack([pts_corner, pts_straight]) if len(pts_corner) or len(pts_straight) else np.empty((0,3))
      liveTorqueParameters.points = (pts[:, [0, 2]].tolist() if len(pts) else [])

    # 필터 출력 클램프(드리프트 억제)
    minF, maxF, minR, maxR = self._dynamic_bands()
    fF = float(np.clip(_sanitize_num(self.filtered_params['latAccelFactor'].x, self.offline_latAccelFactor), minF, maxF))
    fO = float(np.clip(_sanitize_num(self.filtered_params['latAccelOffset'].x, 0.0), -self.max_offset_abs, self.max_offset_abs))
    fR = float(np.clip(_sanitize_num(self.filtered_params['frictionCoefficient'].x, self.offline_friction), minR, maxR))

    liveTorqueParameters.latAccelFactorFiltered = fF
    liveTorqueParameters.latAccelOffsetFiltered = fO
    liveTorqueParameters.frictionCoefficientFiltered = fR
    liveTorqueParameters.totalBucketPoints = len(self.corner_points) + len(self.straight_points)
    liveTorqueParameters.bucketPoints = (
      "[Corner]\n" + self.corner_points.show_bucket_status() +
      "[Straight]\n" + self.straight_points.show_bucket_status()
    )
    liveTorqueParameters.decay = self.decay
    liveTorqueParameters.maxResets = self.resets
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
    # 세션 종료 시: EMA로 누적 저장
    signal.signal(sig, signal.SIG_DFL)
    cloudlog.warning("caching torque params with EMA merge")

    params = Params()
    params.put("LiveTorqueCarParams", CP.as_builder().to_bytes())

    msg = estimator.get_msg(with_points=True)

    try:
      prev_bytes = params.get("LiveTorqueParameters")
      if prev_bytes is not None:
        prev = log.Event.from_bytes(prev_bytes).liveTorqueParameters
        cur = msg.liveTorqueParameters

        cur.latAccelFactorFiltered = merge_with_cache(prev.latAccelFactorFiltered, cur.latAccelFactorFiltered, EMA_ALPHA)
        cur.latAccelOffsetFiltered = merge_with_cache(prev.latAccelOffsetFiltered, cur.latAccelOffsetFiltered, EMA_ALPHA)
        cur.frictionCoefficientFiltered = merge_with_cache(prev.frictionCoefficientFiltered, cur.frictionCoefficientFiltered, EMA_ALPHA)
        cur.decay = max(prev.decay, cur.decay)
      params.put("LiveTorqueParameters", msg.to_bytes())
    except Exception:
      cloudlog.exception("EMA cache merge failed; saving current snapshot")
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

    # 4Hz driven by liveLocationKalman (DT_MDL=0.05 → 20Hz; 5 frames ≈ 0.25s)
    if sm.frame % 5 == 0:
      pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))

if __name__ == "__main__":
  main()
