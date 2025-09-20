#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Equinox 2020 Diesel — Real-time Torque Estimator (Corner-Response & Centering)
- Faster corner detection & response, conservative straight blending during warm-up
- Corner boost: temporary latAccelFactor up-bias within safe bands
- Friction bump on turn to break static friction (small, bounded)
- Straight-line recentering: gently pull latAccelOffset -> 0 to avoid left-hug
- Deterministic RNG, ring-buffer NPQueue, stratified sampling
- Robust validity checks (L/R coverage), asymmetric adaptation wired
- Bands tighten with data, EMA persistence across sessions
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

# =========================
# Equinox 2020 Diesel Anchors (baseline torque tuning)
# =========================
LAT_ACCEL_FACTOR_ANCHOR = 3.05   # ↑ 코너 즉응성 전진
FRICTION_ANCHOR         = 0.180  # 약간 상향(스틱-슬립 대응)

# =========================
# Tunables
# =========================
HISTORY = 5.0
POINTS_PER_BUCKET = 1500

MIN_POINTS_TOTAL        = 2200
MIN_POINTS_TOTAL_QLOG   = 700
FIT_POINTS_TOTAL        = 2200
FIT_POINTS_TOTAL_QLOG   = 700

# Velocity thresholds (m/s). 10 km/h ≈ 2.78 m/s
MIN_VEL_MS          = 6.94   # 직선 학습 25 km/h~
MIN_VEL_CURVE_MS    = 3.33   # ↓ 코너 학습 12 km/h~
FREEZE_UPDATE_MS    = 4.50   # ↓ 16.2 km/h 미만 필터 동결
PARK_VEL_MS         = 0.30
FREEZE_AFTER_STOP_S = 2.0

# Sample decimation
CORNER_KEEP_PROB   = 0.28    # ↑ 코너 채택률
STRAIGHT_KEEP_PROB = 0.06

FRICTION_FACTOR = 1.5
FACTOR_SANITY   = 0.30
FRICTION_SANITY = 0.50
OFFSET_SANITY_ABS = 0.5

STEER_MIN_THRESHOLD = 0.02
MIN_FILTER_DECAY = 12
MAX_FILTER_DECAY = 250
LAT_ACC_THRESHOLD = 3.5

# steer bucket ranges — L/R 대칭
STEER_BUCKET_BOUNDS = [
  (-0.6, -0.35), (-0.35, -0.2), (-0.2, -0.1), (-0.1, 0.0),
  (0.0, 0.1), (0.1, 0.2), (0.2, 0.35), (0.35, 0.6)
]
MIN_BUCKET_POINTS = np.array([120, 320, 520, 520, 520, 520, 320, 120])

# 직선 전용 버킷
STRAIGHT_BUCKET_BOUNDS = [(0.0, 0.1)]
MIN_BUCKET_POINTS_STRAIGHT = np.array([220])

# 직선 판별
STRAIGHT_YAW_RATE_MAX = 0.045
STRAIGHT_LATACC_MAX   = 0.30

# Warm-up & EMA
WARMUP_SECS = 30.0
EMA_ALPHA   = 0.10

# Asymmetric adaptation
CURVE_YAWRATE_MIN       = 0.03   # ↓ 코너 감지 더 민감
CURVE_UP_FAST_MULT      = 0.35   # ↓ 상승 더 빠르게
CURVE_DOWN_SLOW_MULT    = 1.7    # ↑ 복원 더 느리게
STRAIGHT_WARMUP_MAX_W   = 0.35   # 워밍업 직선 상한 더 보수

# Corner boost (within bands)
CURVE_BOOST_MAX         = 0.14   # 최대 +14% latAccelFactor 임시 상향
CURVE_BOOST_YAW_REF     = 0.12   # ~6.9°/s 기준 스케일

# Friction bump on turn
FRICTION_CURVE_BUMP_MAX = 0.025  # 마찰 임시가산 상한

# Straight recentering (reduce left/right hug)
RECENTER_YAW_MAX        = 0.02   # 직선 판단 yaw_rate
RECENTER_LATACC_MAX     = 0.10
RECENTER_SPEED_MIN_MS   = 8.33   # ≥30 km/h에서만
RECENTER_GAIN           = 0.18   # 오프셋을 (1-GAIN)로 수축

MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2  # secs

VERSION = 8  # bump: corner boost + recentering

# =========================
# Utilities
# =========================
def slope2rot(slope: float):
  sin = np.sqrt(slope**2 / (slope**2 + 1.0))
  cos = np.sqrt(1.0 / (slope**2 + 1.0))
  return np.array([[cos, -sin], [sin, cos]])

def merge_with_cache(old_val, new_val, alpha=EMA_ALPHA):
  if old_val is None or np.isnan(old_val): return new_val
  if new_val is None or np.isnan(new_val): return old_val
  return (1.0 - alpha) * float(old_val) + alpha * float(new_val)

def _finite(val): return val is not None and np.isfinite(val)
def _sanitize_num(val, fallback): return float(val) if _finite(val) else float(fallback)

# =========================
# Ring Buffer
# =========================
class NPQueue:
  def __init__(self, maxlen: int, rowsize: int):
    self.maxlen = maxlen
    self.rowsize = rowsize
    self.arr = np.zeros((maxlen, rowsize), dtype=float)
    self.size = 0
    self.idx = 0

  def __len__(self): return self.size

  def append(self, pt):
    self.arr[self.idx] = pt
    self.idx = (self.idx + 1) % self.maxlen
    self.size = min(self.size + 1, self.maxlen)

  @property
  def view(self):
    return self.arr[:self.size] if self.size < self.maxlen else self.arr

# =========================
# Stratified Buckets
# =========================
class PointBuckets:
  def __init__(self, x_bounds, min_points, min_points_total):
    self.bounds = list(x_bounds)
    self.buckets = [NPQueue(POINTS_PER_BUCKET, 3) for _ in self.bounds]
    self.min_pts = [int(m) for m in min_points]
    self.min_points_total = int(min_points_total)

  def bucket_lengths(self):
    return [len(q) for q in self.buckets]

  def __len__(self):
    return sum(self.bucket_lengths())

  def is_valid(self):
    total_ok = self.__len__() >= self.min_points_total
    bucket_ok = all(cur >= tgt for cur, tgt in zip(self.bucket_lengths(), self.min_pts))
    # L/R coverage: each side ≥ 20% of total requirement
    left = right = 0
    for (low, high), q in zip(self.bounds, self.buckets):
      c = len(q)
      if high <= 0.0 or low < 0.0: left += c
      if low >= 0.0 or high > 0.0: right += c
    coverage_ok = (left >= 0.2 * self.min_points_total) and (right >= 0.2 * self.min_points_total)
    return total_ok or (bucket_ok and coverage_ok)

  def show_bucket_status(self):
    lines = []
    for (low, high), cur, tgt in zip(self.bounds, self.bucket_lengths(), self.min_pts):
      status = "(ok)" if cur >= tgt else "(need)"
      lines.append(f"[{low:.2f}~{high:.2f}] cur:{cur} tgt:{tgt} {status}\n")
    return "".join(lines)

  def add_point(self, x, y, times: int = 1):
    times = max(1, min(3, int(times)))
    for i, (low, high) in enumerate(self.bounds):
      if (x >= low) and (x < high):
        for _ in range(times):
          self.buckets[i].append([x, 1.0, y])
        break

  def get_points(self, num_points=None):
    all_views = [q.view for q in self.buckets]
    if num_points is None:
      pts = [v for v in all_views if len(v)]
      return np.vstack(pts) if pts else np.empty((0, 3))
    k = max(1, num_points // max(1, len(all_views)))
    out = []
    for v in all_views:
      n = len(v)
      if n == 0: continue
      idx = np.random.choice(n, min(n, k), replace=False)
      out.append(v[idx])
    return np.vstack(out) if out else np.empty((0, 3))

# =========================
# Estimator
# =========================
class TorqueEstimator:
  def __init__(self, CP, decimated=False):
    self.hist_len = int(HISTORY / DT_MDL)
    self.lag = CP.steerActuatorDelay + 0.2

    # deterministic RNG
    self.rng = np.random.default_rng(12345)

    # decimation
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
      self.min_points_total_straight = max(int(MIN_POINTS_TOTAL * 0.3), 220)

    # Anchors
    self.offline_latAccelFactor = LAT_ACCEL_FACTOR_ANCHOR
    self.offline_friction       = FRICTION_ANCHOR
    self.resets = 0

    # clamp bounds
    self.max_offset_abs = OFFSET_SANITY_ABS
    self.max_latAccelFactor = self.offline_latAccelFactor * (1.0 + FACTOR_SANITY)
    self.min_latAccelFactor = self.offline_latAccelFactor * (1.0 - FACTOR_SANITY)

    # override from CP if sane
    if CP.lateralTuning.which() == 'torque':
      try:
        fric_cp = float(CP.lateralTuning.torque.friction)
        fact_cp = float(CP.lateralTuning.torque.latAccelFactor)
        if np.isfinite(fric_cp) and np.isfinite(fact_cp) and (fact_cp > 0.5) and (fric_cp > 0.08):
          self.offline_friction = fric_cp
          self.offline_latAccelFactor = fact_cp
        else:
          cloudlog.warning("torque estimator: CP torque out of sanity; using anchors")
      except Exception:
        cloudlog.warning("torque estimator: failed to read CP torque tuning; using anchors")

    # states
    self.start_time = None
    self.last_vego = None
    self.last_yaw_rate = None
    self.last_time = None
    self.last_is_frozen = False
    self.stop_freeze_until = 0.0

    self.reset()

    # initial filters
    initial_params = {
      'latAccelFactor': self.offline_latAccelFactor,
      'latAccelOffset': 0.0,
      'frictionCoefficient': self.offline_friction,
    }
    self.decay = 10  # 아주 초기 즉응성
    self.filtered_params = {
      'latAccelFactor': FirstOrderFilter(initial_params['latAccelFactor'], self.decay, DT_MDL),
      'latAccelOffset': FirstOrderFilter(initial_params['latAccelOffset'], self.decay, DT_MDL),
      'frictionCoefficient': FirstOrderFilter(initial_params['frictionCoefficient'], self.decay, DT_MDL),
    }

  def straight_weight(self, vego: float, yaw_rate: float, t: float) -> float:
    yaw = abs(yaw_rate) if yaw_rate is not None else 0.0
    if yaw > CURVE_YAWRATE_MIN:   # 코너 감지 시 0
      return 0.0
    if vego is None:
      return 0.0
    if vego < 15.0:   w = 0.10
    elif vego < 30.0: w = 0.18
    else:             w = 0.32
    if (self.start_time is not None) and (t - self.start_time < WARMUP_SECS):
      w *= 1.5
      w = min(w, STRAIGHT_WARMUP_MAX_W)
    return float(max(0.0, min(0.40, w)))

  def get_restore_key(self, CP, version):
    which = CP.lateralTuning.which()
    return (CP.carFingerprint, which, version)

  def reset(self):
    self.resets += 1
    self.invalid_values_tracker = 0.0
    self.decay = MIN_FILTER_DECAY
    self.raw_points = defaultdict(lambda: deque(maxlen=self.hist_len))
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

  # -------- estimation (SVD with guards) --------
  def _estimate_params_from_points(self, points):
    if points is None or len(points) < 8:
      return np.nan, np.nan, np.nan
    try:
      if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"unexpected points shape: {points.shape}")
      _, _, v = np.linalg.svd(points, full_matrices=False)
      slope, offset = -v.T[0:2, 2] / v.T[2, 2]
      _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
      friction_coeff = float(np.std(spread) * FRICTION_FACTOR)
      if not np.isfinite(friction_coeff) or friction_coeff < 0.0:
        friction_coeff = np.nan
    except Exception as e:
      cloudlog.exception(f"Error computing live torque params: {e}")
      slope = offset = friction_coeff = np.nan
    return float(slope), float(offset), float(friction_coeff)

  def estimate_params_corner(self):
    points = self.corner_points.get_points(self.fit_points)
    return self._estimate_params_from_points(points)

  def estimate_params_straight(self):
    points = self.straight_points.get_points(min(self.fit_points // 2, 900))
    slope, offset, _ = self._estimate_params_from_points(points)
    return float(slope), float(offset)

  # -------- decay schedule --------
  def _update_decay(self):
    if self.decay < 100:
      self.decay = min(self.decay + 3 * DT_MDL, 100)
    else:
      self.decay = min(self.decay + DT_MDL, MAX_FILTER_DECAY)

  def update_params(self, params):
    base_decay = self.decay
    yaw = abs(self.last_yaw_rate) if self.last_yaw_rate is not None else 0.0
    v = self.last_vego if self.last_vego is not None else 0.0
    curve_active = (v > MIN_VEL_CURVE_MS) and (yaw > CURVE_YAWRATE_MIN)

    for param, value in params.items():
      if not _finite(value):
        continue
      cur = self.filtered_params[param].x
      decay_use = base_decay

      if param == 'latAccelFactor':
        if curve_active:
          if value > cur:
            decay_use = max(MIN_FILTER_DECAY * CURVE_UP_FAST_MULT,
                            base_decay * CURVE_UP_FAST_MULT)
          else:
            decay_use = min(MAX_FILTER_DECAY, base_decay * CURVE_DOWN_SLOW_MULT)
        else:
          decay_use = min(base_decay, 45)

      self.filtered_params[param].update_alpha(decay_use)
      self.filtered_params[param].update(value)

  # -------- dynamic bands --------
  def _dynamic_bands(self):
    enough = (len(self.corner_points) > 1.5 * self.min_points_total)
    factor_band = FACTOR_SANITY * (0.5 if enough else 1.0)
    friction_band = FRICTION_SANITY * (0.5 if enough else 1.0)
    min_factor = (1.0 - factor_band) * self.offline_latAccelFactor
    max_factor = (1.0 + factor_band) * self.offline_latAccelFactor
    min_fric = (1.0 - friction_band) * self.offline_friction
    max_fric = (1.0 + friction_band) * self.offline_friction
    return min_factor, max_factor, min_fric, max_fric

  def _coerce_params(self, latFactor, latOffset, friction):
    curF = _sanitize_num(self.filtered_params['latAccelFactor'].x, self.offline_latAccelFactor)
    curO = _sanitize_num(self.filtered_params['latAccelOffset'].x, 0.0)
    curR = _sanitize_num(self.filtered_params['frictionCoefficient'].x, self.offline_friction)
    min_factor, max_factor, min_fric, max_fric = self._dynamic_bands()
    latF = np.clip(_sanitize_num(latFactor, curF), min_factor, max_factor)
    latO = np.clip(_sanitize_num(latOffset, curO), -self.max_offset_abs, self.max_offset_abs)
    fric = np.clip(_sanitize_num(friction, curR), min_fric, max_fric)
    return float(latF), float(latO), float(fric)

  def _freeze_check(self, t, vego):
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

  # -------- log consumption --------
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

        # interp guards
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

        is_frozen = self._freeze_check(t, vego)
        lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)

        min_steer = 0.005
        max_latacc = LAT_ACC_THRESHOLD

        # === Corner collection ===
        if (not any(steer_override)) and (vego > MIN_VEL_CURVE_MS) and (abs(steer) > min_steer) \
           and (abs(lateral_acc) <= max_latacc) and (not is_frozen):
          if self.rng.random() < CORNER_KEEP_PROB:
            la = abs(lateral_acc)
            if la < 0.4:      times = 1
            elif la < 0.9:    times = 2
            elif la < 1.5:    times = 3
            else:             times = 2
            self.corner_points.add_point(float(steer), float(lateral_acc), times=times)

        # === Straight collection ===
        if (abs(steer) <= min_steer) and (vego > MIN_VEL_MS) and (abs(lateral_acc) < STRAIGHT_LATACC_MAX) \
           and (abs(yaw_rate) < STRAIGHT_YAW_RATE_MAX) and (not any(steer_override)) and (not is_frozen):
            if self.rng.random() < STRAIGHT_KEEP_PROB:
              w = self.straight_weight(vego, yaw_rate, t)
              times = 2 if w >= 0.25 else 1
              self.straight_points.add_point(0.0, float(lateral_acc), times=times)

  # -------- message building --------
  def get_msg(self, valid=True, with_points=False):
    msg = messaging.new_message('liveTorqueParameters')
    msg.valid = valid
    ltp = msg.liveTorqueParameters
    ltp.version = VERSION

    # safe defaults for Raw
    curF = _sanitize_num(self.filtered_params['latAccelFactor'].x, self.offline_latAccelFactor)
    curO = _sanitize_num(self.filtered_params['latAccelOffset'].x, 0.0)
    curR = _sanitize_num(self.filtered_params['frictionCoefficient'].x, self.offline_friction)
    ltp.latAccelFactorRaw = float(curF)
    ltp.latAccelOffsetRaw = float(curO)
    ltp.frictionCoefficientRaw = float(curR)

    freeze_update = self.last_is_frozen or (self.last_vego is not None and self.last_vego < FREEZE_UPDATE_MS)

    if self.corner_points.is_valid():
      # 1) corner estimate
      latF_c, latO_c, fric_c = self.estimate_params_corner()

      # 2) (optional) straight supplement
      use_straight = len(self.straight_points) >= self.min_points_total_straight
      latF_s, latO_s = (np.nan, np.nan)
      if use_straight:
        latF_s, latO_s = self.estimate_params_straight()

      # blending
      w = self.straight_weight(self.last_vego, self.last_yaw_rate, self.last_time) if use_straight else 0.0
      if not np.isfinite(latF_s): w = 0.0

      latF_blend = (1.0 - w) * latF_c + w * latF_s if np.isfinite(latF_c) else latF_c
      latO_blend = (1.0 - w) * latO_c + w * latO_s if np.isfinite(latO_c) and np.isfinite(latO_s) else latO_c
      fric_use   = fric_c

      # ---- Straight recentering: 직선일 때 offset을 서서히 0으로 수축 ----
      yaw = abs(self.last_yaw_rate) if self.last_yaw_rate is not None else 0.0
      v   = self.last_vego if self.last_vego is not None else 0.0
      if (v >= RECENTER_SPEED_MIN_MS) and (yaw < RECENTER_YAW_MAX) and (abs(latO_blend) < self.max_offset_abs):
        latO_blend *= (1.0 - RECENTER_GAIN)

      # ---- Corner boost: 코너 상황에서 latFactor를 임시 상향, friction 소폭 bump ----
      curve_intensity = 0.0
      if (v > MIN_VEL_CURVE_MS) and (yaw > CURVE_YAWRATE_MIN):
        curve_intensity = min(1.0, max(0.0, (yaw - CURVE_YAWRATE_MIN) / max(1e-3, CURVE_BOOST_YAW_REF)))
        # latF boost는 밴드 내에서만
        if _finite(latF_blend):
          minF, maxF, minR, maxR = self._dynamic_bands()
          latF_blend = min(maxF, latF_blend * (1.0 + CURVE_BOOST_MAX * curve_intensity))
        # friction bump (정지 마찰 돌파에 도움)
        if _finite(fric_use):
          _, _, minR, maxR = self._dynamic_bands()
          fric_use = min(maxR, fric_use + FRICTION_CURVE_BUMP_MAX * curve_intensity)

      # fill Raw when possible
      if _finite(latF_blend): ltp.latAccelFactorRaw = float(latF_blend)
      if _finite(latO_blend): ltp.latAccelOffsetRaw = float(latO_blend)
      if _finite(fric_use):   ltp.frictionCoefficientRaw = float(fric_use)

      sane = self.is_sane(latF_blend, latO_blend, fric_use)
      enough = len(self.corner_points) >= self.min_points_total

      latF_use, latO_use, fric_coerced = self._coerce_params(latF_blend, latO_blend, fric_use)

      if sane or enough:
        if not sane and enough:
          cloudlog.warning("live torque: forcing liveValid=True (enough points) with clamped params")
        ltp.liveValid = True

        if not freeze_update:
          self.update_params({
            'latAccelFactor': latF_use,
            'latAccelOffset': latO_use,
            'frictionCoefficient': fric_coerced,
          })
        else:
          cloudlog.info("live torque: params frozen due to low speed/parking")
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
      else:
        cloudlog.warning(
          f"live torque invalid range; latF={latF_blend}, latO={latO_blend}, fric={fric_use}"
        )
        ltp.liveValid = False
        self.invalid_values_tracker += 1.0
        if self.invalid_values_tracker > MAX_INVALID_THRESHOLD and len(self.corner_points) < self.min_points_total:
          self.reset()
        if self.invalid_values_tracker > (3 * MAX_INVALID_THRESHOLD):
          cloudlog.warning("live torque: sustained invalids; hard reset")
          self.reset()
    else:
      ltp.liveValid = False

    if with_points:
      pts_corner = self.corner_points.get_points()
      pts_straight = self.straight_points.get_points()
      pts = np.vstack([pts_corner, pts_straight]) if (len(pts_corner) or len(pts_straight)) else np.empty((0, 3))
      ltp.points = (pts[:, [0, 2]].tolist() if len(pts) else [])

    # filtered & clamped outputs
    minF, maxF, minR, maxR = self._dynamic_bands()
    fF = float(np.clip(_sanitize_num(self.filtered_params['latAccelFactor'].x, self.offline_latAccelFactor), minF, maxF))
    fO = float(np.clip(_sanitize_num(self.filtered_params['latAccelOffset'].x, 0.0), -self.max_offset_abs, self.max_offset_abs))
    fR = float(np.clip(_sanitize_num(self.filtered_params['frictionCoefficient'].x, self.offline_friction), minR, maxR))

    ltp.latAccelFactorFiltered = fF
    ltp.latAccelOffsetFiltered = fO
    ltp.frictionCoefficientFiltered = fR
    ltp.totalBucketPoints = len(self.corner_points) + len(self.straight_points)
    ltp.bucketPoints = (
      "[Corner]\n" + self.corner_points.show_bucket_status() +
      "[Straight]\n" + self.straight_points.show_bucket_status()
    )
    ltp.decay = self.decay
    ltp.maxResets = self.resets
    return msg

# =========================
# Main loop
# =========================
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
    # EMA merge on exit
    signal.signal(sig, signal.SIG_DFL)
    cloudlog.warning("caching torque params with EMA merge")

    p = Params()
    p.put("LiveTorqueCarParams", CP.as_builder().to_bytes())

    msg = estimator.get_msg(with_points=True)

    try:
      prev_bytes = p.get("LiveTorqueParameters")
      if prev_bytes is not None:
        prev = log.Event.from_bytes(prev_bytes).liveTorqueParameters
        cur = msg.liveTorqueParameters

        cur.latAccelFactorFiltered = merge_with_cache(prev.latAccelFactorFiltered, cur.latAccelFactorFiltered, EMA_ALPHA)
        cur.latAccelOffsetFiltered = merge_with_cache(prev.latAccelOffsetFiltered, cur.latAccelOffsetFiltered, EMA_ALPHA)
        cur.frictionCoefficientFiltered = merge_with_cache(prev.frictionCoefficientFiltered, cur.frictionCoefficientFiltered, EMA_ALPHA)
        cur.decay = max(prev.decay, cur.decay)
      p.put("LiveTorqueParameters", msg.to_bytes())
    except Exception:
      cloudlog.exception("EMA cache merge failed; saving current snapshot")
      p.put("LiveTorqueParameters", msg.to_bytes())

    sys.exit(0)

  if "REPLAY" not in os.environ:
    signal.signal(signal.SIGINT, cache_params)

  while True:
    sm.update()
    for which in sm.updated.keys():
      if sm.updated[which]:
        t = sm.logMonoTime[which] * 1e-9
        estimator.handle_log(t, which, sm[which])

    # 4Hz publish
    if sm.frame % 5 == 0:
      pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))

if __name__ == "__main__":
  main()
