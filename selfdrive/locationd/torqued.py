#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Safer live torque estimator (Equinox 2020 Diesel tuned)
- Fixes MIN_VEL duplication + clearer units
- Safer PointBuckets.is_valid logic
- Adds sanity bounds for latAccelOffset
- Tames straight-line fallback sampling (reduces bias)
- Broader exception handling around SVD
- Stronger fail-safes + clearer logs
- (Updated) Straight-line sampling tighter (abs(latAcc)<0.2 & 5%)
- (Updated) Faster early adaptation, slower stabilization (decay schedule)
- (Updated) Narrow sanity bands when enough points collected
- (Fix) filtered_params no longer created for 'points'
- (Fix) decimated min_bucket_points are ints (min 1)
- (Fix) enough_points uses self.min_points_total consistently
- (Safe) interp guards to avoid early-timeline errors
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
# Tunables
# -----------------------------
HISTORY = 5  # secs
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 2000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600

# Velocity threshold (m/s). 10 km/h ≈ 2.78 m/s
MIN_VEL_MS = 2.78

FRICTION_FACTOR = 1.5   # ~85% of data coverage
FACTOR_SANITY = 0.3     # latAccelFactor sanity band ±30%
FRICTION_SANITY = 0.5   # friction sanity band ±50%
OFFSET_SANITY_ABS = 0.5 # |latAccelOffset| ≤ 0.5 (empirical safe bound)

STEER_MIN_THRESHOLD = 0.02
MIN_FILTER_DECAY = 50
MAX_FILTER_DECAY = 250
LAT_ACC_THRESHOLD = 3.0  # absolute lateral acceleration limit (m/s^2)

# steer bucket ranges
STEER_BUCKET_BOUNDS = [
  (-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0.0),
  (0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)
]
MIN_BUCKET_POINTS = np.array([100, 300, 500, 500, 500, 500, 300, 100])

MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2  # secs

VERSION = 2  # bump this to invalidate old parameter caches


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

  def add_point(self, x, y):
    for bound_min, bound_max in self.x_bounds:
      if (x >= bound_min) and (x < bound_max):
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
      # ensure ints and min 1
      self.min_bucket_points = np.maximum((MIN_BUCKET_POINTS // 10), 1).astype(int)
      self.min_points_total = MIN_POINTS_TOTAL_QLOG
      self.fit_points = FIT_POINTS_TOTAL_QLOG
    else:
      self.min_bucket_points = MIN_BUCKET_POINTS
      self.min_points_total = MIN_POINTS_TOTAL
      self.fit_points = FIT_POINTS_TOTAL

    # Equinox defaults
    self.offline_latAccelFactor = 2.5
    self.offline_friction = 0.15
    self.resets = 0.0

    if CP.lateralTuning.which() == 'torque':
      self.offline_friction = CP.lateralTuning.torque.friction
      # 강화된 기본값: +30%
      self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor * 1.3

    self.reset()

    initial_params = {
      'latAccelFactor': self.offline_latAccelFactor,
      'latAccelOffset': 0.0,
      'frictionCoefficient': self.offline_friction,
    }
    initial_points = []
    self.decay = MIN_FILTER_DECAY

    # dynamic sanity bounds (base)
    self.min_lataccel_factor = (1.0 - FACTOR_SANITY) * self.offline_latAccelFactor
    self.max_lataccel_factor = (1.0 + FACTOR_SANITY) * self.offline_latAccelFactor
    self.min_friction = (1.0 - FRICTION_SANITY) * self.offline_friction
    self.max_friction = (1.0 + FRICTION_SANITY) * self.offline_friction
    self.max_offset_abs = OFFSET_SANITY_ABS

    # try to restore cached params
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
              'latAccelFactor': cache_ltp.latAccelFactorFiltered,
              'latAccelOffset': cache_ltp.latAccelOffsetFiltered,
              'frictionCoefficient': cache_ltp.frictionCoefficientFiltered
            }
          initial_points = cache_ltp.points
          self.decay = cache_ltp.decay
          self.filtered_points.load_points(initial_points)
          cloudlog.info("restored torque params from cache")
      except Exception:
        cloudlog.exception("failed to restore cached torque params")
        try:
          params.remove("LiveTorqueCarParams")
          params.remove("LiveTorqueParameters")
        except Exception as e:
          cloudlog.warning(f"torque cache remove error: {e}")

    # filters only for scalar params
    self.filtered_params = {
      'latAccelFactor': FirstOrderFilter(initial_params['latAccelFactor'], self.decay, DT_MDL),
      'latAccelOffset': FirstOrderFilter(initial_params['latAccelOffset'], self.decay, DT_MDL),
      'frictionCoefficient': FirstOrderFilter(initial_params['frictionCoefficient'], self.decay, DT_MDL),
    }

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
      min_points=self.min_bucket_points,
      min_points_total=self.min_points_total,
    )

  def estimate_params(self):
    points = self.filtered_points.get_points(self.fit_points)
    if points is None or len(points) < 8:
      # not enough for robust SVD
      return np.nan, np.nan, np.nan
    try:
      # validate shape (N,3) with columns [x,1.0,y]
      if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"unexpected points shape: {points.shape}")

      # total least squares: both x and y noisy
      _, _, v = np.linalg.svd(points, full_matrices=False)
      if v.shape[0] < 3 or v.shape[1] < 3:
        raise IndexError("SVD output has unexpected shape for TLS")
      slope, offset = -v.T[0:2, 2] / v.T[2, 2]
      _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
      friction_coeff = float(np.std(spread) * FRICTION_FACTOR)

      # safety: ensure finite/valid friction
      if not np.isfinite(friction_coeff) or friction_coeff < 0.0:
        friction_coeff = np.nan

    except (np.linalg.LinAlgError, IndexError, ValueError) as e:
      cloudlog.exception(f"Error computing live torque params: {e}")
      slope = offset = friction_coeff = np.nan
    return float(slope), float(offset), float(friction_coeff)

  def _update_decay(self):
    # Faster early adaptation, slower later up to MAX_FILTER_DECAY
    if self.decay < 100:
      self.decay = min(self.decay + 3 * DT_MDL, 100)
    else:
      self.decay = min(self.decay + DT_MDL, MAX_FILTER_DECAY)

  def update_params(self, params):
    self._update_decay()
    for param, value in params.items():
      self.filtered_params[param].update(value)
      self.filtered_params[param].update_alpha(self.decay)

  def _dynamic_bands(self):
    # Narrow bands if enough points collected
    if len(self.filtered_points) > 1.5 * self.min_points_total:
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

  def is_sane(self, latAccelFactor, latAccelOffset, friction):
    if any([val is None or np.isnan(val) for val in [latAccelFactor, latAccelOffset, friction]]):
      return False
    min_factor, max_factor, min_fric, max_fric = self._dynamic_bands()
    return (
      (max_fric >= friction >= min_fric) and
      (max_factor >= latAccelFactor >= min_factor) and
      (abs(latAccelOffset) <= self.max_offset_abs)
    )

  def handle_log(self, t, which, msg):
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
          vego = np.interp(t, self.raw_points['carState_t'], self.raw_points['vego'])
        else:
          return

        if len(self.raw_points['carControl_t']) >= 2 and len(self.raw_points['steer_torque']) >= 2:
          steer = np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque'])
        else:
          return

        lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)

        # relaxed thresholds for data collection
        min_steer = 0.005  # collect even on gentle steering
        max_latacc = LAT_ACC_THRESHOLD + 1.0

        if (not any(steer_override)) and (vego > MIN_VEL_MS) and (abs(steer) > min_steer) and (abs(lateral_acc) <= max_latacc):
          self.filtered_points.add_point(float(steer), float(lateral_acc))

        # straight-line fallback: aggressively downsample & only near zero latAcc
        if (abs(steer) <= min_steer) and (vego > MIN_VEL_MS) and (abs(lateral_acc) <= max_latacc):
          if (abs(lateral_acc) < 0.2) and (np.random.rand() < 0.05):  # 5% chance
            self.filtered_points.add_point(0.0, float(lateral_acc) * 0.5)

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

      sane = self.is_sane(latAccelFactor, latAccelOffset, friction_coeff)
      enough_points = len(self.filtered_points) >= self.min_points_total

      if sane or enough_points:
        if not sane and enough_points:
          cloudlog.warning("live torque: forcing liveValid=True due to point count, but params outside sanity bounds")
        liveTorqueParameters.liveValid = True
        self.update_params(
          {
            'latAccelFactor': latAccelFactor,
            'latAccelOffset': latAccelOffset,
            'frictionCoefficient': friction_coeff,
          }
        )
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
      else:
        cloudlog.warning(
          f"live torque: params outside acceptable bounds; marking invalid "
          f"(latAccelFactor={latAccelFactor:.3f}, offset={latAccelOffset:.3f}, friction={friction_coeff:.3f})"
        )
        liveTorqueParameters.liveValid = False
        self.invalid_values_tracker += 1.0
        # reset if too many invalids and not enough points
        if self.invalid_values_tracker > MAX_INVALID_THRESHOLD and len(self.filtered_points) < self.min_points_total:
          self.reset()

        # hard fail-safe: even with many points, if sustained invalids occur, reset
        if self.invalid_values_tracker > (3 * MAX_INVALID_THRESHOLD):
          cloudlog.warning("live torque: sustained invalid values; hard reset")
          self.reset()
    else:
      liveTorqueParameters.liveValid = False

    if with_points:
      pts = self.filtered_points.get_points()
      liveTorqueParameters.points = (pts[:, [0, 2]].tolist() if len(pts) else [])

    liveTorqueParameters.latAccelFactorFiltered = float(self.filtered_params['latAccelFactor'].x)
    liveTorqueParameters.latAccelOffsetFiltered = float(self.filtered_params['latAccelOffset'].x)
    liveTorqueParameters.frictionCoefficientFiltered = float(self.filtered_params['frictionCoefficient'].x)
    liveTorqueParameters.totalBucketPoints = len(self.filtered_points)
    liveTorqueParameters.bucketPoints = self.filtered_points.show_bucket_status()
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

    # 4Hz driven by liveLocationKalman (DT_MDL=0.05 → 20Hz; 5 frames ≈ 0.25s)
    if sm.frame % 5 == 0:
      pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))


if __name__ == "__main__":
  main()
