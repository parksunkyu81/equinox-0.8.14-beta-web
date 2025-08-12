#!/usr/bin/env python3
import os
import sys
import signal
import time
import numpy as np
from collections import deque, defaultdict

import cereal.messaging as messaging
from cereal import car, log
from common.params import Params
from common.realtime import Priority, config_realtime_process, DT_MDL
from common.filter_simple import FirstOrderFilter
from selfdrive.swaglog import cloudlog
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY

# ===========================
# Core constants (tweakable)
# ===========================
HISTORY = 5  # secs
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 4000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600

# Default collection thresholds (may be overridden for Equinox/presets)
MIN_VEL = 15  # m/s
FRICTION_FACTOR = 1.5
FACTOR_SANITY = 0.3
FRICTION_SANITY = 0.5
STEER_MIN_THRESHOLD = 0.02
MIN_FILTER_DECAY = 50
MAX_FILTER_DECAY = 250
LAT_ACC_THRESHOLD = 1
STEER_BUCKET_BOUNDS = [(-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0),
                       (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)]
MIN_BUCKET_POINTS = np.array([100, 300, 500, 500, 500, 500, 300, 100])
MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2  # secs

VERSION = 1

# ===========================
# Boost (dynamic steering amplification)
# ===========================
BOOST_ENABLED = True
BOOST_MAX = 1.8
BOOST_SPEED_THRESHOLD = 12.0
BOOST_SPEED_FULL = 6.0
BOOST_STEER_THRESHOLD = 0.12
BOOST_STEER_BONUS = 0.15

# ===========================
# Autotune (online optimizer)
# ===========================
AUTOTUNE_ENABLED = True
AUTOTUNE_LR = 0.02
AUTOTUNE_BATCH = 800
AUTOTUNE_MIN_POINTS = 1200
AUTOTUNE_SAVE_INTERVAL = 60.0
AUTOTUNE_PERTURB_PROB = 0.02
AUTOTUNE_PERTURB_SCALE = 0.02

# ===========================
# Manual override (aggressive)
# Toggle via env MANUAL_OVERRIDE=1 or Params key ManualSteerOverride=1
# ===========================
MANUAL_OVERRIDE_PARAM_KEY = "ManualSteerOverride"
MANUAL_OVERRIDE_ENV = bool(int(os.environ.get("MANUAL_OVERRIDE", "0")))
MANUAL_ENABLED_DEFAULT = MANUAL_OVERRIDE_ENV
MANUAL_MAX_MULT = 3.5
MANUAL_MIN_SPEED = 0.0
MANUAL_MAX_LAT_ACCEL = 2.5
MANUAL_IMMEDIATE_ALPHA = 0.7
MANUAL_SAFE_CAP_FACTOR = 2.0

# Utility
def slope2rot(slope):
  sin = np.sqrt(slope**2 / (slope**2 + 1))
  cos = np.sqrt(1 / (slope**2 + 1))
  return np.array([[cos, -sin], [sin, cos]])


# Lightweight numpy queue used by buckets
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
    return all(len(v) >= min_pts for v, min_pts in zip(self.buckets.values(), self.buckets_min_points.values())) and \
           (self.__len__() >= self.min_points_total)

  def add_point(self, x, y):
    for bound_min, bound_max in self.x_bounds:
      if (x >= bound_min) and (x < bound_max):
        self.buckets[(bound_min, bound_max)].append([x, 1.0, y])
        break

  def get_points(self, num_points=None):
    points = np.vstack([x.arr for x in self.buckets.values()])
    if num_points is None:
      return points
    return points[np.random.choice(np.arange(len(points)), min(len(points), num_points), replace=False)]

  def load_points(self, points):
    for x, y in points:
      self.add_point(x, y)


class TorqueEstimator:
  def __init__(self, CP, decimated=False):
    self.hist_len = int(HISTORY / DT_MDL)
    self.lag = CP.steerActuatorDelay + .2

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
      self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor

    # internal state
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
          initial_params['points'] = cache_ltp.points
          self.decay = cache_ltp.decay
          self.filtered_points.load_points(initial_params['points'])
          cloudlog.info("restored torque params from cache")
      except Exception:
        cloudlog.exception("failed to restore cached torque params")
        try:
          params.remove("LiveTorqueCarParams")
          params.remove("LiveTorqueParameters")
        except Exception:
          pass

    # First-order filters for smoothing / stateful storage
    self.filtered_params = {}
    for param in initial_params:
      self.filtered_params[param] = FirstOrderFilter(initial_params[param], self.decay, DT_MDL)

    # autotune bookkeeping
    self.last_autosave_t = time.time()
    self.autotune_iterations = 0
    self.last_opt_report = None
    self.manual_override_active = False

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
    self.filtered_points = PointBuckets(x_bounds=STEER_BUCKET_BOUNDS,
                                       min_points=self.min_bucket_points,
                                       min_points_total=self.min_points_total)

  def estimate_params(self):
    points = self.filtered_points.get_points(self.fit_points)
    try:
      _, _, v = np.linalg.svd(points, full_matrices=False)
      slope, offset = -v.T[0:2, 2] / v.T[2, 2]
      _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
      friction_coeff = np.std(spread) * FRICTION_FACTOR
    except Exception as e:
      cloudlog.exception(f"Error computing live torque params: {e}")
      slope = offset = friction_coeff = np.nan
    return slope, offset, friction_coeff

  def update_params(self, params):
    self.decay = min(self.decay + DT_MDL, MAX_FILTER_DECAY)
    for param, value in params.items():
      if param in self.filtered_params:
        self.filtered_params[param].update(value)
        self.filtered_params[param].update_alpha(self.decay)

  def is_sane(self, latAccelFactor, latAccelOffset, friction):
    if any([val is None or np.isnan(val) for val in [latAccelFactor, latAccelOffset, friction]]):
      return False
    return (self.max_friction >= friction >= self.min_friction) and \
           (self.max_lataccel_factor >= latAccelFactor >= self.min_lataccel_factor)

  # recent vehicle state helper
  def _recent_vehicle_state(self):
    try:
      if len(self.raw_points['vego']) == 0 or len(self.raw_points['steer_torque']) == 0:
        return None, None
      vego_vals = np.array(self.raw_points['vego'])
      vego_mean = float(np.mean(vego_vals[-int(self.hist_len/2):])) if len(vego_vals) >= max(1, int(self.hist_len/2)) else float(np.mean(vego_vals))
      steer_vals = np.array(self.raw_points['steer_torque'])
      steer_abs = float(np.mean(np.abs(steer_vals[-int(self.hist_len/2):]))) if len(steer_vals) >= max(1, int(self.hist_len/2)) else float(np.mean(np.abs(steer_vals)))
      return vego_mean, steer_abs
    except Exception:
      return None, None

  # compute dynamic boost multiplier
  def _compute_boost(self):
    vego, steer_abs = self._recent_vehicle_state()
    if vego is None:
      return 1.0
    boost = 1.0
    if vego < BOOST_SPEED_THRESHOLD:
      denom = max(0.001, (BOOST_SPEED_THRESHOLD - BOOST_SPEED_FULL))
      frac = min(1.0, max(0.0, (BOOST_SPEED_THRESHOLD - vego) / denom))
      boost_speed_add = frac * (BOOST_MAX - 1.0)
      boost += boost_speed_add
    if steer_abs is not None and steer_abs > BOOST_STEER_THRESHOLD:
      steer_frac = min(1.0, (steer_abs - BOOST_STEER_THRESHOLD) / (0.4))
      boost += steer_frac * BOOST_STEER_BONUS
    boost = min(boost, BOOST_MAX)
    boost = max(boost, 1.0)
    return float(boost)

  # --- AUTOTUNE step: MSE gradient descent on batch of pts ---
  def _autotune_step(self):
    if not AUTOTUNE_ENABLED:
      return None
    if len(self.filtered_points) < AUTOTUNE_MIN_POINTS:
      return None

    pts = self.filtered_points.get_points(min(AUTOTUNE_BATCH, len(self.filtered_points)))
    steer = pts[:, 0]
    lat_acc = pts[:, 2]

    current_factor = float(self.filtered_params['latAccelFactor'].x)
    current_offset = float(self.filtered_params['latAccelOffset'].x)

    pred = steer * current_factor + current_offset
    err = lat_acc - pred

    grad_factor = -2.0 * np.mean(steer * err)
    grad_offset = -2.0 * np.mean(err)

    lr = AUTOTUNE_LR
    if np.random.rand() < AUTOTUNE_PERTURB_PROB:
      perturb = 1.0 + (np.random.randn() * AUTOTUNE_PERTURB_SCALE)
      candidate_factor = current_factor * perturb
      cloudlog.info(f"autotune perturb candidate factor {candidate_factor:.4f}")

    new_factor = current_factor - lr * grad_factor
    new_offset = current_offset - lr * grad_offset

    low_f = self.min_lataccel_factor if self.min_lataccel_factor is not None else -1e6
    high_f = self.max_lataccel_factor if self.max_lataccel_factor is not None else 1e6
    margin = 0.4 * max(abs(current_factor), 1.0)
    new_factor = float(np.clip(new_factor, low_f - margin, high_f + margin))

    try:
      mad = np.median(np.abs(err - np.median(err)))
      approx_std = 1.4826 * mad if mad > 0 else np.std(err)
      new_friction = float(approx_std * FRICTION_FACTOR)
      low_fr = self.min_friction if self.min_friction is not None else 0.0
      high_fr = self.max_friction if self.max_friction is not None else 10.0
      new_friction = float(np.clip(new_friction, low_fr, high_fr))
    except Exception:
      new_friction = float(self.filtered_params['frictionCoefficient'].x)

    # gentle nudge to avoid jumps
    nudge_alpha = 0.15
    try:
      cur_x = self.filtered_params['latAccelFactor'].x
      self.filtered_params['latAccelFactor'].x = (1 - nudge_alpha) * cur_x + nudge_alpha * new_factor
      cur_off = self.filtered_params['latAccelOffset'].x
      self.filtered_params['latAccelOffset'].x = (1 - nudge_alpha) * cur_off + nudge_alpha * new_offset
      cur_fric = self.filtered_params['frictionCoefficient'].x
      self.filtered_params['frictionCoefficient'].x = (1 - nudge_alpha) * cur_fric + nudge_alpha * new_friction
    except Exception as e:
      cloudlog.exception(f"Autotune apply failed: {e}")
      return None

    self.autotune_iterations += 1
    report = {
      'iter': self.autotune_iterations,
      'old_factor': current_factor,
      'new_factor': float(self.filtered_params['latAccelFactor'].x),
      'old_offset': current_offset,
      'new_offset': float(self.filtered_params['latAccelOffset'].x),
      'new_friction': float(self.filtered_params['frictionCoefficient'].x),
      'grad_factor': float(grad_factor),
      'grad_offset': float(grad_offset),
    }
    if (self.autotune_iterations % 20) == 0:
      cloudlog.info(f"autotune report: {report}")
    self.last_opt_report = report
    return report

  # message handlers: ingest carControl / carState / liveLocationKalman
  def handle_log(self, t, which, msg):
    if which == "carControl":
      self.raw_points["carControl_t"].append(t + self.lag)
      try:
        self.raw_points["steer_torque"].append(-msg.actuatorsOutput.steer)
      except Exception:
        try:
          self.raw_points["steer_torque"].append(-msg.actuatorsOutput.get('steer', 0.0))
        except Exception:
          self.raw_points["steer_torque"].append(0.0)
      self.raw_points["active"].append(msg.latActive)
    elif which == "carState":
      self.raw_points["carState_t"].append(t + self.lag)
      self.raw_points["vego"].append(msg.vEgo)
      self.raw_points["steer_override"].append(msg.steeringPressed)
    elif which == "liveLocationKalman":
      if len(self.raw_points['steer_torque']) == self.hist_len:
        yaw_rate = msg.angularVelocityCalibrated.value[2]
        roll = msg.orientationNED.value[0]
        active = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
                           self.raw_points['carControl_t'], self.raw_points['active']).astype(bool)
        steer_override = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
                                   self.raw_points['carState_t'], self.raw_points['steer_override']).astype(bool)
        vego = np.interp(t, self.raw_points['carState_t'], self.raw_points['vego'])
        steer = np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque'])
        lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)
        if all(active) and (not any(steer_override)) and (vego > MIN_VEL) and \
           (abs(steer) > STEER_MIN_THRESHOLD) and (abs(lateral_acc) <= LAT_ACC_THRESHOLD):
          self.filtered_points.add_point(float(steer), float(lateral_acc))

  # Build and (optionally) autotune/save message
  def get_msg(self, valid=True, with_points=False):
    # run autotune step (cheap)
    try:
      _ = self._autotune_step()
    except Exception:
      cloudlog.exception("autotune step failed")

    # autosave periodically
    now = time.time()
    try:
      if (now - self.last_autosave_t) >= AUTOTUNE_SAVE_INTERVAL:
        params = Params()
        try:
          msg = self._build_msg(with_points=True, valid=True)
          params.put("LiveTorqueParameters", msg.to_bytes())
          self.last_autosave_t = now
          cloudlog.info("Autotune: saved LiveTorqueParameters to Params")
        except Exception:
          cloudlog.exception("Autotune: failed to save LiveTorqueParameters")
    except Exception:
      pass

    return self._build_msg(with_points=with_points, valid=valid)

  def _build_msg(self, with_points=False, valid=True):
    msg = messaging.new_message('liveTorqueParameters')
    msg.valid = valid
    ltp = msg.liveTorqueParameters
    ltp.version = VERSION

    # raw estimates (if available)
    if self.filtered_points.is_valid():
      latAccelFactor_raw, latAccelOffset_raw, friction_raw = self.estimate_params()
      ltp.latAccelFactorRaw = float(latAccelFactor_raw)
      ltp.latAccelOffsetRaw = float(latAccelOffset_raw)
      ltp.frictionCoefficientRaw = float(friction_raw)
    else:
      ltp.latAccelFactorRaw = float('nan')
      ltp.latAccelOffsetRaw = float('nan')
      ltp.frictionCoefficientRaw = float('nan')

    lat_filtered = float(self.filtered_params['latAccelFactor'].x)
    offset_filtered = float(self.filtered_params['latAccelOffset'].x)
    fric_filtered = float(self.filtered_params['frictionCoefficient'].x)

    # dynamic boost
    try:
      boost = self._compute_boost() if BOOST_ENABLED else 1.0
    except Exception:
      boost = 1.0

    # manual override check via Params/env
    try:
      params = Params()
      p = params.get(MANUAL_OVERRIDE_PARAM_KEY)
      manual_requested = bool(MANUAL_ENABLED_DEFAULT or (p is not None and p.decode() == "1"))
    except Exception:
      manual_requested = MANUAL_ENABLED_DEFAULT

    vego, steer_abs = self._recent_vehicle_state()

    allow_manual = False
    if manual_requested and vego is not None:
      # safety gating: low speed preferred + not excessive lateralAccel estimate (use offset as proxy)
      if (vego <= max(MANUAL_MIN_SPEED + 0.1, 6.0)) and (abs(self.filtered_params['latAccelOffset'].x) <= MANUAL_MAX_LAT_ACCEL):
        allow_manual = True

    # target lat factor
    lat_target = lat_filtered * boost

    if allow_manual:
      lat_target = lat_filtered * MANUAL_MAX_MULT
      try:
        cap = (self.max_lataccel_factor if self.max_lataccel_factor is not None else lat_filtered) * MANUAL_SAFE_CAP_FACTOR
        lat_target = min(lat_target, cap)
      except Exception:
        pass
      # immediate strong nudge into internal filter
      try:
        cur = self.filtered_params['latAccelFactor'].x
        self.filtered_params['latAccelFactor'].x = (1 - MANUAL_IMMEDIATE_ALPHA) * cur + MANUAL_IMMEDIATE_ALPHA * float(lat_target)
        self.manual_override_active = True
        ltp.manualOverrideApplied = True
      except Exception:
        ltp.manualOverrideApplied = False
    else:
      self.manual_override_active = False
      ltp.manualOverrideApplied = False

    # final value for publishing
    final_lat = float(self.filtered_params['latAccelFactor'].x) if self.manual_override_active else lat_filtered * boost
    try:
      cap_val = (self.max_lataccel_factor if self.max_lataccel_factor is not None else final_lat) * 1.5
      if final_lat > cap_val:
        final_lat = cap_val
    except Exception:
      pass

    ltp.latAccelFactorFiltered = float(final_lat)
    ltp.latAccelOffsetFiltered = float(offset_filtered)
    ltp.frictionCoefficientFiltered = float(fric_filtered)
    ltp.totalBucketPoints = len(self.filtered_points)
    ltp.decay = self.decay
    ltp.maxResets = self.resets

    if with_points:
      try:
        ltp.points = self.filtered_points.get_points()[:, [0, 2]].tolist()
      except Exception:
        ltp.points = []

    return msg


def main(sm=None, pm=None):
  config_realtime_process(2, Priority.CTRL_LOW)

  if sm is None:
    sm = messaging.SubMaster(['carControl', 'carState', 'liveLocationKalman'], poll=['liveLocationKalman'])
  if pm is None:
    pm = messaging.PubMaster(['liveTorqueParameters'])

  params = Params()
  CP = car.CarParams.from_bytes(params.get("CarParams", block=True))

  # EQ overrides & presets (applied when fingerprint contains EQUINOX)
  try:
    fp = (CP.carFingerprint or "").upper()
  except Exception:
    fp = ""
  if "EQUINOX" in fp:
    cloudlog.info("Applying Equinox 2020 Diesel torque tuning overrides (optimized)")
    try:
      CP.steerActuatorDelay = 0.28
    except Exception:
      cloudlog.exception("Failed to set steerActuatorDelay override for Equinox")

    try:
      if hasattr(CP.lateralTuning, "init"):
        try:
          CP.lateralTuning.init('torque')
        except Exception:
          pass
      if CP.lateralTuning.which() == 'torque':
        CP.lateralTuning.torque.latAccelFactor = 2.85
        CP.lateralTuning.torque.friction = 0.165
      else:
        try:
          CP.lateralTuning.torque.latAccelFactor = 2.85
          CP.lateralTuning.torque.friction = 0.165
        except Exception:
          pass
    except Exception:
      cloudlog.exception("Failed to set lateralTuning overrides for Equinox")

    # relaxed collection thresholds for SUV
    globals()['MIN_VEL'] = 8
    globals()['STEER_MIN_THRESHOLD'] = 0.012
    globals()['LAT_ACC_THRESHOLD'] = 1.3
    try:
      globals()['MIN_BUCKET_POINTS'] = np.array([80, 240, 400, 400, 400, 400, 240, 80])
    except Exception:
      pass
    globals()['BOOST_ENABLED'] = True
    globals()['AUTOTUNE_ENABLED'] = True

  estimator = TorqueEstimator(CP)

  def cache_params(sig, frame):
    signal.signal(sig, signal.SIG_DFL)
    cloudlog.warning("caching torque params")
    params = Params()
    try:
      params.put("LiveTorqueCarParams", CP.as_builder().to_bytes())
    except Exception:
      cloudlog.exception("Failed to put LiveTorqueCarParams")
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

    if sm.frame % 5 == 0:
      pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))

if __name__ == "__main__":
  main()
