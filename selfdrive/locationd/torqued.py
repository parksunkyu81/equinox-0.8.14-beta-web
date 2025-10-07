#!/usr/bin/env python3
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

# =====================
#  CONFIG (tuning)
# =====================
HISTORY_SEC = 5                            # 히스토리 길이 (sec)
POINTS_PER_BUCKET = 1500                   # 버킷당 최대 포인트
MIN_POINTS_TOTAL = 2000                    # 유효화 최소 총 포인트 (기존 4000)
MIN_POINTS_TOTAL_QLOG = 500                # qlog 시 최소 총 포인트
FIT_POINTS_TOTAL = 1600                    # 1회 적합에 사용할 포인트 수
FIT_POINTS_TOTAL_QLOG = 500

# === 게이트 완화: 도심 포함 ===
MIN_VEL = 9.0                              # m/s (≈32 km/h, 기존 15)
STEER_MIN_THRESHOLD = 0.02                 # abs(steer) 하한 (유지)
LAT_ACC_MIN = 0.30                         # m/s^2 (유효한 횡가속의 하한)
LAT_ACC_MAX = 3.00                         # m/s^2 (이상치 컷)

# 추정기/필터
FRICTION_FACTOR = 1.5                      # 분산 → 마찰 추정 계수 (기존 유지)
FACTOR_SANITY = 0.30                       # latAccelFactor 허용 편차(±30%)
FRICTION_SANITY = 0.50                     # friction 허용 편차(±50%)
MIN_FILTER_DECAY = 50                      # EMA alpha 상한 (느리게 시작)
MAX_FILTER_DECAY = 400                     # EMA alpha 최댓값 상향 (기존 250)
LAT_ACC_THRESHOLD = 1

# 버킷 경계/최소 포인트 (테일은 느슨, 중앙은 촘촘)
STEER_BUCKET_BOUNDS = [(-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0.0),
                       ( 0.0,  0.1), ( 0.1,  0.2), ( 0.2,  0.3), ( 0.3,  0.5)]
MIN_BUCKET_POINTS = np.array([ 60, 180, 300, 300, 300, 300, 180, 60])

MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2.0                    # sec

VERSION = 2  # bump: 캐시 무효화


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
    ok_buckets = all(len(v) >= self.buckets_min_points[b] for b, v in self.buckets.items())
    return ok_buckets and (self.__len__() >= self.min_points_total)

  def show_bucket_status(self):
    lines = []
    for (low, high), cur, tgt in zip(self.x_bounds, self.bucket_lengths(), self.buckets_min_points.values()):
      status = "(success)" if cur >= tgt else "(fail)"
      # 각 구간 한 줄로 작성하고 단락 끝에 \n 추가
      lines.append(f"[{low:.2f}~{high:.2f}] cur:{cur} tgt:{tgt} {status}\n")

    return "".join(lines)

  def add_point(self, x, y):
    for bound_min, bound_max in self.x_bounds:
      if (x >= bound_min) and (x < bound_max):
        self.buckets[(bound_min, bound_max)].append([x, 1.0, y])
        break

  def get_points(self, num_points=None):
    if num_points is None:
      return np.vstack([x.arr for x in self.buckets.values()])
    # === 층화 샘플링: 버킷 균형 확보 ===
    K = len(self.buckets)
    base = max(1, num_points // K)
    pts = []
    remain = num_points
    for q in self.buckets.values():
      n = min(len(q), base)
      if n > 0:
        idx = np.random.choice(np.arange(len(q.arr)), n, replace=False)
        pts.append(q.arr[idx])
        remain -= n
    # 남은 표본은 포인트 많은 버킷부터 추가 배분
    if remain > 0:
      b_sorted = sorted(self.buckets.values(), key=lambda q: len(q.arr), reverse=True)
      for q in b_sorted:
        if remain <= 0 or len(q.arr) == 0:
          break
        take = min(remain, len(q.arr))
        idx = np.random.choice(np.arange(len(q.arr)), take, replace=False)
        pts.append(q.arr[idx])
        remain -= take
    return np.vstack(pts) if len(pts) else np.empty((0, 3))

  def load_points(self, points):
    for x, y in points:
      self.add_point(x, y)


class TorqueEstimator:
  def __init__(self, CP, decimated=False):
    self.hist_len = int(HISTORY_SEC / DT_MDL)
    self.lag = CP.steerActuatorDelay + 0.2

    if decimated:
      self.min_points_total = MIN_POINTS_TOTAL_QLOG
      self.fit_points = FIT_POINTS_TOTAL_QLOG
      self.min_bucket_points = (MIN_BUCKET_POINTS / 10).astype(int)
    else:
      self.min_points_total = MIN_POINTS_TOTAL
      self.fit_points = FIT_POINTS_TOTAL
      self.min_bucket_points = MIN_BUCKET_POINTS

    self.offline_friction = 0.0
    self.offline_latAccelFactor = 0.0
    self.resets = 0.0

    if CP.lateralTuning.which() == 'torque':
      self.offline_friction = CP.lateralTuning.torque.friction
      self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor

    self.reset()

    initial_params = {
      'latAccelFactor': self.offline_latAccelFactor,
      'latAccelOffset': 0.0,
      'frictionCoefficient': self.offline_friction,
      'points': []
    }
    self.decay = MIN_FILTER_DECAY
    self.min_lataccel_factor = (1.0 - FACTOR_SANITY) * max(1e-6, self.offline_latAccelFactor)
    self.max_lataccel_factor = (1.0 + FACTOR_SANITY) * max(1e-6, self.offline_latAccelFactor)
    self.min_friction = (1.0 - FRICTION_SANITY) * self.offline_friction
    self.max_friction = (1.0 + FRICTION_SANITY) * self.offline_friction

    # 캐시 복구
    params = Params()
    params_cache = params.get("LiveTorqueCarParams")
    torque_cache = params.get("LiveTorqueParameters")
    if params_cache is not None and torque_cache is not None:
      try:
        cache_ltp = log.Event.from_bytes(torque_cache).liveTorqueParameters
        cache_CP  = car.CarParams.from_bytes(params_cache)
        if self.get_restore_key(cache_CP, cache_ltp.version) == self.get_restore_key(CP, VERSION):
          if cache_ltp.liveValid:
            initial_params = {
              'latAccelFactor': cache_ltp.latAccelFactorFiltered,
              'latAccelOffset': cache_ltp.latAccelOffsetFiltered,
              'frictionCoefficient': cache_ltp.frictionCoefficientFiltered,
              'points': cache_ltp.points
            }
          self.decay = max(MIN_FILTER_DECAY, min(cache_ltp.decay, MAX_FILTER_DECAY))
          self.filtered_points.load_points(initial_params['points'])
          cloudlog.info("restored torque params from cache")
      except Exception:
        cloudlog.exception("failed to restore cached torque params")
        try:
          params.remove("LiveTorqueCarParams")
          params.remove("LiveTorqueParameters")
        except Exception:
          pass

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
      min_points_total=self.min_points_total)

  # === 견고한 총 Least Squares + 트리밍(2‑pass) ===
  def _tls_fit(self, points):
    # X=[steer, 1], Y=lat_acc; TLS → slope, offset, spread
    _, _, v = np.linalg.svd(points, full_matrices=False)
    slope, offset = -v.T[0:2, 2] / v.T[2, 2]
    _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
    friction_coeff = float(np.std(spread) * FRICTION_FACTOR)
    return float(slope), float(offset), float(friction_coeff), spread

  def estimate_params(self):
    points = self.filtered_points.get_points(self.fit_points)
    if len(points) < 10:
      return np.nan, np.nan, np.nan
    try:
      slope, offset, friction, spread = self._tls_fit(points)
      # === 2‑pass 트리밍: 중앙 85% 유지 후 재적합 ===
      q_lo, q_hi = np.quantile(spread, [0.075, 0.925])
      mask = (spread >= q_lo) & (spread <= q_hi)
      pts2 = points[mask]
      if len(pts2) >= max(200, len(points) * 0.5):
        slope, offset, friction, _ = self._tls_fit(pts2)
    except np.linalg.LinAlgError as e:
      cloudlog.exception(f"Error computing live torque params: {e}")
      slope = offset = friction = np.nan
    return slope, offset, friction

  def update_params(self, params):
    self.decay = min(self.decay + DT_MDL, MAX_FILTER_DECAY)  # 점진적 느려짐(점프 방지)
    for param, value in params.items():
      self.filtered_params[param].update(value)
      self.filtered_params[param].update_alpha(self.decay)

  def is_sane(self, latAccelFactor, latAccelOffset, friction):
    if any([val is None or np.isnan(val) for val in [latAccelFactor, latAccelOffset, friction]]):
      return False
    # 오프라인 시드가 0일 수 있으므로 하한 보호
    fmin, fmax = (min(self.min_friction, self.max_friction), max(self.min_friction, self.max_friction))
    lmin, lmax = (min(self.min_lataccel_factor, self.max_lataccel_factor),
                  max(self.min_lataccel_factor, self.max_lataccel_factor))
    return (fmin <= friction <= fmax) and (lmin <= latAccelFactor <= lmax)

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
        current_lkas_enable = False
        if len(self.raw_points.get("lkas_enable", [])) > 0:
          current_lkas_enable = self.raw_points["lkas_enable"][-1]
        # active = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL), self.raw_points['carControl_t'], self.raw_points['active']).astype(bool)
        steer_override = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL), self.raw_points['carState_t'],
                                   self.raw_points['steer_override']).astype(bool)
        vego = np.interp(t, self.raw_points['carState_t'], self.raw_points['vego'])
        steer = np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque'])
        lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)
        active = False
        if (current_lkas_enable and abs(vego * 3.6) >= 10):
          active = True
        if (not any(steer_override)) and (vego > MIN_VEL) and \
                (abs(steer) > STEER_MIN_THRESHOLD) and (abs(lateral_acc) <= LAT_ACC_THRESHOLD):
          self.filtered_points.add_point(float(steer), float(lateral_acc))


def get_msg(self, valid=True, with_points=False):
    msg = messaging.new_message('liveTorqueParameters')
    msg.valid = valid
    ltp = msg.liveTorqueParameters
    ltp.version = VERSION

    if self.filtered_points.is_valid():
      latAccelFactor, latAccelOffset, friction_coeff = self.estimate_params()
      ltp.latAccelFactorRaw = float(latAccelFactor)
      ltp.latAccelOffsetRaw = float(latAccelOffset)
      ltp.frictionCoefficientRaw = float(friction_coeff)

      if self.is_sane(latAccelFactor, latAccelOffset, friction_coeff):
        ltp.liveValid = True
        self.update_params({'latAccelFactor': latAccelFactor,
                            'latAccelOffset': latAccelOffset,
                            'frictionCoefficient': friction_coeff})
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
      else:
        cloudlog.exception("Live torque parameters outside acceptable bounds.")
        ltp.liveValid = False
        self.invalid_values_tracker += 1.0
        if self.invalid_values_tracker > MAX_INVALID_THRESHOLD:
          # 포인트만 리셋(필터는 유지하여 점프 방지)
          self.reset()
    else:
      ltp.liveValid = False

    if with_points:
      pts = self.filtered_points.get_points()
      ltp.points = pts[:, [0, 2]].tolist() if len(pts) else []

    ltp.latAccelFactorFiltered = float(self.filtered_params['latAccelFactor'].x)
    ltp.latAccelOffsetFiltered = float(self.filtered_params['latAccelOffset'].x)
    ltp.frictionCoefficientFiltered = float(self.filtered_params['frictionCoefficient'].x)
    ltp.totalBucketPoints = len(self.filtered_points)
    ltp.bucketPoints = self.filtered_points.show_bucket_status()
    ltp.decay = self.decay
    ltp.maxResets = self.resets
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
    cloudlog.warning("torqued: caching torque params...")
    params.put_bytes("LiveTorqueCarParams", CP.to_bytes())
    pm.send('liveTorqueParameters', estimator.get_msg(valid=True, with_points=True))
    cloudlog.warning("torqued: cached")

  signal.signal(signal.SIGINT, cache_params)
  signal.signal(signal.SIGTERM, cache_params)

  while True:
    sm.update(100)
    for which in ('carControl', 'carState', 'liveLocationKalman'):
      if sm.updated[which]:
        estimator.handle_log(float(sm.logMonoTime[which] * 1e-9), which, sm[which])

    pm.send('liveTorqueParameters', estimator.get_msg(valid=True, with_points=False))


if __name__ == '__main__':
  main()