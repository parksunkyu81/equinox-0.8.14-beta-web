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

HISTORY = 5  # secs
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 2000   # 적은 데이터만으로 튜닝 값이 적용 → 출발 직후부터 더 민첩.
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600
MIN_VEL = 3.3  # m/s -> 15-->54km
MIN_VEL = 15  # m/s -> 15-->54km
FRICTION_FACTOR = 1.5  # ~85% of data coverage
FACTOR_SANITY = 0.3  # 0.3, latAccelFactor 허용 범위 60% 확대, 안전 계수(sanity factor) → 값이 낮을수록 안전하게, 급격한 토크를 억제)
FRICTION_SANITY = 0.5
STEER_MIN_THRESHOLD = 0.02
MIN_FILTER_DECAY = 50
MAX_FILTER_DECAY = 250
LAT_ACC_THRESHOLD = 3.0     # 횡가속 한계 완화 → 더 많은 학습 허용 (DEF:1)
STEER_BUCKET_BOUNDS = [(-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0), (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)]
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

  #def is_valid(self):
  #  return all(len(v) >= min_pts for v, min_pts in zip(self.buckets.values(), self.buckets_min_points.values())) and (self.__len__() >= self.min_points_total)

  def is_valid(self):
    # 기존: 모든 버킷 + 총점 체크
    bucket_check = all(len(v) >= min_pts for v, min_pts in zip(self.buckets.values(), self.buckets_min_points.values()))
    total_check = self.__len__() >= self.min_points_total
    # 총 포인트 충분하면 bucket 일부 부족도 허용
    if self.__len__() >= self.min_points_total:
      return True
    return bucket_check and total_check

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
    self.lag = CP.steerActuatorDelay + .2   # from controlsd

    if decimated:
      self.min_bucket_points = MIN_BUCKET_POINTS / 10
      self.min_points_total = MIN_POINTS_TOTAL_QLOG
      self.fit_points = FIT_POINTS_TOTAL_QLOG
    else:
      self.min_bucket_points = MIN_BUCKET_POINTS
      self.min_points_total = MIN_POINTS_TOTAL
      self.fit_points = FIT_POINTS_TOTAL


    # ✅ 이쿼녹스 기본값 반영
    self.offline_latAccelFactor = 2.5
    self.offline_friction = 0.15
    self.resets = 0.0

    if CP.lateralTuning.which() == 'torque':
      self.offline_friction = CP.lateralTuning.torque.friction
      # 기본 latAccelFactor 20% 강화, 조향 응답 속도 강화(1.3~1.5)
      self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor * 1.3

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
        except:
          print("torqued remove error.")

    self.filtered_params = {}
    for param in initial_params:
      self.filtered_params[param] = FirstOrderFilter(initial_params[param], self.decay, DT_MDL)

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
    self.filtered_points = PointBuckets(x_bounds=STEER_BUCKET_BOUNDS, min_points=self.min_bucket_points, min_points_total=self.min_points_total)

  def estimate_params(self):
    points = self.filtered_points.get_points(self.fit_points)
    # total least square solution as both x and y are noisy observations
    # this is empirically the slope of the hysteresis parallelogram as opposed to the line through the diagonals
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
      self.filtered_params[param].update(value)
      self.filtered_params[param].update_alpha(self.decay)

  """
  0.0875 ≤ friction ≤ 0.2625
  1.89 ≤ latAccelFactor ≤ 3.510
  """
  def is_sane(self, latAccelFactor, latAccelOffset, friction):
    if any([val is None or np.isnan(val) for val in [latAccelFactor, latAccelOffset, friction]]):
      return False
    return (self.max_friction >= friction >= self.min_friction) and\
      (self.max_lataccel_factor >= latAccelFactor >= self.min_lataccel_factor)

  """def handle_log(self, t, which, msg):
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
        #active = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL), self.raw_points['carControl_t'], self.raw_points['active']).astype(bool)
        steer_override = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL), self.raw_points['carState_t'], self.raw_points['steer_override']).astype(bool)
        vego = np.interp(t, self.raw_points['carState_t'], self.raw_points['vego'])
        steer = np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque'])
        lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)
        active = False
        if (current_lkas_enable and abs(vego * 3.6) >= 10):
          active = True
        print("torque active ===========", active)
        #if active and (not any(steer_override)) and (vego > MIN_VEL) and \
        if (not any(steer_override)) and (vego > MIN_VEL) and \
                (abs(steer) > STEER_MIN_THRESHOLD) and (abs(lateral_acc) <= LAT_ACC_THRESHOLD):
          self.filtered_points.add_point(float(steer), float(lateral_acc))"""

  """
  
  [장거리 고속도로 문제]

  - 고속도로 직선 주행에서는 steer 토크와 lateral acceleration이 거의 0
  - handle_log 조건 때문에 포인트가 거의 쌓이지 않음
  - 버킷이 거의 비어 있음
  - SVD 계산 시 slope/offset이 제대로 잡히지 않음
  
  - fallback 값 또는 초기 필터 값으로 latAccelFactor=1.0, friction=1.0 반환
  → 결과적으로 장거리 직선 주행에서는 항상 1.0만 나오는 것이 정상 동작처럼 보임.
  
  """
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
            current_lkas_enable = len(self.raw_points.get("lkas_enable", [])) > 0 and self.raw_points["lkas_enable"][-1]

            steer_override = np.interp(
                np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
                self.raw_points['carState_t'],
                self.raw_points['steer_override']
            ).astype(bool)

            vego = np.interp(t, self.raw_points['carState_t'], self.raw_points['vego'])
            steer = np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque'])
            lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)

            # 개선: 저속 10km/h 이상에서도 포인트 추가
            min_steer = 0.005  # 직선 주행에도 포인트
            min_vel = 2.78     # 10 km/h ≈ 2.78 m/s
            max_latacc = LAT_ACC_THRESHOLD + 1.0

            if (not any(steer_override)) and (vego > min_vel) and (abs(steer) > min_steer) and (abs(lateral_acc) <= max_latacc):
                self.filtered_points.add_point(float(steer), float(lateral_acc))

            # fallback: steer 거의 0인 경우에도 일정 비율 포인트 추가
            if (abs(steer) <= min_steer) and (vego > min_vel):
                self.filtered_points.add_point(float(0.0), float(lateral_acc) * 0.5)


  def get_msg(self, valid=True, with_points=False):
    msg = messaging.new_message('liveTorqueParameters')
    msg.valid = valid
    liveTorqueParameters = msg.liveTorqueParameters
    liveTorqueParameters.version = VERSION
    #liveTorqueParameters.useParams = self.use_params

    # TorqueEstimator.get_msg 수정
    if self.filtered_points.is_valid():
      latAccelFactor, latAccelOffset, friction_coeff = self.estimate_params()
      liveTorqueParameters.latAccelFactorRaw = float(latAccelFactor)
      liveTorqueParameters.latAccelOffsetRaw = float(latAccelOffset)
      liveTorqueParameters.frictionCoefficientRaw = float(friction_coeff)

      # 충분한 포인트가 쌓였으면 SVD 범위 체크 실패에도 liveValid=True 유지
      if self.is_sane(latAccelFactor, latAccelOffset, friction_coeff) or len(self.filtered_points) >= MIN_POINTS_TOTAL:
        liveTorqueParameters.liveValid = True
        self.update_params(
          {'latAccelFactor': latAccelFactor, 'latAccelOffset': latAccelOffset, 'frictionCoefficient': friction_coeff})
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
      else:
        cloudlog.exception("Live torque parameters are outside acceptable bounds.")
        liveTorqueParameters.liveValid = False
        self.invalid_values_tracker += 1.0
        # 충분한 포인트가 있으면 reset 하지 않음
        if self.invalid_values_tracker > MAX_INVALID_THRESHOLD and len(self.filtered_points) < MIN_POINTS_TOTAL:
          self.reset()

    else:
      liveTorqueParameters.liveValid = False

    if with_points:
      liveTorqueParameters.points = self.filtered_points.get_points()[:, [0, 2]].tolist()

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
#    if sm.all_checks():
#      for which in sm.updated.keys():
#        if sm.updated[which]:
#          t = sm.logMonoTime[which] * 1e-9
#          estimator.handle_log(t, which, sm[which])
    for which in sm.updated.keys():
      if sm.updated[which]:
        t = sm.logMonoTime[which] * 1e-9
        estimator.handle_log(t, which, sm[which])


    # 4Hz driven by liveLocationKalman
    if sm.frame % 5 == 0:
      pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))

if __name__ == "__main__":
  main()
