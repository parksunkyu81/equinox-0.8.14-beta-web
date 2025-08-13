#!/usr/bin/env python3
import os
import sys
import signal
import numpy as np
from collections import deque, defaultdict
import time

import cereal.messaging as messaging
from cereal import car, log
from common.params import Params
from common.realtime import Priority, config_realtime_process, DT_MDL
from common.filter_simple import FirstOrderFilter
from selfdrive.swaglog import cloudlog
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY

# ==== 설정값 ====
HISTORY = 5  # seconds history window
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 4000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600

MIN_VEL = 15  # m/s
FRICTION_FACTOR = 1.5
FACTOR_SANITY = 0.5
FRICTION_SANITY = 0.5

STEER_MIN_THRESHOLD = 0.012
MIN_FILTER_DECAY = 50
MAX_FILTER_DECAY = 250

LAT_ACC_THRESHOLD = 2.0

STEER_BUCKET_BOUNDS = [
  (-0.8, -0.6), (-0.6, -0.4), (-0.4, -0.3), (-0.3, -0.2), (-0.2, -0.1),
  (-0.1, 0), (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4),
  (0.4, 0.6), (0.6, 0.8)
]

MIN_BUCKET_POINTS = np.array([80, 120, 400, 600, 600, 600, 600, 600, 600, 400, 120, 80])

MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2  # seconds

VERSION = 1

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
    return all(len(v) >= min_pts for v, min_pts in zip(self.buckets.values(), self.buckets_min_points.values())) and (self.__len__() >= self.min_points_total)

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
    self.resets = 0.0
    self.hist_len = int(HISTORY / DT_MDL)
    self.lag = CP.steerActuatorDelay + 0.2

    if decimated:
      self.min_bucket_points = MIN_BUCKET_POINTS / 10
      self.min_points_total = MIN_POINTS_TOTAL_QLOG
      self.fit_points = FIT_POINTS_TOTAL_QLOG
    else:
      self.min_bucket_points = MIN_BUCKET_POINTS
      self.min_points_total = MIN_POINTS_TOTAL
      self.fit_points = FIT_POINTS_TOTAL

    # 이쿼녹스 2020 디젤용 초기값 (민감도 및 조향 넓힘 반영)
    self.offline_friction = 0.18
    self.offline_latAccelFactor = 4.2

    if CP.lateralTuning.which() == 'torque':
      self.offline_friction = CP.lateralTuning.torque.friction or self.offline_friction
      self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor or self.offline_latAccelFactor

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
          print("torqued remove error.")

    self.filtered_params = {}
    for param in initial_params:
      self.filtered_params[param] = FirstOrderFilter(initial_params[param], self.decay, DT_MDL)

    # --- 옵티마이저용 변수 ---
    self.opt_last_update = time.time()
    self.opt_update_interval = 30.0  # 30초마다 최적화 시도
    self.opt_best_score = float('-inf')
    self.opt_best_params = {
      'latAccelFactor': self.filtered_params['latAccelFactor'].x,
      'frictionCoefficient': self.filtered_params['frictionCoefficient'].x,
    }
    self.opt_explore_step = 0.05  # 파라미터 변화량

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
    except np.linalg.LinAlgError as e:
      cloudlog.exception(f"Error computing live torque params: {e}")
      slope = offset = friction_coeff = np.nan
    return slope, offset, friction_coeff

  def update_params(self, params):
    self.decay = min(self.decay + DT_MDL, MAX_FILTER_DECAY)
    for param, value in params.items():
      self.filtered_params[param].update(value)
      self.filtered_params[param].update_alpha(self.decay)

  def is_sane(self, latAccelFactor, latAccelOffset, friction):
    if any([val is None or np.isnan(val) for val in [latAccelFactor, latAccelOffset, friction]]):
      return False
    return (self.max_friction >= friction >= self.min_friction) and \
           (self.max_lataccel_factor >= latAccelFactor >= self.min_lataccel_factor)

  def safe_interp(self, x, xp, fp):
    if len(xp) == 0 or len(fp) == 0:
      return np.zeros_like(np.atleast_1d(x), dtype=float)
    # xp, fp 정렬 보장
    xp_arr = np.array(xp)
    fp_arr = np.array(fp, dtype=float)
    sorted_idx = np.argsort(xp_arr)
    xp_sorted = xp_arr[sorted_idx]
    fp_sorted = fp_arr[sorted_idx]
    return np.interp(x, xp_sorted, fp_sorted)

  def handle_log(self, t, which, msg):
    print("which===============", which)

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
        #active = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
        #                   self.raw_points['carControl_t'], self.raw_points['active']).astype(bool)
        if len(self.raw_points['carControl_t']) == 0 or len(self.raw_points['active']) == 0:
          # 보간 불가. 기본값 처리
          active = np.zeros_like(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL), dtype=bool)
          #print("active fail =========================================", all(active))
        else:
          #모두 참이면 True 반환
          active = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
                             self.raw_points['carControl_t'], self.raw_points['active']).astype(bool)
          #print("active success =========================================", all(active))

        #steer_override = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
        #                          self.raw_points['carState_t'], self.raw_points['steer_override']).astype(bool)

        interp_x = np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL)
        # iterable 내 모든 값이 거짓(False)일 때 True가 됨
        steer_override = self.safe_interp(interp_x,
                                     self.raw_points['carState_t'],
                                     self.raw_points['steer_override']).astype(bool)

        #print("steer_override =========================================", steer_override)

        vego = np.interp(t, self.raw_points['carState_t'], self.raw_points['vego'])
        print("vego =========================================>", vego > MIN_VEL)
        steer = np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque'])

        #print("self.raw_points['carControl_t'] ============================", self.raw_points['carControl_t'])
        #print("elf.raw_points['steer_torque'] ============================", self.raw_points['steer_torque'])

        lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)
        #print("lateral_acc =========================================", abs(lateral_acc))

        #if all(active) and (not any(steer_override)) and (vego > MIN_VEL) and (abs(steer) > STEER_MIN_THRESHOLD) and (abs(lateral_acc) <= LAT_ACC_THRESHOLD):
        #  self.filtered_points.add_point(float(steer), float(lateral_acc))
        #print("all(active) =========================================", all(active))
        #print("not any(steer_override) => FALSE =========================================", not any(steer_override))
        #print("vego > MIN_VEL =========================================", vego > MIN_VEL)
        #print("abs(steer) =========================================", abs(steer))
        #print("abs(steer) > STEER_MIN_THRESHOLD =========================================", abs(steer) > STEER_MIN_THRESHOLD)
        #print("abs(lateral_acc) =========================================", abs(lateral_acc))
        #print("abs(lateral_acc) <= LAT_ACC_THRESHOLD =========================================", abs(lateral_acc) <= LAT_ACC_THRESHOLD)
        #if all(active) and (not any(steer_override)) and (vego > MIN_VEL) and (abs(steer) > STEER_MIN_THRESHOLD) and (
        #        abs(lateral_acc) <= LAT_ACC_THRESHOLD):
        if (not any(steer_override)) and (vego > MIN_VEL) and (abs(steer) > STEER_MIN_THRESHOLD) and (
          abs(lateral_acc) <= LAT_ACC_THRESHOLD):
          #cloudlog.info(f"[PSK] Adding point: steer={steer:.3f}, lateral_acc={lateral_acc:.3f}, vego={vego:.3f}")
          print("Adding point =========================================")
          self.filtered_points.add_point(float(steer), float(lateral_acc))
        else:
          print("rejected point ======================================")
          cloudlog.info(
            f"[PSK]Point rejected: active={all(active)}, steer_override={any(steer_override)}, vego={vego}, steer={steer}, lateral_acc={lateral_acc}")

    # 자동 옵티마이저 실행
    self._run_optimizer()

  def _score_params(self, latAccelFactor, friction):
    """
    점수 산출 기준: 최대 조향 범위를 넓히면서 파라미터가 sane 범위 내에 있을수록 점수 높게 부여.
    (예시로 latAccelFactor가 클수록 조향 각도 커짐으로 가정, friction은 적절한 중간값 유지)
    """
    score = 0.0
    # latAccelFactor가 클수록 (조향 반경 넓어짐)
    score += latAccelFactor * 10.0

    # friction이 sane 범위 중간에 가까울수록 점수 보너스
    friction_mid = (self.min_friction + self.max_friction) / 2
    score -= abs(friction - friction_mid) * 5.0

    # sanity 범위 밖이면 큰 페널티
    if friction < self.min_friction or friction > self.max_friction:
      score -= 50.0
    if latAccelFactor < self.min_lataccel_factor or latAccelFactor > self.max_lataccel_factor:
      score -= 50.0

    return score

  def _run_optimizer(self):
    now = time.time()
    if now - self.opt_last_update < self.opt_update_interval:
      return  # 일정 시간 간격으로 실행

    self.opt_last_update = now

    # 현재 파라미터 읽기
    current_latAccel = self.filtered_params['latAccelFactor'].x
    current_friction = self.filtered_params['frictionCoefficient'].x

    # 후보 파라미터 생성 (현재값 기준 + 탐색 스텝)
    candidates = [
      (current_latAccel + self.opt_explore_step, current_friction),
      (current_latAccel - self.opt_explore_step, current_friction),
      (current_latAccel, current_friction + self.opt_explore_step),
      (current_latAccel, current_friction - self.opt_explore_step),
      (current_latAccel, current_friction),
    ]

    best_candidate = (current_latAccel, current_friction)
    best_score = self.opt_best_score

    for latAccel_cand, friction_cand in candidates:
      score = self._score_params(latAccel_cand, friction_cand)
      if score > best_score:
        best_score = score
        best_candidate = (latAccel_cand, friction_cand)

    # 더 좋은 후보가 있으면 필터에 업데이트
    if best_score > self.opt_best_score:
      self.opt_best_score = best_score
      self.opt_best_params['latAccelFactor'], self.opt_best_params['frictionCoefficient'] = best_candidate
      self.update_params({
        'latAccelFactor': best_candidate[0],
        'frictionCoefficient': best_candidate[1]
      })
      cloudlog.info(f"Torque params optimized: latAccelFactor={best_candidate[0]:.3f}, friction={best_candidate[1]:.3f}, score={best_score:.3f}")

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

      if self.is_sane(latAccelFactor, latAccelOffset, friction_coeff):
        liveTorqueParameters.liveValid = True
        self.update_params({'latAccelFactor': latAccelFactor,
                            'latAccelOffset': latAccelOffset,
                            'frictionCoefficient': friction_coeff})
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
      else:
        cloudlog.exception("Live torque parameters are outside acceptable bounds.")
        liveTorqueParameters.liveValid = False
        self.invalid_values_tracker += 1.0
        if self.invalid_values_tracker > MAX_INVALID_THRESHOLD:
          self.reset()
    else:
      liveTorqueParameters.liveValid = False

    if with_points:
      liveTorqueParameters.points = self.filtered_points.get_points()[:, [0, 2]].tolist()

    liveTorqueParameters.latAccelFactorFiltered = float(self.filtered_params['latAccelFactor'].x)
    liveTorqueParameters.latAccelOffsetFiltered = float(self.filtered_params['latAccelOffset'].x)
    liveTorqueParameters.frictionCoefficientFiltered = float(self.filtered_params['frictionCoefficient'].x)
    liveTorqueParameters.totalBucketPoints = len(self.filtered_points)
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

    if sm.frame % 5 == 0:
      pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))

if __name__ == "__main__":
  main()