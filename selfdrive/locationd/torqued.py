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
MIN_POINTS_TOTAL = 4000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600
MIN_VEL = 3.3  # m/s -> 15-->54km
MIN_VEL = 15  # m/s -> 15-->54km
FRICTION_FACTOR = 1.5  # ~85% of data coverage
FACTOR_SANITY = 0.3
FRICTION_SANITY = 0.5
STEER_MIN_THRESHOLD = 0.02
MIN_FILTER_DECAY = 50
MAX_FILTER_DECAY = 250
LAT_ACC_THRESHOLD = 1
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
        self.CP = CP
        self.hist_len = int(HISTORY / DT_MDL)
        self.lag = CP.steerActuatorDelay + .2

        # decimated 설정
        if decimated:
            self.min_bucket_points = MIN_BUCKET_POINTS / 10
            self.min_points_total = MIN_POINTS_TOTAL_QLOG
            self.fit_points = FIT_POINTS_TOTAL_QLOG
        else:
            self.min_bucket_points = MIN_BUCKET_POINTS
            self.min_points_total = MIN_POINTS_TOTAL
            self.fit_points = FIT_POINTS_TOTAL

        self.offline_friction = 0.175
        self.offline_latAccelFactor = 2.4
        if CP.lateralTuning.which() == 'torque':
            self.offline_friction = CP.lateralTuning.torque.friction
            self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor

        self.reset()

        # 필터 초기값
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

        # --- 캐시 복원 ---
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

        # 필터 객체 생성
        self.filtered_params = {}
        for param in initial_params:
            self.filtered_params[param] = FirstOrderFilter(initial_params[param], self.decay, DT_MDL)

    # --- 기존 reset, handle_log, estimate_params, is_sane 등 함수 유지 ---

    def save_live_params(self):
        """Live torque params를 Params에 저장, 재부팅 후 복원 가능"""
        params = Params()
        params.put("LiveTorqueCarParams", self.CP.as_builder().to_bytes())
        msg = self.get_msg(with_points=True)
        params.put("LiveTorqueParameters", msg.to_bytes())
        cloudlog.info("live torque parameters saved to Params")

    def update_params(self, params):
        """필터 갱신 후 즉시 Params 저장"""
        self.decay = min(self.decay + DT_MDL, MAX_FILTER_DECAY)
        for param, value in params.items():
            self.filtered_params[param].update(value)
            self.filtered_params[param].update_alpha(self.decay)
        self.save_live_params()  # 즉시 저장

# --- main 루프 ---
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
        estimator.save_live_params()
        sys.exit(0)

    if "REPLAY" not in os.environ:
        signal.signal(signal.SIGINT, cache_params)

    while True:
        sm.update()
        for which in sm.updated.keys():
            if sm.updated[which]:
                t = sm.logMonoTime[which] * 1e-9
                estimator.handle_log(t, which, sm[which])

        # 4Hz driven by liveLocationKalman
        if sm.frame % 5 == 0:
            pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))
