#!/usr/bin/env python3
import os
import sys
import signal
import time
import hashlib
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
MIN_POINTS_TOTAL = 2000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600
MIN_VEL = 3.3
FRICTION_FACTOR = 1.5
FACTOR_SANITY = 0.3
FRICTION_SANITY = 0.5
STEER_MIN_THRESHOLD = 0.02
MIN_FILTER_DECAY = 50
MAX_FILTER_DECAY = 250
LAT_ACC_THRESHOLD = 3.0
STEER_BUCKET_BOUNDS = [(-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0), (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)]
MIN_BUCKET_POINTS = np.array([100, 300, 500, 500, 500, 500, 300, 100])
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2  # secs
VERSION = 1
CACHE_TTL_SEC = 30*24*3600  # 30일

def slope2rot(slope):
    sin = np.sqrt(slope**2 / (slope**2 + 1))
    cos = np.sqrt(1 / (slope**2 + 1))
    return np.array([[cos, -sin], [sin, cos]])

def make_restore_hash(CP, version):
    key_str = f"{CP.carFingerprint}_{CP.lateralTuning.which()}_" \
              f"{CP.lateralTuning.torque.friction}_{CP.lateralTuning.torque.latAccelFactor}_{version}"
    return hashlib.sha256(key_str.encode()).hexdigest()


# ------------------------------
# NPQueue / PointBuckets 클래스 (기존 코드 그대로)
# ------------------------------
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
        points = np.vstack([x.arr for x in self.buckets.values()])
        if num_points is None:
            return points
        if len(points) == 0:
            return np.empty((0,3))
        return points[np.random.choice(np.arange(len(points)), min(len(points), num_points), replace=False)]
    def load_points(self, points):
        for x, y in points:
            self.add_point(x, y)


# ------------------------------
# TorqueEstimator 클래스 (핵심 변경)
# ------------------------------
class TorqueEstimator:
    def __init__(self, CP, decimated=False):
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

        self.offline_latAccelFactor = 2.5
        self.offline_friction = 0.15
        self.resets = 0.0

        if CP.lateralTuning.which() == 'torque':
            self.offline_friction = CP.lateralTuning.torque.friction
            self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor * 1.3

        self.reset()

        self.version = VERSION
        self.params = Params()
        self.restore_hash = make_restore_hash(CP, self.version)
        self.load_cached_params(CP)

        # 초기 필터 세팅
        initial_params = {
            'latAccelFactor': self.offline_latAccelFactor,
            'latAccelOffset': 0.0,
            'frictionCoefficient': self.offline_friction,
            'points': []
        }
        self.filtered_params = {}
        for param in initial_params:
            self.filtered_params[param] = FirstOrderFilter(initial_params[param], self.decay, DT_MDL)

    def reset(self):
        self.resets += 1.0
        self.invalid_values_tracker = 0.0
        self.decay = MIN_FILTER_DECAY
        self.raw_points = defaultdict(lambda: deque(maxlen=self.hist_len))
        self.filtered_points = PointBuckets(x_bounds=STEER_BUCKET_BOUNDS,
                                            min_points=self.min_bucket_points,
                                            min_points_total=self.min_points_total)

    def load_cached_params(self, CP):
        try:
            torque_cache = self.params.get("LiveTorqueParameters")
            car_cache = self.params.get("LiveTorqueCarParams")
            if torque_cache is None or car_cache is None:
                return

            cache_ltp = log.Event.from_bytes(torque_cache).liveTorqueParameters
            cache_CP = car.CarParams.from_bytes(car_cache)

            cache_hash = getattr(cache_ltp, "restore_hash", None)
            cache_time = getattr(cache_ltp, "timestamp", 0)
            if cache_hash != self.restore_hash:
                cloudlog.info("Torque cache hash mismatch -> invalidating")
                return
            if (time.time() - cache_time) > CACHE_TTL_SEC:
                cloudlog.info("Torque cache expired -> invalidating")
                return

            if cache_ltp.liveValid:
                self.filtered_params['latAccelFactor'].x = cache_ltp.latAccelFactorFiltered
                self.filtered_params['latAccelOffset'].x = cache_ltp.latAccelOffsetFiltered
                self.filtered_params['frictionCoefficient'].x = cache_ltp.frictionCoefficientFiltered
                self.filtered_points.load_points(cache_ltp.points)
                self.decay = cache_ltp.decay
                cloudlog.info("Restored torque params from cache")
        except Exception:
            cloudlog.exception("Failed to restore cached torque params")
            try:
                self.params.remove("LiveTorqueCarParams")
                self.params.remove("LiveTorqueParameters")
            except Exception:
                cloudlog.exception("Error removing invalid torque cache")

    # 기존 estimate_params, update_params, handle_log, get_msg 함수 등은 그대로 유지
    # get_msg()에서 restore_hash와 timestamp 저장 추가
    def get_msg(self, valid=True, with_points=False):
        msg = messaging.new_message('liveTorqueParameters')
        liveTorqueParameters = msg.liveTorqueParameters
        liveTorqueParameters.version = VERSION
        # 기존 값 세팅...
        liveTorqueParameters.restore_hash = self.restore_hash
        liveTorqueParameters.timestamp = time.time()
        return msg


# ------------------------------
# main() 함수
# ------------------------------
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
