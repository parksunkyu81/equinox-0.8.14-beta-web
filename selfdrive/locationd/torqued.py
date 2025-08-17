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

# -------------------- 상수 정의 --------------------
HISTORY = 5
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 4000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600
MIN_VEL = 15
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
MIN_ENGAGE_BUFFER = 2
VERSION = 1

# -------------------- 함수 --------------------
def slope2rot(slope):
    sin = np.sqrt(slope**2 / (slope**2 + 1))
    cos = np.sqrt(1 / (slope**2 + 1))
    return np.array([[cos, -sin], [sin, cos]])

# -------------------- NPQueue --------------------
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

# -------------------- PointBuckets --------------------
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
        return all(len(v) >= min_pts for v, min_pts in zip(self.buckets.values(), self.buckets_min_points.values())) \
               and (self.__len__() >= self.min_points_total)

    def show_bucket_status(self):
        lines = []
        for (low, high), cur, tgt in zip(self.x_bounds, self.bucket_lengths(), self.buckets_min_points.values()):
            lines.append(f"[{low:.2f} ~ {high:.2f}]  Current {cur} / Target {tgt}")
        return "\n".join(lines)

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

# -------------------- TorqueEstimator --------------------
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

        self.offline_friction = 0.0
        self.offline_latAccelFactor = 0.0
        self.resets = 0.0

        if CP.lateralTuning.which() == 'torque':
            self.offline_friction = CP.lateralTuning.torque.friction
            self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor

        self.reset()
        self.decay = MIN_FILTER_DECAY
        self.min_lataccel_factor = (1.0 - FACTOR_SANITY) * self.offline_latAccelFactor
        self.max_lataccel_factor = (1.0 + FACTOR_SANITY) * self.offline_latAccelFactor
        self.min_friction = (1.0 - FRICTION_SANITY) * self.offline_friction
        self.max_friction = (1.0 + FRICTION_SANITY) * self.offline_friction

        self.filtered_params = {
            'latAccelFactor': FirstOrderFilter(self.offline_latAccelFactor, self.decay, DT_MDL),
            'latAccelOffset': FirstOrderFilter(0.0, self.decay, DT_MDL),
            'frictionCoefficient': FirstOrderFilter(self.offline_friction, self.decay, DT_MDL)
        }

    def reset(self):
        self.resets += 1.0
        self.invalid_values_tracker = 0.0
        self.decay = MIN_FILTER_DECAY
        self.raw_points = defaultdict(lambda: deque(maxlen=self.hist_len))
        self.filtered_points = PointBuckets(
            x_bounds=STEER_BUCKET_BOUNDS,
            min_points=MIN_BUCKET_POINTS,
            min_points_total=self.min_points_total
        )

    def estimate_params(self):
        points = self.filtered_points.get_points(self.fit_points)
        try:
            _, _, v = np.linalg.svd(points, full_matrices=False)
            slope, offset = -v.T[0:2, 2] / v.T[2, 2]
            _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
            friction_coeff = np.std(spread) * FRICTION_FACTOR
        except np.linalg.LinAlgError:
            slope = offset = friction_coeff = np.nan
        return slope, offset, friction_coeff

    def is_sane(self, latAccelFactor, latAccelOffset, friction):
        if any([val is None or np.isnan(val) for val in [latAccelFactor, latAccelOffset, friction]]):
            return False
        return (self.max_friction >= friction >= self.min_friction) and \
               (self.max_lataccel_factor >= latAccelFactor >= self.min_lataccel_factor)

    def handle_log(self, t, which, msg):
        if which == "carControl":
            self.raw_points["carControl_t"].append(t + self.lag)
            self.raw_points["steer_torque"].append(-msg.actuatorsOutput.steer)
            self.raw_points["active"].append(msg.latActive)
        elif which == "carState":
            self.raw_points["carState_t"].append(t + self.lag)
            self.raw_points["vego"].append(msg.vEgo)
            self.raw_points["steer_override"].append(msg.steeringPressed)
        elif which == "liveLocationKalman" and len(self.raw_points['steer_torque']) == self.hist_len:
            yaw_rate = msg.angularVelocityCalibrated.value[2]
            roll = msg.orientationNED.value[0]
            steer_override = np.interp(
                np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
                self.raw_points['carState_t'],
                self.raw_points['steer_override']
            ).astype(bool)
            vego = np.interp(t, self.raw_points['carState_t'], self.raw_points['vego'])
            steer = np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque'])
            lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)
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
            ltp.liveValid = self.is_sane(latAccelFactor, latAccelOffset, friction_coeff)

        else:
            ltp.liveValid = False

        if with_points:
            ltp.points = self.filtered_points.get_points()[:, [0, 2]].tolist()

        ltp.latAccelFactorFiltered = float(self.filtered_params['latAccelFactor'].x)
        ltp.latAccelOffsetFiltered = float(self.filtered_params['latAccelOffset'].x)
        ltp.frictionCoefficientFiltered = float(self.filtered_params['frictionCoefficient'].x)
        ltp.totalBucketPoints = len(self.filtered_points)
        ltp.decay = self.decay
        ltp.maxResets = self.resets
        ltp.bucketPoints = self.filtered_points.show_bucket_status()
        print("bucketPoints :\n", ltp.bucketPoints)
        return msg

# -------------------- 메인 실행 --------------------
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
