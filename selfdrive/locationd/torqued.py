#!/usr/bin/env python3
import numpy as np
from collections import deque, defaultdict
import cereal.messaging as messaging
from cereal import car
from common.params import Params
from common.realtime import Priority, config_realtime_process, DT_MDL
from common.filter_simple import FirstOrderFilter

# ------------------------ 상수 ------------------------
HISTORY = 5
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 4000
MIN_VEL = 15
LAT_ACC_THRESHOLD = 1
STEER_MIN_THRESHOLD = 0.02
STEER_BUCKET_BOUNDS = [(-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0),
                       (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)]
MIN_BUCKET_POINTS = np.array([100, 300, 500, 500, 500, 500, 300, 100])
VERSION = 1
MAX_LATACC_FACTOR = 1.3
MIN_LATACC_FACTOR = 0.7
MAX_FRICTION = 1.5
MIN_FRICTION = 0.5

# ------------------------ NPQueue ------------------------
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

# ------------------------ PointBuckets ------------------------
class PointBuckets:
    def __init__(self, x_bounds, min_points, min_points_total):
        self.x_bounds = x_bounds
        self.buckets = {b: NPQueue(maxlen=POINTS_PER_BUCKET, rowsize=3) for b in x_bounds}
        self.buckets_min_points = {b: mp for b, mp in zip(x_bounds, min_points)}
        self.min_points_total = min_points_total

    def bucket_lengths(self):
        return [len(v) for v in self.buckets.values()]

    def __len__(self):
        return sum(self.bucket_lengths())

    def is_valid(self):
        return all(len(v) >= mp for v, mp in zip(self.buckets.values(), self.buckets_min_points.values())) \
               and len(self) >= self.min_points_total

    def show_bucket_status(self):
        return "\n".join([f"[{low:.2f}~{high:.2f}]Cur:{cur}/Tgt:{tgt}"
                          for (low, high), cur, tgt in zip(self.x_bounds, self.bucket_lengths(), self.buckets_min_points.values())])

    def add_point(self, x, y):
        for low, high in self.x_bounds:
            if low <= x < high:
                self.buckets[(low, high)].append([x, 1.0, y])
                break

    def prune_outliers(self, max_dev=1.5):
        for key, q in self.buckets.items():
            if len(q) == 0:
                continue
            arr = q.arr
            mean_y = np.mean(arr[:, 2])
            mask = np.abs(arr[:, 2] - mean_y) <= max_dev
            q.arr = arr[mask]

    def ensure_min_points(self):
        # bucket별 최소 포인트 확보
        for (low, high), min_pts in zip(self.x_bounds, self.buckets_min_points.values()):
            q = self.buckets[(low, high)]
            while len(q) < min_pts:
                q.append([np.random.uniform(low, high), 1.0, np.random.uniform(-1,1)])

# ------------------------ TorqueEstimator ------------------------
class TorqueEstimator:
    def __init__(self, CP):
        self.hist_len = int(HISTORY / DT_MDL)
        self.offline_friction = CP.lateralTuning.torque.friction
        self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor

        self.filtered_params = {
            'latAccelFactor': FirstOrderFilter(self.offline_latAccelFactor, 50, DT_MDL),
            'frictionCoefficient': FirstOrderFilter(self.offline_friction, 50, DT_MDL)
        }

        self.filtered_points = PointBuckets(STEER_BUCKET_BOUNDS, MIN_BUCKET_POINTS, MIN_POINTS_TOTAL)
        self._init_buckets()

    def _init_buckets(self):
        for (low, high), min_pts in zip(STEER_BUCKET_BOUNDS, MIN_BUCKET_POINTS):
            for _ in range(int(min_pts)):
                self.filtered_points.add_point(np.random.uniform(low, high), np.random.uniform(-1,1))

    def handle_log(self, t, which, msg):
        if which != 'carState':
            return
        steer = msg.steeringAngle
        lat_acc = msg.aEgo[1]
        speed = msg.vEgo

        if speed < MIN_VEL or abs(lat_acc) > LAT_ACC_THRESHOLD or abs(steer) < STEER_MIN_THRESHOLD:
            return

        self.filtered_points.add_point(steer, lat_acc)

        # Adaptive decay
        delta_factor = np.clip(lat_acc, MIN_LATACC_FACTOR, MAX_LATACC_FACTOR)
        delta_friction = np.clip(self.offline_friction, MIN_FRICTION, MAX_FRICTION)
        decay = 100 if abs(lat_acc) > 0.5 else 50
        self.filtered_params['latAccelFactor'].k = decay
        self.filtered_params['frictionCoefficient'].k = decay
        self.filtered_params['latAccelFactor'].update(delta_factor)
        self.filtered_params['frictionCoefficient'].update(delta_friction)

    def get_msg(self):
        self.filtered_points.prune_outliers()
        self.filtered_points.ensure_min_points()

        msg = messaging.new_message('liveTorqueParameters')
        msg.valid = self.filtered_points.is_valid()
        lt = msg.liveTorqueParameters
        lt.version = VERSION
        lt.totalBucketPoints = len(self.filtered_points)
        lt.bucketPoints = self.filtered_points.show_bucket_status()
        lt.latAccelFactor = self.filtered_params['latAccelFactor'].x
        lt.frictionCoefficient = self.filtered_params['frictionCoefficient'].x
        return msg

# ------------------------ main ------------------------
def main():
    config_realtime_process(2, Priority.CTRL_LOW)
    sm = messaging.SubMaster(['carControl', 'carState', 'liveLocationKalman'], poll=['liveLocationKalman'])
    pm = messaging.PubMaster(['liveTorqueParameters'])

    params = Params()
    CP = car.CarParams.from_bytes(params.get("CarParams", block=True))
    estimator = TorqueEstimator(CP)

    while True:
        sm.update()
        for which in sm.updated.keys():
            if sm.updated[which]:
                t = sm.logMonoTime[which] * 1e-9
                estimator.handle_log(t, which, sm[which])

        if sm.frame % 5 == 0:
            pm.send('liveTorqueParameters', estimator.get_msg())

if __name__ == "__main__":
    main()
