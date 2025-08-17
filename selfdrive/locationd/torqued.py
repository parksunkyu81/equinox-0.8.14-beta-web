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

# ------------------------ 상수 정의 ------------------------
HISTORY = 5  # secs
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 4000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600
MIN_VEL = 15  # m/s
FRICTION_FACTOR = 1.5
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
VERSION = 1  # 버전

# ------------------------ NPQueue 정의 ------------------------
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

# ------------------------ PointBuckets 정의 ------------------------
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

# ------------------------ TorqueEstimator 정의 ------------------------
class TorqueEstimator:
    def __init__(self, CP, decimated=False):
        self.hist_len = int(HISTORY / DT_MDL)
        self.lag = CP.steerActuatorDelay + 0.2
        self.resets = 0.0

        # 오프라인 튜닝값 읽기, 존재하지 않으면 0.0
        self.offline_friction = 0.0
        self.offline_latAccelFactor = 0.0
        if hasattr(CP, "lateralTuning") and CP.lateralTuning.which() == 'torque':
            self.offline_friction = getattr(CP.lateralTuning.torque, "friction", 0.0)
            self.offline_latAccelFactor = getattr(CP.lateralTuning.torque, "latAccelFactor", 0.0)

        # 클래스 멤버 초기화
        self.latAccelFactor = self.offline_latAccelFactor
        self.frictionCoefficient = self.offline_friction

        # 필터 초기화
        self.filtered_params = {}
        self.filtered_params['latAccelFactor'] = FirstOrderFilter(self.latAccelFactor, self.decay, DT_MDL)
        self.filtered_params['frictionCoefficient'] = FirstOrderFilter(self.frictionCoefficient, self.decay, DT_MDL)

        # 필터 초기화
        self.filtered_params = {
            'latAccelFactor': FirstOrderFilter(self.latAccelFactor, MIN_FILTER_DECAY, DT_MDL),
            'frictionCoefficient': FirstOrderFilter(self.frictionCoefficient, MIN_FILTER_DECAY, DT_MDL)
        }

        if decimated:
            self.min_bucket_points = MIN_BUCKET_POINTS / 10
            self.min_points_total = MIN_POINTS_TOTAL_QLOG
        else:
            self.min_bucket_points = MIN_BUCKET_POINTS
            self.min_points_total = MIN_POINTS_TOTAL

        self.offline_friction = 0.0
        self.offline_latAccelFactor = 0.0
        if CP.lateralTuning.which() == 'torque':
            self.offline_friction = CP.lateralTuning.torque.friction
            self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor

        self.reset()

        initial_params = {
            'latAccelFactor': self.offline_latAccelFactor,
            'frictionCoefficient': self.offline_friction,
        }
        self.decay = MIN_FILTER_DECAY

        self.filtered_params = {}
        for param in initial_params:
            self.filtered_params[param] = FirstOrderFilter(initial_params[param], self.decay, DT_MDL)

    def reset(self):
        self.resets += 1.0
        self.filtered_points = PointBuckets(STEER_BUCKET_BOUNDS, self.min_bucket_points, self.min_points_total)

    def handle_log(self, t, which, msg):
        """
        실제 센서/로그 데이터를 받아 버킷 포인트를 쌓는 함수
        """
        if which == "carState":
            steer = msg.steeringAngleDeg
            vel = msg.vEgo            # m/s
            lat_acc = msg.aEgo[1]     # m/s^2

            # 최소 속도 이상, 스티어 각도 임계치 이상일 때만 버킷 추가
            if vel > MIN_VEL and abs(steer) > 0.01:
                self.filtered_points.add_point(steer, lat_acc)

                # 필터 업데이트 후 클래스 멤버 저장
                self.latAccelFactor = self.filtered_params['latAccelFactor'].update(self.offline_latAccelFactor)
                self.frictionCoefficient = self.filtered_params['frictionCoefficient'].update(self.offline_friction)

    def get_msg(self, valid=True):
        # liveValid는 버킷이 충분히 채워지면 True
        liveValid = self.filtered_points.is_valid()
        msg = messaging.new_message('liveTorqueParameters')
        msg.valid = liveValid
        liveTorqueParameters = msg.liveTorqueParameters
        liveTorqueParameters.version = VERSION
        liveTorqueParameters.totalBucketPoints = len(self.filtered_points)
        liveTorqueParameters.bucketPoints = self.filtered_points.show_bucket_status()
        liveTorqueParameters.latAccelFactor = float(self.filtered_params['latAccelFactor'].x)
        liveTorqueParameters.frictionCoefficient = float(self.filtered_params['frictionCoefficient'].x)
        return msg

# ------------------------ main 함수 ------------------------
def main(sm=None, pm=None):
    config_realtime_process(2, Priority.CTRL_LOW)

    if sm is None:
        sm = messaging.SubMaster(['carControl', 'carState', 'liveLocationKalman'], poll=['liveLocationKalman'])
    if pm is None:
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
