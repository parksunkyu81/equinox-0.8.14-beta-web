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

# ------------------------------
# 상수 정의
# ------------------------------
HISTORY = 5
POINTS_PER_BUCKET = 1500
MIN_BUCKET_POINTS = np.array([50, 150, 300, 400, 400, 300, 150, 50])
MIN_POINTS_TOTAL = 1500
MIN_POINTS_TOTAL_QLOG = 400
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600
MIN_VEL = 2.78
FRICTION_FACTOR = 1.5
FACTOR_SANITY = 0.3
FRICTION_SANITY = 0.5
STEER_MIN_THRESHOLD = 0.005
MIN_FILTER_DECAY = 50
MAX_FILTER_DECAY = 250
LAT_ACC_THRESHOLD = 3.0
STEER_BUCKET_BOUNDS = [(-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0),
                       (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)]
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2
VERSION = 2
CACHE_TTL_SEC = 30*24*3600

# ------------------------------
# 헬퍼 함수
# ------------------------------
def slope2rot(slope):
    sin = np.sqrt(slope**2 / (slope**2 + 1))
    cos = np.sqrt(1 / (slope**2 + 1))
    return np.array([[cos, -sin], [sin, cos]])

def make_restore_hash(CP, version):
    key_str = f"{CP.carFingerprint}_{CP.lateralTuning.which()}_" \
              f"{CP.lateralTuning.torque.friction}_{CP.lateralTuning.torque.latAccelFactor}_{version}"
    return hashlib.sha256(key_str.encode()).hexdigest()

# ------------------------------
# NPQueue / PointBuckets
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
        points = np.vstack([x.arr for x in self.buckets.values()]) if len(self.buckets) > 0 else np.empty((0,3))
        if num_points is None or len(points)==0:
            return points
        return points[np.random.choice(np.arange(len(points)), min(len(points), num_points), replace=False)]
    def load_points(self, points):
        for x, y in points:
            self.add_point(x, y)

# ------------------------------
# TorqueEstimator
# ------------------------------
class TorqueEstimator:
    """def __init__(self, CP, decimated=False):
        self.hist_len = int(HISTORY / DT_MDL)
        self.lag = CP.steerActuatorDelay + 0.2

        # restore_hash 먼저 생성
        try:
            self.restore_hash = make_restore_hash(CP, self.version)
        except Exception:
            cloudlog.exception("Failed to make restore_hash, using default")
            self.restore_hash = "none"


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

        initial_params = {
            'latAccelFactor': self.offline_latAccelFactor,
            'latAccelOffset': 0.0,
            'frictionCoefficient': self.offline_friction,
            'points': []
        }
        self.filtered_params = {}
        for param in initial_params:
            self.filtered_params[param] = FirstOrderFilter(initial_params[param], self.decay, DT_MDL)"""

    class TorqueEstimator:
        def __init__(self, CP, decimated=False):
            self.hist_len = int(HISTORY / DT_MDL)
            self.lag = CP.steerActuatorDelay + 0.2

            # ------------------------
            # 버전/해시 먼저 세팅
            # ------------------------
            self.version = VERSION
            try:
                self.restore_hash = make_restore_hash(CP, self.version)
            except Exception:
                cloudlog.exception("Failed to make restore_hash, using default")
                self.restore_hash = "none"

            # ------------------------
            # 버킷/포인트 관련 세팅
            # ------------------------
            if decimated:
                self.min_bucket_points = MIN_BUCKET_POINTS / 10
                self.min_points_total = MIN_POINTS_TOTAL_QLOG
                self.fit_points = FIT_POINTS_TOTAL_QLOG
            else:
                self.min_bucket_points = MIN_BUCKET_POINTS
                self.min_points_total = MIN_POINTS_TOTAL
                self.fit_points = FIT_POINTS_TOTAL

            # ------------------------
            # 기본 오프라인 튜닝값
            # ------------------------
            self.offline_latAccelFactor = 2.5
            self.offline_friction = 0.15
            self.resets = 0.0

            if CP.lateralTuning.which() == 'torque':
                self.offline_friction = CP.lateralTuning.torque.friction
                self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor * 1.3

            # ------------------------
            # 초기화 / 캐시 로드
            # ------------------------
            self.reset()
            self.params = Params()
            self.load_cached_params(CP)

            # ------------------------
            # 필터 초기화
            # ------------------------
            initial_params = {
                'latAccelFactor': self.offline_latAccelFactor,
                'latAccelOffset': 0.0,
                'frictionCoefficient': self.offline_friction,
                'points': []
            }
            self.filtered_params = {
                param: FirstOrderFilter(initial_params[param], self.decay, DT_MDL)
                for param in initial_params
            }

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

            cache_event = log.Event.from_bytes(torque_cache)
            cache_ltp = getattr(cache_event, "liveTorqueParameters", None)
            if cache_ltp is None:
                cloudlog.info("Torque cache missing liveTorqueParameters")
                return

            # 필드명 일치 (restoreHash)
            cache_hash = getattr(cache_ltp, "restoreHash", None)
            if not cache_hash:
                cloudlog.info("Torque cache missing restoreHash, invalidating cache")
                return

            cache_time = getattr(cache_ltp, "timestamp", 0)
            if cache_hash != self.restore_hash or (time.time() - cache_time) > CACHE_TTL_SEC:
                cloudlog.info("Torque cache hash mismatch or expired, invalidating cache")
                return

            if getattr(cache_ltp, "liveValid", False):
                # 필터가 이미 생성된 상태에서 값 로드
                self.filtered_params['latAccelFactor'].x = getattr(
                    cache_ltp, "latAccelFactorFiltered", self.offline_latAccelFactor
                )
                self.filtered_params['latAccelOffset'].x = getattr(
                    cache_ltp, "latAccelOffsetFiltered", 0.0
                )
                self.filtered_params['frictionCoefficient'].x = getattr(
                    cache_ltp, "frictionCoefficientFiltered", self.offline_friction
                )
                points = getattr(cache_ltp, "points", [])
                self.filtered_points.load_points(points)
                self.decay = getattr(cache_ltp, "decay", MIN_FILTER_DECAY)
                cloudlog.info("Restored torque params from cache safely")
        except Exception:
            cloudlog.exception("Failed to restore cached torque params")
            try:
                self.params.remove("LiveTorqueCarParams")
                self.params.remove("LiveTorqueParameters")
            except Exception:
                cloudlog.exception("Error removing invalid torque cache")

    def estimate_params(self):
        points = self.filtered_points.get_points(self.fit_points)

        # 최소 데이터 체크
        if len(points) < 2 or points.shape[1] < 3:
            return self.offline_latAccelFactor, 0.0, self.offline_friction

        try:
            # SVD 수행
            _, _, v = np.linalg.svd(points, full_matrices=False)

            # v.T shape 체크 후 안전하게 slope/offset 계산
            if v.T.shape[1] >= 3 and v.T.shape[0] >= 3:
                slope, offset = -v.T[0:2, 2] / v.T[2, 2]
                _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
                friction_coeff = np.std(spread) * FRICTION_FACTOR
            else:
                slope, offset, friction_coeff = self.offline_latAccelFactor, 0.0, self.offline_friction

        except np.linalg.LinAlgError:
            slope, offset, friction_coeff = self.offline_latAccelFactor, 0.0, self.offline_friction

        return slope, offset, friction_coeff

    def update_params(self, params):
        self.decay = min(self.decay + DT_MDL, MAX_FILTER_DECAY)
        for param, value in params.items():
            self.filtered_params[param].update(value)
            self.filtered_params[param].update_alpha(self.decay)

    def is_sane(self, latAccelFactor, latAccelOffset, friction):
        return (self.offline_friction*(1-FRICTION_SANITY) <= friction <= self.offline_friction*(1+FRICTION_SANITY) and
                self.offline_latAccelFactor*(1-FACTOR_SANITY) <= latAccelFactor <= self.offline_latAccelFactor*(1+FACTOR_SANITY))

    def handle_log(self, t, which, msg):
        if which == "carControl":
            self.raw_points["carControl_t"].append(t + self.lag)
            self.raw_points["steer_torque"].append(-msg.actuatorsOutput.steer)
        elif which == "carState":
            self.raw_points["carState_t"].append(t + self.lag)
            self.raw_points["vego"].append(msg.vEgo)
            self.raw_points["steer_override"].append(msg.steeringPressed)
        elif which == "liveLocationKalman":
            if len(self.raw_points['steer_torque']) < self.hist_len:
                return
            yaw_rate = msg.angularVelocityCalibrated.value[2]
            roll = msg.orientationNED.value[0]
            vego = np.interp(t, self.raw_points['carState_t'], self.raw_points['vego'])
            steer = np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque'])
            lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)
            steer_override = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
                                       self.raw_points['carState_t'], self.raw_points['steer_override']).astype(bool)
            if (not any(steer_override)) and (vego > MIN_VEL) and (abs(steer) > STEER_MIN_THRESHOLD) and (abs(lateral_acc) <= LAT_ACC_THRESHOLD):
                self.filtered_points.add_point(float(steer), float(lateral_acc))
            elif abs(steer) <= STEER_MIN_THRESHOLD and vego > MIN_VEL:
                self.filtered_points.add_point(0.0, lateral_acc*0.5)

    def get_msg(self, valid=True, with_points=False):
        msg = messaging.new_message('liveTorqueParameters')
        liveTorqueParameters = msg.liveTorqueParameters
        liveTorqueParameters.version = VERSION
        lat, offset, fric = self.estimate_params()
        liveTorqueParameters.latAccelFactorRaw = float(lat)
        liveTorqueParameters.latAccelOffsetRaw = float(offset)
        liveTorqueParameters.frictionCoefficientRaw = float(fric)
        liveTorqueParameters.latAccelFactorFiltered = float(self.filtered_params['latAccelFactor'].x)
        liveTorqueParameters.latAccelOffsetFiltered = float(self.filtered_params['latAccelOffset'].x)
        liveTorqueParameters.frictionCoefficientFiltered = float(self.filtered_params['frictionCoefficient'].x)
        liveTorqueParameters.totalBucketPoints = len(self.filtered_points)
        liveTorqueParameters.bucketPoints = self.filtered_points.show_bucket_status()
        liveTorqueParameters.decay = self.decay
        liveTorqueParameters.maxResets = self.resets
        liveTorqueParameters.restoreHash = self.restore_hash
        liveTorqueParameters.timestamp = time.time()
        liveTorqueParameters.liveValid = valid
        if with_points:
            liveTorqueParameters.points = self.filtered_points.get_points()[:, [0, 2]].tolist()
        return msg

# ------------------------------
# main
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
        cloudlog.warning("Caching torque params")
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
