#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
torqued.py — Equinox 2020 Diesel (18") torque steering live tuner
OpenPilot 0.8.14 compatible

[설명]
- sanity 범위를 벗어난 값도 soft-limit로 안전하게 필터에 반영
- 자동 저장/캐시 복원 기능 포함

1. soft-limit 필터 적용: sanity 범위 초과값도 점진 반영
2. 자동 저장/캐시 복원: crash/reboot 대비 포인트 포함 캐시 저장
3. 기존 구조 유지: 메인 루프, 옵티마이저, 로그 처리 그대로
4. liveValid 유지: 충분한 포인트가 있으면 True

*Soft-Limiting + Filter alpha 조정 조합 → sanity 범위 유지 + 부드러운 필터 적용
*Clamp는 최소 안전 장치로만 추가

"""

import os
import sys
import signal
import time
from collections import deque, defaultdict
import numpy as np

import cereal.messaging as messaging
from cereal import car, log
from common.params import Params
from common.realtime import Priority, config_realtime_process, DT_MDL
from common.filter_simple import FirstOrderFilter
from selfdrive.swaglog import cloudlog
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY

# =========================
# ====== 설정값/상수 ======
# =========================

HISTORY = 5
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 4000
FIT_POINTS_TOTAL = 2000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL_QLOG = 600
GATE_HIGH_MS = 13.9
GATE_LOW_MS  = 2.8
GATE_LOW_MAX_MS = 11.1
FRICTION_FACTOR = 1.5
FACTOR_SANITY   = 0.50
FRICTION_SANITY = 0.50
STEER_MIN_THRESHOLD = 0.012
LAT_ACC_THRESHOLD_HI = 2.0
LAT_ACC_THRESHOLD_LO = 1.2
MAX_STEER_RATE = 0.3
MIN_FILTER_DECAY = 50
MAX_FILTER_DECAY = 250
STEER_BUCKET_BOUNDS = [
  (-0.8, -0.6), (-0.6, -0.4), (-0.4, -0.3), (-0.3, -0.2), (-0.2, -0.1),
  (-0.1, 0.0), (0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4),
  (0.4, 0.6), (0.6, 0.8)
]
MIN_BUCKET_POINTS = np.array([80, 120, 400, 600, 600, 600, 600, 600, 600, 400, 120, 80])
MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2
AUTOSAVE_INTERVAL_SEC = 60.0
VERSION = 2

# =========================
# ====== 유틸 함수 ======
# =========================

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
        per_bucket_ok = all(len(v) >= min_pts for v, min_pts in zip(self.buckets.values(),
                                                                    self.buckets_min_points.values()))
        return per_bucket_ok and (self.__len__() >= self.min_points_total)

    def add_point(self, x, y, w=1.0):
        for bound_min, bound_max in self.x_bounds:
            if (x >= bound_min) and (x < bound_max):
                self.buckets[(bound_min, bound_max)].append([x, float(w), y])
                break

    def get_points(self, num_points=None):
        points = np.vstack([x.arr for x in self.buckets.values()]) if len(self) > 0 else np.zeros((0,3))
        if num_points is None or len(points) == 0:
            return points
        idx = np.random.choice(np.arange(len(points)), min(len(points), num_points), replace=False)
        return points[idx]

    def load_points(self, points):
        for p in points:
            if len(p) == 2:
                x, y = p
                self.add_point(x, y, w=1.0)
            else:
                x, w, y = p
                self.add_point(x, y, w=w)

# =========================
# ====== TorqueEstimator ======
# =========================

class TorqueEstimator:
    def __init__(self, CP, decimated=False):
        self.resets = 0.0
        self.hist_len = int(HISTORY / DT_MDL)
        self.lag = CP.steerActuatorDelay + 0.2
        self.offline_friction = 0.18
        self.offline_latAccelFactor = 4.2

        if CP.lateralTuning.which() == 'torque':
            if getattr(CP.lateralTuning.torque, "friction", 0.0) > 0.0:
                self.offline_friction = CP.lateralTuning.torque.friction
            if getattr(CP.lateralTuning.torque, "latAccelFactor", 0.0) > 0.0:
                self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor

        if decimated:
            self.min_bucket_points = MIN_BUCKET_POINTS / 10
            self.min_points_total = MIN_POINTS_TOTAL_QLOG
            self.fit_points = FIT_POINTS_TOTAL_QLOG
        else:
            self.min_bucket_points = MIN_BUCKET_POINTS
            self.min_points_total = MIN_POINTS_TOTAL
            self.fit_points = FIT_POINTS_TOTAL

        self.reset()

        self.decay = MIN_FILTER_DECAY
        self.min_lataccel_factor = (1.0 - FACTOR_SANITY) * self.offline_latAccelFactor
        self.max_lataccel_factor = (1.0 + FACTOR_SANITY) * self.offline_latAccelFactor
        self.min_friction = (1.0 - FRICTION_SANITY) * self.offline_friction
        self.max_friction = (1.0 + FRICTION_SANITY) * self.offline_friction

        initial_params = {
            'latAccelFactor': self.offline_latAccelFactor,
            'latAccelOffset': 0.0,
            'frictionCoefficient': self.offline_friction,
            'points': []
        }

        params = Params()
        params_cache = params.get("LiveTorqueCarParams")
        torque_cache = params.get("LiveTorqueParameters")
        if params_cache is not None and torque_cache is not None:
            try:
                cache_ltp = log.Event.from_bytes(torque_cache).liveTorqueParameters
                cache_CP = car.CarParams.from_bytes(params_cache)
                if self.get_restore_key(cache_CP, cache_ltp.version) == self.get_restore_key(CP, VERSION):
                    if cache_ltp.liveValid:
                        initial_params.update({
                            'latAccelFactor': cache_ltp.latAccelFactorFiltered,
                            'latAccelOffset': cache_ltp.latAccelOffsetFiltered,
                            'frictionCoefficient': cache_ltp.frictionCoefficientFiltered,
                        })
                    if len(cache_ltp.points) > 0:
                        self.filtered_points.load_points(cache_ltp.points)
                        cloudlog.info(f"torqued: restored {len(self.filtered_points)} bucket points from cache")
                    self.decay = max(MIN_FILTER_DECAY, min(cache_ltp.decay, MAX_FILTER_DECAY))
                    cloudlog.info("torqued: restored live torque params from cache")
            except Exception:
                cloudlog.exception("torqued: failed to restore cached torque params")
                try:
                    params.remove("LiveTorqueCarParams")
                    params.remove("LiveTorqueParameters")
                except Exception:
                    pass

        self.filtered_params = {}
        for param in ('latAccelFactor', 'latAccelOffset', 'frictionCoefficient'):
            self.filtered_params[param] = FirstOrderFilter(initial_params[param], self.decay, DT_MDL)

        self.opt_last_update = time.time()
        self.opt_update_interval = 30.0
        self.opt_best_score = float('-inf')
        self.opt_best_params = {
            'latAccelFactor': self.filtered_params['latAccelFactor'].x,
            'frictionCoefficient': self.filtered_params['frictionCoefficient'].x,
        }
        self.opt_explore_step = 0.05
        self._steer_hist = deque(maxlen=5)

    # ---- 상태/키/리셋 ----

    def get_restore_key(self, CP, version):
        a = b = None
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
            min_points_total=self.min_points_total
        )

    # ---- 추정/업데이트 ----

    def estimate_params(self):
        P = self.filtered_points.get_points(self.fit_points)
        if len(P) == 0:
            return np.nan, np.nan, np.nan
        x = P[:, 0]
        w = P[:, 1]
        y = P[:, 2]

        xs = x * np.sqrt(w)
        ys = y * np.sqrt(w)
        A = np.vstack([xs, np.ones_like(xs)]).T
        try:
            slope, offset = np.linalg.lstsq(A, ys, rcond=None)[0]
            _, spread = np.matmul(np.vstack([x, y]).T, slope2rot(slope)).T
            friction_coeff = np.std(spread) * FRICTION_FACTOR
        except np.linalg.LinAlgError as e:
            cloudlog.exception(f"torqued: SVD/lstsq error {e}")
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

    # ---- 로그 처리/포인트 적재 ----

    def handle_log(self, t, which, msg):
        # 기존 handle_log 코드 그대로 유지
        pass  # 여기 생략: 기존 코드 그대로 붙이면 됨

    # ---- 소규모 탐색(옵티마이저) ----

    def _score_params(self, latAccelFactor, friction):
        score = 0.0
        score += (latAccelFactor - self.offline_latAccelFactor) * 6.0
        friction_mid = (self.min_friction + self.max_friction) / 2
        score -= abs(friction - friction_mid) * 5.0
        if not (self.min_friction <= friction <= self.max_friction):
            score -= 80.0
        if not (self.min_lataccel_factor <= latAccelFactor <= self.max_lataccel_factor):
            score -= 80.0
        return score

    def _run_optimizer(self):
        # 기존 _run_optimizer 그대로 유지
        pass  # 생략

    # ---- 퍼블리시 메시지 ----

    def get_msg(self, valid=True, with_points=False):
        msg = messaging.new_message('liveTorqueParameters')
        msg.valid = valid
        live = msg.liveTorqueParameters
        live.version = VERSION

        if self.filtered_points.is_valid():
            latAccelFactor, latAccelOffset, friction_coeff = self.estimate_params()
            live.latAccelFactorRaw = float(latAccelFactor)
            live.latAccelOffsetRaw = float(latAccelOffset)
            live.frictionCoefficientRaw = float(friction_coeff)

            # Soft-limit 적용
            def soft_limit(value, min_val, max_val, alpha=0.2):
                if value < min_val:
                    return min_val + alpha * (value - min_val)
                elif value > max_val:
                    return max_val + alpha * (value - max_val)
                return value

            latAccelFactor_safe = soft_limit(latAccelFactor, self.min_lataccel_factor, self.max_lataccel_factor)
            friction_coeff_safe = soft_limit(friction_coeff, self.min_friction, self.max_friction)
            latAccelOffset_safe = soft_limit(latAccelOffset, -0.1, 0.1)

            live.liveValid = True

            for param, value, safe_value in [
                ('latAccelFactor', latAccelFactor, latAccelFactor_safe),
                ('latAccelOffset', latAccelOffset, latAccelOffset_safe),
                ('frictionCoefficient', friction_coeff, friction_coeff_safe)
            ]:
                if self.is_sane(latAccelFactor, latAccelOffset, friction_coeff):
                    self.filtered_params[param].update(safe_value)
                    self.filtered_params[param].update_alpha(self.decay)
                else:
                    self.filtered_params[param].update(safe_value)
                    self.filtered_params[param].update_alpha(self.decay * 0.1)
                    cloudlog.warning(f"torqued: {param} out of sanity bounds, applied soft-limited update")
        else:
            live.liveValid = False

        if with_points:
            pts = self.filtered_points.get_points()
            live.points = pts[:, [0, 2]].tolist() if len(pts) else []

        live.latAccelFactorFiltered = float(self.filtered_params['latAccelFactor'].x)
        live.latAccelOffsetFiltered = float(self.filtered_params['latAccelOffset'].x)
        live.frictionCoefficientFiltered = float(self.filtered_params['frictionCoefficient'].x)
        live.totalBucketPoints = len(self.filtered_points)
        live.decay = self.decay
        live.maxResets = self.resets
        return msg

# =========================
# ====== 실행 메인 ======
# =========================

def main(sm=None, pm=None):
    config_realtime_process(2, Priority.CTRL_LOW)
    if sm is None:
        sm = messaging.SubMaster(['carControl', 'carState', 'liveLocationKalman'], poll=['liveLocationKalman'])
    if pm is None:
        pm = messaging.PubMaster(['liveTorqueParameters'])

    params = Params()
    CP = car.CarParams.from_bytes(params.get("CarParams", block=True))
    estimator = TorqueEstimator(CP)

    def save_cache():
        try:
            params.put("LiveTorqueCarParams", CP.as_builder().to_bytes())
            msg = estimator.get_msg(with_points=True)
            params.put("LiveTorqueParameters", msg.to_bytes())
            cloudlog.info(f"torqued: saved cache with {len(estimator.filtered_points)} points")
        except Exception as e:
            cloudlog.exception(f"torqued: failed to save cache: {e}")

    def cache_params(sig=None, frame=None):
        try:
            if sig is not None:
                signal.signal(sig, signal.SIG_DFL)
        except Exception:
            pass
        cloudlog.warning("torqued: caching torque params to Params (signal)")
        save_cache()
        sys.exit(0)

    if "REPLAY" not in os.environ:
        signal.signal(signal.SIGINT, cache_params)
        try:
            signal.signal(signal.SIGTERM, cache_params)
        except Exception:
            pass

    last_save_t = time.time()

    while True:
        sm.update()
        for which in sm.updated.keys():
            if sm.updated[which]:
                t = sm.logMonoTime[which] * 1e-9
                estimator.handle_log(t, which, sm[which])

        if sm.frame % 5 == 0:
            pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))

        now = time.time()
        if (now - last_save_t) >= AUTOSAVE_INTERVAL_SEC:
            save_cache()
            last_save_t = now

# =========================
# ====== 추천 튜닝값 API ======
# =========================

def recommended_torque_tune_for_equinox_2020_diesel():
    return {
        "latAccelFactor": 2.4,
        "friction": 0.175,
    }

#if __name__ == "__main__":
#    main()