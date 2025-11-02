#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
통합 torqued.py (개선본 · 2025-10-27, 로그 기반 튠 통합)
- 버킷 유효성 판단 로직을 더 보수적으로 변경
  (총 포인트 OK AND 버킷별 최소포인트 OK AND 좌/우 방향 데이터 모두 확보 OK)
- 좌/우 조향 데이터 불균형 시 회귀 가중치 재조정으로 편향 완화
- HB(하트비트) 중복 로깅 방지(1Hz 스로틀)
- dict 순서 의존 제거
- 필터 업데이트/예외 보호 강화
- 수집 가드 로직 가독성/안정성 개선
- 도심 친화 수집 완화 및 0축(스티어≈0) 노이즈 억제 추가
- 적응형 decay(변동성 기반) 옵션 추가
- ★ 로그(2025-10-18~19) 기반 latAF/마찰 튠값 기본치 및 sanity 범위 고정

추가 (2025-10-29)
- 실시간 추정 파라미터(latAF_f, latAO_f, fric_f)를 이용한
  1) steering feedforward 프리로드 (steerPreloadFF)
  2) static friction kick (frictionKick)
  3) 방향성 코너 rate boost (cornerRateBoostDir)
  을 liveTorqueParameters에 포함해 lateral 제어가 즉시 쓸 수 있게 함.

추가 (2025-11-02, 와리가리/코너 과민 억제 통합)
- 좌/우 재가중 폭 축소(0.7~1.5)로 과보정 방지
- 코너부스트 게이트 강화(속도/곡률/지속시간)
- 프리로드 클램프 축소(±0.15) + 히스테리시스(0.25s)로 중앙 넘침/잔떨림 억제
- 마찰킥 엣지 1회 + 0.8s 쿨다운 + 강도 제한(≤0.18)
- 힌트 퍼블리시는 liveValid일 때만
"""

import os
import sys
import time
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

# =========================
# 설정 상수 (도심 친화 · 안정성 향상)
# =========================
HISTORY = 5  # secs
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 3200  # was 4000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 1500  # was 2000
FIT_POINTS_TOTAL_QLOG = 600

MIN_VEL = 4.0  # m/s (≈14.4 km/h) was 5.0
FRICTION_FACTOR = 1.35  # 마찰 과대 추정 완화 스케일

# how fast the live torque params filter is allowed to adapt
# smaller = faster adaptation (초반에 차 특성 빨리 따라감),
# larger  = 느리게/안정적으로만 바뀜
# (와리가리 억제 위해 응답성 약간 보수화)
MIN_FILTER_DECAY = 90
MAX_FILTER_DECAY = 360

# steering sample acceptance thresholds
# Equinox 디젤은 저속/일상 조향이 약간 무거워서
# 너무 빡센 컷을 두면 학습 포인트가 부족해진다.
# -> 살짝 완화했으나 0축 노이즈는 더 억제
STEER_MIN_THRESHOLD = 0.010  # was 0.006
LAT_ACC_MIN = 0.10  # m/s^2
LAT_ACC_THRESHOLD = 3.5  # m/s^2

# 버킷 경계/최소포인트(좌→우 대칭)
STEER_BUCKET_BOUNDS = [
    (-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1, 0),
    (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)
]
# 좌/우 균형 충분히 확보될 때까지 liveValid 지연 → 초기 안정
MIN_BUCKET_POINTS = np.array([80, 300, 420, 420, 420, 420, 300, 80])

MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2  # secs

# ===== 로그 기반 튠값(2025-10-19) =====
# liveValid=1 구간에서의 로버스트 통계값(중앙값/10,90백분위) — 업로드된 CSV 전체 기준
TUNED_LAT_AF_BASE = 1.27805
TUNED_FRIC_BASE = 0.18902

# tuned bounds for live torque params (derived from prior fleet logs)
# Equinox 2020 디젤:
#  - 앞 하중/타이어 스크럽 때문에 실제로 더 많은 토크를 넣어야 비슷한 yaw/ay가 나오는 경향
#  - 초반 턴인에서 ‘움직이기 시작하는 마찰’이 큰 편
TUNED_LAT_AF_MIN = 1.16
TUNED_LAT_AF_MAX = 1.28
TUNED_FRIC_MIN = 0.182
TUNED_FRIC_MAX = 0.225

VERSION = 5  # bump to invalidate old caches

# === 직선 센터 홀드 힌트 ===
#  - 저곡률(사실상 직선) 구간에서 '직진 유지에 필요했던 평균 토크'를 EMA로 추정
#  - 컨트롤러는 이 값을 반대 부호로 더해주면 중앙 수렴/LDW 억제에 즉효
CENTER_CURV_THR   = 0.0015     # [rad/m] 저곡률 임계 (≈ 사실상 직선)
CENTER_HOLD_ALPHA = 0.05       # EMA 계수 (크면 빠르게 추종)
CENTER_HOLD_GAIN  = 0.85       # EMA 보정 적용 세기 (0~1)
MAX_CENTER_HOLD   = 0.18       # 최대 상쇄 토크 절대값

def slope2rot(slope: float) -> np.ndarray:
    s2 = slope * slope
    inv = 1.0 / np.sqrt(s2 + 1.0)
    sin = np.sqrt(s2) * inv
    cos = inv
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
        self.x_bounds = list(x_bounds)
        self.buckets = {b: NPQueue(maxlen=POINTS_PER_BUCKET, rowsize=3) for b in self.x_bounds}
        self.buckets_min_points = {b: int(mp) for b, mp in zip(self.x_bounds, min_points)}
        self.min_points_total = int(min_points_total)

        # 좌/우 방향 샘플 밸런스 추적
        self.pos_count = 0
        self.neg_count = 0

    def bucket_lengths(self):
        return [len(self.buckets[b]) for b in self.x_bounds]

    def __len__(self):
        return sum(self.bucket_lengths())

    def is_valid(self):
        """
        total_ok AND bucket_ok AND sides_ok
        """
        total_ok = (self.__len__() >= self.min_points_total)
        bucket_ok = all(len(self.buckets[b]) >= self.buckets_min_points[b] for b in self.x_bounds)

        # 좌/우 최소 샘플 수 요구(최소 5, 전체의 1/6 이상)
        min_side_req = max(5, self.min_points_total // 6)
        sides_ok = (self.pos_count >= min_side_req) and (self.neg_count >= min_side_req)

        return bool(total_ok and bucket_ok and sides_ok)

    def show_bucket_status(self):
        lines = []
        for (low, high), cur in zip(self.x_bounds, self.bucket_lengths()):
            tgt = self.buckets_min_points[(low, high)]
            status = "(ok)" if cur >= tgt else "(need)"
            lines.append(f"[{low:.2f}~{high:.2f}] cur:{cur} / tgt:{tgt} {status}")
        return "\n".join(lines)

    def add_point(self, x, y):
        for bound_min, bound_max in self.x_bounds:
            if bound_min <= x < bound_max:
                self.buckets[(bound_min, bound_max)].append([x, 1.0, y])
                if x >= 0.0:
                    self.pos_count += 1
                else:
                    self.neg_count += 1
                break

    def get_points(self, num_points=None):
        if self.__len__() == 0:
            return np.empty((0, 3))
        points = np.vstack([self.buckets[b].arr for b in self.x_bounds if len(self.buckets[b]) > 0])
        if num_points is None or len(points) <= num_points:
            return points
        idx = np.random.choice(np.arange(len(points)), num_points, replace=False)
        return points[idx]

    def load_points(self, points):
        for x, y in points:
            self.add_point(x, y)


class TorqueEstimator:
    def __init__(self, CP, decimated=False):
        self.hist_len = int(HISTORY / DT_MDL)
        self.lag = CP.steerActuatorDelay + .2

        if decimated:
            self.min_bucket_points = (MIN_BUCKET_POINTS / 10).astype(int)
            self.min_points_total = MIN_POINTS_TOTAL_QLOG
            self.fit_points = FIT_POINTS_TOTAL_QLOG
        else:
            self.min_bucket_points = MIN_BUCKET_POINTS
            self.min_points_total = MIN_POINTS_TOTAL
            self.fit_points = FIT_POINTS_TOTAL

        self.offline_friction = 0.0
        self.offline_latAccelFactor = 0.0
        self.resets = 0.0
        self._sat_active = False;

        if CP.lateralTuning.which() == 'torque':
            self.offline_friction = float(TUNED_FRIC_BASE)
            self.offline_latAccelFactor = float(TUNED_LAT_AF_BASE)

        self._init_logger()
        self._last_hb_ts = 0  # HB 스로틀링

        self.reset()

        initial_params = {
            'latAccelFactor': self.offline_latAccelFactor,
            'latAccelOffset': 0.0,
            'frictionCoefficient': self.offline_friction,
            'points': []
        }
        self.decay = MIN_FILTER_DECAY

        # sanity 범위
        self.min_lataccel_factor = float(TUNED_LAT_AF_MIN)
        self.max_lataccel_factor = float(TUNED_LAT_AF_MAX)
        self.min_friction = float(TUNED_FRIC_MIN)
        self.max_friction = float(TUNED_FRIC_MAX)

        # try to restore cached params
        try:
            params = Params()
            params_cache = params.get("LiveTorqueCarParams")
            torque_cache = params.get("LiveTorqueParameters")
            if params_cache is not None and torque_cache is not None:
                cache_ltp = log.Event.from_bytes(torque_cache).liveTorqueParameters
                cache_CP = car.CarParams.from_bytes(params_cache)
                if self.get_restore_key(cache_CP, cache_ltp.version) == self.get_restore_key(CP, VERSION):
                    if cache_ltp.liveValid:
                        initial_params.update({
                            'latAccelFactor': float(cache_ltp.latAccelFactorFiltered),
                            'latAccelOffset': float(cache_ltp.latAccelOffsetFiltered),
                            'frictionCoefficient': float(cache_ltp.frictionCoefficientFiltered),
                        })
                    else:
                        initial_params.update({
                            'latAccelFactor': float(TUNED_LAT_AF_BASE),
                            'latAccelOffset': 0.0,
                            'frictionCoefficient': float(TUNED_FRIC_BASE),
                        })
                    if hasattr(cache_ltp, 'points') and len(cache_ltp.points) > 0:
                        initial_params['points'] = cache_ltp.points
                        self.filtered_points.load_points(initial_params['points'])
                    self.decay = float(getattr(cache_ltp, 'decay', MIN_FILTER_DECAY))
                    cloudlog.info("[LTP] restored torque params from cache")
        except Exception:
            cloudlog.exception("failed to restore cached torque params")
            try:
                params = Params()
                params.remove("LiveTorqueCarParams")
                params.remove("LiveTorqueParameters")
            except Exception:
                pass

        # 3개 필터 생성
        self.filtered_params = {
            'latAccelFactor': FirstOrderFilter(initial_params['latAccelFactor'], self.decay, DT_MDL),
            'latAccelOffset': FirstOrderFilter(initial_params['latAccelOffset'], self.decay, DT_MDL),
            'frictionCoefficient': FirstOrderFilter(initial_params['frictionCoefficient'], self.decay, DT_MDL),
        }

        self.bucket_str = ""
        # 변동성 기반 적응형 decay용 히스토리
        self._lataf_hist = deque(maxlen=300)
        self._fric_hist = deque(maxlen=300)

        # === 조향 반응성 향상용 상태 ===
        self._preview_hist_yaw = deque(maxlen=20)    # 최근 yaw_rate [rad/s]
        self._preview_hist_steer = deque(maxlen=20)  # 최근 steer torque cmd 추세
        self._corner_boost_active = False
        self._corner_boost_dir = 0.0  # +1.0 우, -1.0 좌, 0.0 없음

        # lateral 제어기가 쓸 힌트 값
        self._steer_preload_cmd = 0.0
        self._steer_fric_kick = 0.0
        self._corner_rate_boost = 0.0

        # 과민 억제/히스테리시스 상태
        self._last_fric_kick_ts = 0.0
        self._last_preload_dir = 0.0
        self._preload_hysteresis_on = False
        self._preload_enter_ts = 0.0

        # 직선 센터 홀드 EMA & 퍼블리시용 힌트
        self._center_hold_ema = 0.0
        self._center_hold_hint = 0.0

    def _init_logger(self):
        self._log_dir = os.environ.get('LTP_LOG_DIR', '/data/openpilot/ltp_logs')
        self._log_cols = [
            't', 'topic', 'vEgo', 'steer', 'yaw_rate', 'roll', 'lateral_acc',
            'active_all', 'override_any', 'added', 'points_total',
            'latAF_f', 'latAO_f', 'fric_f', 'center_hold', 'liveValid'
        ]
        self._log_fh = None
        try:
            os.makedirs(self._log_dir, exist_ok=True)
            ts = time.strftime('%Y%m%d_%H%M%S', time.localtime())
            self._log_path = os.path.join(self._log_dir, f'ltp_{ts}.csv')
            self._log_fh = open(self._log_path, 'w', buffering=1)
            self._log_fh.write(','.join(self._log_cols) + '\n')
            self._log_fh.flush()
            cloudlog.info(f"[LTP] CSV logging → {self._log_path}")
        except Exception as e:
            cloudlog.exception(f'LTP log init failed: {e}')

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

    def _directional_reweight(self, X, W):
        """
        좌/우(조향 부호) 데이터 밸런스 가중치 보정.
        과보정 방지를 위해 재가중 폭을 0.7~1.5로 축소.
        """
        try:
            steer_sign = np.sign(X)
            n_pos = max(1, int(np.sum(steer_sign >= 0)))
            n_neg = max(1, int(np.sum(steer_sign < 0)))
            n_tot = max(1, int(len(X)))

            w_pos = n_tot / (2.0 * n_pos)
            w_neg = n_tot / (2.0 * n_neg)

            balance = np.where(steer_sign >= 0, w_pos, w_neg).astype(float)
            W_bal = W * balance
            W_bal = np.clip(W_bal, 0.7, 1.5)
            return W_bal
        except Exception:
            return W

    def estimate_params(self):
        """
        TLS(SVD) 기반 추정(좌우 가중 보정), 샘플 부족/특이행렬 시 OLS 폴백.
        반환: (latAccelFactor=slope, latAccelOffset=offset, frictionCoefficient)
        """
        points = self.filtered_points.get_points(self.fit_points)
        if points is None or len(points) < 3:
            return (np.nan, np.nan, np.nan)

        try:
            m, n = points.shape  # (N,3) with [steer, weight, lat_acc]
            X = points[:, 0]  # steer
            W = points[:, 1]  # weight (기본 1.0)
            Y = points[:, 2]  # lateral accel

            # 좌/우 밸런스 가중치로 보정
            Wb = self._directional_reweight(X, W)

            # TLS 시도
            use_tls = m >= 3
            if use_tls:
                sqrtw = np.sqrt(np.clip(Wb, 1e-6, None))
                pts_w = np.column_stack([X * sqrtw, sqrtw, Y * sqrtw])

                U, S, Vh = np.linalg.svd(pts_w, full_matrices=False)
                if Vh.shape[0] >= 3:
                    denom = Vh.T[2, 2]
                    if abs(denom) > 1e-9:
                        slope, offset = -Vh.T[0:2, 2] / denom

                        # TLS 잔차 기반 마찰 추정
                        _, spread = np.matmul(
                            np.column_stack([X, Y]),
                            slope2rot(slope)
                        ).T
                        friction_coeff = np.std(spread) * FRICTION_FACTOR

                        return float(slope), float(offset), float(friction_coeff)

            # TLS 실패 → 가중 OLS
            A = np.vstack([X, np.ones_like(X)]).T

            if np.any(np.isfinite(Wb)) and not np.allclose(Wb, 1.0):
                sqrtw = np.sqrt(np.clip(Wb, 1e-6, None))
                Aw = A * sqrtw[:, None]
                Yw = Y * sqrtw
                slope, offset = np.linalg.lstsq(Aw, Yw, rcond=None)[0]
            else:
                slope, offset = np.linalg.lstsq(A, Y, rcond=None)[0]

            denom = np.sqrt(slope * slope + 1.0)
            spread = (slope * X - Y + offset) / max(denom, 1e-6)
            friction_coeff = np.std(spread) * FRICTION_FACTOR

        except Exception as e:
            cloudlog.exception(f"Error computing live torque params (safe): {e}")
            slope = offset = friction_coeff = np.nan

        return float(slope), float(offset), float(friction_coeff)

    def _adaptive_decay_step(self):
        """변동성(latAF/마찰) 기반으로 decay를 완만히 조정"""
        try:
            def _std(x):
                arr = np.array(x, dtype=float)
                if arr.size < 30: return 0.0
                return float(np.nanstd(arr))

            vol = max(_std(self._lataf_hist), _std(self._fric_hist))
            # 안정(vol<0.02) → 느림(큰 decay), 불안정(vol>0.06) → 빠름(작은 decay)
            target = np.clip(np.interp(vol, [0.02, 0.06], [220, 80]), 80, 320)
            self.decay = float(np.clip(0.9 * self.decay + 0.1 * target, MIN_FILTER_DECAY, MAX_FILTER_DECAY))
        except Exception:
            pass

    def update_params(self, params):
        # 서서히 decay 상향(응답성 → 안정성) + 적응형 보정
        self.decay = float(min(self.decay + DT_MDL, MAX_FILTER_DECAY))
        for param, value in params.items():
            if param in self.filtered_params and value is not None and not np.isnan(value):
                try:
                    self.filtered_params[param].update(float(value))
                    try:
                        self.filtered_params[param].update_alpha(self.decay)
                    except Exception:
                        if hasattr(self.filtered_params[param], "k"):
                            self.filtered_params[param].k = self.decay
                            # alpha도 동기화
                            if hasattr(self.filtered_params[param], "dt") and hasattr(self.filtered_params[param], "alpha"):
                                dt_now = getattr(self.filtered_params[param], "dt")
                                if dt_now and dt_now > 0.0:
                                    self.filtered_params[param].alpha = dt_now / max(self.decay, 1e-3)
                except Exception:
                    pass
        # decay를 변동성에 맞춰 소폭 재조정
        self._adaptive_decay_step()

    def is_sane(self, latAccelFactor, latAccelOffset, friction):
        if any([val is None or np.isnan(val) for val in [latAccelFactor, latAccelOffset, friction]]):
            return False
        return (self.max_friction >= friction >= self.min_friction) and \
               (self.max_lataccel_factor >= latAccelFactor >= self.min_lataccel_factor)

    # ===== CSV =====
    def _log_row(self, row: dict):
        fh = getattr(self, "_log_fh", None)
        if not fh:
            return
        try:
            vals = [row.get(k, "") for k in self._log_cols]
            fh.write(",".join(str(v) for v in vals) + "\n")
        except Exception as e:
            try:
                cloudlog.exception(f"LTP log write failed: {e}")
            except Exception:
                print("LTP log write failed:", e)

    # ===== 입력 처리 =====
    def handle_log(self, t, which, msg):
        if which == "carControl":
            self.raw_points["carControl_t"].append(t + self.lag)
            self.raw_points["steer_torque"].append(-msg.actuatorsOutput.steer)
            self.raw_points["lkas_enable"].append(bool(msg.latActive))

        elif which == "carState":
            self.raw_points["carState_t"].append(t + self.lag)
            self.raw_points["vego"].append(msg.vEgo)
            self.raw_points["steer_override"].append(msg.steeringPressed)

        elif which == "liveLocationKalman":
            # 데이터가 충분할 때만 계산
            if len(self.raw_points['steer_torque']) == self.hist_len:
                yaw_rate = msg.angularVelocityCalibrated.value[2]
                # orientationNED: [pitch, roll, yaw] 이므로 roll = [1]
                roll = msg.orientationNED.value[1]  # FIX: was [0], pitch였음
                lkas_en = bool(self.raw_points["lkas_enable"][-1]) if len(self.raw_points.get("lkas_enable", [])) else False

                # 최근 MIN_ENGAGE_BUFFER 구간 인터폴레이션
                t_grid = np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL)
                steer_override = np.interp(t_grid, self.raw_points['carState_t'], self.raw_points['steer_override']).astype(bool)
                vego = float(np.interp(t, self.raw_points['carState_t'], self.raw_points['vego']))
                steer = float(np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque']))
                lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)
                curvature = abs(yaw_rate) / max(vego, 1e-3)

                # ===== 0축 노이즈 억제(소조향) =====
                added_flag = 0
                if abs(steer) < 0.02:
                    model_latacc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)
                    if abs(lateral_acc - model_latacc) > 0.25:
                        pass
                    else:
                        if (not bool(np.any(steer_override))) and (vego > MIN_VEL) and \
                           (abs(steer) > STEER_MIN_THRESHOLD) and \
                           (LAT_ACC_MIN <= abs(lateral_acc) <= LAT_ACC_THRESHOLD):
                            self.filtered_points.add_point(steer, lateral_acc)
                            added_flag = 1
                else:
                    # 일반 수집 가드
                    if (not bool(np.any(steer_override))) and (vego > MIN_VEL) and \
                       (abs(steer) > STEER_MIN_THRESHOLD) and \
                       (LAT_ACC_MIN <= abs(lateral_acc) <= LAT_ACC_THRESHOLD):
                        self.filtered_points.add_point(steer, lateral_acc)
                        added_flag = 1

                # 파라미터 추정/필터 갱신
                latAF, latAO, fric = self.estimate_params()

                # ---- clip to safe tuned bounds before feeding filter ----
                if not np.isnan(latAF):
                    latAF_clipped = float(np.clip(latAF, self.min_lataccel_factor, self.max_lataccel_factor))
                else:
                    latAF_clipped = latAF

                if not np.isnan(fric):
                    fric_clipped = float(np.clip(fric, self.min_friction, self.max_friction))
                else:
                    fric_clipped = fric

                # 학습 유효성
                live_valid = self.filtered_points.is_valid()
                if not np.isnan(latAF):
                    self.update_params({
                        'latAccelFactor': latAF_clipped,
                        'latAccelOffset': latAO,
                        'frictionCoefficient': fric_clipped
                    })

                    # 적응형 decay용 히스토리 축적
                    self._lataf_hist.append(self.filtered_params['latAccelFactor'].x)
                    self._fric_hist.append(self.filtered_params['frictionCoefficient'].x)

                self.bucket_str = self.filtered_points.show_bucket_status()

                # === 조향 반응성 향상 로직 (feedforward / frictionKick / cornerRateBoostDir) ===
                # 히스토리 누적해서 "같은 방향 코너 계속 진입 중"인지 감지
                self._preview_hist_yaw.append(yaw_rate)
                self._preview_hist_steer.append(steer)

                def _same_sign(seq, thresh=0.0):
                    """
                    seq 안 값들 중 절댓값이 thresh 이상인 샘플만 모아서,
                    전부 부호가 같으면 +1/-1, 아니면 0.
                    """
                    vals = [v for v in seq if abs(v) > thresh]
                    if len(vals) < 5:
                        return 0.0
                    s = np.sign(vals)
                    if np.all(s > 0):
                        return +1.0
                    if np.all(s < 0):
                        return -1.0
                    return 0.0

                # 코너부스트 오검 줄이기: 스레시홀드·속도·곡률·지속시간 게이트
                yaw_dir = _same_sign(self._preview_hist_yaw,  thresh=0.06)  # yaw_rate 안정 방향
                steer_dir = _same_sign(self._preview_hist_steer, thresh=0.03)  # 조향 안정 방향
                corner_allowed_speed = (vego > 8.0) and (vego < 25.0)  # ≈30~90 km/h
                curvature = abs(yaw_rate) / max(vego, 1e-3)
                sustained = (len(self._preview_hist_yaw) >= 12)  # ~0.6s 이상 유지

                if corner_allowed_speed and sustained and (yaw_dir == steer_dir) and (yaw_dir != 0.0) and live_valid:
                    self._corner_boost_active = (curvature > 0.005)   # 완만한 코너 이상만
                    self._corner_boost_dir = yaw_dir if self._corner_boost_active else 0.0
                else:
                    self._corner_boost_active = False
                    self._corner_boost_dir = 0.0

                # feedforward 조향 프리로드: 속도·곡률 동시 스케일로 과민 억제
                latAF_f_now = self.filtered_params['latAccelFactor'].x
                latAO_f_now = self.filtered_params['latAccelOffset'].x
                fric_f_now = self.filtered_params['frictionCoefficient'].x

                EXTRA_LAT_A_MAX = 0.28
                speed_mps = vego
                speed_scale = np.clip(1.0 - (speed_mps / 22.0), 0.0, 1.0)
                curv_scale  = np.clip((abs(yaw_rate) / max(speed_mps, 1e-3)) / 0.01, 0.0, 1.0)
                a_lat_des = lateral_acc + EXTRA_LAT_A_MAX * min(speed_scale, curv_scale)

                steer_ff = 0.0
                if abs(latAF_f_now) > 1e-3:
                    steer_ff = (a_lat_des - latAO_f_now) / latAF_f_now

                # --- 조향 포화 감지: carControl 토크 명령이 ceiling 근처면 플래그 ---
                steer_sat = bool(abs(steer) >= 0.95)
                now_t = time.time()
                if steer_sat and not self._sat_active:
                    self._sat_active = True
                    self._sat_t0 = now_t
                elif (not steer_sat) and self._sat_active and (now_t - self._sat_t0) > 0.5:
                    self._sat_active = False

                # 프리로드 클램프: 속도·곡률·포화상태 기반 가변 (기본 ±0.18, 포화 시 최대 ±0.22)
                base_ff_clamp = 0.18
                curvature = abs(yaw_rate) / max(speed_mps, 1e-3)
                if self._sat_active and (curvature > 0.006):
                    base_ff_clamp = 0.22
                steer_ff = float(np.clip(steer_ff, -base_ff_clamp, base_ff_clamp))

                preload_dir = np.sign(steer_ff)

                if preload_dir != 0.0 and preload_dir == self._last_preload_dir:
                    if not self._preload_hysteresis_on:
                        self._preload_hysteresis_on = True
                        self._preload_enter_ts = now_t
                else:
                    self._preload_hysteresis_on = False
                    self._preload_enter_ts = now_t
                # 코너 조건에서는 히스테리시스 짧게(0.15s) → 초입 반응 빠르게
                preload_hys = 0.25
                if curvature > 0.006 and speed_mps > 10.0:
                    preload_hys = 0.15
                if (now_t - self._preload_enter_ts) < preload_hys:
                    steer_ff = 0.0
                self._last_preload_dir = preload_dir

                # frictionKick: 엣지 1회 + 0.8s 쿨다운 + 강도 제한
                fric_kick = 0.0
                edge = (len(self._preview_hist_steer) >= 2 and
                        np.sign(self._preview_hist_steer[-1]) != np.sign(self._preview_hist_steer[-2]) and
                        abs(self._preview_hist_steer[-1]) > 0.02)
                if edge and (now_t - self._last_fric_kick_ts) > 0.7:
                    fric_kick = float(min(max(fric_f_now * 0.9, 0.0), 0.18))
                    self._last_fric_kick_ts = now_t

                # cornerRateBoostDir: 포화·지속 코너에서 가변 강화 (최대 ±0.50)
                corner_boost_gain = 0.35
                if self._corner_boost_active and (curvature > 0.006):
                    corner_boost_gain = 0.42
                if self._sat_active and self._corner_boost_active:
                    corner_boost_gain = 0.50
                corner_rate_boost = float(corner_boost_gain * self._corner_boost_dir) if self._corner_boost_active else 0.0

                # 저장 → get_msg()에서 퍼블리시
                self._steer_preload_cmd = steer_ff
                self._steer_fric_kick = fric_kick
                self._corner_rate_boost = corner_rate_boost

                # === 직선 센터 홀드 EMA ===
                # 조건: 저곡률 & 소가속(거의 직진), LKAS 활성 & 수동오버라이드 없음
                if (curvature < CENTER_CURV_THR) and (abs(lateral_acc) < 0.05) and lkas_en and (
                not bool(np.any(steer_override))):
                    # 현재 '직진 유지' 위해 쓰인 토크 명령(steer)을 EMA로 추정
                    self._center_hold_ema = (
                                                        1.0 - CENTER_HOLD_ALPHA) * self._center_hold_ema + CENTER_HOLD_ALPHA * steer
                # 컨트롤러에 전달할 상쇄 힌트(반대 부호로 적용)
                center_hold = -CENTER_HOLD_GAIN * self._center_hold_ema
                self._center_hold_hint = float(np.clip(center_hold, -MAX_CENTER_HOLD, MAX_CENTER_HOLD))

                # 항상 로깅 1줄
                self._log_row({
                    't': time.time(), 'topic': 'LLK', 'vEgo': abs(vego * 3.6), 'steer': steer,
                    'yaw_rate': yaw_rate, 'roll': roll, 'lateral_acc': lateral_acc,
                    'active_all': int(lkas_en),
                    'override_any': int(np.any(steer_override)), 'added': added_flag,
                    'points_total': len(self.filtered_points),
                    'latAF_f': self.filtered_params['latAccelFactor'].x,
                    'latAO_f': self.filtered_params['latAccelOffset'].x,
                    'fric_f': self.filtered_params['frictionCoefficient'].x,
                    'center_hold': self._center_hold_hint,
                    'liveValid': int(live_valid),
                })

            # HB(1Hz) 스로틀
            now_sec = int(time.time())
            if now_sec != getattr(self, "_last_hb_ts", 0) and getattr(self, "_log_fh", None):
                self._last_hb_ts = now_sec
                self._log_row({
                    't': time.time(), 'topic': 'HB', 'vEgo': '', 'steer': '',
                    'yaw_rate': '', 'roll': '', 'lateral_acc': '',
                    'active_all': '', 'override_any': '', 'added': '',
                    'points_total': len(self.filtered_points),
                    'latAF_f': self.filtered_params['latAccelFactor'].x,
                    'latAO_f': self.filtered_params['latAccelOffset'].x,
                    'fric_f': self.filtered_params['frictionCoefficient'].x,
                    'liveValid': '',
                })

    # ===== 메시지 작성 =====
    def get_msg(self, valid=True, with_points=False):
        msg = messaging.new_message('liveTorqueParameters')
        msg.valid = valid
        ltp = msg.liveTorqueParameters
        ltp.version = VERSION

        if self.filtered_points.is_valid():
            latAF, latAO, fric = self.estimate_params()
            ltp.latAccelFactorRaw = float(latAF)
            ltp.latAccelOffsetRaw = float(latAO)
            ltp.frictionCoefficientRaw = float(fric)

            # clip again for publishing/update safety
            latAF_pub = float(np.clip(latAF, self.min_lataccel_factor, self.max_lataccel_factor)) if not np.isnan(latAF) else latAF
            fric_pub  = float(np.clip(fric,  self.min_friction,         self.max_friction))         if not np.isnan(fric)  else fric

            if self.is_sane(latAF, latAO, fric) or len(self.filtered_points) >= self.min_points_total:
                ltp.liveValid = True
                self.update_params({
                    'latAccelFactor': latAF_pub,
                    'latAccelOffset': latAO,
                    'frictionCoefficient': fric_pub
                })
                self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
            else:
                cloudlog.exception("Live torque parameters are outside acceptable bounds.")
                ltp.liveValid = False
                self.invalid_values_tracker += 1.0
                if self.invalid_values_tracker > MAX_INVALID_THRESHOLD and len(self.filtered_points) < self.min_points_total:
                    self.reset()
        else:
            ltp.liveValid = False

        if with_points:
            pts = self.filtered_points.get_points()
            if pts is not None and len(pts) > 0:
                ltp.points = pts[:, [0, 2]].tolist()

        # 항상 퍼블리시되는 필터 후 값들
        ltp.latAccelFactorFiltered = float(self.filtered_params['latAccelFactor'].x)
        ltp.latAccelOffsetFiltered = float(self.filtered_params['latAccelOffset'].x)
        ltp.frictionCoefficientFiltered = float(self.filtered_params['frictionCoefficient'].x)
        ltp.totalBucketPoints = len(self.filtered_points)
        ltp.bucketPoints = self.filtered_points.show_bucket_status()
        ltp.decay = float(self.decay)
        ltp.maxResets = float(self.resets)

        # === 새로 추가한 조향 반응성 힌트들 ===
        try:
            # 라이브 유효일 때만 활성화
            if self.filtered_points.is_valid():
                ltp.steerPreloadFF = float(self._steer_preload_cmd)
                ltp.frictionKick = float(self._steer_fric_kick)
                ltp.cornerRateBoostDir = float(self._corner_rate_boost)
                # 직선 센터 홀드 힌트도 함께 퍼블리시 (컨트롤러에서 반영 권장)
                ltp.centerHoldTorque = float(self._center_hold_hint)
            else:
                ltp.steerPreloadFF = 0.0
                ltp.frictionKick = 0.0
                ltp.cornerRateBoostDir = 0.0
                ltp.centerHoldTorque = 0.0
        except Exception:
            ltp.steerPreloadFF = 0.0
            ltp.frictionKick = 0.0
            ltp.cornerRateBoostDir = 0.0
            ltp.centerHoldTorque = 0.0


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
        try:
            signal.signal(signal.SIGINT, cache_params)
        except Exception:
            pass

    while True:
        sm.update()
        for which in sm.updated.keys():
            if sm.updated[which]:
                t = sm.logMonoTime[which] * 1e-9
                estimator.handle_log(t, which, sm[which])

        # 4Hz 전송 (SubMaster frame 기준)
        if sm.frame % 5 == 0:
            pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))


if __name__ == "__main__":
    main()
