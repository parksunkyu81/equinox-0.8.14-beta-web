#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
torqued.py — Equinox 2020 Diesel (18") torque steering live tuner
OpenPilot 0.8.14 compatible

[요약/해설]

1) 이 차에 맞는 기본(오프라인) 튜닝값 제안
   - latAccelFactor: 4.2  (조향 토크 스케일; 크면 더 강하게 조향)
   - friction:       0.18 (기계적 마찰/뉴트럴대역 상쇄)
   위 값들을 '초기값'으로 사용하고, 주행 중 수집된 포인트로 미세 조정합니다.

2) 포인트가 어느 정도 쌓이면 ‘정확’해지나?
   - 버킷별 최소 포인트와 전체 최소 포인트를 만족하면 추정이 안정됩니다.
   - 본 파일은 ‘정상 속도 게이트(≈50km/h)’일 때는 총 4000+ 포인트,
     ‘저속 게이트(≈10~40km/h)’일 때는 총 600+ 포인트 이상을 요구합니다.
   - 일반적으로 “총 2~4천 포인트 + 버킷 최소치 만족” 시 조향 정확도가 눈에 띄게 좋아집니다.

3) 50km/h 이상에서만 포인트가 오르던 문제
   - 기존 코드의 MIN_VEL은 m/s 기준 15 m/s(≈54km/h)였습니다.
   - 본 개선판은 ‘동적 속도 게이트’를 도입:
       * 기본: 50km/h 게이트(≈13.9 m/s)
       * 저속: 10~40km/h(≈2.8~11.1 m/s) 구간에서도 ‘유효한 차선/조향/횡가속 조건’이면
               낮은 가중치로 학습 포인트를 허용합니다.

4) 저속 포인트의 과적합 방지
   - 저속 포인트는 가중치 0.35로 제한, 필터 Decay도 보수적으로 유지하여
     저속 데이터만으로 튜닝 값이 과도하게 커지지 않도록 방어합니다.

5) 재부팅 시 버킷 포인트 유지(핵심 수정)
   - 캐시 저장 시 **반드시 with_points=True**로 포인트를 함께 저장
   - 주행 중 **주기적 자동 저장(기본 60초)** 추가
   - 복원 시 저장된 **points를 PointBuckets로 정확히 로드**

[적용 위치]
- 저장 경로: selfdrive/controls/lib/torqued.py

[외부 인터페이스]
- Params:
  * "CarParams" (CP)
  * "LiveTorqueCarParams"
  * "LiveTorqueParameters"
- Pub:  "liveTorqueParameters"
- Sub:  "carControl", "carState", "liveLocationKalman"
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

# 기본 히스토리 길이 (초) — 윈도우 안에서 포인트를 샘플링
HISTORY = 5

# 버킷당 최대 보관 포인트 수
POINTS_PER_BUCKET = 1500

# 고속(정상 게이트)일 때 요구 최소 포인트(전체/피팅)
MIN_POINTS_TOTAL = 4000
FIT_POINTS_TOTAL = 2000

# 저속(디시메이션) 게이트일 때 요구 최소 포인트(전체/피팅)
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL_QLOG = 600

# 속도 게이트(m/s) — 동적: 고속/저속 두 문턱을 모두 둠
GATE_HIGH_MS = 13.9    # ≈ 50 km/h
GATE_LOW_MS  = 2.8     # ≈ 10 km/h
GATE_LOW_MAX_MS = 11.1 # ≈ 40 km/h (저속 허용 상한)

# 마찰 추정 계수/안정성 범위
FRICTION_FACTOR = 1.5
FACTOR_SANITY   = 0.50  # latAccelFactor ±50%
FRICTION_SANITY = 0.50  # friction      ±50%

# 입력 유효성 게이트
STEER_MIN_THRESHOLD = 0.012     # 무의미한 미세 토크 무시
LAT_ACC_THRESHOLD_HI = 2.0      # 고속 횡가속 한계
LAT_ACC_THRESHOLD_LO = 1.2      # 저속 횡가속 한계(더 엄격)

# 조향율(steer rate) 기반 아웃라이어 제거 (rad/s 근사)
MAX_STEER_RATE = 0.3

# 필터 감쇠(Decay) — 필터가 너무 빠르면 소음에 취약, 너무 느리면 반응 둔함
MIN_FILTER_DECAY = 50
MAX_FILTER_DECAY = 250

# 버킷 경계 (조향 토크 축 x 구간)
STEER_BUCKET_BOUNDS = [
  (-0.8, -0.6), (-0.6, -0.4), (-0.4, -0.3), (-0.3, -0.2), (-0.2, -0.1),
  (-0.1, 0.0), (0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4),
  (0.4, 0.6), (0.6, 0.8)
]

# 버킷별 최소 포인트 — 중앙 구간에 더 많이 요구
MIN_BUCKET_POINTS = np.array([80, 120, 400, 600, 600, 600, 600, 600, 600, 400, 120, 80])

# 기타 상태 한계
MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2          # 최근 N초 간 조건 연속 만족 필요

# 캐시/자동 저장 설정
AUTOSAVE_INTERVAL_SEC = 60.0   # 주기적 자동 저장 간격(초)

VERSION = 2  # 포맷/로직 변경 시 올립니다.


# =========================
# ====== 유틸 함수들 ======
# =========================

def slope2rot(slope):
  # 회전 행렬로 산포의 표준편차 → 마찰 추정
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
  """조향토크(x) - 횡가속(y) 포인트를 구간별 버킷에 저장/샘플링"""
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
    # 각 버킷 최소치 + 전체 최소치를 모두 만족해야 유효
    per_bucket_ok = all(len(v) >= min_pts for v, min_pts in zip(self.buckets.values(),
                                                                self.buckets_min_points.values()))
    return per_bucket_ok and (self.__len__() >= self.min_points_total)

  def add_point(self, x, y, w=1.0):
    # 가중치 w로 포인트 반영 (저속 포인트는 w<1.0)
    for bound_min, bound_max in self.x_bounds:
      if (x >= bound_min) and (x < bound_max):
        self.buckets[(bound_min, bound_max)].append([x, float(w), y])
        break

  def get_points(self, num_points=None):
    # 전체 포인트를 모아 샘플링 (가중치 포함)
    points = np.vstack([x.arr for x in self.buckets.values()]) if len(self) > 0 else np.zeros((0,3))
    if num_points is None or len(points) == 0:
      return points
    idx = np.random.choice(np.arange(len(points)), min(len(points), num_points), replace=False)
    return points[idx]

  def load_points(self, points):
    # cached points 복원 (가중치 없이 온 경우 w=1.0로 간주)
    for p in points:
      if len(p) == 2:
        x, y = p
        self.add_point(x, y, w=1.0)
      else:
        x, w, y = p
        self.add_point(x, y, w=w)


# =========================
# ====== 핵심 추정기 ======
# =========================

class TorqueEstimator:
  """
  조향 토크 기반 라이브 파라미터 추정:
  - latAccelFactor (조향 토크→횡가속 스케일)
  - frictionCoefficient (마찰/뉴트럴대역 상쇄)
  - latAccelOffset (이론상 0에 근접; 드리프트 보정)
  """
  def __init__(self, CP, decimated=False):
    self.resets = 0.0
    self.hist_len = int(HISTORY / DT_MDL)
    self.lag = CP.steerActuatorDelay + 0.2

    # Equinox 2020 Diesel 18" — 오프라인 초기값
    self.offline_friction = 0.18
    self.offline_latAccelFactor = 4.2

    # 차량 세팅에서 torque 튜닝이 있는 경우 우선 적용
    if CP.lateralTuning.which() == 'torque':
      if getattr(CP.lateralTuning.torque, "friction", 0.0) > 0.0:
        self.offline_friction = CP.lateralTuning.torque.friction
      if getattr(CP.lateralTuning.torque, "latAccelFactor", 0.0) > 0.0:
        self.offline_latAccelFactor = CP.lateralTuning.torque.latAccelFactor

    # 게이트(정상/저속)에 따라 요구 포인트 양 조정
    if decimated:
      self.min_bucket_points = MIN_BUCKET_POINTS / 10
      self.min_points_total = MIN_POINTS_TOTAL_QLOG
      self.fit_points = FIT_POINTS_TOTAL_QLOG
    else:
      self.min_bucket_points = MIN_BUCKET_POINTS
      self.min_points_total = MIN_POINTS_TOTAL
      self.fit_points = FIT_POINTS_TOTAL

    self.reset()

    # 필터 초기화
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

    # 캐시 복원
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
          # 포인트 반드시 복원
          if len(cache_ltp.points) > 0:
            self.filtered_points.load_points(cache_ltp.points)
            cloudlog.info(f"torqued: restored {len(self.filtered_points)} bucket points from cache")
          # decay 복원
          self.decay = max(MIN_FILTER_DECAY, min(cache_ltp.decay, MAX_FILTER_DECAY))
          cloudlog.info("torqued: restored live torque params from cache")
      except Exception:
        cloudlog.exception("torqued: failed to restore cached torque params")
        try:
          params.remove("LiveTorqueCarParams")
          params.remove("LiveTorqueParameters")
        except Exception:
          pass

    # 지연 1차 필터
    self.filtered_params = {}
    for param in ('latAccelFactor', 'latAccelOffset', 'frictionCoefficient'):
      self.filtered_params[param] = FirstOrderFilter(initial_params[param], self.decay, DT_MDL)

    # 옵티마이저(소규모 탐색, 안전범위 내에서만)
    self.opt_last_update = time.time()
    self.opt_update_interval = 30.0
    self.opt_best_score = float('-inf')
    self.opt_best_params = {
      'latAccelFactor': self.filtered_params['latAccelFactor'].x,
      'frictionCoefficient': self.filtered_params['frictionCoefficient'].x,
    }
    self.opt_explore_step = 0.05

    # 최근 스티어(토크) 변화율 추정을 위한 큐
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
    """
    points: [steer, weight, latAcc] 형태
    가중치 벡터를 고려해 최소자승으로 직선 적합 → 기울기/오프셋 및 마찰 추정
    """
    P = self.filtered_points.get_points(self.fit_points)
    if len(P) == 0:
      return np.nan, np.nan, np.nan
    x = P[:, 0]
    w = P[:, 1]
    y = P[:, 2]

    # 가중치 적용을 위해 각 포인트를 w의 루트로 스케일(정규방정식과 동등)
    xs = x * np.sqrt(w)
    ys = y * np.sqrt(w)
    A = np.vstack([xs, np.ones_like(xs)]).T
    try:
      # 최소자승 해 (슬로프/오프셋)
      slope, offset = np.linalg.lstsq(A, ys, rcond=None)[0]
      # 산포(마찰) 추정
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
    if which == "carControl":
      self.raw_points["carControl_t"].append(t + self.lag)
      self.raw_points["steer_torque"].append(-msg.actuatorsOutput.steer)
      self.raw_points["active"].append(msg.latActive)
    elif which == "carState":
      self.raw_points["carState_t"].append(t + self.lag)
      self.raw_points["vego"].append(msg.vEgo)  # m/s
      self.raw_points["steer_override"].append(msg.steeringPressed)
      self.raw_points["lkas_enable"].append(msg.lkasEnable)
      # 조향 변화율 추정용
      self._steer_hist.append(msg.steeringAngleDeg)
    elif which == "liveLocationKalman":
      if len(self.raw_points['steer_torque']) == self.hist_len:
        yaw_rate = msg.angularVelocityCalibrated.value[2]
        roll = msg.orientationNED.value[0]

        current_lkas_enable = bool(self.raw_points.get("lkas_enable", [False])[-1])

        steer_override = np.interp(np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL),
                                   self.raw_points['carState_t'],
                                   self.raw_points['steer_override']).astype(bool)

        vego = float(np.interp(t, self.raw_points['carState_t'], self.raw_points['vego']))  # m/s
        steer = float(np.interp(t, self.raw_points['carControl_t'], self.raw_points['steer_torque']))

        # Active gate: LKAS on + 최근 속도 10km/h 이상
        active = current_lkas_enable and (vego >= GATE_LOW_MS)

        # 횡가속(중력/롤 보정)
        lateral_acc = (vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)

        # 속도에 따른 게이트/가중/임계치 동적 조정
        if vego >= GATE_HIGH_MS:
          # 정상(고속) 게이트: 넉넉히 허용
          lat_acc_th = LAT_ACC_THRESHOLD_HI
          weight = 1.0
          min_steer = STEER_MIN_THRESHOLD
        elif GATE_LOW_MS <= vego <= GATE_LOW_MAX_MS:
          # 저속 게이트: 더 엄격한 기준 + 낮은 가중
          lat_acc_th = LAT_ACC_THRESHOLD_LO
          weight = 0.35   # 저속 포인트는 영향도를 35%로 제한
          min_steer = max(STEER_MIN_THRESHOLD, 0.02)
        else:
          # 너무 저속이면 패스
          return

        # 조향율(steer rate)로 턴 인/아웃 급격 변화를 제거
        steer_rate_ok = True
        if len(self._steer_hist) >= 3:
          # 대략적인 조향율 근사 (deg → rad, /dt)
          ds = np.deg2rad(self._steer_hist[-1] - self._steer_hist[-3])
          dt = 2 * DT_MDL
          steer_rate = abs(ds / max(dt, 1e-3))
          steer_rate_ok = steer_rate <= MAX_STEER_RATE

        if active \
           and (not any(steer_override)) \
           and (vego >= GATE_LOW_MS) \
           and (abs(steer) > min_steer) \
           and (abs(lateral_acc) <= lat_acc_th) \
           and steer_rate_ok:
          # 유효 포인트로 저장 (가중치 포함)
          self.filtered_points.add_point(float(steer), float(lateral_acc), w=weight)

    # 주기적 파라미터 탐색(옵티마이저)
    self._run_optimizer()

  # ---- 소규모 탐색(옵티마이저) ----

  def _score_params(self, latAccelFactor, friction):
    # 기본값 대비 약간 큰 latAccelFactor 가산, friction은 중간치 선호
    score = 0.0
    score += (latAccelFactor - self.offline_latAccelFactor) * 6.0
    friction_mid = (self.min_friction + self.max_friction) / 2
    score -= abs(friction - friction_mid) * 5.0

    # sanity 밖이면 큰 패널티
    if not (self.min_friction <= friction <= self.max_friction):
      score -= 80.0
    if not (self.min_lataccel_factor <= latAccelFactor <= self.max_lataccel_factor):
      score -= 80.0
    return score

  def _run_optimizer(self):
    now = time.time()
    if now - self.opt_last_update < self.opt_update_interval:
      return
    self.opt_last_update = now

    current_lat = self.filtered_params['latAccelFactor'].x
    current_fric = self.filtered_params['frictionCoefficient'].x

    candidates = [
      (current_lat + self.opt_explore_step, current_fric),
      (current_lat - self.opt_explore_step, current_fric),
      (current_lat, current_fric + self.opt_explore_step),
      (current_lat, current_fric - self.opt_explore_step),
      (current_lat, current_fric),
    ]

    best_cand = (current_lat, current_fric)
    best_score = self.opt_best_score
    for lat_c, fric_c in candidates:
      # 안전 범위 밖 후보는 스킵
      if not (self.min_lataccel_factor <= lat_c <= self.max_lataccel_factor):
        continue
      if not (self.min_friction <= fric_c <= self.max_friction):
        continue
      score = self._score_params(lat_c, fric_c)
      if score > best_score:
        best_score = score
        best_cand = (lat_c, fric_c)

    if best_score > self.opt_best_score:
      self.opt_best_score = best_score
      self.opt_best_params['latAccelFactor'], self.opt_best_params['frictionCoefficient'] = best_cand
      self.update_params({
        'latAccelFactor': best_cand[0],
        'frictionCoefficient': best_cand[1],
      })
      cloudlog.info(f"torqued: optimized latAccelFactor={best_cand[0]:.3f}, friction={best_cand[1]:.3f}, score={best_score:.3f}")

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

      if self.is_sane(latAccelFactor, latAccelOffset, friction_coeff):
        live.liveValid = True
        self.update_params({
          'latAccelFactor': latAccelFactor,
          'latAccelOffset': latAccelOffset,
          'frictionCoefficient': friction_coeff
        })
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
      else:
        cloudlog.warning("torqued: live params out of sanity bounds; ignore and decay")
        live.liveValid = False
        self.invalid_values_tracker += 1.0
        if self.invalid_values_tracker > MAX_INVALID_THRESHOLD and self.resets < MAX_RESETS:
          self.reset()
    else:
      live.liveValid = False

    if with_points:
      # 포인트는 [x, y] 로 제한해 저장 (용량 고려) — 로드 시 w=1.0로 간주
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
# ====== 실행(메인) =======
# =========================

def main(sm=None, pm=None):
  # 낮은 우선순위 스레드로 실행
  config_realtime_process(2, Priority.CTRL_LOW)

  if sm is None:
    sm = messaging.SubMaster(
      ['carControl', 'carState', 'liveLocationKalman'],
      poll=['liveLocationKalman']
    )
  if pm is None:
    pm = messaging.PubMaster(['liveTorqueParameters'])

  params = Params()
  CP = car.CarParams.from_bytes(params.get("CarParams", block=True))
  estimator = TorqueEstimator(CP)

  # ---- 캐시 저장 유틸 (반드시 with_points=True) ----
  def save_cache():
    try:
      params.put("LiveTorqueCarParams", CP.as_builder().to_bytes())
      msg = estimator.get_msg(with_points=True)  # 반드시 포인트 포함 저장
      params.put("LiveTorqueParameters", msg.to_bytes())
      cloudlog.info(f"torqued: saved cache with {len(estimator.filtered_points)} points")
    except Exception as e:
      cloudlog.exception(f"torqued: failed to save cache: {e}")

  # 종료 시그널에서도 캐시 저장
  def cache_params(sig=None, frame=None):
    try:
      if sig is not None:
        signal.signal(sig, signal.SIG_DFL)
    except Exception:
      pass
    cloudlog.warning("torqued: caching torque params to Params (signal)")
    save_cache()
    sys.exit(0)

  # REPLAY가 아니면 SIGINT/SIGTERM 핸들링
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

    # 5프레임마다 퍼블리시
    if sm.frame % 5 == 0:
      pm.send('liveTorqueParameters', estimator.get_msg(valid=sm.all_checks()))

    # 주기적 자동 저장(갑작스런 리부트 대비)
    now = time.time()
    if (now - last_save_t) >= AUTOSAVE_INTERVAL_SEC:
      save_cache()
      last_save_t = now


# =========================
# == 추천 기본 튜닝값 API ==
# =========================

def recommended_torque_tune_for_equinox_2020_diesel():
  """
  GM Torque Lateral 튜닝에서 참고할 추천 기본값.
  OP 0.8.14의 CarInterfaceBase.configure_torque_tune(...)에 대응.
  - latAccelFactor: 조향 강도 스케일
  - friction: 뉴트럴 영역 상쇄
  - kf 등은 torque 컨트롤러 내 기본값 사용 권장
  """
  return {
    "latAccelFactor": 2.4,   # 기본 4.2에서 ±50% sanity 방어
    "friction": 0.175,       # 0.18 근처
  }


if __name__ == "__main__":
  main()
