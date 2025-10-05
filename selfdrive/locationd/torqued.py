#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import signal
import json                              # ★ 추가: L/R 파라미터 브릿지 저장용
import numpy as np
from collections import deque, defaultdict

import cereal.messaging as messaging
from cereal import car, log
from common.params import Params
from common.realtime import Priority, config_realtime_process, DT_MDL
from common.filter_simple import FirstOrderFilter
from selfdrive.swaglog import cloudlog
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY

# ============================
#    CONFIG / CONSTANTS
# ============================

VERSION = 3  # 비대칭 + 센터오프셋 통합

HISTORY = 5.0                # seconds
POINTS_PER_BUCKET = 1500
MIN_POINTS_TOTAL = 4000
MIN_POINTS_TOTAL_QLOG = 600
FIT_POINTS_TOTAL = 2000
FIT_POINTS_TOTAL_QLOG = 600

# ---- 수집 속도 범위 (m/s) ----
MIN_VEL = 6.0      # ≈ 21.6 km/h
MAX_VEL = 36.0     # ≈ 129.6 km/h

# ---- 데이터 품질 게이트 ----
FRICTION_FACTOR = 1.5
FACTOR_SANITY   = 0.55            # ★ 완화(기존 0.45)
FRICTION_SANITY = 0.55            # ★ 완화(기존 0.40)
STEER_MIN_THRESHOLD = 0.02
LAT_ACC_THRESHOLD   = 1.6
MIN_FILTER_DECAY = 50.0
MAX_FILTER_DECAY = 250.0

# ---- 좌/우 스티어 버킷 경계 ----
STEER_BUCKET_BOUNDS = [
  (-0.55, -0.30), (-0.30, -0.20), (-0.20, -0.10), (-0.10,  0.00),   # ★ 가장자리 살짝 확대
  ( 0.00,  0.10), ( 0.10,  0.20), ( 0.20,  0.30), ( 0.30,  0.55)
]
MIN_BUCKET_POINTS = np.array([100, 300, 500, 500, 500, 500, 300, 100])

# ---- 기타 ----
MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2.0      # seconds

# ---- 직진 오프셋 추정기 조건 ----
CENTER_V_MIN = 13.9   # 50 km/h
CENTER_V_MAX = 25.0   # 90 km/h
CENTER_YAW_ABS_MAX = 0.02    # rad/s
CENTER_LATACC_ABS_MAX = 0.20 # m/s^2
CENTER_STEER_ABS_MAX = 0.05  # command 단위
CENTER_TAU_SEC = 45.0        # 오프셋 저주파 필터 시간상수(느리게 추정)

# ---- 워밍업(적응 완화) ----
ADAPT_WARMUP_S = 60.0         # ★ 시동 후 60초 완화 가동
ADAPT_BUCKET_RELAX = 0.60     # ★ 버킷 요구량 60%까지 완화

LAT_ACC_MIN = 0.05

# ============================
#    UTILS
# ============================

def slope2rot(slope: float) -> np.ndarray:
  sin = np.sqrt((slope ** 2) / (slope ** 2 + 1.0))
  cos = np.sqrt(1.0 / (slope ** 2 + 1.0))
  return np.array([[cos, -sin], [sin, cos]])

def speed_adaptive_thresholds(v_mps: float):
  """
  ★ 속도 적응 임계치:
     - 저/중속에서 lat_acc 허용치 약간 상향 (1.6→최대 2.0)
     - 저속에서 steer_min 약간 완화
  """
  latacc = LAT_ACC_THRESHOLD + np.clip((v_mps - 6.0) / 19.0, 0.0, 1.0) * 0.4
  steer_min = max(0.02, STEER_MIN_THRESHOLD - np.clip((25.0 - v_mps), 0.0, 19.0) * 0.0005)
  return latacc, steer_min

class NPQueue:
  def __init__(self, maxlen: int, rowsize: int):
    self.maxlen = int(maxlen)
    self.rowsize = int(rowsize)
    self.arr = np.zeros((self.maxlen, self.rowsize), dtype=float)
    self._len = 0
    self._idx = 0

  def __len__(self) -> int:
    return self._len

  def append(self, pt):
    self.arr[self._idx, :] = pt
    self._idx = (self._idx + 1) % self.maxlen
    self._len = min(self._len + 1, self.maxlen)

  @property
  def view(self) -> np.ndarray:
    if self._len < self.maxlen:
      return self.arr[:self._len]
    return np.concatenate((self.arr[self._idx:], self.arr[:self._idx]), axis=0)

class PointBuckets:
  def __init__(self, x_bounds, min_points, min_points_total):
    self.x_bounds = x_bounds
    self.buckets = {bounds: NPQueue(maxlen=POINTS_PER_BUCKET, rowsize=3) for bounds in x_bounds}
    self.buckets_min_points = {bounds: int(min_point) for bounds, min_point in zip(x_bounds, min_points)}
    self.min_points_total = int(min_points_total)

  def bucket_lengths(self):
    return [len(v) for v in self.buckets.values()]

  def __len__(self):
    return sum(self.bucket_lengths())

  def is_valid(self, relax=False) -> bool:
    """
    ★ 완화 모드(relax=True)일 때 요구치를 60%까지 낮춰 초기 학습을 빠르게 시작.
    또한 좌/우 가장자리 버킷이 최소 제한을 만족하면 임시 유효로 간주.
    """
    total_need = int(self.min_points_total * (ADAPT_BUCKET_RELAX if relax else 1.0))
    if self.__len__() >= total_need:
      return True

    factor = ADAPT_BUCKET_RELAX if relax else 1.0
    bucket_ok = all(len(v) >= max(10, int(self.buckets_min_points[b] * factor)) for b, v in self.buckets.items())

    left_need  = max(30, int(self.buckets_min_points[self.x_bounds[0]]  * (0.5 if not relax else 0.4)))
    right_need = max(30, int(self.buckets_min_points[self.x_bounds[-1]] * (0.5 if not relax else 0.4)))
    left_ok  = len(self.buckets[self.x_bounds[0]])  >= left_need
    right_ok = len(self.buckets[self.x_bounds[-1]]) >= right_need
    # 1) 전체 포인트 충분, 또는
    # 2) 양끝(가장자리) 버킷 채웠고 총량도 70% 이상이면 임시 유효
    return bucket_ok or (left_ok and right_ok and self.__len__() >= int(0.7 * total_need))

  def show_bucket_status(self) -> str:
    lines = []
    for (low, high), cur, tgt in zip(self.x_bounds, self.bucket_lengths(), self.buckets_min_points.values()):
      status = "(ok)" if cur >= tgt else "(need)"
      lines.append(f"[{low:.2f}~{high:.2f}] cur:{cur} tgt:{tgt} {status}\n")
    return "".join(lines)

  def add_point(self, x, y):
    for bound_min, bound_max in self.x_bounds:
      if (x >= bound_min) and (x < bound_max):
        self.buckets[(bound_min, bound_max)].append([x, 1.0, y])
        break

  def get_points(self, num_points=None) -> np.ndarray:
    if self.__len__() == 0:
      return np.empty((0, 3))
    points = np.vstack([q.view for q in self.buckets.values() if len(q) > 0])
    if num_points is None or points.shape[0] <= num_points:
      return points
    idx = np.random.choice(points.shape[0], num_points, replace=False)
    return points[idx]

  def load_points(self, points):
    for x, y in points:
      self.add_point(x, y)

# ============================
#    ESTIMATOR
# ============================

class TorqueEstimator:
  def __init__(self, CP, decimated: bool = False):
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
      self.offline_friction = float(CP.lateralTuning.torque.friction)
      self.offline_latAccelFactor = float(CP.lateralTuning.torque.latAccelFactor) * 1.2

    self.reset()

    initial_params = {
      'latAccelFactor_L': self.offline_latAccelFactor,
      'latAccelOffset_L': 0.0,
      'frictionCoefficient_L': self.offline_friction,
      'latAccelFactor_R': self.offline_latAccelFactor,
      'latAccelOffset_R': 0.0,
      'frictionCoefficient_R': self.offline_friction,
      'points': []
    }
    self.decay = MIN_FILTER_DECAY

    # 허용 범위(오프라인 기준 ±)
    self.min_lataccel_factor = (1.0 - FACTOR_SANITY) * self.offline_latAccelFactor
    self.max_lataccel_factor = (1.0 + FACTOR_SANITY) * self.offline_latAccelFactor
    self.min_friction = (1.0 - FRICTION_SANITY) * self.offline_friction
    self.max_friction = (1.0 + FRICTION_SANITY) * self.offline_friction

    # 캐시 복원 (스키마 유지: points/decay만 복원, 파라미터는 필터 초기값에 사용)
    params = Params()
    params_cache = params.get("LiveTorqueCarParams")
    torque_cache = params.get("LiveTorqueParameters")
    if params_cache is not None and torque_cache is not None:
      try:
        cache_ltp = log.Event.from_bytes(torque_cache).liveTorqueParameters
        cache_CP  = car.CarParams.from_bytes(params_cache)
        if self.get_restore_key(cache_CP, cache_ltp.version) == self.get_restore_key(CP, VERSION):
          if cache_ltp.liveValid:
            # 이전 평균값을 L/R 초기값으로 사용
            initial_params.update({
              'latAccelFactor_L': cache_ltp.latAccelFactorFiltered,
              'latAccelOffset_L': cache_ltp.latAccelOffsetFiltered,
              'frictionCoefficient_L': cache_ltp.frictionCoefficientFiltered,
              'latAccelFactor_R': cache_ltp.latAccelFactorFiltered,
              'latAccelOffset_R': cache_ltp.latAccelOffsetFiltered,
              'frictionCoefficient_R': cache_ltp.frictionCoefficientFiltered,
            })
          initial_params['points'] = cache_ltp.points
          self.decay = float(cache_ltp.decay)
          self.filtered_points.load_points(initial_params['points'])
          cloudlog.info("restored torque params from cache")
      except Exception:
        cloudlog.exception("failed to restore cached torque params")
        try:
          params.remove("LiveTorqueCarParams")
          params.remove("LiveTorqueParameters")
        except Exception:
          pass

    # L/R 필터
    self.filtered_params = {}
    for k in ('latAccelFactor_L','latAccelOffset_L','frictionCoefficient_L',
              'latAccelFactor_R','latAccelOffset_R','frictionCoefficient_R'):
      self.filtered_params[k] = FirstOrderFilter(initial_params[k], self.decay, DT_MDL)

    # 직진 오프셋(조향 센터) 필터
    self.center_offset = 0.0
    self.center_alpha = DT_MDL / max(1e-3, CENTER_TAU_SEC)  # 1st-order LPF 계수

    # ★ 워밍업 타이머
    self._started_t = None
    self._warmup_relax = False
    self._gate = defaultdict(int)  # ★ 게이트 누적 카운터

    # ★ TTL 버퍼 초기화
    self._active_seen_until = 0.0

  def get_restore_key(self, CP, version):
    a, b = None, None
    if CP.lateralTuning.which() == 'torque':
      a = float(CP.lateralTuning.torque.friction)
      b = float(CP.lateralTuning.torque.latAccelFactor)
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

  # ---- 견고 추정: SVD + MAD 스프레드 ----
  @staticmethod
  def _estimate(points: np.ndarray):
    if points.shape[0] < 3:
      return np.nan, np.nan, np.nan
    try:
      X = points.copy()
      _, _, v = np.linalg.svd(X, full_matrices=False)
      slope, offset = -v.T[0:2, 2] / v.T[2, 2]
      _, spread = np.matmul(X[:, [0, 2]], slope2rot(slope)).T
      mad = np.median(np.abs(spread - np.median(spread))) + 1e-6
      friction_coeff = 1.4826 * mad * FRICTION_FACTOR
    except np.linalg.LinAlgError as e:
      cloudlog.exception(f"Error computing live torque params: {e}")
      slope = offset = friction_coeff = np.nan
    return float(slope), float(offset), float(friction_coeff)

  def estimate_params_lr(self):
    pts = self.filtered_points.get_points(self.fit_points)
    if pts.shape[0] == 0:
      return (np.nan, np.nan, np.nan), (np.nan, np.nan, np.nan)

    # 좌/우 분리 (x=steer_corrected)
    left_mask  = pts[:,0] < -1e-6
    right_mask = pts[:,0] >  1e-6

    L = self._estimate(pts[left_mask])  if np.any(left_mask)  else (np.nan, np.nan, np.nan)
    R = self._estimate(pts[right_mask]) if np.any(right_mask) else (np.nan, np.nan, np.nan)
    return L, R

  def update_params_lr(self, L, R):
    self.decay = min(self.decay + DT_MDL * 0.5, MAX_FILTER_DECAY)
    updates = {
      'latAccelFactor_L': L[0], 'latAccelOffset_L': L[1], 'frictionCoefficient_L': L[2],
      'latAccelFactor_R': R[0], 'latAccelOffset_R': R[1], 'frictionCoefficient_R': R[2],
    }
    for k, v in updates.items():
      if v is None or np.isnan(v):  # 한쪽 데이터 부족 시 업데이트 건너뜀
        continue
      self.filtered_params[k].update(float(v))
      self.filtered_params[k].update_alpha(self.decay)

  def is_sane_triplet(self, latF, latO, fric) -> bool:
    if any([val is None or np.isnan(val) for val in [latF, latO, fric]]):
      return False
    in_fric = (self.max_friction >= fric >= self.min_friction)
    in_fac  = (self.max_lataccel_factor >= latF >= self.min_lataccel_factor)
    in_off  = (abs(latO) <= 0.35)
    return in_fric and in_fac and in_off

  def _center_offset_update(self, steer_cmd, yaw_rate, lat_acc, v_mps, no_override, is_active):
    # 직선 조건에서만 느리게 업데이트
    cond = (is_active and no_override and
            (CENTER_V_MIN <= v_mps <= CENTER_V_MAX) and
            (abs(yaw_rate) <= CENTER_YAW_ABS_MAX) and
            (abs(lat_acc)  <= CENTER_LATACC_ABS_MAX) and
            (abs(steer_cmd) <= CENTER_STEER_ABS_MAX))
    if cond:
      # 1차 저역 통과 (LPF)
      self.center_offset = (1.0 - self.center_alpha) * self.center_offset + self.center_alpha * float(steer_cmd)

  def handle_log(self, t, which, msg):
    if which == "carControl":
      self.raw_points["carControl_t"].append(t + self.lag)
      # NOTE: 부호는 차량/EPS 구현별 확인 필요
      def _get_steer_cmd(cc):
        try:
          return float(-cc.actuatorsOutput.steer)
        except AttributeError:
          try:
            return float(-cc.actuators.steer)
          except AttributeError:
            return None

      v = _get_steer_cmd(msg)
      if v is not None:
        self.raw_points["steer_cmd"].append(v)
      # latActive는 계속 남겨두되, controlsState가 있으면 그것을 우선 사용
      self.raw_points["active"].append(bool(getattr(msg, "latActive", False)))
      self.raw_points["carControl_active_t"].append(t + self.lag)  # ★ 타임축 분리

    elif which == "controlsState":  # ★ 추가: 활성 신호의 1순위 소스
      self.raw_points["controls_t"].append(t + self.lag)
      a = False
      if hasattr(msg, "lateralActive"):
        a = bool(msg.lateralActive)
      elif hasattr(msg, "active"):
        a = bool(msg.active)
      self.raw_points["active_cs"].append(a)  # ★ controlsState 기반 활성값

    elif which == "carState":
      self.raw_points["carState_t"].append(t + self.lag)
      self.raw_points["vego"].append(float(msg.vEgo))
      self.raw_points["steer_override"].append(bool(msg.steeringPressed))

    elif which == "liveLocationKalman":
      # 샘플 최소 확보
      if len(self.raw_points.get('steer_cmd', [])) < self.hist_len:
        return
      if len(self.raw_points.get("carControl_t", [])) < 2 or len(self.raw_points.get("carState_t", [])) < 2:
        return

      if self._started_t is None:
        self._started_t = t
      self._warmup_relax = (t - self._started_t) <= ADAPT_WARMUP_S  # ★ 워밍업 상태 갱신

      yaw_rate = float(msg.angularVelocityCalibrated.value[2])
      roll     = float(msg.orientationNED.value[0])

      # =========================
      # ★★★ 핵심: 참조 시간 축 정렬
      #   저장은 t + lag로 했으므로, 판정도 t_ref = t + lag로 맞춘다.
      # =========================
      t_ref = t + self.lag

      # ---- 신호 소스 선택 & is_active 계산(보간 제거 + TTL 버퍼) ----
      have_cs = ('controls_t' in self.raw_points) and ('active_cs' in self.raw_points) and (len(self.raw_points['active_cs']) > 0)
      if have_cs:
        active_t = np.array(self.raw_points['controls_t'], dtype=float)
        active_v = np.array(self.raw_points['active_cs'], dtype=bool)
        active_src = "controlsState"
      else:
        active_t = np.array(self.raw_points.get('carControl_active_t', self.raw_points['carControl_t']), dtype=float)
        active_v = np.array(self.raw_points['active'], dtype=bool)
        active_src = "carControl"

      win_start = t_ref - MIN_ENGAGE_BUFFER
      mask = (active_t >= win_start) & (active_t <= t_ref)
      seen_any_true = bool(active_v[mask].any()) if active_t.size > 0 else False
      latest_active = bool(active_v[-1]) if active_v.size > 0 else False

      # TTL(신호 드랍 내성)
      if seen_any_true or latest_active:
        self._active_seen_until = max(self._active_seen_until, t_ref + 0.6)  # 0.6초 버퍼
      is_active = seen_any_true or latest_active or (t_ref <= self._active_seen_until)

      # ---- 나머지 보간은 상태값용으로만 (t_ref 기준) ----
      t_axis = np.arange(t_ref - MIN_ENGAGE_BUFFER, t_ref, DT_MDL)
      try:
        override_seq = np.interp(t_axis, self.raw_points['carState_t'],   self.raw_points['steer_override']).astype(bool)
        v_mps        = float(np.interp(t_ref,   self.raw_points['carState_t'],  self.raw_points['vego']))
        steer_cmd    = float(np.interp(t_ref,   self.raw_points['carControl_t'], self.raw_points['steer_cmd']))
      except Exception:
        return

      # 속도 적응 임계치
      latacc_thr, steer_thr = speed_adaptive_thresholds(v_mps)
      lat_acc = (v_mps * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY)

      no_override = (override_seq.mean() < 0.2)  # 최근 2초 중 20% 미만만 override면 수집 허용
      speed_ok    = (v_mps > MIN_VEL) and (v_mps < MAX_VEL)
      steer_ok    = (abs(steer_cmd) > steer_thr)
      latacc_ok   = (LAT_ACC_MIN <= abs(lat_acc) <= latacc_thr)

      # ---- 디버그: 정렬 상태 확인(선택)
      try:
        if have_cs:
          latest_src_t = self.raw_points['controls_t'][-1]
        else:
          latest_src_t = self.raw_points['carControl_active_t'][-1]
        cloudlog.info(f"[ACTIVE ALIGN] src={active_src} t_ref={t_ref:.3f} latest_src_t={latest_src_t:.3f} win_true={int(seen_any_true)} latest={int(latest_active)} ttl_left={max(0.0, self._active_seen_until - t_ref):.2f}s")
      except Exception:
        pass

      # ---- 디버그: 게이트 누적 카운트 ----
      if not is_active:
        self._gate['inactive'] += 1
      elif not no_override:
        self._gate['override'] += 1
      elif not speed_ok:
        self._gate['speed'] += 1
      elif not steer_ok:
        self._gate['steer'] += 1
      elif not latacc_ok:
        self._gate['latacc'] += 1

      # ---- 직진 오프셋 업데이트 ----
      self._center_offset_update(steer_cmd, yaw_rate, lat_acc, v_mps, no_override, is_active)

      # ---- 수집: 오프셋 제거 후 좌/우 비대칭 학습용 포인트 추가 ----
      if is_active and no_override and speed_ok and steer_ok and latacc_ok:
        steer_corr = float(steer_cmd - self.center_offset)  # 센터 보정
        self.filtered_points.add_point(steer_corr, float(lat_acc))

      # 선택: 활성 디버그 라인 저장(버킷 문자열에 표시)
      self._active_src = active_src
      self._active_dbg = (int(seen_any_true), int(latest_active), max(0.0, self._active_seen_until - t_ref))

  def get_msg(self, valid=True, with_points=False):
    msg = messaging.new_message('liveTorqueParameters')
    msg.valid = valid
    ltp = msg.liveTorqueParameters
    ltp.version = VERSION

    # ★ 워밍업 동안엔 버킷 유효성 기준 완화
    relax = bool(self._warmup_relax)

    if self.filtered_points.is_valid(relax=relax):
      L, R = self.estimate_params_lr()
      # sanity: 한쪽만 sane여도 업데이트 허용(각각 개별 필터)
      L_ok = self.is_sane_triplet(*L)
      R_ok = self.is_sane_triplet(*R)

      # raw(추정치) 보고(스키마 제약으로 하나만 실을 수 있어 우선순위: L → R)
      if not np.isnan(L[0]):  # L
        ltp.latAccelFactorRaw      = float(L[0])
        ltp.latAccelOffsetRaw      = float(L[1])
        ltp.frictionCoefficientRaw = float(L[2])
      elif not np.isnan(R[0]): # R만 있을 때
        ltp.latAccelFactorRaw      = float(R[0])
        ltp.latAccelOffsetRaw      = float(R[1])
        ltp.frictionCoefficientRaw = float(R[2])

      live_ok = False
      if L_ok or R_ok or len(self.filtered_points) >= int(self.min_points_total * (ADAPT_BUCKET_RELAX if relax else 1.0)):
        live_ok = True
        # ★ 한쪽만 sane여도 그쪽만 업데이트
        L_use = L if L_ok else (np.nan, np.nan, np.nan)
        R_use = R if R_ok else (np.nan, np.nan, np.nan)
        self.update_params_lr(L_use, R_use)
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.5)
      else:
        self.invalid_values_tracker += 1.0
        if (self.invalid_values_tracker > MAX_INVALID_THRESHOLD) and (len(self.filtered_points) < self.min_points_total):
          self.reset()

      ltp.liveValid = live_ok
    else:
      ltp.liveValid = False

    # ---- 출력: 스키마 유지(평균 효과값) + 상세는 bucketPoints에 기록 ----
    latF_L = float(self.filtered_params['latAccelFactor_L'].x)
    latO_L = float(self.filtered_params['latAccelOffset_L'].x)
    fric_L = float(self.filtered_params['frictionCoefficient_L'].x)

    latF_R = float(self.filtered_params['latAccelFactor_R'].x)
    latO_R = float(self.filtered_params['latAccelOffset_R'].x)
    fric_R = float(self.filtered_params['frictionCoefficient_R'].x)

    # 효과값: 단순 평균(컨트롤러에서 L/R 선택/보간을 쓰는 경우엔 아래 브릿지 Params를 사용)
    latF_eff = 0.5 * (latF_L + latF_R)
    latO_eff = 0.5 * (latO_L + latO_R)
    fric_eff = 0.5 * (fric_L + fric_R)

    ltp.latAccelFactorFiltered      = float(latF_eff)
    ltp.latAccelOffsetFiltered      = float(latO_eff)
    ltp.frictionCoefficientFiltered = float(fric_eff)
    ltp.totalBucketPoints           = len(self.filtered_points)

    # 상세 상태 문자열: L/R 별 필터/센터오프셋/버킷요약 + 활성 디버그
    extra = (
      f"[CENTER] offset={self.center_offset:+.4f}\n"
      f"[LEFT ] latF={latF_L:.3f} latO={latO_L:+.3f} fric={fric_L:.3f}\n"
      f"[RIGHT] latF={latF_R:.3f} latO={latO_R:+.3f} fric={fric_R:.3f}\n"
      f"[RELAX] warmup={self._warmup_relax}\n"
    )
    # 활성 디버그 라인
    src = getattr(self, "_active_src", "n/a")
    dbg = getattr(self, "_active_dbg", (0, 0, 0.0))
    extra += f"[ACTIVE] src={src} win_true={dbg[0]} latest={dbg[1]} ttl_left={dbg[2]:.2f}s\n"

    extra += f"[GATE] {dict(self._gate)}\n"  # ★ 게이트 통계 표시
    ltp.bucketPoints = extra + self.filtered_points.show_bucket_status()
    ltp.decay = float(self.decay)
    ltp.maxResets = float(self.resets)

    # ★★★ 브릿지 저장: 컨트롤러 소비 경로 (센터 오프셋 + L/R 개별값)
    try:
      p = Params()
      p.put("TorqueCenterOffset", f"{self.center_offset:.6f}")
      lr_blob = json.dumps({
        "latF_L": latF_L, "latO_L": latO_L, "fric_L": fric_L,
        "latF_R": latF_R, "latO_R": latO_R, "fric_R": fric_R
      })
      p.put("LiveTorqueLR", lr_blob)  # 컨트롤러에서 선택/보간용으로 참조 가능
    except Exception:
      cloudlog.exception("failed to write TorqueCenterOffset / LiveTorqueLR")

    if with_points and len(self.filtered_points) > 0:
      pts = self.filtered_points.get_points()[:, [0, 2]].tolist()
      ltp.points = pts
    return msg

# ============================
#    MAIN
# ============================

def main(sm=None, pm=None):
  config_realtime_process(2, Priority.CTRL_LOW)

  if sm is None:
    # ★ controlsState 구독 추가
    sm = messaging.SubMaster(['carControl', 'carState', 'liveLocationKalman', 'controlsState'],
                             poll=['liveLocationKalman'])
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
    # 종료 직전 마지막 오프셋/파라미터도 남겨두기
    try:
      params.put("TorqueCenterOffset", f"{estimator.center_offset:.6f}")
    except Exception:
      pass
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
