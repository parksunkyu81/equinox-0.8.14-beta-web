#!/usr/bin/env python3
import math
import numpy as np
import time
from common.numpy_fast import interp

import cereal.messaging as messaging
from common.conversions import Conversions as CV
from common.filter_simple import FirstOrderFilter
from common.realtime import DT_MDL
from selfdrive.modeld.constants import T_IDXS
from selfdrive.controls.lib.longcontrol import LongCtrlState
from selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc
from selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from selfdrive.controls.lib.drive_helpers import V_CRUISE_MAX, CONTROL_N
from selfdrive.swaglog import cloudlog
from common.params import Params

LON_MPC_STEP = 0.2
AWARENESS_DECEL = -0.2

# ---- 저속 우/좌회전 시 ‘멍때림’ 방지용 바닥값 ----
TURN_CRAWL_SPEED_MAX = 4.5   # m/s (~16.2 km/h)
TURN_CRAWL_AX_MIN    = 0.25  # m/s^2 (아주 보수적 크롤 가속 하한)

"""
음수 값은 감속(브레이크·엔진브레이크).

ECO: -4.0 ~ -3.0 → 상대적으로 완만한 감속.
NORMAL: -4.2 ~ -3.2 → ECO보다 약간 강함.
SPORT: -4.5 ~ -3.5 → 가장 강한 감속 → 급제동 가능.
TRAFFIC: -4.0 ~ -3.2 → ECO랑 비슷하지만 중간대에서 더 강함(막히는 도로 대응).
"""
# =========================================================
# 모드별 가속 상한 테이블 (ECO / NORMAL / SPORT / TRAFFIC)
MODE_TABLES = {
    "ECO": {
        "A_CRUISE_MAX_BP": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "A_TOTAL_MAX_BP": [0, 25, 50, 70, 100],
        "A_CRUISE_MAX_V_NOLEAD": [0.90, 0.86, 0.83, 0.72, 0.70, 0.69, 0.71, 0.72, 0.72, 0.70, 0.70],
        "A_CRUISE_MAX_V_FOLLOW": [0.81, 0.76, 0.72, 0.64, 0.64, 0.63, 0.65, 0.66, 0.66, 0.63, 0.63],
        "A_TOTAL_MAX_V": [1.31, 1.76, 1.93, 2.08, 2.10]
    },
    "NORMAL": {
        "A_CRUISE_MAX_BP": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "A_TOTAL_MAX_BP": [0, 25, 50, 70, 100],
        "A_CRUISE_MAX_V_NOLEAD": [0.98, 0.93, 0.88, 0.76, 0.74, 0.74, 0.76, 0.77, 0.77, 0.75, 0.75],
        "A_CRUISE_MAX_V_FOLLOW": [0.85, 0.81, 0.77, 0.70, 0.68, 0.69, 0.71, 0.72, 0.72, 0.69, 0.69],
        "A_TOTAL_MAX_V": [1.37, 1.79, 1.94, 2.09, 2.10],
    },
    "SPORT": {
        "A_CRUISE_MAX_BP": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "A_TOTAL_MAX_BP": [0, 25, 50, 70, 100],
        "A_CRUISE_MAX_V_NOLEAD": [1.16, 1.11, 1.05, 0.89, 0.87, 0.82, 0.84, 0.86, 0.86, 0.83, 0.83],
        "A_CRUISE_MAX_V_FOLLOW": [1.02, 0.99, 0.92, 0.78, 0.77, 0.72, 0.75, 0.76, 0.76, 0.73, 0.73],
        "A_TOTAL_MAX_V": [1.66, 2.08, 2.25, 2.41, 2.42],
    },
    "TRAFFIC": {
        "A_CRUISE_MAX_BP": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "A_TOTAL_MAX_BP": [0, 25, 50, 70, 100],
        "A_CRUISE_MAX_V_NOLEAD": [1.07, 1.02, 0.95, 0.83, 0.81, 0.76, 0.78, 0.78, 0.78, 0.76, 0.76],
        "A_CRUISE_MAX_V_FOLLOW": [1.16, 1.11, 1.03, 0.88, 0.80, 0.75, 0.78, 0.78, 0.78, 0.75, 0.75],
        "A_TOTAL_MAX_V": [1.53, 1.93, 2.08, 2.23, 2.25],
    }
}

# =========================================================
# accel_min(엔진브레이크) 상수 정책
A_MIN_STRONG = -3.8
A_MIN_SOFT   = -3.5
LOW_KPH      = 20.0
HIGH_KPH     = 90.0

def _clip_profile(name: str) -> str:
  if name in MODE_TABLES:
    return name
  return "ECO"

def get_accel_profile() -> str:
  val = Params().get("AccelControl", encoding="utf8")
  if not val:
    return "ECO"
  return _clip_profile(val) if val != "AUTO" else "AUTO"

def engine_brake_min(v_ego_kph: float, has_lead: bool) -> float:
  if v_ego_kph < LOW_KPH:
    return A_MIN_STRONG
  if v_ego_kph < HIGH_KPH:
    return A_MIN_STRONG if has_lead else A_MIN_SOFT
  return A_MIN_SOFT

def calc_cruise_accel_limits(v_ego: float, has_lead: bool):
  """
  a_max는 has_lead에 따라 FOLLOW/NOLEAD 테이블을 선택.
  AUTO 모드일 때만 DriverAccelStyle(0.7~1.2)을 곱해 운전자 성향을 반영.
  """
  profile = get_accel_profile()
  v_ego_kph = v_ego * CV.MS_TO_KPH

  # ---- accel_min ----
  a_cruise_min = engine_brake_min(v_ego_kph, has_lead)

  # ---- accel_max ----
  if profile == "AUTO":
      try:
          style_val = float(Params().get("DriverAccelStyle", encoding="utf8"))
      except Exception:
          style_val = 1.0
      tbl = MODE_TABLES["TRAFFIC"]
      a_follow  = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_FOLLOW"])
      a_nolead  = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_NOLEAD"])
      a_cruise_max = (a_follow if has_lead else a_nolead) * style_val
  else:
      tbl = MODE_TABLES[profile]
      a_follow  = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_FOLLOW"])
      a_nolead  = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_NOLEAD"])
      a_cruise_max = (a_follow if has_lead else a_nolead)

  return [a_cruise_min, a_cruise_max]

def limit_accel_in_turns_curv(v_ego: float, curvature: float, a_target: list, CP):
  """
  곡률 기반 횡가속(a_y)으로 총가속 예산 내에서 종가속 허용치를 계산.
  저속 큰 회전에서 '멍때림' 방지를 위해 a_x_allowed에 보수적 바닥값을 둔다.
  """
  profile = get_accel_profile()
  tbl = MODE_TABLES["TRAFFIC"] if profile == "AUTO" else MODE_TABLES[profile]

  v_ego_kph = v_ego * CV.MS_TO_KPH
  a_total_max = interp(v_ego_kph, tbl["A_TOTAL_MAX_BP"], tbl["A_TOTAL_MAX_V"])

  a_y = abs((v_ego ** 2) * float(curvature))
  a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.0))

  # 저속 회전 ‘멍때림’ 방지: 최소한의 크롤 가속 허용
  if v_ego < TURN_CRAWL_SPEED_MAX:
    a_x_allowed = max(a_x_allowed, TURN_CRAWL_AX_MIN)

  a_max_out = min(a_target[1], a_x_allowed)
  return [a_target[0], a_max_out]

def limit_stop_acceleration(v_ego, a_target):
  if v_ego < 0.5:
    a_target = max(a_target, AWARENESS_DECEL / 2)
  return a_target

# =========================================================
class Planner:
  def __init__(self, CP, init_v=0.0, init_a=0.0):
    self.CP = CP
    self.mpc = LongitudinalMpc()
    self.fcw = False
    self.a_desired = init_a
    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, DT_MDL)

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)
    self.solverExecutionTime = 0.0

    # ----- [ADD] 유저 튜닝 파라미터 캐시 -----
    self._params = Params()
    self._last_tune_t = 0.0
    self.agility_bump = 0.02           # 0.00 ~ 0.10
    self.glide_aggr = 0.50             # 0.00 ~ 1.00
    self.jerk_limit = 3.00             # 1.00 ~ 5.00

    # ----- [ADD] SNG(Stop&Go) 출발 부스트 상태/상수 -----
    self._sng_boost_until = 0.0
    self.SNG_WINDOW_S        = 1.0   # 부스트 유지 시간(초) ← 지연 50% 체감 목표
    self.SNG_AX_MIN          = 0.45  # 출발 가속 하한 (m/s^2)
    self.SNG_JERK_MIN        = 4.0   # 출발 초기에 보장할 최소 저크 한계
    self.SNG_LEAD_VREL_MIN   = 0.20  # 리드 상대속도 시작 판단 (m/s)
    self.SNG_LEAD_A_MIN      = 0.20  # 리드 가속 시작 판단 (m/s^2)
    self.SNG_LEAD_DREL_MIN   = 2.5   # 너무 근접하면 부스트 금지 (m)

  # ===== [ADD] 파라미터 로딩 유틸 =====
  def _read_param_float(self, name: str, default: float) -> float:
    try:
      v = self._params.get(name, encoding='utf8')
      return float(v) if v not in (None, "") else float(default)
    except Exception:
      return float(default)

  def _refresh_user_tuning(self):
    """1초 주기로 Params 읽어 캐시 갱신"""
    now = time.monotonic()
    if now - self._last_tune_t < 1.0:
      return
    self._last_tune_t = now

    a = self._read_param_float("AgilityBump", 0.02)
    g = self._read_param_float("GlideAggressiveness", 0.50)
    j = self._read_param_float("JerkLimit", 3.00)

    self.agility_bump = max(0.0, min(0.10, a))
    self.glide_aggr   = max(0.0, min(1.00, g))
    self.jerk_limit   = max(1.0, min(5.0,  j))

    # MPC에 저크 한계 전달
    if hasattr(self.mpc, "set_jerk_limit"):
      try: self.mpc.set_jerk_limit(self.jerk_limit)
      except Exception: pass
    elif hasattr(self.mpc, "jerk_limit"):
      try: self.mpc.jerk_limit = self.jerk_limit
      except Exception: pass

  def _apply_glide_agility_to_limits(self, v_ego: float, v_cruise: float, has_lead: bool, a_limits: list) -> list:
    """
    AgilityBump, GlideAggressiveness로 a_max(가속 상한)를 보정.
    - AgilityBump: 저속/재가속에서 a_max에 소폭 가산 (즉각성 +)
    - GlideAggressiveness: 앞차 없고 목표속도 근접/초과 시 a_max 축소 (코스팅 유지)
    """
    a_min, a_max = a_limits[0], a_limits[1]
    v_kph = v_ego * CV.MS_TO_KPH

    # Agility: 저속일수록 가산
    if v_kph < 20.0:
      a_max += self.agility_bump * 0.6
    elif v_kph < 50.0:
      a_max += self.agility_bump * 0.4
    else:
      a_max += self.agility_bump * 0.2

    # Glide: 앞차 없고 목표속도 근접/초과면 상한 축소
    if not has_lead:
      speed_err = v_cruise - v_ego  # m/s
      if speed_err <= 0.3:
        scale = max(0.30, 1.0 - 0.5 * self.glide_aggr)  # 최대 50% 축소
        a_max *= scale

    return [a_min, a_max]

  def update(self, sm):
    v_ego = sm['carState'].vEgo
    standstill = bool(sm['carState'].standstill)
    v_cruise_kph = min(sm['controlsState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off
    force_slow_decel = sm['controlsState'].forceDecel
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['controlsState'].enabled
    prev_accel_constraint = not (reset_state or standstill)

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.a_desired = 0.0

    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # 앞차 정보
    lead = None
    try:
      lead = sm['radarState'].leadOne
      has_lead = bool(lead.status)
    except Exception:
      has_lead = False

    # 유저 튜닝 갱신
    self._refresh_user_tuning()

    # === SNG(Stop&Go) 출발 부스트 트리거 ===
    # 정지 상태에서 리드가 '움직이기 시작'할 때만 타이머 스타트 (가드 포함)
    if has_lead and standstill and lead is not None:
      try:
        v_rel = float(lead.vRel)   # m/s
        a_lead = float(lead.a)     # m/s^2
        d_rel = float(lead.dRel)   # m
      except Exception:
        v_rel = a_lead = d_rel = 0.0

      if (v_rel > self.SNG_LEAD_VREL_MIN or a_lead > self.SNG_LEAD_A_MIN) and d_rel > self.SNG_LEAD_DREL_MIN:
        self._sng_boost_until = time.monotonic() + self.SNG_WINDOW_S

    # 가/감속 한계
    accel_limits = calc_cruise_accel_limits(v_ego, has_lead)

    # 곡률 기반 회전 가속 제한 + 저속 크롤 바닥값
    measured_curvature = sm['controlsState'].curvature
    accel_limits_turns = limit_accel_in_turns_curv(v_ego, measured_curvature, accel_limits, self.CP)

    # Agility/Glide 보정
    accel_limits_turns = self._apply_glide_agility_to_limits(v_ego, v_cruise, has_lead, accel_limits_turns)

    # === SNG 부스트: 부스트 윈도 동안 a_max/jerk 최소 보장 ===
    now = time.monotonic()
    if now < self._sng_boost_until:
      # 종가속 상한을 최소 보장 (너무 작게 잘리는 것을 방지)
      accel_limits_turns[1] = max(accel_limits_turns[1], self.SNG_AX_MIN)

      # 저크 한계를 일시 상향 (지원 시)
      if hasattr(self.mpc, "set_jerk_limit"):
        try:
          self.mpc.set_jerk_limit(max(self.jerk_limit, self.SNG_JERK_MIN))
        except Exception:
          pass
      elif hasattr(self.mpc, "jerk_limit"):
        try:
          self.mpc.jerk_limit = max(getattr(self.mpc, "jerk_limit", self.jerk_limit), self.SNG_JERK_MIN)
        except Exception:
          pass

    # 추가 제약
    if force_slow_decel:
      accel_limits_turns[1] = min(accel_limits_turns[1], AWARENESS_DECEL)
      accel_limits_turns[0] = min(accel_limits_turns[0], accel_limits_turns[1])

    accel_limits_turns[0] = min(accel_limits_turns[0], self.a_desired + 0.05)
    accel_limits_turns[1] = max(accel_limits_turns[1], self.a_desired - 0.05)
    accel_limits_turns[1] = limit_stop_acceleration(v_ego, accel_limits_turns[1])

    # MPC
    self.mpc.set_accel_limits(accel_limits_turns[0], accel_limits_turns[1])
    self.mpc.set_cur_state(self.v_desired_filter.x, self.a_desired)

    if (len(sm['modelV2'].position.x) == 33 and
        len(sm['modelV2'].velocity.x) == 33 and
        len(sm['modelV2'].acceleration.x) == 33):
      x = np.interp(T_IDXS_MPC, T_IDXS, sm['modelV2'].position.x)
      v = np.interp(T_IDXS_MPC, T_IDXS, sm['modelV2'].velocity.x)
      a = np.interp(T_IDXS_MPC, T_IDXS, sm['modelV2'].acceleration.x)
    else:
      x = np.zeros(len(T_IDXS_MPC))
      v = np.zeros(len(T_IDXS_MPC))
      a = np.zeros(len(T_IDXS_MPC))

    self.mpc.update(sm['carState'], sm['radarState'], sm['modelV2'], v_cruise, x, v, a, prev_accel_constraint)

    self.v_desired_trajectory = np.interp(T_IDXS[:CONTROL_N], T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(T_IDXS[:CONTROL_N], T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(T_IDXS[:CONTROL_N], T_IDXS_MPC[:-1], self.mpc.j_solution)

    self.fcw = self.mpc.crash_cnt > 5
    if self.fcw:
      cloudlog.info("FCW triggered")

    a_prev = self.a_desired
    self.a_desired = float(interp(DT_MDL, T_IDXS[:CONTROL_N], self.a_desired_trajectory))
    self.v_desired_filter.x += DT_MDL * (self.a_desired + a_prev) / 2.0

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')
    plan_send.valid = sm.all_checks(service_list=['carState', 'controlsState'])

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime / 1e9) - sm.logMonoTime['modelV2']

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    try:
      longitudinalPlan.hasLead = bool(sm['radarState'].leadOne.status)
    except Exception:
      longitudinalPlan.hasLead = False

    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    pm.send('longitudinalPlan', plan_send)
