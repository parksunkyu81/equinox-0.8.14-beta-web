#!/usr/bin/env python3
import math
import numpy as np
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
        "A_CRUISE_MAX_V_NOLEAD": [0.907, 0.864, 0.837, 0.727, 0.704, 0.696,0.72, 0.73, 0.73, 0.71, 0.71],
        "A_CRUISE_MAX_V_FOLLOW": [0.818, 0.769, 0.726, 0.650, 0.642, 0.631,
                                  0.66, 0.67, 0.67, 0.64, 0.64],
        "A_TOTAL_MAX_BP": [0, 25, 50, 70, 100],
        "A_TOTAL_MAX_V": [1.324, 1.779, 1.95, 2.10, 2.12]
    },
    "NORMAL": {
         "A_CRUISE_MAX_BP": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
         "A_CRUISE_MAX_V_NOLEAD": [1.163, 1.107, 1.045, 0.906, 0.881, 0.875, 0.90, 0.92, 0.92, 0.89, 0.89],
         "A_CRUISE_MAX_V_FOLLOW": [1.007, 0.961, 0.915, 0.835, 0.805, 0.818, 0.84, 0.85, 0.85, 0.82, 0.82],
         "A_TOTAL_MAX_BP": [0, 25, 50, 70, 100],
         "A_TOTAL_MAX_V": [1.627, 2.122, 2.30, 2.48, 2.50]
    },
    "SPORT": {
        "A_CRUISE_MAX_BP": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "A_CRUISE_MAX_V_NOLEAD": [1.449, 1.390, 1.312, 1.111, 1.088, 1.018, 1.05, 1.07, 1.07, 1.03, 1.03],
        "A_CRUISE_MAX_V_FOLLOW": [1.274, 1.228, 1.145, 0.975, 0.960, 0.894, 0.93, 0.95, 0.95, 0.91, 0.91],
        "A_TOTAL_MAX_BP": [0, 25, 50, 70, 100],
        "A_TOTAL_MAX_V": [2.069, 2.590, 2.80, 3.00, 3.02]
    },
    "TRAFFIC": {
      "A_CRUISE_MAX_BP": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
      "A_CRUISE_MAX_V_NOLEAD": [1.195, 1.141, 1.071, 0.928, 0.910, 0.850, 0.87, 0.88, 0.88, 0.85, 0.85],
      "A_CRUISE_MAX_V_FOLLOW": [1.305, 1.242, 1.152, 0.983, 0.899, 0.847, 0.87, 0.88, 0.88, 0.84, 0.84],
      "A_TOTAL_MAX_BP": [0, 25, 50, 70, 100],
      "A_TOTAL_MAX_V": [1.713, 2.166, 2.34, 2.50, 2.52]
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
  profile = get_accel_profile()
  v_ego_kph = v_ego * CV.MS_TO_KPH

  # ---- accel_min ----
  a_cruise_min = engine_brake_min(v_ego_kph, has_lead)

  # ---- accel_max ----
  if profile == "AUTO":
      # 운전자 스타일 Params 반영 (0.7~1.2)
      try:
          style_val = float(Params().get("DriverAccelStyle", encoding="utf8"))
      except Exception:
          style_val = 1.0
      tbl = MODE_TABLES["TRAFFIC"]  # AUTO 모드일 경우, 기본은 "TRAFFIC" 테이블 사용
      a_cruise_max_follow = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_FOLLOW"])
      a_cruise_max_nolead = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_NOLEAD"])
      a_cruise_max = min(a_cruise_max_follow, a_cruise_max_nolead) * style_val  # style_val 곱해서 운전자 성향 반영
  else:
      tbl = MODE_TABLES[profile]  # 운전자 성향은 반영하지 않음
      a_cruise_max_follow = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_FOLLOW"])
      a_cruise_max_nolead = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_NOLEAD"])
      a_cruise_max = min(a_cruise_max_follow, a_cruise_max_nolead)

  return [a_cruise_min, a_cruise_max]

def limit_accel_in_turns(v_ego, angle_steers, a_target, CP):
  profile = get_accel_profile()
  tbl = MODE_TABLES["TRAFFIC"] if profile=="AUTO" else MODE_TABLES[profile]
  v_ego_kph = v_ego * CV.MS_TO_KPH
  a_total_max = interp(v_ego_kph, tbl["A_TOTAL_MAX_BP"], tbl["A_TOTAL_MAX_V"])
  a_y = v_ego ** 2 * angle_steers * CV.DEG_TO_RAD / (CP.steerRatio * CP.wheelbase)
  a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.))
  return [a_target[0], min(a_target[1], a_x_allowed)]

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

  def update(self, sm):
    v_ego = sm['carState'].vEgo
    v_cruise_kph = min(sm['controlsState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off
    force_slow_decel = sm['controlsState'].forceDecel
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['controlsState'].enabled
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.a_desired = 0.0

    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # ----- 앞차 유무 -----
    try:
      has_lead = bool(sm['radarState'].leadOne.status)
    except Exception:
      has_lead = False

    # ----- 가/감속 한계 -----
    accel_limits = calc_cruise_accel_limits(v_ego, has_lead)
    accel_limits_turns = limit_accel_in_turns(v_ego, sm['carState'].steeringAngleDeg, accel_limits, self.CP)

    if force_slow_decel:
      accel_limits_turns[1] = min(accel_limits_turns[1], AWARENESS_DECEL)
      accel_limits_turns[0] = min(accel_limits_turns[0], accel_limits_turns[1])

    accel_limits_turns[0] = min(accel_limits_turns[0], self.a_desired + 0.05)
    accel_limits_turns[1] = max(accel_limits_turns[1], self.a_desired - 0.05)
    accel_limits_turns[1] = limit_stop_acceleration(v_ego, accel_limits_turns[1])

    # ----- MPC -----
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
