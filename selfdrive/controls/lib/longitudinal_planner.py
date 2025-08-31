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

# =========================================================
# 모드별 가속 상한 테이블 (ECO / NORMAL / SPORT)
#  - accel_min(감속 한계)은 아래 상수 로직으로만 결정한다!
#  - 여기서는 accel_max만 사용한다.
# =========================================================
MODE_TABLES = {
  "ECO": {
    "A_CRUISE_MAX_BP": [0., 10., 20., 30., 40., 55., 70., 85., 100.],
    "A_CRUISE_MAX_V_NOLEAD": [1.00, 0.95, 0.90, 0.80, 0.78, 0.72, 0.65, 0.65, 0.60],
    "A_CRUISE_MAX_V_FOLLOW": [0.90, 0.85, 0.80, 0.72, 0.70, 0.65, 0.58, 0.58, 0.52],

    "A_TOTAL_MAX_BP": [0., 25., 55.],
    "A_TOTAL_MAX_V": [1.30, 1.70, 2.10],
  },

  "NORMAL": {
    "A_CRUISE_MAX_BP": [0., 10., 20., 30., 40., 55., 70., 85., 100.],
    "A_CRUISE_MAX_V_NOLEAD": [1.15, 1.10, 1.00, 0.90, 0.88, 0.82, 0.75, 0.75, 0.70],
    "A_CRUISE_MAX_V_FOLLOW": [1.00, 0.95, 0.90, 0.82, 0.80, 0.75, 0.68, 0.68, 0.62],

    "A_TOTAL_MAX_BP": [0., 25., 55.],
    "A_TOTAL_MAX_V": [1.55, 1.95, 2.35],
  },

  "SPORT": {
    "A_CRUISE_MAX_BP": [0., 10., 20., 30., 40., 55., 70., 85., 100.],
    "A_CRUISE_MAX_V_NOLEAD": [1.30, 1.25, 1.15, 1.00, 0.98, 0.92, 0.85, 0.85, 0.78],
    "A_CRUISE_MAX_V_FOLLOW": [1.15, 1.10, 1.00, 0.92, 0.88, 0.82, 0.74, 0.74, 0.68],

    "A_TOTAL_MAX_BP": [0., 25., 55.],
    "A_TOTAL_MAX_V": [1.85, 2.30, 2.70],
  },

  "TRAFFIC": {
    "A_CRUISE_MAX_BP": [0., 10., 20., 30., 40., 55., 70., 85., 100.],

    # 앞차 없을 때 → NORMAL보다 살짝 억제
    "A_CRUISE_MAX_V_NOLEAD": [1.10, 1.05, 0.95, 0.88, 0.85, 0.80, 0.72, 0.72, 0.68],

    # 앞차 있을 때 → SPORT와 NORMAL 사이 (타이트 추종)
    "A_CRUISE_MAX_V_FOLLOW": [1.20, 1.15, 1.05, 0.95, 0.92, 0.88, 0.80, 0.80, 0.74],

    # 전체 가속 한계 (출발 부스트 & 정체 대응)
    "A_TOTAL_MAX_BP": [0., 25., 55.],
    "A_TOTAL_MAX_V": [1.65, 2.05, 2.45],
  },

}

# =========================================================
# accel_min(엔진브레이크) 상수 정책
# - 저속(<20): 항상 강하게  -3.8
# - 중속(20~<90): 앞차 있으면 -3.8 / 없으면 -3.5
# - 고속(>=90):   항상 부드럽게 -3.5
# =========================================================
A_MIN_STRONG = -3.8
A_MIN_SOFT   = -3.5
LOW_KPH      = 20.0
HIGH_KPH     = 90.0


def _clip_profile(name: str) -> str:
  if name in MODE_TABLES:
    return name
  return "ECO"


def get_accel_profile() -> str:
  # Params().put("AccelControl", "ECO"|"NORMAL"|"SPORT")
  val = Params().get("AccelControl", encoding="utf8")
  if not val:
    return "ECO"
  return _clip_profile(val)


def engine_brake_min(v_ego_kph: float, has_lead: bool) -> float:
  if v_ego_kph < LOW_KPH:
    return A_MIN_STRONG
  if v_ego_kph < HIGH_KPH:
    return A_MIN_STRONG if has_lead else A_MIN_SOFT
  return A_MIN_SOFT


def calc_cruise_accel_limits(v_ego: float, has_lead: bool):
  """
  accel_min: 상수 정책(위 engine_brake_min)만 사용
  accel_max: 모드 테이블 사용, 앞차/무앞차 중 작은 값
  """
  profile = get_accel_profile()
  tbl = MODE_TABLES[profile]

  try:
    v_ego_kph = v_ego * CV.MS_TO_KPH

    # ---- accel_min (상수 정책) ----
    a_cruise_min = engine_brake_min(v_ego_kph, has_lead)

    # ---- accel_max (테이블) ----
    a_cruise_max_follow = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_FOLLOW"])
    a_cruise_max_nolead = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_NOLEAD"])
    a_cruise_max = min(a_cruise_max_follow, a_cruise_max_nolead)

  except Exception as e:
    cloudlog.error(f"Accel table error: {e}")
    a_cruise_min = -3.0
    a_cruise_max = 0.5

  return [a_cruise_min, a_cruise_max]


def limit_accel_in_turns(v_ego, angle_steers, a_target, CP):
  """
  횡가속 한계 내에서 a_max를 제한.
  모드별 A_TOTAL_MAX_* 테이블을 사용.
  """
  profile = get_accel_profile()
  tbl = MODE_TABLES[profile]

  v_ego_kph = v_ego * CV.MS_TO_KPH
  a_total_max = interp(v_ego_kph, tbl["A_TOTAL_MAX_BP"], tbl["A_TOTAL_MAX_V"])
  a_y = v_ego ** 2 * angle_steers * CV.DEG_TO_RAD / (CP.steerRatio * CP.wheelbase)
  a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.))
  return [a_target[0], min(a_target[1], a_x_allowed)]


def limit_stop_acceleration(v_ego, a_target):
  """
  극저속에서 의도치 않은 추가 감속을 조금 완화.
  """
  if v_ego < 0.5:
    a_target = max(a_target, AWARENESS_DECEL / 2)
  return a_target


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

    v_cruise_kph = sm['controlsState'].vCruise
    v_cruise_kph = min(v_cruise_kph, V_CRUISE_MAX)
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

    # ----- 가/감속 한계 계산 -----
    accel_limits = calc_cruise_accel_limits(v_ego, has_lead)
    accel_limits_turns = limit_accel_in_turns(v_ego, sm['carState'].steeringAngleDeg, accel_limits, self.CP)

    if force_slow_decel:
      accel_limits_turns[1] = min(accel_limits_turns[1], AWARENESS_DECEL)
      accel_limits_turns[0] = min(accel_limits_turns[0], accel_limits_turns[1])

    # jerk smoothing guard
    accel_limits_turns[0] = min(accel_limits_turns[0], self.a_desired + 0.05)
    accel_limits_turns[1] = max(accel_limits_turns[1], self.a_desired - 0.05)

    # 정지 근처 완화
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
    self.v_desired_filter.x = self.v_desired_filter.x + DT_MDL * (self.a_desired + a_prev) / 2.0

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
