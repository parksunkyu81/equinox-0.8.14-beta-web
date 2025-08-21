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


LON_MPC_STEP = 0.2  # first step is 0.2s
AWARENESS_DECEL = -0.2  # car smoothly decel at .2m/s^2 when user is distracted

# 가속도를 낮추어 엑셀 사용을 최소화합니다.
"""
음수 값은 "얼마나 강하게 감속할 수 있는지"를 의미

값이 크게 음수일수록 → 더 급제동 허용

앞차를 따라갈 때(FOLLOWING)는 더 큰 음수 허용 (급정지 상황 대비)

일반 크루즈에서는 마이너스 값이 적어서 급제동을 줄이고 승차감을 유지

스로틀을 완전히 놓았을 때 차량이 얼마만큼 감속(엔진브레이크)할 수 있느냐를
"""

# 감속(엔진브레이크) – 항상 최대 엔진브레이크
_A_CRUISE_MIN_V_FOLLOWING = [-2.5, -2.5, -2.5, -2.5, -2.5]  # 앞차 있을 때
_A_CRUISE_MIN_V           = [-2.5, -2.5, -2.5, -2.5, -2.5]  # 앞차 없을 때
_A_CRUISE_MIN_BP          = [0., 15., 30., 55., 85.]

# ------------------------------
# 가속 – 저속일 땐 약간 빠릿, 고속일수록 점점 완만
# ------------------------------

"""
# 앞차 있을 때 (더 보수적/부드럽게)
_A_CRUISE_MAX_V_FOLLOWING = [
    0.90,  # 0~10 km/h
    0.85,  # 10~20
    0.80,  # 20~30
    0.70,  # 30~40
    0.65,  # 40~50
    0.60,  # 50~60
    0.55,  # 60~70
    0.50,  # 70~80
    0.45,  # 80~90
    0.40,  # 90~100
    0.35   # 100+
]
"""

# 앞차 있을 때 (더 보수적/부드럽게) → 기존보다 +10%
_A_CRUISE_MAX_V_FOLLOWING = [
    0.97,  # 0~10 km/h
    0.92,  # 10~20
    0.86,  # 20~30
    0.76,  # 30~40
    0.74,  # 40~50 (+5%)
    0.68,  # 50~60 (+5%)
    0.59,  # 60~70 (기존 유지)
    0.59,  # 70~80 (+10%)
    0.54,  # 80~90 (+10%)
    0.47,  # 90~100 (+10%)
    0.42   # 100+ (+10%)
]

"""
# 앞차 없을 때 (약간 더 민첩, 하지만 30km/h 이후부터 급가속 방지)
_A_CRUISE_MAX_V = [
    1.00,  # 0~10 km/h → 스타트 약간 빠릿
    0.95,  # 10~20
    0.90,  # 20~30
    0.80,  # 30~40
    0.75,  # 40~50
    0.70,  # 50~60
    0.65,  # 60~70
    0.60,  # 70~80
    0.55,  # 80~90
    0.50,  # 90~100
    0.45   # 100+
]"""

# 앞차 없을 때 (약간 더 민첩, 하지만 30km/h 이후부터 급가속 방지) → 기존보다 +10%
_A_CRUISE_MAX_V = [
    1.08,  # 0~10 km/h
    1.03,  # 10~20
    0.97,  # 20~30
    0.86,  # 30~40
    0.85,  # 40~50 (+5%)
    0.80,  # 50~60 (+5%)
    0.70,  # 60~70 (기존 유지)
    0.72,  # 70~80 (+10%)
    0.65,  # 80~90 (+10%)
    0.59,  # 90~100 (+10%)
    0.54   # 100+ (+10%)
]

_A_CRUISE_MAX_BP = [0., 10., 20., 30., 40., 50., 60., 70., 80., 90., 100.]

"""# 총 가속 제한 (급가속/급제동 억제)
_A_TOTAL_MAX_V  = [1.2, 1.6, 2.0]   # 최대 감속 확보 위해 살짝 줄임
_A_TOTAL_MAX_BP = [0., 25., 55.]
"""
# 총 가속 제한 (급가속/급제동 억제) → 기존보다 +10%
_A_TOTAL_MAX_V  = [1.30, 1.73, 2.16]
_A_TOTAL_MAX_BP = [0., 25., 55.]

def calc_cruise_accel_limits(v_ego):
  try:
    v_ego_kph = v_ego * CV.MS_TO_KPH  # m/s -> kph 변환

    # 최소 가속도 (엔진브레이크 강하게)
    a_cruise_min = interp(v_ego_kph, _A_CRUISE_MIN_BP, _A_CRUISE_MIN_V)

    # 최대 가속도 (앞차 유무별)
    a_cruise_max_follow = interp(v_ego_kph, _A_CRUISE_MAX_BP, _A_CRUISE_MAX_V_FOLLOWING)
    a_cruise_max_normal = interp(v_ego_kph, _A_CRUISE_MAX_BP, _A_CRUISE_MAX_V)  # ← 여기 고침
    a_cruise_max = min(a_cruise_max_follow, a_cruise_max_normal)

  except NameError:
    # 정의 누락 등 문제가 있을 경우의 안전 기본값
    a_cruise_min = -3.0
    a_cruise_max = 0.5

  return [a_cruise_min, a_cruise_max]


def limit_accel_in_turns(v_ego, angle_steers, a_target, CP):
  v_ego_kph = v_ego * CV.MS_TO_KPH  # m/s -> kph
  a_total_max = interp(v_ego_kph, _A_TOTAL_MAX_BP, _A_TOTAL_MAX_V)
  a_y = v_ego ** 2 * angle_steers * CV.DEG_TO_RAD / (CP.steerRatio * CP.wheelbase)
  a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.))
  return [a_target[0], min(a_target[1], a_x_allowed)]


def limit_stop_acceleration(v_ego, a_target):
    if v_ego < 0.5:  # 감속을 부드럽게 조정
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

    accel_limits = calc_cruise_accel_limits(v_ego)
    accel_limits_turns = limit_accel_in_turns(v_ego, sm['carState'].steeringAngleDeg, accel_limits, self.CP)
    if force_slow_decel:
      accel_limits_turns[1] = min(accel_limits_turns[1], AWARENESS_DECEL)
      accel_limits_turns[0] = min(accel_limits_turns[0], accel_limits_turns[1])
    accel_limits_turns[0] = min(accel_limits_turns[0], self.a_desired + 0.05)
    accel_limits_turns[1] = max(accel_limits_turns[1], self.a_desired - 0.05)

    accel_limits_turns[1] = limit_stop_acceleration(v_ego, accel_limits_turns[1])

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

    longitudinalPlan.hasLead = sm['radarState'].leadOne.status
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    pm.send('longitudinalPlan', plan_send)