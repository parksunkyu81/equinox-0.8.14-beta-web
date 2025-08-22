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
- 저속 시내(0~40 km/h): 엔진 브레이크와 가속이 부드럽게 적용 → 엑셀 최소 개입
- 중속(40~70 km/h): 점진적 가속과 거리 기반 엔진 브레이크 → 자연스러운 운전
- 고속(70~120 km/h): 급가속 억제, 안전거리 유지

그래프를 보면 0~120 km/h 구간에서 엑셀 개입 없이도 편안하게 운전할 수 있는 흐름이 한눈에 보입니다.

[0~40 km/h]

앞차 있든 없든 최소 감속(Min V)이 거의 -0.5~ -1.0 수준 → 엔진 브레이크가 약하게 작용, 자연 가속 가능
최대 가속(Max V)도 0.76~1.08 수준 → 출발·정지 반복 시 엑셀 거의 안 밟아도 무리 없음

[40~85 km/h]

점진적 엔진 브레이크와 최대 가속 제한이 조합되어 → 브레이크를 수동으로 밟는 구간과 자연스럽게 연결

[85~120 km/h]

고속 구간에서는 총 가속 제한(Total Max V)이 2.16 → 급가속 억제, 안전거리 확보

즉, 저속 시내주행(0~40 km/h)에서는 엔진 브레이크가 약하게 적용되어 엑셀 개입을 최소화하면서, 
중·고속 구간에서는 점진적 감속/가속으로 안전성을 확보하도록 튜닝된 상태입니다.

"""

# 앞차 있을 때: 부드러운 엔진 브레이크, 저속에서는 거의 체감 안됨
_A_CRUISE_MIN_V_FOLLOWING = [
    -0.5,  # 0~10 km/h
    -0.5,  # 10~20
    -0.5,  # 20~30
    -0.5,  # 30~40
    -0.7,  # 40~55
    -1.0,  # 55~70
    -1.5,  # 70~85
    -2.0,  # 85~100
    -2.3,  # 100~120
]

# 앞차 없을 때: 엔진 브레이크 강도 조금 더 강함, 안전거리 확보 목적
_A_CRUISE_MIN_V = [
    -0.5,  # 0~10 km/h
    -0.7,  # 10~20
    -1.0,  # 20~30
    -1.0,  # 30~40
    -1.5,  # 40~55
    -2.0,  # 55~70
    -2.2,  # 70~85
    -2.5,  # 85~100
    -2.5,  # 100~120
]

# 속도 구간(Break Point, km/h)
_A_CRUISE_MIN_BP = [0., 10., 20., 30., 40., 55., 70., 85., 100., 120.]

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

# 앞차 있을 때: 부드럽게, 저속 자연 가속, 고속 안전거리 유지
_A_CRUISE_MAX_V_FOLLOWING = [
    0.97,  # 0~10 km/h → 정지-출발 반복 자연스럽게
    0.92,  # 10~20
    0.86,  # 20~30
    0.76,  # 30~40
    0.74,  # 40~55
    0.68,  # 55~70
    0.59,  # 70~85
    0.59,  # 85~100
    0.54,  # 100~120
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

# 앞차 없을 때: 저속 약간 빠릿, 고속 점진적 가속
_A_CRUISE_MAX_V = [
    1.08,  # 0~10 km/h → 스타트 약간 빠릿
    1.03,  # 10~20
    0.97,  # 20~30
    0.86,  # 30~40
    0.85,  # 40~55
    0.80,  # 55~70
    0.70,  # 70~85
    0.72,  # 85~100
    0.65,  # 100~120
]

# 속도 구간(Break Point, km/h)
_A_CRUISE_MAX_BP = [0., 10., 20., 30., 40., 55., 70., 85., 100., 120.]

"""# 총 가속 제한 (급가속/급제동 억제)
_A_TOTAL_MAX_V  = [1.2, 1.6, 2.0]   # 최대 감속 확보 위해 살짝 줄임
_A_TOTAL_MAX_BP = [0., 25., 55.]
"""


# 급가속/급제동 억제, 저속에서 조금 여유, 고속에서 안전 확보
_A_TOTAL_MAX_V  = [
    1.35,  # 0~25 km/h → 저속, 스타트 자연스러움
    1.73,  # 25~55 km/h → 시내/중속, 점진적 가속
    2.16   # 55~120 km/h → 고속, 급가속 억제
]
# 속도 구간(Break Point, km/h)
_A_TOTAL_MAX_BP = [0., 25., 55., 120.]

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