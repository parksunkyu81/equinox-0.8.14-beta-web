#!/usr/bin/env python3
import math
import numpy as np
from common.numpy_fast import interp, clip
import cereal.messaging as messaging
from common.conversions import Conversions as CV
from common.filter_simple import FirstOrderFilter
from common.realtime import DT_MDL, DT_CTRL, sec_since_boot
from selfdrive.modeld.constants import T_IDXS
from selfdrive.controls.lib.longcontrol import LongCtrlState
from selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc
from selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from selfdrive.controls.lib.drive_helpers import V_CRUISE_MAX, CONTROL_N, apply_deadzone
from selfdrive.swaglog import cloudlog
from common.params import Params
from cereal import car
from selfdrive.controls.lib.pid import PIDController
from selfdrive.controls.lib.dynamic_follow import DynamicFollow

# =============================================================================
# 상수
# =============================================================================
LON_MPC_STEP = 0.2
AWARENESS_DECEL = -0.2

# ISO limits for safety (used as hard clip for feedforward)
ACCEL_MIN_ISO = -3.5
ACCEL_MAX_ISO = 2.0

# Engine-brake policy constants (사용자 요청 반영)
A_MIN_STRONG = -3.8
A_MIN_SOFT = -3.5
LOW_KPH = 20.0
HIGH_KPH = 90.0

# =============================================================================
# 모드별 accel_max 테이블 (ECO / NORMAL / SPORT)
# =============================================================================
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
}

# =============================================================================
# Helpers: 프로필, 엔진브레이크 정책, 테이블 계산
# =============================================================================
def _clip_profile(name: str) -> str:
  if not name:
    return "ECO"
  name_u = name.upper()
  return name_u if name_u in MODE_TABLES else "ECO"

def get_accel_profile() -> str:
  # Params().put("AccelControl", "ECO"|"NORMAL"|"SPORT")
  try:
    val = Params().get("AccelControl", encoding="utf8")
  except Exception:
    val = None
  return _clip_profile(val)

def engine_brake_min(v_ego_kph: float, has_lead: bool) -> float:
  # 정책:
  # - v < 20 kph : 항상 강하게 -3.8
  # - 20 <= v < 90 : 앞차 있으면 -3.8, 없으면 -3.5 (보간: 20~80 구간 보간 요구 -> 여기선 보간을 LongControl에서 사용)
  # - v >= 90 : -3.5 (부드럽게)
  if v_ego_kph < LOW_KPH:
    return A_MIN_STRONG
  if v_ego_kph < HIGH_KPH:
    return A_MIN_STRONG if has_lead else A_MIN_SOFT
  return A_MIN_SOFT

def calc_cruise_accel_limits(v_ego: float, has_lead: bool):
  """
  반환: [a_min, a_max]
   - a_min: 위 상수 정책(엔진브레이크) 사용 (최종 neg_limit은 LongControl에서 더 엄격하게 덮어쓸 수 있음)
   - a_max: MODE_TABLES에서 앞차/무앞차 중 작은 값
  """
  profile = get_accel_profile()
  tbl = MODE_TABLES[profile]

  try:
    v_ego_kph = v_ego * CV.MS_TO_KPH

    # accel_min: 상수 정책
    a_cruise_min = engine_brake_min(v_ego_kph, has_lead)

    # accel_max: 테이블에서 앞차/무앞차 값을 계산하고 더 보수적인(작은) 값 선택
    a_cruise_max_follow = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_FOLLOW"])
    a_cruise_max_nolead = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_NOLEAD"])
    a_cruise_max = min(a_cruise_max_follow, a_cruise_max_nolead)

  except Exception as e:
    cloudlog.error(f"Accel table error: {e}")
    a_cruise_min = -3.0
    a_cruise_max = 0.5

  return [a_cruise_min, a_cruise_max]

def limit_accel_in_turns(v_ego, angle_steers, a_target, CP):
  profile = get_accel_profile()
  tbl = MODE_TABLES[profile]

  v_ego_kph = v_ego * CV.MS_TO_KPH
  a_total_max = interp(v_ego_kph, tbl["A_TOTAL_MAX_BP"], tbl["A_TOTAL_MAX_V"])
  a_y = v_ego ** 2 * angle_steers * CV.DEG_TO_RAD / (CP.steerRatio * CP.wheelbase)
  a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.))
  return [a_target[0], min(a_target[1], a_x_allowed)]

def limit_stop_acceleration(v_ego, a_target):
  if v_ego < 0.5:
    a_target = max(a_target, AWARENESS_DECEL / 2)
  return a_target

# =============================================================================
# Planner (MPC) - 기존 구조 보존
# =============================================================================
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

    # has lead?
    try:
      has_lead = bool(sm['radarState'].leadOne.status)
    except Exception:
      has_lead = False

    accel_limits = calc_cruise_accel_limits(v_ego, has_lead)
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

    try:
      longitudinalPlan.hasLead = bool(sm['radarState'].leadOne.status)
    except Exception:
      longitudinalPlan.hasLead = False

    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    pm.send('longitudinalPlan', plan_send)

# =============================================================================
# LongControl (PID) - 감속(neg_limit) 고정 정책 통합
# =============================================================================
# Use the LongCtrlState imported from selfdrive.controls.lib.longcontrol

def long_control_state_trans(CP, active, long_control_state, v_ego, v_target,
                             v_target_future, brake_pressed, cruise_standstill):
  """Update longitudinal control state machine (duplicate safe version used by LongControl)"""
  accelerating = v_target_future > v_target
  stopping_condition = (v_ego < 2.0 and cruise_standstill) or \
                       (v_ego < CP.vEgoStopping and
                        (v_target_future < CP.vEgoStopping and not accelerating))

  starting_condition = v_target_future > CP.vEgoStarting and accelerating and not cruise_standstill

  if not active:
    long_control_state = LongCtrlState.off

  else:
    if long_control_state == LongCtrlState.off:
      long_control_state = LongCtrlState.pid

    elif long_control_state == LongCtrlState.pid:
      if stopping_condition:
        long_control_state = LongCtrlState.stopping

    elif long_control_state == LongCtrlState.stopping:
      if starting_condition:
        long_control_state = LongCtrlState.pid

  return long_control_state

class LongControl:
  def __init__(self, CP):
    self.CP = CP
    self.long_control_state = LongCtrlState.off
    self.pid = PIDController((CP.longitudinalTuning.kpBP, CP.longitudinalTuning.kpV),
                             (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             k_f=CP.longitudinalTuning.kf, rate=1 / DT_CTRL)
    self.v_pid = 0.0
    self.last_output_accel = 0.0
    self.df = DynamicFollow()
    # ensure sng flags exist
    self.sng_boost_active = False
    self.sng_boost_start = 0.0
    self.sng_boost_duration = 0.0

  def reset(self, v_pid):
    self.pid.reset()
    self.v_pid = v_pid

  def update(self, active, CS, long_plan, accel_limits, t_since_plan):
    # 1) Interp control trajectory
    speeds = long_plan.speeds
    if len(speeds) == CONTROL_N:
      v_target = interp(t_since_plan, T_IDXS[:CONTROL_N], speeds)
      a_target = interp(t_since_plan, T_IDXS[:CONTROL_N], long_plan.accels)

      v_target_lower = interp(self.CP.longitudinalActuatorDelayLowerBound + t_since_plan,
                              T_IDXS[:CONTROL_N], speeds)
      a_target_lower = 2 * (v_target_lower - v_target) / self.CP.longitudinalActuatorDelayLowerBound - a_target

      v_target_upper = interp(self.CP.longitudinalActuatorDelayUpperBound + t_since_plan,
                              T_IDXS[:CONTROL_N], speeds)
      a_target_upper = 2 * (v_target_upper - v_target) / self.CP.longitudinalActuatorDelayUpperBound - a_target

      a_target = min(a_target_lower, a_target_upper)
      v_target_future = speeds[-1]
    else:
      v_target = 0.0
      v_target_future = 0.0
      a_target = 0.0

    # Clip feedforward by ISO safety
    a_target = clip(a_target, ACCEL_MIN_ISO, ACCEL_MAX_ISO)

    # PID limits: pos_limit = accel_max (from planner), neg_limit = our fixed policy
    accel_min_in, accel_max = accel_limits

    # Determine whether planner/long_plan indicates lead:
    has_lead = False
    try:
      has_lead = bool(long_plan.hasLead)
    except Exception:
      # fallback: try controlsState / radarState not available here
      has_lead = False

    # Apply neg_limit policy:
    if has_lead:
      neg_limit = A_MIN_STRONG
    else:
      v_kph = CS.vEgo * CV.MS_TO_KPH
      if v_kph <= 20.0:
        neg_limit = A_MIN_STRONG
      elif v_kph >= 80.0:
        neg_limit = A_MIN_SOFT
      else:
        neg_limit = interp(v_kph, [20.0, 80.0], [A_MIN_STRONG, A_MIN_SOFT])
    # Apply to PID controller
    self.pid.neg_limit = float(neg_limit)
    self.pid.pos_limit = float(accel_max)

    # 2) State machine
    output_accel = self.last_output_accel
    self.long_control_state = long_control_state_trans(
      self.CP, active, self.long_control_state, CS.vEgo,
      v_target, v_target_future, CS.brakePressed, CS.cruiseState.standstill
    )

    if self.long_control_state == LongCtrlState.off or CS.gasPressed or CS.brakePressed:
      self.reset(CS.vEgo)
      output_accel = 0.0
      self.sng_boost_active = False

    elif self.long_control_state == LongCtrlState.pid:
      self.v_pid = v_target
      prevent_overshoot = (
        not self.CP.stoppingControl and
        CS.vEgo < 1.5 and
        v_target_future < 0.7 and
        v_target_future < self.v_pid
      )
      deadzone = interp(CS.vEgo, self.CP.longitudinalTuning.deadzoneBP,
                        self.CP.longitudinalTuning.deadzoneV)
      freeze_integrator = prevent_overshoot

      error = self.v_pid - CS.vEgo
      error_deadzone = apply_deadzone(error, deadzone)
      output_accel = self.pid.update(
        error_deadzone, speed=CS.vEgo, feedforward=a_target,
        freeze_integrator=freeze_integrator
      )

      if prevent_overshoot:
        output_accel = min(output_accel, 0.0)

    elif self.long_control_state == LongCtrlState.stopping:
      if not CS.standstill or output_accel > self.CP.stopAccel:
        output_accel -= self.CP.stoppingDecelRate * DT_CTRL
      output_accel = clip(output_accel, self.pid.neg_limit, accel_max)
      self.reset(CS.vEgo)

    # 3) SNG boost for smooth initial acceleration
    now = sec_since_boot()
    if not CS.standstill and CS.vEgo < (10.0 / CV.KPH_TO_MS):
      if not self.sng_boost_active:
        self.sng_boost_active = True
        self.sng_boost_start = now
        self.sng_boost_duration = 2.0
      if self.sng_boost_active:
        t = now - self.sng_boost_start
        if t < self.sng_boost_duration:
          boost_gain = 0.6 * np.sin((t / self.sng_boost_duration) * (np.pi / 2))
          output_accel = min(output_accel + boost_gain, accel_max)
        else:
          self.sng_boost_active = False
    else:
      self.sng_boost_active = False

    # 4) Final clip and return
    self.last_output_accel = output_accel
    final_accel = clip(output_accel, self.pid.neg_limit, accel_max)
    return final_accel
