from cereal import car
from common.numpy_fast import clip, interp
from common.realtime import DT_CTRL
from selfdrive.controls.lib.drive_helpers import CONTROL_N, apply_deadzone
from selfdrive.controls.lib.pid import PIDController
from selfdrive.modeld.constants import T_IDXS
from selfdrive.controls.lib.dynamic_follow import DynamicFollow
from common.realtime import sec_since_boot

LongCtrlState = car.CarControl.Actuators.LongControlState

# As per ISO 15622:2018 for all speeds
ACCEL_MIN_ISO = -3.5  # m/s^2
ACCEL_MAX_ISO = 2.0  # m/s^2


def long_control_state_trans(CP, active, long_control_state, v_ego, v_target,
                             v_target_future, brake_pressed, cruise_standstill):
  """Update longitudinal control state machine"""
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
    self.long_control_state = LongCtrlState.off  # initialized to off
    self.pid = PIDController((CP.longitudinalTuning.kpBP, CP.longitudinalTuning.kpV),
                             (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             k_f=CP.longitudinalTuning.kf, rate=1 / DT_CTRL)
    self.v_pid = 0.0
    self.last_output_accel = 0.0
    self.df = DynamicFollow()

  def reset(self, v_pid):
    """Reset PID controller and change setpoint"""
    self.pid.reset()
    self.v_pid = v_pid

  """def update(self, active, CS, long_plan, accel_limits, t_since_plan):
    # Interp control trajectory
    speeds = long_plan.speeds
    if len(speeds) == CONTROL_N:
      v_target = interp(t_since_plan, T_IDXS[:CONTROL_N], speeds)
      a_target = interp(t_since_plan, T_IDXS[:CONTROL_N], long_plan.accels)

      v_target_lower = interp(self.CP.longitudinalActuatorDelayLowerBound + t_since_plan, T_IDXS[:CONTROL_N], speeds)
      a_target_lower = 2 * (v_target_lower - v_target) / self.CP.longitudinalActuatorDelayLowerBound - a_target

      v_target_upper = interp(self.CP.longitudinalActuatorDelayUpperBound + t_since_plan, T_IDXS[:CONTROL_N], speeds)
      a_target_upper = 2 * (v_target_upper - v_target) / self.CP.longitudinalActuatorDelayUpperBound - a_target
      a_target = min(a_target_lower, a_target_upper)

      v_target_future = speeds[-1]
    else:
      v_target = 0.0
      v_target_future = 0.0
      a_target = 0.0

    # TODO: This check is not complete and needs to be enforced by MPC
    a_target = clip(a_target, ACCEL_MIN_ISO, ACCEL_MAX_ISO)

    self.pid.neg_limit = accel_limits[0]
    self.pid.pos_limit = accel_limits[1]

    # Update state machine
    output_accel = self.last_output_accel
    self.long_control_state = long_control_state_trans(self.CP, active, self.long_control_state, CS.vEgo,
                                                       v_target, v_target_future, CS.brakePressed,
                                                       CS.cruiseState.standstill)

    if self.long_control_state == LongCtrlState.off or CS.gasPressed or CS.brakePressed:
      self.reset(CS.vEgo)
      output_accel = 0.

    # tracking objects and driving
    elif self.long_control_state == LongCtrlState.pid:
      self.v_pid = v_target

      # Toyota starts braking more when it thinks you want to stop
      # Freeze the integrator so we don't accelerate to compensate, and don't allow positive acceleration
      prevent_overshoot = not self.CP.stoppingControl and CS.vEgo < 1.5 and v_target_future < 0.7 and v_target_future < self.v_pid
      deadzone = interp(CS.vEgo, self.CP.longitudinalTuning.deadzoneBP, self.CP.longitudinalTuning.deadzoneV)
      freeze_integrator = prevent_overshoot

      error = self.v_pid - CS.vEgo
      error_deadzone = apply_deadzone(error, deadzone)
      output_accel = self.pid.update(error_deadzone, speed=CS.vEgo, feedforward=a_target, freeze_integrator=freeze_integrator)

      if prevent_overshoot:
        output_accel = min(output_accel, 0.0)

    # Intention is to stop, switch to a different brake control until we stop
    elif self.long_control_state == LongCtrlState.stopping:
      # Keep applying brakes until the car is stopped
      if not CS.standstill or output_accel > self.CP.stopAccel:
        output_accel -= self.CP.stoppingDecelRate * DT_CTRL
      output_accel = clip(output_accel, accel_limits[0], accel_limits[1])
      self.reset(CS.vEgo)

    self.last_output_accel = output_accel
    final_accel = clip(output_accel, accel_limits[0], accel_limits[1])

    return final_accel"""

  """
  포인트

   EB 스케일링은 목표속도/가속을 보수적으로 줄이고 a_target의 양(+) 가속을 금지합니다.

   SNG 부스트는 self.df.sng_boost_active=True가 된 동안만 동작하며, 10 km/h 초과 또는 2초 타이머 만료 시 자동 해제됩니다.

   모든 외부 의존(self.df, engine_brake_mod, user_profile 등)은 존재 체크 후 사용합니다.

   리셋/해제 조건을 한 곳에서 처리해 중복 리셋 부작용 방지했습니다.
  """
  def update(self, active, CS, long_plan, accel_limits, t_since_plan):
    """Update longitudinal control. This updates the state machine and runs a PID loop"""

    # ======================
    # 1) Interp control traj
    # ======================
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

    # MPC 한계 보정
    a_target = clip(a_target, ACCEL_MIN_ISO, ACCEL_MAX_ISO)

    # PID 한계
    self.pid.neg_limit = accel_limits[0]
    self.pid.pos_limit = accel_limits[1]

    # =======================================
    # 2) Engine Brake(가속만 차단) 사전 스케일링
    # =======================================
    # 기본 스케일 기준 (필요 시 조정 가능)
    TR_base, TR_target = 1.8, 1.0
    if hasattr(self, "df") and hasattr(self.df, "engine_brake_mod"):
      # df_profile 안전 획득
      df_profile = getattr(self.df, "user_profile",
                           getattr(getattr(self.df, "df_profiles", None), "medium", 1))
      try:
        TR_new = self.df.engine_brake_mod(TR_base, TR_target, df_profile)
      except Exception:
        TR_new = None

      if TR_new is not None and TR_new < TR_base:
        scale = max(0.25, TR_new / TR_base)  # 과도 축소 방지
        v_target *= scale
        v_target_future *= scale
        # EB 중 +가속 금지(가속만 차단)
        a_target = min(a_target, 0.0)

    # ======================
    # 3) 상태기계 전이
    # ======================
    output_accel = self.last_output_accel
    self.long_control_state = long_control_state_trans(
      self.CP, active, self.long_control_state, CS.vEgo,
      v_target, v_target_future, CS.brakePressed, CS.cruiseState.standstill
    )

    # 오프/수동 개입 시 리셋
    if self.long_control_state == LongCtrlState.off or CS.gasPressed or CS.brakePressed:
      self.reset(CS.vEgo)
      output_accel = 0.0
      if hasattr(self, "df"):
        # SNG 부스트 즉시 해제
        setattr(self.df, "sng_boost_active", False)

    # 일반 추종(PID)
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

    # 정지 의도(브레이크 제어)
    elif self.long_control_state == LongCtrlState.stopping:
      if not CS.standstill or output_accel > self.CP.stopAccel:
        output_accel -= self.CP.stoppingDecelRate * DT_CTRL
      output_accel = clip(output_accel, accel_limits[0], accel_limits[1])
      self.reset(CS.vEgo)

    # =====================================
    # 4) SNG 가속 부스트 (+0.6 m/s², 안전 가드)
    #    10 km/h 초과 또는 2초 경과 시 자동 해제
    # =====================================
    if hasattr(self, "df") and getattr(self.df, "sng_boost_active", False):
      boost_gain = float(getattr(self.df, "sng_boost_gain", 0.6))  # 기본 0.6
      try:
        output_accel = min(output_accel + boost_gain, accel_limits[1])
      except Exception:
        # 타입 보호: 산술 실패 시 부스트 무시
        pass

      # 해제 조건
      boost_deadline = float(getattr(self.df, "sng_boost_until", 0.0))
      if (CS.vEgo > (10.0 / 3.6)) or (sec_since_boot() >= boost_deadline):
        self.df.sng_boost_active = False

    # =====================================
    # 5) 최종 가속 안전 보정 및 반환
    # =====================================
    self.last_output_accel = output_accel
    final_accel = clip(output_accel, accel_limits[0], accel_limits[1])

    # EB 안전거리 이내면 +가속 차단 (가속만 0 또는 음수 허용)
    if hasattr(self, "df") and getattr(self.df, "force_accel_zero", False):
      final_accel = min(final_accel, 0.0)

    return final_accel



