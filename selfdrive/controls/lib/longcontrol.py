from cereal import car
from common.numpy_fast import clip, interp
from common.realtime import DT_CTRL, sec_since_boot
from selfdrive.controls.lib.drive_helpers import CONTROL_N, apply_deadzone
from selfdrive.controls.lib.pid import PIDController
from selfdrive.modeld.constants import T_IDXS
from selfdrive.controls.lib.dynamic_follow import DynamicFollow
from common.params import Params
import numpy as np

LongCtrlState = car.CarControl.Actuators.LongControlState

# As per ISO 15622:2018 for all speeds
ACCEL_MIN_ISO = -3.5  # m/s^2
ACCEL_MAX_ISO = 2.0   # m/s^2

# 출발 부스트 로직 (최대 3초 + 30km/h까지 유지)
BOOST_SPEED_LIMIT = 30.0 / 3.6  # 30 km/h
BOOST_MAX_DURATION = 3.5        # 최대 3초
STRONG_BOOST = 0.7              # 초기 강한 부스트 세기
WEAK_BOOST = 0.2                # 유지용 약한 부스트 세기

def long_control_state_trans(CP, active, long_control_state, v_ego, v_target,
                             v_target_future, brake_pressed, cruise_standstill, has_lead):
  """Update longitudinal control state machine (시작 조건을 더 이르게)"""
  accelerating = v_target_future > v_target

  # 정지 조건(원 로직 유지)
  stopping_condition = ((v_ego < 2.0 and cruise_standstill) or
                        (v_ego < CP.vEgoStopping and
                         (v_target_future < CP.vEgoStopping and not accelerating)))

  # 시작 조건 완화:
  #  - 목표가 실제로 올라가고(accelerating)
  #  - 아주 작은 목표라도 존재(>0.3m/s)
  #  - (A) cruise_standstill이 이미 풀렸거나
  #  - (B) 아직 안 풀렸어도 has_lead & 목표가 약간이라도 있음 → 선제 PID 전환
  starting_soft_gate = (v_target > 0.3) or (v_target_future > max(CP.vEgoStarting * 0.5, 0.3))
  starting_condition = accelerating and starting_soft_gate and (not brake_pressed) and \
                       ((not cruise_standstill) or has_lead)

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

    # ---- Agility / Glide / Jerk 파라미터 및 내부 상태 ----
    self._params = Params()
    self.agility_bump = self._get_param_f("AgilityBump", 0.02)         # 0.00 ~ 0.10
    self.glide_aggr   = self._get_param_f("GlideAggressiveness", 0.50) # 0.00 ~ 1.00
    self.jerk_limit   = self._get_param_f("JerkLimit", 3.00)           # m/s^3

    self._accel_cmd_prev = 0.0
    self._last_params_read_t = 0.0
    self.sng_boost_active = False

    # 상태 전이 보조
    self._last_state = LongCtrlState.off
    self._stopping_reset_done = False

  def _get_param_f(self, key, default):
    try:
      v = self._params.get(key, encoding="utf8")
      return float(v) if v not in (None, "") else default
    except Exception:
      return default

  def reset(self, v_pid):
    """Reset PID controller and change setpoint"""
    self.pid.reset()
    self.v_pid = v_pid
    self._accel_cmd_prev = 0.0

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

    # =====================================
    # PID 한계 설정 (accel_max는 그대로, neg_limit만 조건 적용)
    # =====================================
    accel_min, accel_max = accel_limits
    if getattr(long_plan, "hasLead", False):   # 앞차 있는 경우
      self.pid.neg_limit = -3.8
    else:                                      # 앞차 없는 경우: 속도 20~80 km/h 구간 보간
      v_kph = CS.vEgo * 3.6
      if v_kph <= 20:
        neg_limit = -3.8
      elif v_kph >= 80:
        neg_limit = -3.5
      else:
        neg_limit = interp(v_kph, [20, 80], [-3.8, -3.5])
      self.pid.neg_limit = neg_limit

    self.pid.pos_limit = accel_max

    # ======================
    # 2) 상태기계 전이
    # ======================
    prev_state = self.long_control_state
    output_accel = self.last_output_accel

    self.long_control_state = long_control_state_trans(
      self.CP, active, self.long_control_state, CS.vEgo,
      v_target, v_target_future, CS.brakePressed, CS.cruiseState.standstill,
      getattr(long_plan, "hasLead", False)
    )

    state_changed = (prev_state != self.long_control_state)
    if state_changed and self.long_control_state == LongCtrlState.stopping:
      # stopping 진입 시점에만 reset 준비 (매 tick reset 금지)
      self._stopping_reset_done = False

    # 오프/수동 개입 시 리셋
    if self.long_control_state == LongCtrlState.off or CS.gasPressed or CS.brakePressed:
      self.reset(CS.vEgo)
      output_accel = 0.0
      self.sng_boost_active = False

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
      # 감속 램프다운
      if not CS.standstill or output_accel > self.CP.stopAccel:
        output_accel -= self.CP.stoppingDecelRate * DT_CTRL
      output_accel = clip(output_accel, accel_min, accel_max)

      # "정지 확정" 시점에만 1회 reset
      if CS.standstill and not self._stopping_reset_done:
        self.reset(CS.vEgo)
        self._stopping_reset_done = True

    # =====================================
    # 3) SNG 가속 곡선 부스트 (출발 30 km/h 미만)
    # =====================================
    now = sec_since_boot()
    if not CS.standstill and CS.vEgo < BOOST_SPEED_LIMIT:
      if not self.sng_boost_active:
        self.sng_boost_active = True
        self.sng_boost_start = now

      t = now - self.sng_boost_start
      if t < BOOST_MAX_DURATION:
        boost_gain = STRONG_BOOST * np.sin((t / BOOST_MAX_DURATION) * (np.pi / 2))
      else:
        boost_gain = WEAK_BOOST

      output_accel = min(output_accel + boost_gain, accel_max)
    else:
      # 30 km/h 이상 도달 or 다시 정지 → 부스트 해제
      self.sng_boost_active = False

    # =====================================
    # 3.5) Agility/Glide/Jerk 보정 (실차 반응층)
    # =====================================
    # (A) 파라미터 리프레시(1초 주기)
    if now - self._last_params_read_t > 1.0:
      try:
        v = self._params.get("AgilityBump", encoding="utf8")
        if v not in (None, ""):
          self.agility_bump = float(v)
        v = self._params.get("GlideAggressiveness", encoding="utf8")
        if v not in (None, ""):
          self.glide_aggr = float(v)
        v = self._params.get("JerkLimit", encoding="utf8")
        if v not in (None, ""):
          self.jerk_limit = float(v)
      except Exception:
        pass
      self._last_params_read_t = now

    # (B) AgilityBump: 부드럽게/민첩하게 가속 명령 필터
    alpha = max(0.05, min(0.20, 0.08 + self.agility_bump))  # 0.05~0.20
    raw_accel = output_accel
    output_accel = self._accel_cmd_prev + alpha * (raw_accel - self._accel_cmd_prev)

    # (C) GlideAggressiveness: 코스팅 성향(양(+) 가속만 억제)
    if output_accel > 0.0 and not CS.brakePressed and not CS.gasPressed and not CS.standstill:
      glide_scale = 1.0 - 0.40 * max(0.0, min(1.0, self.glide_aggr))  # 최대 40% 억제
      output_accel = min(output_accel, raw_accel * glide_scale)

    # (D) 로컬 jerk rate limiter: 한 주기 당 |Δa| 제한
    max_da = max(0.5, self.jerk_limit) * DT_CTRL  # m/s^2 per step
    output_accel = self._accel_cmd_prev + clip(output_accel - self._accel_cmd_prev, -max_da, max_da)

    # 내부 상태 갱신
    self._accel_cmd_prev = output_accel

    # =====================================
    # 4) 최종 가속 안전 보정 및 반환
    # =====================================
    self.last_output_accel = output_accel
    final_accel = clip(output_accel, self.pid.neg_limit, accel_max)

    return final_accel
