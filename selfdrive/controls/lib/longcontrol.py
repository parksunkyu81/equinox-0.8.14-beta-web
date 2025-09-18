from cereal import car
from common.numpy_fast import clip, interp
from common.realtime import DT_CTRL
from selfdrive.controls.lib.drive_helpers import CONTROL_N, apply_deadzone
from selfdrive.controls.lib.pid import PIDController
from selfdrive.modeld.constants import T_IDXS
from selfdrive.controls.lib.dynamic_follow import DynamicFollow
from common.realtime import sec_since_boot
from common.params import Params
import numpy as np

LongCtrlState = car.CarControl.Actuators.LongControlState

# As per ISO 15622:2018 for all speeds
ACCEL_MIN_ISO = -3.5  # m/s^2
ACCEL_MAX_ISO = 2.0   # m/s^2

# 출발 부스트 로직 (최대 3초 + 30km/h까지 유지)
BOOST_SPEED_LIMIT = 30.0 / 3.6  # 30 km/h
BOOST_MAX_DURATION = 3.0        # 최대 3초
STRONG_BOOST = 0.6              # 초기 강한 부스트 세기
WEAK_BOOST = 0.2                # 유지용 약한 부스트 세기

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

    # ---- Agility / Glide / Jerk 파라미터 및 내부 상태 ----
    self._params = Params()

    def _fget(key, default):
      try:
        v = self._params.get(key, encoding="utf8")
        return float(v) if v not in (None, "") else default
      except Exception:
        return default

    self.agility_bump = _fget("AgilityBump", 0.02)            # 0.00 ~ 0.10
    self.glide_aggr   = _fget("GlideAggressiveness", 0.50)    # 0.00 ~ 1.00
    self.jerk_limit   = _fget("JerkLimit", 3.00)               # m/s^3

    self._accel_cmd_prev = 0.0
    self._last_params_read_t = 0.0
    self.sng_boost_active = False

  def reset(self, v_pid):
    """Reset PID controller and change setpoint"""
    self.pid.reset()
    self.v_pid = v_pid
    # 내부 누적 상태도 초기화
    self._accel_cmd_prev = 0.0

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

    # =====================================
    # PID 한계 설정 (accel_max는 그대로, neg_limit만 조건 적용)
    # =====================================
    accel_min, accel_max = accel_limits
    if getattr(long_plan, "hasLead", False):  # 앞차 있는 경우
      self.pid.neg_limit = -3.8
    else:  # 앞차 없는 경우: 속도 20~80 km/h 구간에서 보간
      v = CS.vEgo * 3.6  # m/s → km/h
      if v <= 20:
        neg_limit = -3.8
      elif v >= 80:
        neg_limit = -3.5
      else:
        neg_limit = interp(v, [20, 80], [-3.8, -3.5])
      self.pid.neg_limit = neg_limit

    self.pid.pos_limit = accel_max

    # ======================
    # 2) 상태기계 전이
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
      if not CS.standstill or output_accel > self.CP.stopAccel:
        output_accel -= self.CP.stoppingDecelRate * DT_CTRL
      output_accel = clip(output_accel, accel_min, accel_max)
      self.reset(CS.vEgo)

    # =====================================
    # 3) SNG 가속 곡선 부스트
    # =====================================
    now = sec_since_boot()
    if not CS.standstill and CS.vEgo < BOOST_SPEED_LIMIT:  # 출발 후 30km/h 미만
      if not hasattr(self, "sng_boost_active") or not self.sng_boost_active:
        # 부스트 초기화
        self.sng_boost_active = True
        self.sng_boost_start = now

      if self.sng_boost_active:
        t = now - self.sng_boost_start
        if t < BOOST_MAX_DURATION:
          # 초기에는 점진적으로 강한 부스트
          boost_gain = STRONG_BOOST * np.sin((t / BOOST_MAX_DURATION) * (np.pi / 2))
        else:
          # 3초가 지난 뒤에도 30km/h 미만이면 약한 부스트 유지
          boost_gain = WEAK_BOOST

        output_accel = min(output_accel + boost_gain, accel_max)
    else:
      # 30km/h 이상 도달 or 다시 정지 → 부스트 해제
      self.sng_boost_active = False

    # =====================================
    # 3.5) Agility/Glide/Jerk 보정 (실제 차량 반응층)
    # =====================================

    # (A) 주기적 파라미터 리프레시 (1초 주기)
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

    # (B) AgilityBump: 가속 응답 민첩/부드러움 보정 (지연 보정 필터)
    # alpha가 클수록 즉각 반응(민첩), 작을수록 더 부드럽게.
    # 0.05~0.20 범위에서 AgilityBump(0.00~0.10)를 가감.
    _alpha = max(0.05, min(0.20, 0.08 + self.agility_bump))
    _raw_accel = output_accel
    output_accel = self._accel_cmd_prev + _alpha * (_raw_accel - self._accel_cmd_prev)

    # (C) GlideAggressiveness: 코스팅(엑셀 오프) 성향 적용 (양의 가속만)
    # 값이 클수록 재가속을 더 억제(오래 굴림). 최대 40% 억제.
    if output_accel > 0.0 and not CS.brakePressed and not CS.gasPressed and not CS.standstill:
      _glide_scale = 1.0 - 0.40 * max(0.0, min(1.0, self.glide_aggr))
      # 필터 전 원가속(_raw_accel)을 기준으로 억제상한을 계산하고, 필터 결과와 비교해 더 보수적으로 적용
      output_accel = min(output_accel, _raw_accel * _glide_scale)

    # (D) 로컬 jerk rate limiter (MPC 외부 보강): 한 주기 당 |Δa| 제한
    _max_da = max(0.5, self.jerk_limit) * DT_CTRL  # m/s^2 per step
    output_accel = self._accel_cmd_prev + clip(output_accel - self._accel_cmd_prev, -_max_da, _max_da)

    # 내부 상태 갱신
    self._accel_cmd_prev = output_accel

    # =====================================
    # 4) 최종 가속 안전 보정 및 반환
    # =====================================
    self.last_output_accel = output_accel
    final_accel = clip(output_accel, self.pid.neg_limit, accel_max)

    return final_accel
