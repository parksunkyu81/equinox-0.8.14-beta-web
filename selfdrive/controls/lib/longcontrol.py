from cereal import car
from common.numpy_fast import clip, interp
from common.realtime import DT_CTRL, sec_since_boot
from selfdrive.controls.lib.drive_helpers import CONTROL_N, apply_deadzone
from selfdrive.controls.lib.pid import PIDController
from selfdrive.modeld.constants import T_IDXS
from selfdrive.controls.lib.dynamic_follow import DynamicFollow  # (미사용) 호환성 유지용
from common.params import Params
import numpy as np

LongCtrlState = car.CarControl.Actuators.LongControlState

# ISO 15622:2018 권장 범위 (모든 속도에서)
ACCEL_MIN_ISO = -3.5  # m/s^2
ACCEL_MAX_ISO =  2.0  # m/s^2

# 출발 부스트 로직 (초반 킥 제거  15km/h까지만 유지)
BOOST_SPEED_LIMIT   = 20.0 / 3.6  # 15 km/h
BOOST_MAX_DURATION  = 3.0         # 유지시간은 동일(필요시 2.0~3.0 조절)
STRONG_BOOST        = 0.30        # ★ 초반 킥 제거
WEAK_BOOST          = 0.18        # 유지용 약한 부스트만 소폭 적용

# 부스트 적용 가드(과도/불안정 방지)
GAIN_MIN, GAIN_MAX = 0.70, 1.30   # 출력 가속/감속 게인 가드

def long_control_state_trans(CP, active, long_control_state, v_ego, v_target,
                             v_target_future, brake_pressed, cruise_standstill, has_lead):
  """
  Update longitudinal control state machine (시작 조건을 더 이르게)
  """
  accelerating = v_target_future > v_target

  # 정지 조건(원 로직 유지)
  stopping_condition = (
    (v_ego < 2.0 and cruise_standstill) or
    (v_ego < CP.vEgoStopping and (v_target_future < CP.vEgoStopping and not accelerating))
  )

  # 시작 조건 완화: 약한 가속 의도에도 PID 복귀를 조금 더 빠르게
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
  """
  - MPC FF(a_target) + PID로 구성
  - AccelBoost는 'FF에만' 1회 적용해 일관된 체감과 오버슈트 억제
  - 저크 한계 → AgilityBump(스무딩) → Glide(코스팅 억제) → 최종 저크 한계 순서로 안정화
  - 무리드 시 간단한 크루즈 거버너로 과가속/지연을 줄임
  - 출발(SNG) 부스트는 30km/h/3.0s 범위에서 안전 캡과 함께 동작
  """
  def __init__(self, CP):
    self.CP = CP
    self.long_control_state = LongCtrlState.off
    self.pid = PIDController((CP.longitudinalTuning.kpBP, CP.longitudinalTuning.kpV),
                             (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             k_f=CP.longitudinalTuning.kf, rate=1 / DT_CTRL)
    self.v_pid = 0.0
    self.last_output_accel = 0.0

    self._had_lead_prev = False
    self._floor_until_s = 0.0

    # (미사용) 일부 외부 코드 호환 위해 유지
    self.df = DynamicFollow()

    # ---- Agility / Glide / Jerk 파라미터 및 내부 상태 ----
    self._params = Params()
    self.agility_bump = self._get_param_f("AgilityBump", 0.02)         # 0.00 ~ 0.10
    self.glide_aggr   = self._get_param_f("GlideAggressiveness", 0.50) # 0.00 ~ 1.00
    self.jerk_limit   = self._get_param_f("JerkLimit", 3.00)           # m/s^3

    # AccelBoost(–20~+20): decide_params 측에서 계산된 최종값(%)을 사용
    self.boost_pct = self._read_boost_pct()

    self._accel_cmd_prev = 0.0
    self._last_params_read_t = 0.0
    self.sng_boost_active = False

    # 상태 전이 보조
    self._last_state = LongCtrlState.off
    self._stopping_reset_done = False

  def _read_boost_pct(self):
    try:
      v = self._params.get('AccelBoost', encoding='utf8')
      if v in (None, ''):
        v = self._params.get('accelBoost', encoding='utf8')
      val = float(v) if v not in (None, '') else 0.0
    except Exception:
      val = 0.0
    return max(-20.0, min(20.0, val))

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

  def _refresh_runtime_params(self):
    """1초 주기로 파라미터 갱신"""
    try:
      now = float(sec_since_boot())
    except Exception:
      # sec_since_boot가 없을 때도 안전 동작
      import time as _t
      now = float(getattr(self, "_last_params_read_t", 0.0) or _t.monotonic())

    # 1초 폴링
    if now - float(getattr(self, "_last_params_read_t", 0.0) or 0.0) <= 1.0:
      return

    # 안전한 float 읽기 유틸
    def _get_float(name, default):
      try:
        v = self._params.get(name, encoding="utf8")
        if v in (None, ""):
          return default
        return float(v)
      except Exception:
        return default

    try:
      # 기본 튜닝 파라미터들
      agility = _get_float("AgilityBump", getattr(self, "agility_bump", 0.02))
      glide = _get_float("GlideAggressiveness", getattr(self, "glide_aggr", 0.50))
      jerk = _get_float("JerkLimit", getattr(self, "jerk_limit", 3.00))

      # 합리적 범위로 클램프(필요시 조정)
      self.agility_bump = max(0.00, min(0.50, agility))
      self.glide_aggr = max(0.00, min(1.00, glide))
      self.jerk_limit = max(0.50, min(3.50, jerk))

      # 부스트: 헬퍼가 있으면 사용, 없으면 폴백(AccelBoost/accelBoost 모두 지원)
      if hasattr(self, "_read_boost_pct") and callable(self._read_boost_pct):
        boost = self._read_boost_pct()  # 내부에서 -20~+20 클램프 권장
      else:
        v = self._params.get("AccelBoosst", encoding="utf8")
        if v in (None, ""):
          v = self._params.get("accelBoost", encoding="utf8")
        try:
          boost = float(v) if v not in (None, "") else 0.0
        except Exception:
          boost = 0.0
        boost = max(-20.0, min(20.0, boost))
      self.boost_pct = boost

    except Exception:
      # 읽기 실패 시 기존 값 유지(침묵 실패)
      pass

    self._last_params_read_t = now

  def update(self, active, CS, long_plan, accel_limits, t_since_plan):
    """Update longitudinal control. 이 함수는 상태기계 갱신과 PID 루프를 실행합니다."""
    # ======================
    # 0) 최신 파라미터 갱신(+ 부스트)
    # ======================
    self._refresh_runtime_params()

    # ======================
    # 1) Interp control traj (FF 계산)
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

    # ===== AccelBoost: FF에 '부호별'로 1회 적용 (가속/감속 분리) =====
    boost_pct_eff = clip(self.boost_pct, -20.0, 20.0)
    # ★ 저속(1~15 km/h) 구간에서는 사용자 부스트 미적용
    v_kph_gate = CS.vEgo * 3.6
    if 1.0 <= v_kph_gate <= 15.0:
      boost_pct_eff = 0.0
    # 가속()은 1.5%/pt, 감속(–)은 1.2%/pt로 분리해 체감 강화
    gain_accel = clip(1.0 + (0.015 * boost_pct_eff), GAIN_MIN, GAIN_MAX)
    gain_decel = clip(1.0 - (0.012 * boost_pct_eff), GAIN_MIN, GAIN_MAX)
    if a_target >= 0.0:
      a_target *= gain_accel
    else:
      a_target *= gain_decel
    # MPC 한계 보정(안전 상/하한)
    a_target = clip(a_target, ACCEL_MIN_ISO, ACCEL_MAX_ISO)

    # =====================================
    # PID 한계 설정 (accel_min을 neg_limit 하한으로도 반영)
    # =====================================
    accel_min, accel_max = accel_limits
    if getattr(long_plan, "hasLead", False):   # 앞차 있는 경우
      neg_limit = -3.8
    else:                                      # 앞차 없는 경우: 속도 20~80 km/h 구간 보간
      v_kph = CS.vEgo * 3.6
      if v_kph <= 20:
        neg_limit = -3.8
      elif v_kph >= 80:
        neg_limit = -3.5
      else:
        neg_limit = interp(v_kph, [20, 80], [-3.8, -3.5])

    # accel_min(플래너/플랫폼 하한)도 함께 고려
    self.pid.neg_limit = max(accel_min, neg_limit)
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
        v_target_future < 0.5 and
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

      # --- AccelBoost post-PID multiplier (부호별) ---
      v_kph = CS.vEgo * 3.6
      # 저속 가속감은 별도로 살짝 보정(중복증폭 방지 위해 10%)
      if output_accel > 0.0 and v_kph <= 20.0:
        output_accel = min(output_accel * 1.10, accel_max)
      # 부호별 후단 게인: FF와 동일한 룰을 출력단에도 1회 적용
      if output_accel >= 0.0:
        output_accel = min(output_accel * gain_accel, accel_max)
      else:
        output_accel = max(output_accel * gain_decel, self.pid.neg_limit)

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
    #    - 리드가 없거나, 있더라도 미래 속도가 현 속도보다 충분히 큰 경우만
    # =====================================
    now = sec_since_boot()
    has_lead = getattr(long_plan, "hasLead", False)
    sng_gate = (not CS.standstill) and (CS.vEgo < BOOST_SPEED_LIMIT) and (v_target > CS.vEgo + 0.05) and \
               ((not has_lead) or (v_target_future > v_target + 0.10))

    # 그레이스/바닥가속 자동 암
    if has_lead and not getattr(self, "_had_lead_prev", False):
      self._floor_until_s = now + 1.0  # 1.0s 유지
    self._had_lead_prev = has_lead

    # 정지→출발 휴리스틱(저속에서 목표가 상승)도 바닥가속 암
    if (CS.vEgo * 3.6 < 8.0) and (v_target_future > CS.vEgo + 0.2):
      self._floor_until_s = max(self._floor_until_s, now + 1.0)

    if sng_gate:
      if not self.sng_boost_active:
        self.sng_boost_active = True
        self.sng_boost_start = now

      t = now - self.sng_boost_start
      if t < BOOST_MAX_DURATION:
        boost_gain = STRONG_BOOST * np.sin((t / BOOST_MAX_DURATION) * (np.pi / 2))
      else:
        boost_gain = WEAK_BOOST

      output_accel = min(output_accel + boost_gain, accel_max)  # 안전 캡
      output_accel = min(output_accel, accel_max)                # 재확인(안전)
    else:
      # 30 km/h 이상 도달 or 다시 정지 → 부스트 해제
      self.sng_boost_active = False

    # =====================================
    # 3.5) Agility/Glide/Jerk 보정 (역할 분리 버전)
    # =====================================
    # JerkLimit 기반 한 주기 최대 Δa (최소 스텝 상향으로 답답함 완화)
    max_da = max(1.5 * DT_CTRL, self.jerk_limit * DT_CTRL)  # m/s^2 per tick

    raw_accel = output_accel  # Glide 계산에서 참조

    # (B) AgilityBump: '스무딩'은 JerkLimit이 느슨할 때만 약하게
    if self.jerk_limit >= 2.5:
      alpha_base = 0.06 + np.clip(self.agility_bump, 0.0, 0.10) * 0.7  # 0.06~0.13
      # 스무딩이 JerkLimit(step 한계)을 넘지 않도록 상한
      alpha_cap = max_da / (abs(raw_accel - self._accel_cmd_prev) + 1e-5)
      alpha = float(np.clip(min(alpha_base, alpha_cap), 0.0, 1.0))
      output_accel = self._accel_cmd_prev + alpha * (output_accel - self._accel_cmd_prev)
    # else: 저크 한계가 이미 타이트 → 추가 스무딩 생략

    # (C) Glide: 목표 근처 '코스팅'에서만, SNG/강가속 이벤트 제외
    v_err = self.v_pid - CS.vEgo
    if (output_accel > 0.0 and not CS.brakePressed and not CS.gasPressed
        and not CS.standstill and not self.sng_boost_active):
      near_setpoint = abs(v_err) < 0.4   # (≈ 1.4 km/h)
      small_ff      = a_target <= 0.3
      if near_setpoint and small_ff:
        glide_scale = 1.0 - 0.35 * np.clip(self.glide_aggr, 0.0, 1.0)  # 최대 35% 억제
        cand = min(output_accel, raw_accel * glide_scale)
        # Glide 적용도 jerk 상한을 함께 존중
        output_accel = self._accel_cmd_prev + np.clip(cand - self._accel_cmd_prev, -max_da, max_da)

    # (D) 최종 안전 레이어: Jerk limiter (항상 마지막에 1회)
    output_accel = self._accel_cmd_prev + np.clip(output_accel - self._accel_cmd_prev, -max_da, max_da)

    # === 앞차 없음일 때 크루즈 속도 거버너 =====================
    if not has_lead:
      # 오버슈트 억제: 목표보다 빠르면 (+0.7 m/s ≈ +2.5km/h) 가속 금지
      if CS.vEgo > v_target + 0.7:
        output_accel = min(output_accel, 0.0)

      # 언더슈트 완화: 목표보다 느리면 (–0.7 m/s) 코스팅 억제, 최소 가속 바닥 유지
      if CS.vEgo < v_target - 0.7 and output_accel > 0.0:
        want = max(output_accel, 0.30)  # 최소 가속 바닥 (m/s^2)
        output_accel = self._accel_cmd_prev + np.clip(want - self._accel_cmd_prev, -max_da, max_da)

    # 최종 출력 직전: 바닥가속 강제(0.06 m/s^2)
    if (now <= self._floor_until_s) and (output_accel < 0.06):
      output_accel = 0.06

    # 내부 상태 갱신
    self._accel_cmd_prev = output_accel

    # =====================================
    # 4) 최종 가속 안전 보정 및 반환
    # =====================================
    self.last_output_accel = output_accel
    final_accel = clip(output_accel, max(accel_min, self.pid.neg_limit), accel_max)
    return final_accel
