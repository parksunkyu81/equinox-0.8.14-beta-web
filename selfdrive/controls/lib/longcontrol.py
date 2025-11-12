from cereal import car
from common.numpy_fast import clip, interp
from common.realtime import DT_CTRL, sec_since_boot
from selfdrive.controls.lib.drive_helpers import CONTROL_N, apply_deadzone
from selfdrive.controls.lib.pid import PIDController
from selfdrive.modeld.constants import T_IDXS
from selfdrive.controls.lib.dynamic_follow import DynamicFollow  # 호환성 유지용(미사용)
from common.params import Params
import numpy as np

LongCtrlState = car.CarControl.Actuators.LongControlState

# ISO 15622:2018 권장 범위(참고 한계)
ACCEL_MIN_ISO = -3.5  # m/s^2
ACCEL_MAX_ISO =  2.0  # m/s^2


def long_control_state_trans(CP, active, long_control_state, v_ego, v_target,
                             v_target_future, brake_pressed, cruise_standstill, has_lead):
  """
  Longitudinal state machine (수동 브레이크 환경용)
  - 시작 조건을 완화해 정지→출발 복귀 지연을 줄임
  """
  accelerating = v_target_future > v_target

  # 정지 판단(원형 유지)
  stopping_condition = (
    (v_ego < 2.0 and cruise_standstill) or
    (v_ego < CP.vEgoStopping and (v_target_future < CP.vEgoStopping and not accelerating))
  )

  # 시작 판단 완화(약한 가속 의도 + 브레이크 미압 + 리드가 있거나 크루즈 스탠드스틸 아님)
  starting_soft_gate = (v_target > 0.3) or (v_target_future > max(CP.vEgoStarting * 0.5, 0.3))
  # [GUARD] 무리드·저속이면 더 느슨하게(정지잔류 탈출), 정지잔류가 줄고, 출발 가속이 더 일찍 붙음 (2025-11-12)
  if (not has_lead) and (v_ego < 4.0) and (not brake_pressed):
    starting_soft_gate = starting_soft_gate or (v_target_future > 0.20)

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
  [Equinox 1.6D + Comma Pedal + Manual Brake 최적화]
  - 제어 범위: '양(+)가속'만 출력(감속은 운전자 브레이크/엔진브레이크)
  - 구조: FF(a_target 지연보정) + PID → Agility 스무딩 → Glide(목표 근처 잔가속 억제) → 최종 저크리미터
  - 리드 없음(무리드) 시: 오버슈트 억제, 언더슈트 시 속도연동 바닥가속 유지
  - 디젤 스풀(12~35 km/h): 저크 하한·바닥가속을 완만히 강화해 '멍때림' 최소화
  - SNG/accelBoost 제거, 파라미터는 Params에서 주기 갱신
    * AgilityBump[0..0.50], GlideAggressiveness[0..1.00], JerkLimit[0.5..3.5]
  """
  def __init__(self, CP):
    self.CP = CP
    self.long_control_state = LongCtrlState.off

    self.pid = PIDController((CP.longitudinalTuning.kpBP, CP.longitudinalTuning.kpV),
                             (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             k_f=CP.longitudinalTuning.kf, rate=1 / DT_CTRL)
    self.v_pid = 0.0
    self.last_output_accel = 0.0

    # (미사용) 외부 호환용
    self.df = DynamicFollow()

    # ---- 파라미터/상태 ----
    self._params = Params()
    self.agility_bump = self._get_param_f("AgilityBump", 0.06)          # 0.00~0.50 (기본 소폭↑)
    self.glide_aggr   = self._get_param_f("GlideAggressiveness", 0.50)  # 0.00~1.00
    self.jerk_limit   = self._get_param_f("JerkLimit", 2.40)            # 0.5~3.5 (기본 약간 타이트)

    self._accel_cmd_prev = 0.0
    self._last_params_read_t = 0.0
    self._last_state = LongCtrlState.off
    self._stopping_reset_done = False
    self._lead_go_until = 0.0  # lead stop->go boost window (s)

    # 부스트 완화 계수(참조만 하고 로컬에서 미할당 되면 UnboundLocalError 방지)
    self._boost_relax = 0.0
    # ISO 상한을 항상 인스턴스 속성으로도 보유(지역/전역 혼동 방지)
    try:
      from selfdrive.controls.lib.longcontrol import ACCEL_MAX_ISO as _ISO_MAX_CONST
      self.accel_max_iso = float(_ISO_MAX_CONST)
    except Exception:
      self.accel_max_iso = 2.0  # 합리적 기본값

  def _get_param_f(self, key, default):
    try:
      v = self._params.get(key, encoding="utf8")
      return float(v) if v not in (None, "") else default
    except Exception:
      return default

  def reset(self, v_pid):
    self.pid.reset()
    self.v_pid = v_pid
    self._accel_cmd_prev = 0.0

  def _refresh_runtime_params(self):
    """1초 주기 파라미터 갱신"""
    try:
      now = float(sec_since_boot())
    except Exception:
      import time as _t
      now = float(getattr(self, "_last_params_read_t", 0.0) or _t.monotonic())

    if now - float(getattr(self, "_last_params_read_t", 0.0) or 0.0) <= 1.0:
      return

    def _get_float(name, default):
      try:
        v = self._params.get(name, encoding="utf8")
        if v in (None, ""): return default
        return float(v)
      except Exception:
        return default

    try:
      agility = _get_float("AgilityBump", self.agility_bump)
      glide   = _get_float("GlideAggressiveness", self.glide_aggr)
      jerk    = _get_float("JerkLimit", self.jerk_limit)

      self.agility_bump = clip(agility, 0.00, 0.50)
      self.glide_aggr   = clip(glide,   0.00, 1.00)
      self.jerk_limit   = clip(jerk,    0.50, 3.50)
    except Exception:
      pass

    self._last_params_read_t = now

  def apply_lead_go_boost_2s(self,
                             CS,
                             long_plan,
                             accel_min: float,
                             accel_max: float,
                             *,  # 키워드 전용
                             boost_gain: float = 1.10,
                             boost_window_s: float = 2.0,
                             hard_cap: float = None) -> (float, float):
    """
    리드(앞차) 정지→출발 시 초기 2초간 accel_max를 +10% 상향(보수적 하드캡 준수).
    prev_state 인자 없이 self._lc_prev_state로 내부 추적.
    """
    # 안전 초기화
    try:
      has_lead = bool(getattr(long_plan, "hasLead", False))
    except Exception:
      has_lead = False

    cur_state = getattr(self, "long_control_state", None)
    prev_state = getattr(self, "_lc_prev_state", cur_state)
    if not hasattr(self, "_lead_go_until"):
      self._lead_go_until = 0.0

    # 시간
    try:
      from common.realtime import sec_since_boot
      now_s = float(sec_since_boot())
    except Exception:
      import time as _t
      now_s = float(_t.monotonic())

    # 상태 전이 심볼
    try:
      from selfdrive.controls.lib.longcontrol import LongCtrlState
    except Exception:
      LongCtrlState = type("LongCtrlState", (), {"stopping": 0, "pid": 1})

    # 정지 -> PID 전이 시 2초 윈도우 시작 (리드 있고 브레이크 미압)
    if (prev_state == LongCtrlState.stopping) and (cur_state == LongCtrlState.pid):
      if has_lead and (not CS.brakePressed):
        self._lead_go_until = now_s + float(boost_window_s)

    # 윈도우 동안 + 리드 + 브레이크 미압이면 accel_max 상향
    in_window = (now_s <= float(self._lead_go_until or 0.0))
    if in_window and has_lead and (not CS.brakePressed):
      try:
        boosted = float(accel_max) * float(boost_gain)
        if hard_cap is not None:
          boosted = min(float(hard_cap), boosted)
        accel_max = max(float(accel_min), boosted)
      except Exception:
        pass

    # 다음 프레임을 위해 현재 상태 저장
    self._lc_prev_state = cur_state
    return float(accel_min), float(accel_max)

  def update(self, active, CS, long_plan, accel_limits, t_since_plan):
    """
    Longitudinal 업데이트(수동 브레이크/콤마 페달 특화)
    반환: 최종 +가속 명령(음수는 0으로 클립)
    """
    # 0) 파라미터 갱신
    self._refresh_runtime_params()

    # 1) FF(interp) + 지연 보정(보수적 선택)
    speeds = long_plan.speeds
    if len(speeds) == CONTROL_N:
      v_target = interp(t_since_plan, T_IDXS[:CONTROL_N], speeds)
      a_target = interp(t_since_plan, T_IDXS[:CONTROL_N], long_plan.accels)

      v_t_lower = interp(self.CP.longitudinalActuatorDelayLowerBound + t_since_plan,
                         T_IDXS[:CONTROL_N], speeds)
      a_t_lower = 2 * (v_t_lower - v_target) / self.CP.longitudinalActuatorDelayLowerBound - a_target

      v_t_upper = interp(self.CP.longitudinalActuatorDelayUpperBound + t_since_plan,
                         T_IDXS[:CONTROL_N], speeds)
      a_t_upper = 2 * (v_t_upper - v_target) / self.CP.longitudinalActuatorDelayUpperBound - a_target

      a_target = min(a_t_lower, a_t_upper)  # 보수적(min) 채택
      v_target_future = speeds[-1]
    else:
      v_target = 0.0
      v_target_future = 0.0
      a_target = 0.0

    a_target = clip(a_target, ACCEL_MIN_ISO, self.accel_max_iso)

    # 2) PID 한계 설정
    accel_min, accel_max = accel_limits
    has_lead = getattr(long_plan, "hasLead", False)
    v_kph = CS.vEgo * 3.6

    # [GUARD] 언더슈트인데 accel_max가 프레임 상한 붕괴로 매우 작아진 경우,
    #         최소한의 절대 상한을 보장해 '페달 100%인데 안 나감' 방지
    # 저크/글라이드가 세게 눌러도 "언더슈트에서의 절대 상한"이 0.2~0.4 m/s2 밑으로는 잘 안 떨어지게 하여,
    # 실가속이 체감될 만큼 나오도록 한다.
    v_err = (v_target - CS.vEgo)
    if (v_err > 0.2) and (not CS.brakePressed) and (not CS.gasPressed):
      # 속도별 바닥 상한 (도심 가속 반응 보장)
      floor = interp(v_kph, [0.0, 10.0, 30.0, 60.0, 100.0],
                              [0.35, 0.40, 0.32, 0.24, 0.20])  # m/s^2
      if accel_max < floor:
        accel_max = floor





    accel_min, accel_max = self.apply_lead_go_boost_2s(
      CS, long_plan, accel_min, accel_max,
      boost_gain=1.20,  # +20%
      boost_window_s=2.0,  # 2초 유지
      hard_cap=self.accel_max_iso  # ISO 상한(없으면 None)
    )

    # 음(-)가속은 사용하지 않음 → 유효 하한은 반드시 0.0 이상
    eff_accel_min = max(accel_min, 0.0)

    # PID 내부 neg_limit/pos_limit 설정(neg_limit은 0으로 수렴)
    #   - 수동 브레이크 환경이므로 제동 요구는 출력 0으로 대체
    self.pid.neg_limit = eff_accel_min
    self.pid.pos_limit = accel_max

    # 3) 상태기계 전이
    prev_state = self.long_control_state
    output_accel = self.last_output_accel

    self.long_control_state = long_control_state_trans(
      self.CP, active, self.long_control_state, CS.vEgo,
      v_target, v_target_future, CS.brakePressed, CS.cruiseState.standstill,
      has_lead
    )

    state_changed = (prev_state != self.long_control_state)
    if state_changed and self.long_control_state == LongCtrlState.stopping:
      self._stopping_reset_done = False

    # 오프/수동 개입 시 리셋
    if self.long_control_state == LongCtrlState.off or CS.gasPressed or CS.brakePressed:
      self.reset(CS.vEgo)
      output_accel = 0.0

    elif self.long_control_state == LongCtrlState.pid:
      # PID 계산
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
      pid_out = self.pid.update(
        error_deadzone, speed=CS.vEgo, feedforward=a_target,
        freeze_integrator=freeze_integrator
      )

      # 음(-)가속은 사용하지 않음 → 0으로 클립
      output_accel = max(0.0, pid_out)

    elif self.long_control_state == LongCtrlState.stopping:
      # 정지 의도: 스로틀 0, 필요 감속은 운전자 브레이크가 수행
      output_accel = 0.0
      if CS.standstill and not self._stopping_reset_done:
        self.reset(CS.vEgo)
        self._stopping_reset_done = True

    # 4) Agility / Glide / Jerk 체인
    # 4-1) jerk 한계(틱당 Δa 상한) + 디젤 스풀 구간 보강
    #   - 기본 Δa 상한
    base_max_da = max(1.2 * DT_CTRL, self.jerk_limit * DT_CTRL)  # 약간 타이트
    #   - 스풀 구간(12~35kph)일 때 Δa 완만 상향
    spool_boost = interp(v_kph, [0.0, 12.0, 20.0, 35.0, 60.0], [1.00, 1.08, 1.12, 1.10, 1.00])
    max_da = base_max_da * spool_boost

    raw_accel = output_accel

    # 4-2) AgilityBump: 저크가 느슨할수록 강도↑, 타이트해도 최소치 스무딩으로 진동 억제
    if self.jerk_limit >= 2.5:
      alpha_base = 0.06 + np.clip(self.agility_bump, 0.0, 0.50) * 0.12   # 0.06~0.12
    else:
      alpha_base = 0.03 + np.clip(self.agility_bump, 0.0, 0.50) * 0.06   # 0.03~0.06 (하한 유지)

    # jerk 상한을 넘지 않도록 cap
    alpha_cap = max_da / (abs(raw_accel - self._accel_cmd_prev) + 1e-5)
    alpha = float(np.clip(min(alpha_base, alpha_cap), 0.0, 1.0))
    output_accel = self._accel_cmd_prev + alpha * (output_accel - self._accel_cmd_prev)

    # 4-3) Glide(목표 근처 양(+)가속 억제, 속도 연동 게이트)
    if (output_accel > 0.0 and not CS.brakePressed and not CS.gasPressed and not CS.standstill):
      v_err = self.v_pid - CS.vEgo
      near_setpoint = abs(v_err) < interp(v_kph, [0.0, 50.0], [0.30, 0.15])
      small_ff      = a_target <= 0.30
      # 언더슈트가 큰 경우엔 글라이드 억제 (빠른 재가속 허용)
      if near_setpoint and small_ff and (v_err < 0.25):
        glide_scale = 1.0 - 0.25 * clip(self.glide_aggr, 0.0, 1.0)  # 최대 25% 감쇄
        cand = min(output_accel, raw_accel * glide_scale)
        output_accel = self._accel_cmd_prev + np.clip(cand - self._accel_cmd_prev, -max_da, max_da)

    # 4-4) 최종 저크리미터(무리드 & 목표 빠름이면 약간 완화)
    relax = 1.2 if (not has_lead and (v_target - CS.vEgo) > 0.5) else 1.0
    output_accel = self._accel_cmd_prev + np.clip(output_accel - self._accel_cmd_prev,
                                                  -max_da * relax, max_da * relax)

    # 5) 리드 없음(무리드) 크루즈 거버너
    if not has_lead:
      # 오버슈트 억제: 목표+0.7 m/s 초과 시 가속 금지
      if CS.vEgo > v_target + 0.7:
        output_accel = min(output_accel, 0.0)

      # 언더슈트 완화: 속도연동 바닥가속(저속↑/고속↓)
      if CS.vEgo < v_target - 0.7 and output_accel > 0.0:
        floor = interp(v_kph, [0.0, 20.0, 40.0, 80.0, 120.0], [0.30, 0.30, 0.24, 0.16, 0.12])
        want = max(output_accel, floor)
        output_accel = self._accel_cmd_prev + np.clip(want - self._accel_cmd_prev, -max_da, max_da)

    # 내부 상태
    self._accel_cmd_prev = output_accel

    # 6) 최종 안전 보정: +가속만 허용(감속은 운전자 브레이크)
    self.last_output_accel = max(0.0, output_accel)
    final_accel = clip(self.last_output_accel, eff_accel_min, accel_max)
    return final_accel
