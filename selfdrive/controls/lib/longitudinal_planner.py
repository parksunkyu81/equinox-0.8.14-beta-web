#!/usr/bin/env python3
import math
import numpy as np
import time
import time as pytime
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

# ---- 저속 우/좌회전 시 ‘멍때림’ 방지용 바닥값 ----
TURN_CRAWL_SPEED_MAX = 4.5   # m/s (~16.2 km/h)
TURN_CRAWL_AX_MIN    = 0.25  # m/s^2 (아주 보수적 크롤 가속 하한)

# === 임시 스위치: 파라미터(Agility/Jerk/Glide) 무시하고 MPC 기반으로 추정 === (2025-10-30)
USE_MPC_TUNING = False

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
        "A_TOTAL_MAX_BP":  [0, 25, 50, 70, 100],
        "A_CRUISE_MAX_V_NOLEAD": [0.90, 0.86, 0.83, 0.74, 0.72, 0.71, 0.73, 0.74, 0.74, 0.71, 0.71],
        "A_CRUISE_MAX_V_FOLLOW": [0.81, 0.76, 0.73, 0.65, 0.65, 0.64, 0.66, 0.67, 0.67, 0.64, 0.64],
        "A_TOTAL_MAX_V":   [1.31, 1.76, 1.93, 2.08, 2.10],
    },
    "NORMAL": {
        "A_CRUISE_MAX_BP": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "A_TOTAL_MAX_BP":  [0, 25, 50, 70, 100],
        "A_CRUISE_MAX_V_NOLEAD": [0.98, 0.93, 0.88, 0.78, 0.76, 0.76, 0.78, 0.79, 0.79, 0.76, 0.76],
        "A_CRUISE_MAX_V_FOLLOW": [0.85, 0.81, 0.77, 0.71, 0.69, 0.70, 0.72, 0.73, 0.73, 0.70, 0.70],
        "A_TOTAL_MAX_V":   [1.37, 1.79, 1.94, 2.09, 2.10],
    },
    "SPORT": {
        "A_CRUISE_MAX_BP": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "A_TOTAL_MAX_BP":  [0, 25, 50, 70, 100],
        "A_CRUISE_MAX_V_NOLEAD": [1.16, 1.11, 1.05, 0.89, 0.88, 0.85, 0.85, 0.86, 0.86, 0.83, 0.83],
        "A_CRUISE_MAX_V_FOLLOW": [1.02, 0.99, 0.92, 0.78, 0.77, 0.74, 0.76, 0.76, 0.76, 0.73, 0.73],
        "A_TOTAL_MAX_V":   [1.66, 2.08, 2.25, 2.41, 2.42],
    },
    "TRAFFIC": {
        "A_CRUISE_MAX_BP": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "A_TOTAL_MAX_BP":  [0, 25, 50, 70, 100],
        "A_CRUISE_MAX_V_NOLEAD": [1.07, 0.918, 0.855, 0.82, 0.81, 0.76, 0.78, 0.78, 0.78, 0.76, 0.76],
        "A_CRUISE_MAX_V_FOLLOW": [1.16, 0.999, 0.927, 0.87, 0.80, 0.75, 0.78, 0.78, 0.78, 0.75, 0.75],
        "A_TOTAL_MAX_V":   [1.53, 1.93, 2.08, 2.23, 2.25],
    },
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
  """
  a_max는 has_lead에 따라 FOLLOW/NOLEAD 테이블을 선택.
  AUTO 모드일 때만 DriverAccelStyle(0.7~1.2)을 곱해 운전자 성향을 반영.
  """
  profile = get_accel_profile()
  v_ego_kph = v_ego * CV.MS_TO_KPH
  has_lead = bool(has_lead)

  # ---- accel_min ----
  a_cruise_min = engine_brake_min(v_ego_kph, has_lead)

  # ---- accel_max ----
  if profile == "AUTO":
      try:
          style_val = float(Params().get("DriverAccelStyle", encoding="utf8"))
      except Exception:
          style_val = 1.0
      # 안전 클램프
      if not (0.7 <= style_val <= 1.2):
          style_val = max(0.7, min(1.2, style_val if isinstance(style_val, (int,float)) else 1.0))

      tbl = MODE_TABLES["TRAFFIC"]
      a_follow  = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_FOLLOW"])
      a_nolead  = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_NOLEAD"])
      a_cruise_max = (a_follow if has_lead else a_nolead) * style_val
  else:
      tbl = MODE_TABLES.get(profile, MODE_TABLES["TRAFFIC"])
      a_follow  = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_FOLLOW"])
      a_nolead  = interp(v_ego_kph, tbl["A_CRUISE_MAX_BP"], tbl["A_CRUISE_MAX_V_NOLEAD"])
      a_cruise_max = (a_follow if has_lead else a_nolead)

  # [ADD] 저속 리드 존재 시 a_cruise_max 바닥값 (정지→출발 붙임 보강)
  # v_ego_kph ≤ 7.2 km/h  (≈ v_ego ≤ 2.0 m/s)
  try:
    if has_lead and (v_ego_kph <= 7.2):
      a_cruise_max = max(a_cruise_max, 0.80)  # m/s^2
  except Exception:
    pass

  return [a_cruise_min, a_cruise_max]

def limit_accel_in_turns_curv(v_ego: float, curvature: float, a_target: list, CP):
  """
  곡률 기반 횡가속(a_y)으로 총가속 예산 내에서 종가속 허용치를 계산.
  저속 큰 회전에서 '멍때림' 방지를 위해 a_x_allowed에 보수적 바닥값을 둔다.
  """
  profile = get_accel_profile()
  tbl = MODE_TABLES["TRAFFIC"] if profile == "AUTO" else MODE_TABLES[profile]

  v_ego_kph = v_ego * CV.MS_TO_KPH
  a_total_max = interp(v_ego_kph, tbl["A_TOTAL_MAX_BP"], tbl["A_TOTAL_MAX_V"])

  a_y = abs((v_ego ** 2) * float(curvature))
  a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.0))

  # 저속 회전 ‘멍때림’ 방지: 최소한의 크롤 가속 허용
  if v_ego < TURN_CRAWL_SPEED_MAX:
    a_x_allowed = max(a_x_allowed, TURN_CRAWL_AX_MIN)

  a_max_out = min(a_target[1], a_x_allowed)
  return [a_target[0], a_max_out]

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

    # ----- [ADD] 유저 튜닝 파라미터 캐시 -----
    self._params = Params()
    self._last_tune_t = 0.0
    self.agility_bump = 0.02           # 0.00 ~ 0.10
    self.glide_aggr = 0.50             # 0.00 ~ 1.00
    self.jerk_limit = 3.00             # 1.00 ~ 5.00

    # ----- [ADD] SNG(Stop&Go) 출발 부스트 상태/상수 -----
    self._sng_boost_until = 0.0
    self.SNG_WINDOW_S        = 1.0   # 부스트 유지 시간(초) ← 지연 50% 체감 목표
    self.SNG_AX_MIN          = 0.45  # 출발 가속 하한 (m/s^2)
    self.SNG_JERK_MIN        = 4.0   # 출발 초기에 보장할 최소 저크 한계
    self.SNG_LEAD_VREL_MIN   = 0.20  # 리드 상대속도 시작 판단 (m/s)
    self.SNG_LEAD_A_MIN      = 0.20  # 리드 가속 시작 판단 (m/s^2)
    self.SNG_LEAD_DREL_MIN   = 2.5   # 너무 근접하면 부스트 금지 (m)

  # ==== [LEAD Fallback Helpers · Planner] =====================================
  def _safe_now_s(self):
    try:
      from common.realtime import sec_since_boot
      return float(sec_since_boot())
    except Exception:
      import time as _t
      return float(_t.monotonic())

  def _pick_model_lead(self, md):
    """
    modelV2에 여러 lead가 있을 수 있어 가장 신뢰도 높은 1개를 선택.
    필드명이 브랜치마다 다를 수 있어 getattr로 안전 접근.
    반환: (ok, d_rel, v_rel)
    """
    # 후보 세트: leadsV3 또는 leads
    leads = getattr(md, "leadsV3", None)
    if leads is None:
      leads = getattr(md, "leads", [])

    best = None
    best_prob = 0.0
    for l in leads:
      prob = float(getattr(l, "prob", getattr(l, "probability", 0.0)))
      if prob > best_prob:
        best = l
        best_prob = prob

    if best is None or best_prob < 0.50:  # 신뢰 최소치(필요시 조정)
      return (False, None, None)

    # 거리/상대속도 후보 필드들(브랜치별 호환)
    d_rel = None
    v_rel = None

    # 거리
    for cand in ("x", "dist", "xRel", "x_lead"):
      val = getattr(best, cand, None)
      if val is not None:
        # 시그널이 배열인 경우 첫 원소 사용
        d_rel = float(val[0]) if hasattr(val, "__len__") and len(val) > 0 else float(val)
        break

    # 상대속도
    for cand in ("vRel", "v", "relVel", "v_lead_rel"):
      val = getattr(best, cand, None)
      if val is not None:
        v_rel = float(val[0]) if hasattr(val, "__len__") and len(val) > 0 else float(val)
        break

    # 거리 sanity
    if (d_rel is None) or (d_rel < 0.3) or (d_rel > 200.0):
      return (False, None, None)

    return (True, d_rel, v_rel)

  def _get_lead_from_sensors(self, sm, ttl_s: float = 0.40):
    """
    우선순위:
    1) radarState.leadOne (정식 레이더)
    2) modelV2.leads / leadsV3 (비전 기반)
    3) 직전 검출 홀드(프리징 방지 TTL)
    반환: (has_lead, d_rel, v_rel, source)
    """
    now = self._safe_now_s()
    has_lead = False
    d_rel = None
    v_rel = None
    source = "none"

    # 1) 레이더
    try:
      lead = sm['radarState'].leadOne
      if bool(getattr(lead, "status", False)):
        has_lead = True
        d_rel = float(getattr(lead, "dRel", getattr(lead, "relDist", None)))
        v_rel = float(getattr(lead, "vRel", getattr(lead, "relVel", 0.0)))
        source = "radar"
    except Exception:
      pass

    # 2) 비전(modelV2)
    if not has_lead:
      try:
        md = sm['modelV2']
        ok, d_mv2, v_mv2 = self._pick_model_lead(md)
        if ok:
          has_lead = True
          d_rel = d_mv2
          v_rel = v_mv2 if v_mv2 is not None else 0.0
          source = "vision"
      except Exception:
        pass

    # 3) 홀드(깜박임 억제)
    hold_until = float(getattr(self, "_lead_present_until", 0.0))
    if not has_lead and (hold_until > now):
      has_lead = True
      d_rel = getattr(self, "_lead_last_d", None)
      v_rel = getattr(self, "_lead_last_v", None)
      source = "hold"

    # 상태 갱신
    if has_lead:
      self._lead_present_until = now + float(ttl_s)
      if d_rel is not None:
        self._lead_last_d = float(d_rel)
      if v_rel is not None:
        self._lead_last_v = float(v_rel)

    return (has_lead, d_rel, v_rel, source)

  # ==== [LAUNCH SAFETY HELPERS · Planner] =====================================
  def _safe_now_s(self):
    try:
      from common.realtime import sec_since_boot
      return float(sec_since_boot())
    except Exception:
      import time as _t
      return float(_t.monotonic())

  def _lead_go_window_active(self, has_lead: bool, brake_pressed: bool, window_s: float = 1.0) -> bool:
    """
    정지→출발 초창(기본 1.0s) 동안은 '최소 양(+)가속'과 '완만한 저크'를 보장하여 멍때림을 차단.
    """
    now_s = self._safe_now_s()
    t_until = getattr(self, "_lead_go_until_planner", 0.0)
    active = (now_s <= float(t_until)) and has_lead and (not brake_pressed)
    return bool(active)

  def _arm_lead_go_window(self, was_stopped: bool, now_pid: bool, has_lead: bool, brake_pressed: bool,
                          dur_s: float = 1.0):
    """
    '정지상태→PID 복귀' 전이가 감지되면 출발창 타임박스를 암.
    """
    if was_stopped and now_pid and has_lead and (not brake_pressed):
      self._lead_go_until_planner = self._safe_now_s() + float(dur_s)

  def _apply_launch_guards(self, a_des: float, has_lead: bool, brake_pressed: bool) -> float:
    """
    출발창 동안 최소 가속 바닥/저크창 완화를 적용(과도한 0고정 방지).
    """
    if self._lead_go_window_active(has_lead, brake_pressed, window_s=1.0):
      # 최소 양(+)가속 바닥
      if a_des < 0.18:
        a_des = 0.18
      # (선택) 추가 완화가 필요하다면 여기서 상한을 살짝 올리거나 jerk 완화치와 엮을 수 있음
    return a_des


  # ===== [ADD] 파라미터 로딩 유틸 =====
  def _read_param_float(self, name: str, default: float) -> float:
    try:
      v = self._params.get(name, encoding='utf8')
      return float(v) if v not in (None, "") else float(default)
    except Exception:
      return float(default)

  def _refresh_user_tuning(self):
    if USE_MPC_TUNING:
      # 이 함수는 USE_MPC_TUNING=False 일 때만 호출됨 (호출부에서 분기),
      # 안전을 위해 no-op 처리
      return
    now = time.monotonic()
    if now - self._last_tune_t < 1.0:
      return
    self._last_tune_t = now
    # (기존) Params 기반 튜닝
    a = self._read_param_float("AgilityBump", 0.02)
    g = self._read_param_float("GlideAggressiveness", 0.50)
    j = self._read_param_float("JerkLimit", 3.00)
    self.agility_bump = max(0.0, min(0.10, a))
    self.glide_aggr = max(0.0, min(1.00, g))
    self.jerk_limit = max(1.0, min(5.0, j))
    # MPC에 저크 한계 전달
    if hasattr(self.mpc, "set_jerk_limit"):
      try:
        self.mpc.set_jerk_limit(self.jerk_limit)
      except Exception:
        pass
    elif hasattr(self.mpc, "jerk_limit"):
      try:
        self.mpc.jerk_limit = self.jerk_limit
      except Exception:
        pass

    # --- [ADD] MPC 해/주행상태 기반으로 Agility/Glide/Jerk을 추정 ---

  def _derive_tuning_from_mpc(self, v_ego: float, v_cruise: float, has_lead: bool, lead):
    """
    - jerk_limit: MPC j_solution의 RMS로 동적 산출 (2.0~4.5)
    - agility_bump: (v_cruise - v_ego)+ 및 리드 접근성(vRel>0)로 0.02~0.12
    - glide_aggr:   무리한 가속 억제. 리드 없음 & 속도초과/근접이면 ↑(최대 0.70), 추격이면 ↓(최소 0.40)
    """
    # jerk 기반
    try:
      j = np.asarray(getattr(self.mpc, "j_solution", []), dtype=float)
      if j.size > 0:
        j_rms = float(np.sqrt(np.mean(np.square(j))))
      else:
        j_rms = 0.0
    except Exception:
      j_rms = 0.0
    # 활동도 높으면 상향, 정체적이면 보수
    jerk_lim = 2.0 + 0.9 * min(2.5, j_rms)  # 2.0 ~ 4.25 근사
    jerk_lim = max(2.0, min(4.5, jerk_lim))

    # 추종/가속 요구량
    try:
      speed_err = float(v_cruise - v_ego)
    except Exception:
      speed_err = 0.0
    pos_err = max(0.0, speed_err)

    v_rel = 0.0
    d_rel = 50.0
    if has_lead and lead is not None:
      try:
        v_rel = float(lead.vRel)
        d_rel = float(lead.dRel)
      except Exception:
        pass

    # agility: 저속/추격일수록 가산. 상한 0.12
    v_kph = v_ego * CV.MS_TO_KPH
    base_ag = 0.02 + 0.06 * (1.0 if v_kph < 20.0 else 0.6 if v_kph < 50.0 else 0.3)
    chase_bonus = 0.04 * min(1.0, max(0.0, pos_err) / 2.5)  # 0~0.04
    if has_lead and (v_rel > 0.1) and (d_rel > 6.0):
      chase_bonus += 0.02
    agility = max(0.02, min(0.12, base_ag + chase_bonus))

    # glide: 무리한 가속 억제. 리드 없고 정속/초과면 ↑, 추격이면 ↓
    if not has_lead:
      if speed_err <= 0.2:
        glide = 0.65  # 정속/초과 → 코스팅 성향↑
      else:
        # 추격 요구가 있으면 완화
        glide = 0.50 - 0.08 * min(1.0, speed_err / 3.0)  # 최대 ~0.42
    else:
      # 리드 있을 때는 너무 높지 않게
      glide = 0.48 if (v_rel > 0.1 and d_rel > 6.0) else 0.52
    glide = max(0.40, min(0.70, glide))

    self.jerk_limit = jerk_lim
    self.agility_bump = agility
    self.glide_aggr = glide

    # MPC에 즉시 반영(지원 시)
    if hasattr(self.mpc, "set_jerk_limit"):
      try:
        self.mpc.set_jerk_limit(self.jerk_limit)
      except Exception:
        pass
    elif hasattr(self.mpc, "jerk_limit"):
      try:
        self.mpc.jerk_limit = self.jerk_limit
      except Exception:
        pass


  def _apply_glide_agility_to_limits(self, v_ego: float, v_cruise: float, has_lead: bool, a_limits: list) -> list:
    """
    AgilityBump, GlideAggressiveness로 a_max(가속 상한)를 보정.
    - AgilityBump: 저속/재가속에서 a_max에 소폭 가산 (즉각성 +)
    - GlideAggressiveness: 앞차 없고 목표속도 근접/초과 시 a_max 축소 (코스팅 유지)
    """
    a_min, a_max = a_limits[0], a_limits[1]
    v_kph = v_ego * CV.MS_TO_KPH

    # Agility: 저속일수록 가산
    if v_kph < 20.0:
      a_max += self.agility_bump * 0.6
    elif v_kph < 50.0:
      a_max += self.agility_bump * 0.4
    else:
      a_max += self.agility_bump * 0.2

    # Glide: 앞차 없고 목표속도 근접/초과면 상한 축소
    if not has_lead:
      speed_err = v_cruise - v_ego  # m/s
      if speed_err <= 0.3:
        scale = max(0.30, 1.0 - 0.5 * self.glide_aggr)  # 최대 50% 축소
        # 저속(≤15km/h)에서는 축소 폭을 추가로 제한해 멍때림 체감 감소
        if v_kph <= 15.0:
          scale = max(scale, 0.55)
        a_max *= scale

    return [a_min, a_max]

  def _apply_low_speed_accel_floor(self, has_lead: bool, v_ego: float, a_cruise_max: float) -> float:
    """
    v_ego < 2.0 m/s & 리드 있을 때 a_cruise_max를 최소 0.80 m/s^2로 보정.
    (초기 붙임을 확보하여 출발 지연 체감 감소)
    """
    try:
      if has_lead and (float(v_ego) < 2.0):
        return max(float(a_cruise_max), 0.80)
    except Exception:
      pass
    return a_cruise_max

  def update(self, sm):
    v_ego = sm['carState'].vEgo
    standstill = bool(sm['carState'].standstill)
    v_cruise_kph = min(sm['controlsState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off
    force_slow_decel = sm['controlsState'].forceDecel
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['controlsState'].enabled
    prev_accel_constraint = not (reset_state or standstill)

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.a_desired = 0.0

    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # 앞차 정보(레이더→비전→홀드 순 Fallback)
    has_lead, d_rel, v_rel, lead_source = self._get_lead_from_sensors(sm, ttl_s=0.40)

    # 정지→PID 전이 감지 시 출발창 암(arm)
    prev_standstill = getattr(self, "_prev_standstill", True)
    try:
      now_pid = (sm['controlsState'].longControlState == LongCtrlState.pid)
    except Exception:
      now_pid = True  # 보수적 기본
    self._arm_lead_go_window(prev_standstill, now_pid, has_lead, bool(sm['carState'].brakePressed), dur_s=1.0)
    self._prev_standstill = bool(standstill)

    self._refresh_user_tuning()

    # === SNG(Stop&Go) 출발 부스트 트리거 (에러 안전 버전) ===
    # 준비: 외부에서 제공된 has_lead, v_rel, d_rel가 None이어도 안전한 로컬 값으로 정리
    v_rel_cur = 0.0 if (v_rel is None) else float(v_rel)  # m/s  (리드가 멀어지면 +)
    d_rel_cur = 999.0 if (d_rel is None) else float(d_rel)  # m
    a_lead = 0.0  # m/s^2  (기본값 보장)

    if has_lead and bool(sm['carState'].standstill):
      # 리드 가속이 직접 측정되지 않는 브랜치가 있으므로 v_rel 변화율로 근사
      prev_vrel = getattr(self, "_sng_prev_vrel", None)
      if prev_vrel is not None:
        # DT_MDL이 import 되어 있어야 합니다: from common.realtime import DT_MDL
        try:
          a_lead = (v_rel_cur - float(prev_vrel)) / DT_MDL
        except Exception:
          a_lead = 0.0
      self._sng_prev_vrel = v_rel_cur  # 다음 프레임 대비 업데이트

    # 창 시작 조건: 리드가 멀어지기 시작하거나(속도↑) 리드 가속 근사가 임계 초과, 그리고 너무 가깝지 않을 때
    if ((v_rel_cur > self.SNG_LEAD_VREL_MIN) or (a_lead > self.SNG_LEAD_A_MIN)) and (
            d_rel_cur > self.SNG_LEAD_DREL_MIN):
      # time.monotonic() 사용 시 파일 상단에 import time 필요
      import time
      self._sng_boost_until = time.monotonic() + self.SNG_WINDOW_S

    # 가/감속 한계
    accel_limits = calc_cruise_accel_limits(v_ego, has_lead)

    # 곡률 기반 회전 가속 제한 + 저속 크롤 바닥값
    # 일부 브랜치/빌드에서 controlsState.curvature 미존재 가드 (2025-10-30)
    try:
      measured_curvature = sm['controlsState'].curvature
    except Exception:
      measured_curvature = 0.0
    accel_limits_turns = limit_accel_in_turns_curv(v_ego, measured_curvature, accel_limits, self.CP)

    # Agility/Glide 보정
    accel_limits_turns = self._apply_glide_agility_to_limits(v_ego, v_cruise, has_lead, accel_limits_turns)

    # === SNG 부스트: 부스트 윈도 동안 a_max/jerk 최소 보장 ===
    now = pytime.monotonic()
    if now < self._sng_boost_until:
      # 종가속 상한을 최소 보장 (너무 작게 잘리는 것을 방지)
      accel_limits_turns[1] = max(accel_limits_turns[1], self.SNG_AX_MIN)

      # 저크 한계를 일시 상향 (지원 시)
      if hasattr(self.mpc, "set_jerk_limit"):
        try: self.mpc.set_jerk_limit(max(self.jerk_limit, self.SNG_JERK_MIN))
        except Exception: pass
      elif hasattr(self.mpc, "jerk_limit"):
        try: self.mpc.jerk_limit = max(getattr(self.mpc, "jerk_limit", self.jerk_limit), self.SNG_JERK_MIN)
        except Exception: pass


    # 추가 제약
    if force_slow_decel:
      accel_limits_turns[1] = min(accel_limits_turns[1], AWARENESS_DECEL)
      accel_limits_turns[0] = min(accel_limits_turns[0], accel_limits_turns[1])

    # a_desired 주변 윈도 가드(급락 방지)
    accel_limits_turns[0] = min(accel_limits_turns[0], self.a_desired + 0.05)
    accel_limits_turns[1] = max(accel_limits_turns[1], self.a_desired - 0.05)

    # 정지 직전 부드러운 감속 하한
    accel_limits_turns[1] = limit_stop_acceleration(v_ego, accel_limits_turns[1])

    # [보강] 리드 없음 & 정속/초과 코스팅 상황에서도 a_max를 너무 낮게 만들지 않도록
    # 글라이드 축소 이후 최소 양(+) 가속 바닥 보장 (체감 멍때림 완화)
    if not has_lead:
      speed_err = v_cruise - v_ego
      if speed_err <= 0.3:
        accel_limits_turns[1] = max(accel_limits_turns[1], 0.10)

    # [보강] 최종 안전 정렬: a_min <= a_max 보장
    if accel_limits_turns[0] > accel_limits_turns[1]:
      # 너무 뒤집히면 a_min을 살짝 끌어내려 정렬
      accel_limits_turns[0] = accel_limits_turns[1] - 0.05

    # MPC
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

    # 출발창 가드(최소 양(+)가속 보장)
    self.a_desired = self._apply_launch_guards(self.a_desired, has_lead=has_lead, brake_pressed=bool(sm['carState'].brakePressed))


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
