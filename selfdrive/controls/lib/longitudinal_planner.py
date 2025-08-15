#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenPilot 0.8.14 – planner.py (Equinox 2020 Diesel + Comma Pedal aware, CP-based auto scaling)

목표
- 감속 시 엔진브레이크 체감을 최대화 (브레이크 페달 사용 최소화)
- 급가속 억제, 간격 벌어질 때도 부드러운 가속 (가족 승차감/불안감 개선)
- 서울 시내 주행: 간격을 타이트하게 유지하되 가속은 천천히
- 연비 주행: 가감속 연속성 제약 강화, 불필요한 엑셀 최소화

이 파일은 stock 구조를 유지하면서, 차종/하드웨어(CP) 값을 바탕으로
가속/감속 한계, Soft catch-up 상한, 연속성 제약 등을 자동 스케일링합니다.
Equinox 2020 Diesel + Comma Pedal 조합을 감지하면 더 공격적인 엔진브레이크/더 부드러운 가속을 적용합니다.

*가속 제한 확인 : A_MAX_FREE와 A_MAX_FOLLOW를 낮춰 급가속 방지

*엔진 브레이크 강화 : A_MIN_FOLLOW를 낮춰 브레이크 페달 사용 최소화

*연속성 확보 : CONTINUITY를 0.02~0.03 정도로 설정 → 승차감 개선

*시내 주행 세팅 : LOW_SPEED_A_MAX_CAP = 0.25, SOFT_CATCH_A_MAX = 0.25~0.3, 간격 좁히면서도 부드럽게 가속

*테스트 반복 : 실제 주행과 시뮬레이션 확인 후 값 미세 조정



"""

import math
import numpy as np
from common.numpy_fast import interp, clip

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

LON_MPC_STEP = 0.2
AWARENESS_DECEL = -0.2

# ---------------------- Base (generic) tuning tables ----------------------
# Speed breakpoints in m/s (≈ {0, 54, 108, 198, 306} kph)
_BP_V = [0., 15., 30., 55., 85.]

# Base min accel (negative means decel). Following uses stronger engine braking than free-cruise.
_BASE_A_MIN_FOLLOW = [-2.0, -2.0, -1.6, -1.4, -1.2]
_BASE_A_MIN_FREE   = [-1.0, -1.0, -0.9, -0.7, -0.5]

# Base max accel (fuel- and comfort-friendly)
_BASE_A_MAX_FREE   = [0.60, 0.55, 0.50, 0.45, 0.40]
_BASE_A_MAX_FOLLOW = [0.80, 0.70, 0.60, 0.50, 0.45]

# Lateral + longitudinal combined accel envelope
_A_TOTAL_MAX_V = [2.5, 3.0, 4.0]
_A_TOTAL_MAX_BP = [0., 25., 55.]

# Soft catch-up accel cap vs kph (prevents sudden surge when lead pulls away)
_SOFT_CATCH_BP_KPH = [0., 30., 80., 120.]
_BASE_SOFT_CATCH_A_MAX  = [0.25, 0.35, 0.45, 0.55]

# Base continuity band (limits accel step each planning tick to reduce jitter)
_BASE_CONTINUITY = 0.03  # ±0.03 m/s^2

# ---------------------- CP-based auto scaling ----------------------
def _detect_equinox_diesel_pedal(CP):
  name = (getattr(CP, "carName", "") or "").lower()
  powertrain = (getattr(CP, "powertrain", "") or "").lower()
  has_pedal = bool(getattr(CP, "commaPedal", False) or getattr(CP, "hasCommaPedal", False))
  return ("equinox" in name) and ("diesel" in powertrain) and has_pedal

def _build_cfg(CP):
  """
  Build per-vehicle config using CP.
  For Equinox 2020 Diesel + Comma Pedal (18\" tire spec), apply stronger engine braking,
  softer accel, and tighter continuity for smoothness and fuel efficiency.
  """
  cfg = {
    "A_MIN_FOLLOW": list(_BASE_A_MIN_FOLLOW),
    "A_MIN_FREE":   list(_BASE_A_MIN_FREE),
    "A_MAX_FREE":   list(_BASE_A_MAX_FREE),
    "A_MAX_FOLLOW": list(_BASE_A_MAX_FOLLOW),
    "SOFT_CATCH_A_MAX": list(_BASE_SOFT_CATCH_A_MAX),
    "CONTINUITY": _BASE_CONTINUITY,
    "LOW_SPEED_A_MAX_CAP": 0.30,   # 0~30km/h additional cap
    "LOW_SPEED_KPH": 30.0,
  }

  if _detect_equinox_diesel_pedal(CP):
    # Weight-based slight amplification (heavier car -> stronger engine braking feels natural)
    mass = float(getattr(CP, "mass", 1800.0))
    mass_scale = clip((mass / 1800.0), 0.9, 1.2)

    # Stronger engine braking
    cfg["A_MIN_FOLLOW"] = [v * mass_scale - 0.6 for v in _BASE_A_MIN_FOLLOW]  # about ~ -0.6 m/s^2 stronger across bp
    # Keep free-cruise decel slightly stronger too
    cfg["A_MIN_FREE"]   = [v - 0.2 for v in _BASE_A_MIN_FREE]

    # Softer accel overall, esp. when following (family comfort, fuel)
    cfg["A_MAX_FREE"]   = [min(v, 0.50) for v in _BASE_A_MAX_FREE]
    cfg["A_MAX_FOLLOW"] = [min(v, 0.45) for v in _BASE_A_MAX_FOLLOW]

    # Soft catch-up even softer to avoid surge when gap opens
    cfg["SOFT_CATCH_A_MAX"] = [max(0.20, v * 0.75) for v in _BASE_SOFT_CATCH_A_MAX]

    # Tighter continuity band (smoother accel profile)
    cfg["CONTINUITY"] = 0.03   # 가속 변화율 완화

    # Extra low-speed cap (urban Seoul traffic, reduce cut-in anxiety)
    # 저속(30km/h 이하)에서 최대 가속을 제한
    cfg["LOW_SPEED_A_MAX_CAP"] = 1.85   # 0.35~0.4  # 저속 가속 완화
    cfg["LOW_SPEED_KPH"] = 30.0

  return cfg

# ---------------------- helper functions ----------------------
def limit_accel_in_turns(v_ego, angle_steers, a_minmax, CP):
  a_total_max = interp(v_ego, _A_TOTAL_MAX_BP, _A_TOTAL_MAX_V)
  a_y = v_ego ** 2 * angle_steers * CV.DEG_TO_RAD / (CP.steerRatio * CP.wheelbase)
  a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.))
  return [a_minmax[0], min(a_minmax[1], a_x_allowed)]

def limit_stop_acceleration(v_ego, a_max):
  if v_ego < 0.5:
    a_max = max(a_max, AWARENESS_DECEL / 2)  # suppress small positive spikes
  return a_max

def calc_cruise_accel_limits(cfg, v_ego, following, v_rel, d_rel, v_ego_kph):
  # Pick from tables
  if following:
    a_min = interp(v_ego, _BP_V, cfg["A_MIN_FOLLOW"])
    a_max = interp(v_ego, _BP_V, cfg["A_MAX_FOLLOW"])
    # Lead pulling away -> cap accel softly
    if v_rel is not None and v_rel > 0.2:
      soft_cap = interp(v_ego_kph, _SOFT_CATCH_BP_KPH, cfg["SOFT_CATCH_A_MAX"])
      a_max = min(a_max, soft_cap)
    # Closing quickly with short distance -> allow more decel
    if v_rel is not None and v_rel < -0.2 and d_rel is not None and d_rel < 18.0:
      a_min = min(a_min, -2.8)  # emphasize engine braking
  else:
    a_min = interp(v_ego, _BP_V, cfg["A_MIN_FREE"])
    a_max = interp(v_ego, _BP_V, cfg["A_MAX_FREE"])

  # Extra low-speed cap for urban smoothness
  if v_ego_kph < cfg["LOW_SPEED_KPH"]:
    a_max = min(a_max, cfg["LOW_SPEED_A_MAX_CAP"])

  return [a_min, a_max]

# ---------------------- Planner ----------------------
class Planner:
  def __init__(self, CP, init_v=0.0, init_a=0.0):
    self.CP = CP
    self.cfg = _build_cfg(CP)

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
    v_ego_kph = v_ego * CV.MS_TO_KPH

    # Cruise target
    v_cruise_kph = min(sm['controlsState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off
    force_slow_decel = sm['controlsState'].forceDecel
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['controlsState'].enabled
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.a_desired = 0.0

    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # Lead info
    lead = sm['radarState'].leadOne
    following = bool(lead.status)
    v_rel = lead.vRel if following else None   # leadV - egoV
    d_rel = lead.dRel if following else None

    # 1) CP-scaled accel limits
    a_min, a_max = calc_cruise_accel_limits(self.cfg, v_ego, following, v_rel, d_rel, v_ego_kph)

    # 2) Turns limit (respect lateral envelope)
    a_minmax = limit_accel_in_turns(v_ego, sm['carState'].steeringAngleDeg, [a_min, a_max], self.CP)

    # 3) Awareness decel & continuity around previous accel (tighter band for smoothness)
    if force_slow_decel:
      a_minmax[1] = min(a_minmax[1], AWARENESS_DECEL)
      a_minmax[0] = min(a_minmax[0], a_minmax[1])

    cont = float(self.cfg["CONTINUITY"])
    a_minmax[0] = min(a_minmax[0], self.a_desired + cont)
    a_minmax[1] = max(a_minmax[1], self.a_desired - cont)

    # 4) Near stop, prevent positive spikes
    a_minmax[1] = limit_stop_acceleration(v_ego, a_minmax[1])

    # Feed limits to MPC
    self.mpc.set_accel_limits(a_minmax[0], a_minmax[1])
    self.mpc.set_cur_state(self.v_desired_filter.x, self.a_desired)

    # Model interpolation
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

    # Run MPC
    self.mpc.update(sm['carState'], sm['radarState'], sm['modelV2'], v_cruise, x, v, a, prev_accel_constraint)

    # Export trajectories
    self.v_desired_trajectory = np.interp(T_IDXS[:CONTROL_N], T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(T_IDXS[:CONTROL_N], T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(T_IDXS[:CONTROL_N], T_IDXS_MPC[:-1], self.mpc.j_solution)

    # FCW
    self.fcw = self.mpc.crash_cnt > 5
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Integrate first step for smoother a_desired evolution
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