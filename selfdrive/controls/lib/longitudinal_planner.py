#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from common.realtime import DT_MDL
from common.numpy_fast import clip, interp
from selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc
from selfdrive.controls.lib.drive_helpers import V_CRUISE_MAX
from cereal import log

AWARENESS_DECEL = -0.2

class Planner:
  def __init__(self, CP):
    self.CP = CP
    self.mpc = LongitudinalMpc(CP)
    self.v_desired = 0.0
    self.a_desired = 0.0
    self.v_cruise = V_CRUISE_MAX

  def limit_accel(self, v_ego, accel_limits_turns, a_desired, has_lead, lead_v):
    """
    accel_min/accel_max 제한 적용
    - accel_max는 기존 모드대로 유지
    - accel_min(neg_limit)은 조건 따라 고정 상수/보간 적용
    - 저속 멍때림 방지 위해 jerk guard 완화 및 출발 boost 추가
    """

    accel_min, accel_max = accel_limits_turns

    # ==========================
    # 1. 감속 한계 (neg_limit)
    # ==========================
    if has_lead:
      neg_limit = -3.8  # 앞차 있을 때는 항상 -3.8
    else:
      if v_ego >= 90 / 3.6:  # 90km/h 이상
        neg_limit = -3.5
      elif v_ego <= 20 / 3.6:  # 20km/h 이하
        neg_limit = -3.8
      else:
        # 20~80km/h 구간 선형 보간 (-3.8 ~ -3.5)
        neg_limit = interp(v_ego, [20/3.6, 80/3.6], [-3.8, -3.5])

    accel_min = neg_limit

    # ==========================
    # 2. jerk smoothing guard 완화
    # ==========================
    if v_ego < 5.0:  # 저속에서는 완화
      accel_min = min(accel_min, a_desired + 0.2)
      accel_max = max(accel_max, a_desired - 0.2)
    else:
      accel_min = min(accel_min, a_desired + 0.05)
      accel_max = max(accel_max, a_desired - 0.05)

    # ==========================
    # 3. 출발 boost (앞차가 출발할 때)
    # ==========================
    if v_ego < 5.0 and has_lead and lead_v > 0.5:
      accel_max = max(accel_max, 0.4)  # 최소 가속 확보

    return [accel_min, accel_max]

  def limit_stop_acceleration(self, v_ego, a_target):
    """ 정지 근처에서 accel 제약 완화 """
    if v_ego < 0.5:
      a_target = max(a_target, 0.0)   # 감속만 막고, 출발 accel은 허용
    return a_target

  def update(self, sm):
    v_ego = sm['carState'].vEgo
    has_lead = sm['radarState'].leadOne.status
    lead_v = sm['radarState'].leadOne.vLead

    # ==========================
    # accel 제한 계산 (없으면 기본값 사용)
    # ==========================
    accel_min = getattr(self.CP.longitudinalTuning, "accelMin", -3.5)
    accel_max = getattr(self.CP.longitudinalTuning, "accelMax", 2.0)
    accel_limits_turns = [accel_min, accel_max]

    accel_limits = self.limit_accel(v_ego, accel_limits_turns, self.a_desired, has_lead, lead_v)

    # Longitudinal MPC 업데이트
    prev_accel_constraint = not (sm['carState'].standstill)
    self.mpc.update(sm['carState'], sm['radarState'], sm['modelV2'],
                    self.v_cruise, self.v_desired, v_ego,
                    self.a_desired, prev_accel_constraint)

    # 결과 저장
    self.v_desired = float(self.mpc.v_solution[0])
    self.a_desired = float(self.mpc.a_solution[0])

    # 정지 근처 accel 제한 적용
    self.a_desired = self.limit_stop_acceleration(v_ego, self.a_desired)

    return self.v_desired, self.a_desired
