#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from common.realtime import DT_MDL
from common.numpy_fast import clip, interp
from selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc
from selfdrive.controls.lib.drive_helpers import V_CRUISE_MAX

AWARENESS_DECEL = -0.2

class Planner:
  def __init__(self, CP):
    self.CP = CP
    self.mpc = LongitudinalMpc(CP)

    # ==========================
    # MPC 필드 안전 초기화
    # ==========================
    # accelMin/accelMax 기본값
    self.accel_min_default = getattr(CP.longitudinalTuning, "accelMin", -3.5)
    self.accel_max_default = getattr(CP.longitudinalTuning, "accelMax", 2.0)
    # MPC cruise_min_a 기본값
    if not hasattr(self.mpc, "cruise_min_a"):
      self.mpc.cruise_min_a = self.accel_min_default
    if not hasattr(self.mpc, "cruise_max_a"):
      self.mpc.cruise_max_a = self.accel_max_default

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
      neg_limit = -3.8
    else:
      if v_ego >= 90 / 3.6:
        neg_limit = -3.5
      elif v_ego <= 20 / 3.6:
        neg_limit = -3.8
      else:
        neg_limit = interp(v_ego, [20/3.6, 80/3.6], [-3.8, -3.5])

    accel_min = neg_limit

    # ==========================
    # 2. jerk smoothing guard 완화
    # ==========================
    if v_ego < 5.0:
      accel_min = min(accel_min, a_desired + 0.2)
      accel_max = max(accel_max, a_desired - 0.2)
    else:
      accel_min = min(accel_min, a_desired + 0.05)
      accel_max = max(accel_max, a_desired - 0.05)

    # ==========================
    # 3. 출발 boost
    # ==========================
    if v_ego < 5.0 and has_lead and lead_v > 0.5:
      accel_max = max(accel_max, 0.4)

    return [accel_min, accel_max]

  def limit_stop_acceleration(self, v_ego, a_target):
    """ 정지 근처에서 accel 제약 완화 """
    if v_ego < 0.5:
      a_target = max(a_target, 0.0)
    return a_target

  def update(self, sm):
    v_ego = sm['carState'].vEgo
    has_lead = sm['radarState'].leadOne.status
    lead_v = sm['radarState'].leadOne.vLead

    # ==========================
    # accel 제한 계산 (없으면 기본값 사용)
    # ==========================
    accel_min = getattr(self.CP.longitudinalTuning, "accelMin", self.accel_min_default)
    accel_max = getattr(self.CP.longitudinalTuning, "accelMax", self.accel_max_default)
    accel_limits_turns = [accel_min, accel_max]

    accel_limits = self.limit_accel(v_ego, accel_limits_turns, self.a_desired, has_lead, lead_v)

    # ==========================
    # Longitudinal MPC 업데이트
    # ==========================
    prev_accel_constraint = not sm['carState'].standstill

    # MPC 내부에서 cruise_min_a가 없으면 기본값 설정
    if not hasattr(self.mpc, "cruise_min_a"):
      self.mpc.cruise_min_a = accel_limits[0]

    self.mpc.update(sm['carState'], sm['radarState'], sm['modelV2'],
                    self.v_cruise, self.v_desired, v_ego,
                    self.a_desired, prev_accel_constraint)

    # ==========================
    # 결과 저장
    # ==========================
    self.v_desired = float(self.mpc.v_solution[0])
    self.a_desired = float(self.mpc.a_solution[0])

    # 정지 근처 accel 제한 적용
    self.a_desired = self.limit_stop_acceleration(v_ego, self.a_desired)

    return self.v_desired, self.a_desired
