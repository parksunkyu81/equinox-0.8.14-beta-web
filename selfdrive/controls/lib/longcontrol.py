#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Patched LongControl + LatControlTorque for Equinox 2020 Diesel + OpenPilot 0.8.14

- 서울 시내 최적화 (저속 안정성, 앞차 거리 유지)
- 0~10 km/h 민첩 가속, 40~80 km/h 안정적 가속
- 핸들 토크/조향 민감도 튜닝
- 실시간 bucket points 및 friction 보정
"""

import math
from decimal import Decimal
from cereal import log, car
from common.numpy_fast import clip, interp
from common.realtime import DT_CTRL
from common.params import Params
from selfdrive.controls.lib.latcontrol import LatControl, MIN_STEER_SPEED
from selfdrive.controls.lib.pid import PIDController
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY
from selfdrive.controls.lib.drive_helpers import CONTROL_N, apply_deadzone
from selfdrive.modeld.constants import T_IDXS

LongCtrlState = car.CarControl.Actuators.LongControlState

# ===================== Longitudinal Tuning =====================
ACCEL_MIN_ISO = -3.5
ACCEL_MAX_ISO = 2.0
ACCEL_MIN = -4.5
ACCEL_MAX = 2.5
ACCEL_RISE_RATE_LOW = 6.0        # 0~10 km/h 민첩 가속
ACCEL_RISE_RATE_HIGH = 1.5       # 10~40 km/h 안정적 가속
ACCEL_FALL_RATE = 3.0
CITY_VTARGET_BOOST_MIN = 0.0     # 0~40 km/h 부스트 없음
CITY_VTARGET_BOOST_MAX = 0.015   # 40~60 km/h 서서히 부스트
CITY_SPEED_KPH_MIN = 0
CITY_SPEED_KPH_MAX = 60
DEADZONE_ADD = 0.05

EQUINOX_DIESEL_PEDAL_CONFIG = {
    "ACCEL_MIN": ACCEL_MIN,
    "ACCEL_MAX": ACCEL_MAX,
    "ACCEL_RISE_RATE_LOW": ACCEL_RISE_RATE_LOW,
    "ACCEL_RISE_RATE_HIGH": ACCEL_RISE_RATE_HIGH,
    "ACCEL_FALL_RATE": ACCEL_FALL_RATE,
    "CITY_VTARGET_BOOST_MIN": CITY_VTARGET_BOOST_MIN,
    "CITY_VTARGET_BOOST_MAX": CITY_VTARGET_BOOST_MAX,
    "CITY_SPEED_KPH_MIN": CITY_SPEED_KPH_MIN,
    "CITY_SPEED_KPH_MAX": CITY_SPEED_KPH_MAX,
    "DEADZONE_ADD": DEADZONE_ADD,
}

# ===================== LatControlTorque =====================
class LatControlTorque(LatControl):
    def __init__(self, CP, CI):
        super().__init__(CP, CI)

        self.steer_max = 3.5
        kp = 1.2
        ki = 0.08
        kf = 0.5
        self.use_steering_angle = False
        self.steering_angle_deadzone_deg = 0.1

        self.latAccelFactor = 1.0
        self.latAccelOffset = 0.0
        self.friction = 0.08
        self.totalBucketPoints = 4000

        self.low_speed_factor_table = {
            "speed_bp": [0, 5, 10, 20, 30],
            "torque_values": [500, 450, 400, 300, 200]
        }

        self.pid = PIDController(kp, ki, k_f=kf,
                                 pos_limit=self.steer_max, neg_limit=-self.steer_max)
        self.torque_from_lateral_accel = CI.torque_from_lateral_accel()

    def update_live_torque_params(self, latAccelFactor, latAccelOffset, friction, totalBucketPoints=0):
        self.latAccelFactor = latAccelFactor
        self.latAccelOffset = latAccelOffset
        self.friction = friction
        self.totalBucketPoints = totalBucketPoints

    def update(self, active, CS, VM, params, last_actuators, steer_limited,
               desired_curvature, desired_curvature_rate, llk):
        pid_log = log.ControlsState.LateralTorqueState.new_message()

        if CS.vEgo < MIN_STEER_SPEED or not active:
            output_torque = 0.0
            pid_log.active = False
            angle_steers_des = 0.0
        else:
            actual_curvature_vm = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg),
                                                     CS.vEgo, params.roll)
            actual_curvature_llk = llk.angularVelocityCalibrated.value[2] / CS.vEgo
            actual_curvature = interp(CS.vEgo, [2.0, 5.0], [actual_curvature_vm, actual_curvature_llk])
            curvature_deadzone = 0.0

            desired_lateral_accel = desired_curvature * CS.vEgo ** 2
            actual_lateral_accel = actual_curvature * CS.vEgo ** 2
            lateral_accel_deadzone = curvature_deadzone * CS.vEgo ** 2

            isLowSpeed = Params().get_bool('IsLowSpeedFactor')
            if isLowSpeed:
                low_speed_factor = interp(CS.vEgo,
                                          self.low_speed_factor_table["speed_bp"],
                                          self.low_speed_factor_table["torque_values"])
            else:
                low_speed_factor = 0

            setpoint = desired_lateral_accel + low_speed_factor * desired_curvature
            measurement = actual_lateral_accel + low_speed_factor * actual_curvature
            error = setpoint - measurement

            pid_log.error = self.torque_from_lateral_accel(lateral_accel_value=error,
                                                           torque_params={
                                                               'latAccelFactor': self.latAccelFactor,
                                                               'friction': self.friction,
                                                               'latAccelOffset': self.latAccelOffset,
                                                               'totalBucketPoints': self.totalBucketPoints,
                                                           })

            ff = self.torque_from_lateral_accel(
                lateral_accel_value=desired_lateral_accel - params.roll * ACCELERATION_DUE_TO_GRAVITY,
                torque_params={
                    'latAccelFactor': self.latAccelFactor,
                    'friction': self.friction,
                    'latAccelOffset': self.latAccelOffset,
                    'totalBucketPoints': self.totalBucketPoints,
                },
                lateral_accel_error=error,
                lateral_accel_deadzone=lateral_accel_deadzone,
                friction_compensation=True
            )

            freeze_integrator = steer_limited or CS.steeringPressed or CS.vEgo < 5
            output_torque = self.pid.update(pid_log.error,
                                            feedforward=ff,
                                            speed=CS.vEgo,
                                            freeze_integrator=freeze_integrator)

            pid_log.active = True
            pid_log.p = self.pid.p
            pid_log.i = self.pid.i
            pid_log.d = self.pid.d
            pid_log.f = self.pid.f
            pid_log.output = -output_torque
            pid_log.actualLateralAccel = actual_lateral_accel
            pid_log.desiredLateralAccel = desired_lateral_accel
            pid_log.saturated = self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited)

            angle_steers_des = math.degrees(
                VM.get_steer_from_curvature(-desired_curvature, CS.vEgo, params.roll)) + params.angleOffsetDeg

        return -output_torque, angle_steers_des, pid_log

# ===================== LongControl =====================
def get_long_tuning_config(CP):
    return EQUINOX_DIESEL_PEDAL_CONFIG.copy()

def long_control_state_trans(CP, active, long_control_state, v_ego, v_target,
                             v_target_future, brake_pressed, cruise_standstill):
    accelerating = v_target_future > v_target
    stopping_condition = (v_ego < 2.0 and cruise_standstill) or \
                         (v_ego < CP.vEgoStopping and
                          (v_target_future < CP.vEgoStopping and not accelerating))
    starting_condition = v_target_future > CP.vEgoStarting and accelerating and not cruise_standstill

    if not active:
        return LongCtrlState.off
    if long_control_state == LongCtrlState.off:
        return LongCtrlState.pid
    if long_control_state == LongCtrlState.pid and stopping_condition:
        return LongCtrlState.stopping
    if long_control_state == LongCtrlState.stopping and starting_condition:
        return LongCtrlState.pid
    return long_control_state

class LongControl:
    def __init__(self, CP):
        self.CP = CP
        self.cfg = get_long_tuning_config(CP)
        self.long_control_state = LongCtrlState.off
        self.pid = PIDController(
            (CP.longitudinalTuning.kpBP, CP.longitudinalTuning.kpV),
            (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
            k_f=CP.longitudinalTuning.kf, rate=1/DT_CTRL
        )
        self.v_pid = 0.0
        self.last_output_accel = 0.0
        self._last_cmd_accel = 0.0
        self._last_v_target = 0.0

    def reset(self, v_pid):
        self.pid.reset()
        self.v_pid = v_pid
        self._last_cmd_accel = 0.0
        self._last_v_target = v_pid

    def _city_vtarget_boost(self, v_ego):
        kph = v_ego * 3.6
        if kph <= self.cfg["CITY_SPEED_KPH_MIN"] or kph >= self.cfg["CITY_SPEED_KPH_MAX"]:
            return 0.0
        frac = (kph - self.cfg["CITY_SPEED_KPH_MIN"]) / (self.cfg["CITY_SPEED_KPH_MAX"] - self.cfg["CITY_SPEED_KPH_MIN"])
        return self.cfg["CITY_VTARGET_BOOST_MIN"] + frac * (self.cfg["CITY_VTARGET_BOOST_MAX"] - self.cfg["CITY_VTARGET_BOOST_MIN"])

    def _rate_limit(self, desired, last, v_ego):
        kph = v_ego * 3.6
        if kph <= 10:
            rise_rate = self.cfg["ACCEL_RISE_RATE_LOW"]
        elif kph <= 40:
            rise_rate = self.cfg["ACCEL_RISE_RATE_HIGH"]
        elif kph <= 80:
            rise_rate = 1.0  # 안정적 가속
        else:
            rise_rate = self.cfg["ACCEL_RISE_RATE_HIGH"]
        dv_max_up = rise_rate * DT_CTRL
        dv_max_dn = self.cfg["ACCEL_FALL_RATE"] * DT_CTRL
        return min(desired, last + dv_max_up) if desired > last else max(desired, last - dv_max_dn)

    def update(self, active, CS, long_plan, accel_limits, t_since_plan):
        speeds = long_plan.speeds
        if len(speeds) == CONTROL_N:_
