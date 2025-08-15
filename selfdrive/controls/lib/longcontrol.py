#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Equinox 2020 Diesel Patch (OpenPilot 0.8.14)
- LatControlTorque + LongControl 통합
- 타입 안전성 보장 (float 변환 적용)
- 저속 안정 가속, 앞차 거리 유지
- 핸들 토크 튜닝 최적화
"""

import math
from cereal import log, car
from common.numpy_fast import interp, clip
from common.realtime import DT_CTRL
from selfdrive.controls.lib.latcontrol import LatControl, MIN_STEER_SPEED
from selfdrive.controls.lib.pid import PIDController
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY
from selfdrive.controls.lib.drive_helpers import CONTROL_N, apply_deadzone
from selfdrive.modeld.constants import T_IDXS
from common.params import Params

LongCtrlState = car.CarControl.Actuators.LongControlState

# ===================== LongControl Tuning =====================
ACCEL_MIN_ISO = -3.5
ACCEL_MAX_ISO = 2.0
ACCEL_MIN = -4.5
ACCEL_MAX = 2.0
ACCEL_RISE_RATE_LOW = 6.0
ACCEL_RISE_RATE_HIGH = 2.0
ACCEL_FALL_RATE = 3.0
CITY_VTARGET_BOOST_MIN = 0.02
CITY_VTARGET_BOOST_MAX = 0.03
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
        rise_rate = self.cfg["ACCEL_RISE_RATE_LOW"] if kph <= 10 else self.cfg["ACCEL_RISE_RATE_HIGH"]
        dv_max_up = rise_rate * DT_CTRL
        dv_max_dn = self.cfg["ACCEL_FALL_RATE"] * DT_CTRL
        if desired > last:
            return min(desired, last + dv_max_up)
        else:
            return max(desired, last - dv_max_dn)

    def update(self, active, CS, long_plan, accel_limits, t_since_plan):
        speeds = long_plan.speeds
        if len(speeds) == CONTROL_N:
            v_target = interp(t_since_plan, T_IDXS[:CONTROL_N], speeds)
            a_target = interp(t_since_plan, T_IDXS[:CONTROL_N], long_plan.accels)

            v_target_lower = interp(self.CP.longitudinalActuatorDelayLowerBound + t_since_plan, T_IDXS[:CONTROL_N], speeds)
            a_target_lower = 2*(v_target_lower - v_target)/self.CP.longitudinalActuatorDelayLowerBound - a_target

            v_target_upper = interp(self.CP.longitudinalActuatorDelayUpperBound + t_since_plan, T_IDXS[:CONTROL_N], speeds)
            a_target_upper = 2*(v_target_upper - v_target)/self.CP.longitudinalActuatorDelayUpperBound - a_target

            a_target = min(a_target_lower, a_target_upper)
            v_target_future = speeds[-1]
        else:
            v_target = 0.0
            v_target_future = 0.0
            a_target = 0.0

        a_target = clip(a_target, ACCEL_MIN_ISO, ACCEL_MAX_ISO)

        req_min, req_max = accel_limits
        tuned_min = self.cfg["ACCEL_MIN"]
        tuned_max = self.cfg["ACCEL_MAX"]
        accel_limits = (max(req_min, tuned_min), min(req_max, tuned_max))

        self.pid.neg_limit = accel_limits[0]
        self.pid.pos_limit = accel_limits[1]

        output_accel = self.last_output_accel
        self.long_control_state = long_control_state_trans(
            self.CP, active, self.long_control_state, CS.vEgo,
            v_target, v_target_future, CS.brakePressed, CS.cruiseState.standstill
        )

        if self.long_control_state == LongCtrlState.off or CS.gasPressed or CS.brakePressed:
            self.reset(CS.vEgo)
            output_accel = 0.0

        elif self.long_control_state == LongCtrlState.pid:
            boost = self._city_vtarget_boost(CS.vEgo)
            if boost > 0.0:
                v_target *= (1.0 + boost)

            v_target_ramped = self._rate_limit(v_target, self._last_v_target, CS.vEgo)
            self._last_v_target = v_target_ramped
            self.v_pid = v_target_ramped

            deadzone = interp(CS.vEgo, self.CP.longitudinalTuning.deadzoneBP,
                              [v + DEADZONE_ADD for v in self.CP.longitudinalTuning.deadzoneV])
            prevent_overshoot = (not self.CP.stoppingControl and
                                 CS.vEgo < 1.5 and v_target_future < 0.7 and v_target_future < self.v_pid)
            freeze_integrator = prevent_overshoot

            error = self.v_pid - CS.vEgo
            error_deadzone = apply_deadzone(error, deadzone)
            cmd = self.pid.update(error_deadzone, speed=CS.vEgo, feedforward=a_target,
                                  freeze_integrator=freeze_integrator)

            if prevent_overshoot:
                cmd = min(cmd, 0.0)

            cmd = clip(cmd, accel_limits[0], accel_limits[1])
            cmd = self._rate_limit(cmd, self._last_cmd_accel, CS.vEgo)
            self._last_cmd_accel = cmd
            output_accel = cmd

        elif self.long_control_state == LongCtrlState.stopping:
            decel_rate = self.CP.stoppingDecelRate * (1.5 if self.cfg["ACCEL_MIN"] < -4.0 else 1.0)
            if not CS.standstill or output_accel > self.CP.stopAccel:
                output_accel -= decel_rate * DT_CTRL
            output_accel = clip(output_accel, accel_limits[0], accel_limits[1])
            output_accel = self._rate_limit(output_accel, self._last_cmd_accel, CS.vEgo)
            self._last_cmd_accel = output_accel
            self.reset(CS.vEgo)

        self.last_output_accel = output_accel
        return float(clip(output_accel, accel_limits[0], accel_limits[1]))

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
        self.totalBucketPoints = 4000.0  # 타입 안전 float
        self.low_speed_factor_table = {
            "speed_bp": [0, 5, 10, 20, 30],
            "torque_values": [500, 450, 400, 300, 200]
        }

        self.pid = PIDController(kp, ki, k_f=kf,
                                 pos_limit=self.steer_max, neg_limit=-self.steer_max)
        self.torque_from_lateral_accel = CI.torque_from_lateral_accel()

    def update_live_torque_params(self, latAccelFactor, latAccelOffset, friction, totalBucketPoints=0.0):
        self.latAccelFactor = float(latAccelFactor)
        self.latAccelOffset = float(latAccelOffset)
        self.friction = float(friction)
        self.totalBucketPoints = float(totalBucketPoints)

    def update(self, active, CS, VM, params, last_actuators, steer_limited,
               desired_curvature, desired_curvature_rate, llk):
        pid_log = log.ControlsState.LateralTorqueState.new_message()

        if CS.vEgo < MIN_STEER_SPEED or not active:
            output_torque = 0.0
            pid_log.active = False
            angle_steers_des = 0.0
        else:
            actual_curvature_vm = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - float(params.angleOffsetDeg)),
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
                low_speed_factor = 0.0

            setpoint = desired_lateral_accel + low_speed_factor * desired_curvature
            measurement = actual_lateral_accel + low_speed_factor * actual_curvature

            error = setpoint - measurement
            pid_log.error = float(self.torque_from_lateral_accel(
                lateral_accel_value=error,
                torque_params={
                    'latAccelFactor': self.latAccelFactor,
                    'friction': self.friction,
                    'latAccelOffset': self.latAccelOffset,
                    'totalBucketPoints': self.totalBucketPoints,
                }
            ))

            ff = float(self.torque_from_lateral_accel(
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
            ))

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
            pid_log.output = -float(output_torque)
            pid_log.actualLateralAccel = float(actual_lateral_accel)
            pid_log.desiredLateralAccel = float(desired_lateral_accel)
            pid_log.saturated = self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited)

            angle_steers_des = float(math.degrees(
                VM.get_steer_from_curvature(-desired_curvature, CS.vEgo, params.roll))) + float(params.angleOffsetDeg)

        return -float(output_torque), angle_steers_des, pid_log
