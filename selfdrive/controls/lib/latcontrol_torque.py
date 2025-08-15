#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Patched LatControlTorque for Equinox 2020 Diesel + OpenPilot 0.8.14

- 서울 시내 주행 최적화 (저속 안정성, 앞차 거리 유지)
- 저속/고속 구간별 토크 민감도 적용
- 실시간 bucket points 확인 및 friction 보정
- PID 및 FF 개선으로 핸들 반응 향상
"""

import math
from decimal import Decimal

from cereal import log
from common.numpy_fast import interp
from selfdrive.controls.lib.latcontrol import LatControl, MIN_STEER_SPEED
from selfdrive.controls.lib.pid import PIDController
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY
from common.params import Params
import cereal.messaging as messaging

class LatControlTorque(LatControl):
    def __init__(self, CP, CI):
        super().__init__(CP, CI)

        # ---------------------- Equinox 2020 Diesel Tuning ----------------------
        self.steer_max = 3.5
        kp = 1.5        # P 증가 → 조향 반응 빠르게
        ki = 0.10       # I 증가 → 미세 속도 유지 개선
        kf = 0.55       # FF 증가 → 커브 선반영
        self.use_steering_angle = False
        self.steering_angle_deadzone_deg = 0.06  # 미세조향 반응 개선

        self.latAccelFactor = 1.0
        self.latAccelOffset = 0.0
        self.friction = 0.065        # 저속 핸들 무거움 방지
        self.totalBucketPoints = 4000

        self.low_speed_factor_table = {
            "speed_bp": [0, 5, 10, 20, 30],
            "torque_values": [600, 550, 450, 350, 250]  # 저속 민감도 증가
        }

        # PID 초기화
        self.pid = PIDController(kp, ki, k_f=kf,
                                 pos_limit=self.steer_max, neg_limit=-self.steer_max)
        self.torque_from_lateral_accel = CI.torque_from_lateral_accel()

    def update_live_torque_params(self, latAccelFactor, latAccelOffset, friction, totalBucketPoints=0):
        self.latAccelFactor = latAccelFactor
        self.latAccelOffset = latAccelOffset
        self.friction = friction
        self.totalBucketPoints = totalBucketPoints

    def update(self, active, CS, VM, params, last_actuators, steer_limited, desired_curvature, desired_curvature_rate, llk):
        pid_log = log.ControlsState.LateralTorqueState.new_message()

        if CS.vEgo < MIN_STEER_SPEED or not active:
            output_torque = 0.0
            pid_log.active = False
            angle_steers_des = 0.0
        else:
            if self.use_steering_angle:
                actual_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg),
                                                      CS.vEgo, params.roll)
                curvature_deadzone = abs(VM.calc_curvature(math.radians(self.steering_angle_deadzone_deg), CS.vEgo, 0.0))
            else:
                actual_curvature_vm = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg),
                                                         CS.vEgo, params.roll)
                actual_curvature_llk = llk.angularVelocityCalibrated.value[2] / max(CS.vEgo, 0.1)
                actual_curvature = interp(CS.vEgo, [2.0, 5.0], [actual_curvature_vm, actual_curvature_llk])
                curvature_deadzone = 0.0

            desired_lateral_accel = desired_curvature * CS.vEgo ** 2
            actual_lateral_accel = actual_curvature * CS.vEgo ** 2
            lateral_accel_deadzone = curvature_deadzone * CS.vEgo ** 2

            # ---------------------- Low speed factor ----------------------
            isLowSpeed = Params().get_bool('IsLowSpeedFactor')
            if isLowSpeed:
                low_speed_factor = interp(CS.vEgo,
                                          self.low_speed_factor_table["speed_bp"],
                                          self.low_speed_factor_table["torque_values"])
            else:
                low_speed_factor = 0

            # ---------------------- Setpoint & Measurement ----------------------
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