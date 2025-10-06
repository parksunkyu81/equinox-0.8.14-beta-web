import math

from cereal import log
from common.numpy_fast import interp
from selfdrive.controls.lib.latcontrol import LatControl, MIN_STEER_SPEED
from selfdrive.controls.lib.pid import PIDController
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY
from common.params import Params

LOW_SPEED_X = [0, 5, 10, 20, 30]
LOW_SPEED_Y = [15, 10, 0, 0, 5]


class LatControlTorque(LatControl):
    def __init__(self, CP, CI):
        super().__init__(CP, CI)
        self.pid = PIDController(CP.lateralTuning.torque.kp, CP.lateralTuning.torque.ki,
                                 k_f=CP.lateralTuning.torque.kf, pos_limit=self.steer_max, neg_limit=-self.steer_max)
        self.torque_from_lateral_accel = CI.torque_from_lateral_accel()
        self.use_steering_angle = CP.lateralTuning.torque.useSteeringAngle
        self.steering_angle_deadzone_deg = CP.lateralTuning.torque.steeringAngleDeadzoneDeg
        # 오프라인 시드로 초기화
        self.update_live_torque_params(CP.lateralTuning.torque.latAccelFactor,
                                       CP.lateralTuning.torque.latAccelOffset,
                                       CP.lateralTuning.torque.friction)

    def update_live_torque_params(self, latAccelFactor, latAccelOffset, friction, totalBucketPoints=0):
        self.live_torque_params = {
            'latAccelFactor': float(latAccelFactor),
            'latAccelOffset': float(latAccelOffset),
            'friction': float(friction),
            'totalBucketPoints': float(totalBucketPoints),
        }

    def refresh_from_msg(self, ltp_msg):
        if ltp_msg is None or not getattr(ltp_msg, 'valid', False):
            return
        p = ltp_msg.liveTorqueParameters
        # liveValid 여부와 무관하게 "filtered" 값은 항상 유효(EMA) → 안전하게 사용
        self.update_live_torque_params(
            p.latAccelFactorFiltered,
            p.latAccelOffsetFiltered,
            p.frictionCoefficientFiltered,
            p.totalBucketPoints,
        )

    def update(self, active, CS, VM, params, last_actuators, steer_limited, desired_curvature, desired_curvature_rate, llk):
        pid_log = log.ControlsState.LateralTorqueState.new_message()

        if CS.vEgo < MIN_STEER_SPEED or not active:
            output_torque = 0.0
            pid_log.active = False
            angle_steers_des = 0.0
        else:
            if self.use_steering_angle:
                actual_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), CS.vEgo, params.roll)
                curvature_deadzone = abs(VM.calc_curvature(math.radians(self.steering_angle_deadzone_deg), CS.vEgo, 0.0))
            else:
                actual_curvature_vm = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), CS.vEgo, params.roll)
                actual_curvature_llk = llk.angularVelocityCalibrated.value[2] / CS.vEgo
                actual_curvature = interp(CS.vEgo, [2.0, 5.0], [actual_curvature_vm, actual_curvature_llk])
                curvature_deadzone = 0.0

            desired_lateral_accel = desired_curvature * CS.vEgo ** 2
            actual_lateral_accel  = actual_curvature * CS.vEgo ** 2
            lateral_accel_deadzone = curvature_deadzone * CS.vEgo ** 2

            isLowSpeed = Params().get_bool('IsLowSpeedFactor')
            if isLowSpeed:
                low_speed_factor = interp(CS.vEgo, [0, 10, 20], [500, 500, 200])
            else:
                low_speed_factor = interp(CS.vEgo, [0, 5], [300, 0])

            setpoint = desired_lateral_accel + low_speed_factor * desired_curvature
            measurement = actual_lateral_accel + low_speed_factor * actual_curvature

            error = setpoint - measurement
            pid_log.error = self.torque_from_lateral_accel(
                lateral_accel_value=error,
                torque_params=self.live_torque_params,
            )

            ff = self.torque_from_lateral_accel(
                lateral_accel_value=desired_lateral_accel - params.roll * ACCELERATION_DUE_TO_GRAVITY,
                torque_params=self.live_torque_params,
                lateral_accel_error=error,
                lateral_accel_deadzone=lateral_accel_deadzone,
                friction_compensation=True,
            )

            freeze_integrator = steer_limited or CS.steeringPressed or CS.vEgo < 5
            output_torque = self.pid.update(pid_log.error, feedforward=ff, speed=CS.vEgo, freeze_integrator=freeze_integrator)

            pid_log.active = True
            pid_log.p = self.pid.p
            pid_log.i = self.pid.i
            pid_log.d = self.pid.d
            pid_log.f = self.pid.f
            pid_log.output = -output_torque
            pid_log.actualLateralAccel = actual_lateral_accel
            pid_log.desiredLateralAccel = desired_lateral_accel
            pid_log.saturated = self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited)

            angle_steers_des = math.degrees(VM.get_steer_from_curvature(-desired_curvature, CS.vEgo, params.roll)) + params.angleOffsetDeg

        return -output_torque, angle_steers_des, pid_log