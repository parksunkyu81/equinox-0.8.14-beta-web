import math

from cereal import log
from common.numpy_fast import interp
from selfdrive.controls.lib.latcontrol import LatControl, MIN_STEER_SPEED
from selfdrive.controls.lib.pid import PIDController
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY
from common.params import Params
from math import copysign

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

        # ---- Corner boost 상태 (controlsd에서 내려줌) ----
        # boost_allowed_lvl1 / lvl2:
        #   True면 해당 레벨까지 조향 토크 한계를 풀어도 OK 라는 의미.
        #   lvl2가 더 강함.
        # boost_dir:
        #   +1.0이면 우로 도는 코너, -1.0이면 좌로 도는 코너.
        #   feedforward에 초반 "프리로드"를 줄 때 방향을 결정.
        self.boost_allowed_lvl1 = False
        self.boost_allowed_lvl2 = False
        self.boost_dir = 0.0

        # 저속 프리로드 모드:
        #  - 깊은 조향까지는 안 열고
        #  - 초입 반응용 프리로드/마찰 킥만 사용
        self.low_speed_preload_allowed = False

        # ----- LTP(liveTorqueParameters) 힌트 버퍼 -----
        # torqued.py가 퍼블리시하는 즉시 반영용 힌트
        self.ltp_preload_ff = 0.0         # 코너 초입 프리로드
        self.ltp_friction_kick = 0.0      # 스틱션 깨는 소펄스
        self.ltp_corner_rate_dir = 0.0    # -1/0/+1 (한 방향 rate 완화)
        self.center_hold_torque = 0.0     # 직선 중앙유지 상쇄 토크

    def update_corner_boost_state(self,
                                  lvl1: bool,
                                  lvl2: bool,
                                  lowspd: bool,
                                  direction_sign: float) -> None:
        """
        controlsd 쪽에서 고속/지속 코너 판정 후 호출.

        lvl1: 약 +30%까지 조향 토크/각 허용
        lvl2: 약 +50%까지 조향 토크/각 허용
        lowspd: 저속 코너 초입만 프리로드/마찰 킥을 넣어 굼뜸을 줄이고 싶을 때 True
        direction_sign: +1(우), -1(좌), 0(없음)
        """
        self.boost_allowed_lvl1 = bool(lvl1)
        self.boost_allowed_lvl2 = bool(lvl2)
        self.low_speed_preload_allowed = bool(lowspd)

        # 어느 모드든(고속 부스트든 저속 프리로드든) 방향성은 필요하다.
        if (lvl1 or lvl2 or lowspd):
            self.boost_dir = float(direction_sign)
        else:
            self.boost_dir = 0.0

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

        # 선택 필드(없으면 0.0) — torqued.py에서 liveValid일 때만 퍼블리시
        self.ltp_preload_ff      = float(getattr(p, 'steerPreloadFF', 0.0))
        self.ltp_friction_kick   = float(getattr(p, 'frictionKick', 0.0))
        self.ltp_corner_rate_dir = float(getattr(p, 'cornerRateBoostDir', 0.0))
        self.center_hold_torque  = float(getattr(p, 'centerHoldTorque', 0.0))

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

            # ===== LTP 힌트 1) 직선 중앙 유지 상쇄 토크 =====
            # torqued.py에서 부호 포함되어 옴 → 그대로 더하면 중앙 쏠림 억제
            ff += self.center_hold_torque

            # ===== LTP 힌트 2) 코너 초입 프리로드 + 스틱션 킥 =====
            # 방향 부호는 (controlsd에서 내려온 boost_dir 우선) → 없으면 목표 곡률 부호 사용
            dir_sign = self.boost_dir if abs(self.boost_dir) > 0.0 else (1.0 if desired_curvature >= 0.0 else -1.0)
            ltp_ff_kick = abs(self.ltp_preload_ff) + abs(self.ltp_friction_kick)
            # 과도 보호(이중적용 대비): 0.0~0.22 클램프
            if ltp_ff_kick > 0.0:
                ff += copysign(min(ltp_ff_kick, 0.22), dir_sign)

            # ===== Corner boost / Low-speed preload 적용부 =====   (2025-10-29 확장)
            #
            # case A) 고속/중고속 코너 부스트(boost_allowed_lvl1/lvl2):
            #   - 목적: 램프/고속 커브에서 핸들을 더 깊게 더 빨리 물어주기
            #   - 조치:
            #       * feedforward에 비교적 큰 프리로드+마찰킥을 얹음
            #       * steer_max(허용 토크/각)를 1.3x~1.5x로 확장
            #
            # case B) 저속 프리로드(low_speed_preload_allowed):
            #   - 목적: 교차로/국도 저속 코너 초입 굼뜸 개선
            #   - 조치:
            #       * feedforward에만 소프트 프리로드/킥 추가
            #       * steer_max는 기본값 그대로 (안전: 깊이까지 막 벌리지 않음)
            #
            steer_max_dynamic = float(self.steer_max)

            # LTP 힌트 3) cornerRateBoostDir: 같은 방향이면 한계를 살짝 풀어줌
            # (torqued에서 이미 0.35 스케일 적용됨 → 여기선 1.12배만)
            if self.ltp_corner_rate_dir != 0.0:
                # 목표 곡률 부호와 cornerRateBoostDir 부호가 같을 때만 완화
                goal_dir = 1.0 if desired_curvature >= 0.0 else -1.0
                if copysign(1.0, goal_dir) == copysign(1.0, self.ltp_corner_rate_dir):
                    steer_max_dynamic *= 1.12


            if self.boost_allowed_lvl1 or self.boost_allowed_lvl2:
                # 고속/중고속용 강한 킥
                PRELOAD_TORQUE = 0.08  # 비교적 큰 초기 물림
                FRICTION_KICK = 0.05  # EPS 스틱션 깨기
                ff += copysign(PRELOAD_TORQUE + FRICTION_KICK, self.boost_dir)

                if self.boost_allowed_lvl2:
                    steer_max_dynamic *= 1.5
                elif self.boost_allowed_lvl1:
                    steer_max_dynamic *= 1.3

                # 과격 폭주 방지: 절대 1.5배 이상은 금지
                steer_max_dynamic = min(steer_max_dynamic, self.steer_max * 1.5)

            elif self.low_speed_preload_allowed:
                # 저속 프리로드 전용: 깊이 풀지 말고 초입만 밀어준다
                PRELOAD_TORQUE_LO = 0.04  # 더 부드러운 스타트
                FRICTION_KICK_LO = 0.02  # 살짝만 스틱션 깨기
                ff += copysign(PRELOAD_TORQUE_LO + FRICTION_KICK_LO, self.boost_dir)

                # steer_max_dynamic 그대로 self.steer_max 유지
                steer_max_dynamic = float(self.steer_max)

            # PID 토크 한계를 (동적 steer_max_dynamic) 기준으로 반영
            self.pid.pos_limit = steer_max_dynamic
            self.pid.neg_limit = -steer_max_dynamic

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
            # saturation 판정도 현재 열려있는 동적 한계 기준으로
            pid_log.saturated = self._check_saturation(
                steer_max_dynamic - abs(output_torque) < 1e-3,
                CS,
                steer_limited
            )
            angle_steers_des = math.degrees(VM.get_steer_from_curvature(-desired_curvature, CS.vEgo, params.roll)) + params.angleOffsetDeg

        return -output_torque, angle_steers_des, pid_log