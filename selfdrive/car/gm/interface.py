#!/usr/bin/env python3
from cereal import car
from common.numpy_fast import interp
from math import fabs
from common.conversions import Conversions as CV
from selfdrive.ntune import ntune_scc_get
from selfdrive.car.gm.values import CAR, CruiseButtons, CarControllerParams, NO_ASCM
from selfdrive.car import STD_CARGO_KG, scale_rot_inertia, scale_tire_stiffness, gen_empty_fingerprint, \
    get_safety_config
from selfdrive.car.interfaces import CarInterfaceBase
from selfdrive.ntune import ntune_common_get, ntune_torque_get
from common.params import Params
from decimal import Decimal

ButtonType = car.CarState.ButtonEvent.Type
EventName = car.CarEvent.EventName
GearShifter = car.CarState.GearShifter


def get_steer_feedforward_sigmoid(desired_angle, v_ego, ANGLE, ANGLE_OFFSET, SIGMOID_SPEED, SIGMOID, SPEED):
    x = ANGLE * (desired_angle + ANGLE_OFFSET)
    sigmoid = x / (1 + fabs(x))
    return (SIGMOID_SPEED * sigmoid * v_ego) + (SIGMOID * sigmoid) + (SPEED * v_ego)

class CarInterface(CarInterfaceBase):

    @staticmethod
    def get_pid_accel_limits(CP, current_speed, cruise_speed):
       params = CarControllerParams(CP)
       return params.ACCEL_MIN, params.ACCEL_MAX
       #v_current_kph = current_speed * CV.MS_TO_KPH
       #accel_max_bp = [10., 20., 50.]
       #accel_max_v = [0.7, 1.0, 0.95]
       #return params.ACCEL_MIN, interp(v_current_kph, accel_max_bp, accel_max_v)

    # Determined by iteratively plotting and minimizing error for f(angle, speed) = steer.
    @staticmethod
    def get_steer_feedforward_bolt_euv(desired_angle, v_ego):
        ANGLE = 0.0758345580739845
        ANGLE_OFFSET = 0.31396926577596984
        SIGMOID_SPEED = 0.04367532050459129
        SIGMOID = 0.43144116109994846
        SPEED = -0.002654134623368279
        return get_steer_feedforward_sigmoid(desired_angle, v_ego, ANGLE, ANGLE_OFFSET, SIGMOID_SPEED, SIGMOID, SPEED)

    @staticmethod
    def get_steer_feedforward_bolt(desired_angle, v_ego):
        ANGLE = 0.06370624896135679
        ANGLE_OFFSET = 0.32536345911579184
        SIGMOID_SPEED = 0.06479105208670367
        SIGMOID = 0.34485246691603205
        SPEED = -0.0010645479469461995
        return get_steer_feedforward_sigmoid(desired_angle, v_ego, ANGLE, ANGLE_OFFSET, SIGMOID_SPEED, SIGMOID, SPEED)

    def get_steer_feedforward_function(self):
        lateral_control = Params().get("LateralControl", encoding='utf-8')
        if lateral_control == 'PID':
            return self.get_steer_feedforward_bolt_euv    # bolt EUV
        else:
            return CarInterfaceBase.get_steer_feedforward_default

    @staticmethod
    def get_params(candidate, fingerprint=gen_empty_fingerprint(), car_fw=None, disable_radar=False):
        ret = CarInterfaceBase.get_std_params(candidate, fingerprint)
        ret.carName = "gm"
        ret.safetyConfigs = [get_safety_config(car.CarParams.SafetyModel.gm)]
        ret.alternativeExperience = 1  # UNSAFE_DISABLE_DISENGAGE_ON_GAS
        ret.pcmCruise = False  # stock cruise control is kept off
        ret.openpilotLongitudinalControl = True  # ASCM vehicles use OP for long
        ret.radarOffCan = False  # ASCM vehicles (typically) have radar

        # Default to normal torque limits
        ret.safetyConfigs[0].safetyParam = 0

        # Start with a baseline lateral tuning for all GM vehicles. Override tuning as needed in each model section below.
        ret.enableGasInterceptor = 0x201 in fingerprint[0]
        #ret.minEnableSpeed = 18 * CV.MPH_TO_MS
        ret.minSteerSpeed = 11 * CV.KPH_TO_MS
        ret.minEnableSpeed = -1
        ret.steerRateCost = 0.2  # def : 2.0

        # steerActuatorDelay, steerMaxV 커질수록 인으로 붙고, scale 작을수록 인으로 붙는다.
        # steeractuatordelay는 계산된 주행곡선을 좀더 빠르게 혹은 느리게 반영할지를 결정합니다
        #ret.steerActuatorDelay = max(ntune_common_get('steerActuatorDelay'), 0.1)
        ret.steerActuatorDelay = 0.2  # def: 0.2 Default delay, not measured yet

        ret.mass = 3500. * CV.LB_TO_KG + STD_CARGO_KG
        ret.wheelbase = 2.72
        ret.centerToFront = ret.wheelbase * 0.4
        ret.steerRatio = 16.8  # default Equinox 2019
        # no rear steering, at least on the listed cars above
        ret.steerRatioRear = 0.
        ret.steerControlType = car.CarParams.SteerControlType.torque

        tire_stiffness_factor = 0.444  # 1. 을 기준으로 줄면 민감(오버), 커지면 둔감(언더) DEF : 0.5
        ret.maxSteeringAngleDeg = 1000.  # 최대 조향 각도
        #ret.disableLateralLiveTuning = True

        ret.lateralTuning.init('torque')
        ret.lateralTuning.torque.useSteeringAngle = True
        max_lat_accel = 2.6531724862969748
        ret.lateralTuning.torque.kp = 1.0 / max_lat_accel
        ret.lateralTuning.torque.kf = 0.1919764879840985 / max_lat_accel
        ret.lateralTuning.torque.ki = 0.009054123646805178 / max_lat_accel
        ret.lateralTuning.torque.friction = 0.175

        ret.lateralTuning.torque.kd = 1.0
        ret.lateralTuning.torque.deadzone = 0.03

        """lateral_control = Params().get("LateralControl", encoding='utf-8')
        if lateral_control == 'INDI':
            ret.lateralTuning.init('indi')
            ret.lateralTuning.indi.innerLoopGainBP = [0.]
            ret.lateralTuning.indi.innerLoopGainV = [3.3]
            ret.lateralTuning.indi.outerLoopGainBP = [0.]
            ret.lateralTuning.indi.outerLoopGainV = [2.8]
            ret.lateralTuning.indi.timeConstantBP = [0.]
            ret.lateralTuning.indi.timeConstantV = [1.4]
            ret.lateralTuning.indi.actuatorEffectivenessBP = [0.]
            ret.lateralTuning.indi.actuatorEffectivenessV = [1.8]
        elif lateral_control == 'LQR':
            ret.lateralTuning.init('lqr')
            ret.lateralTuning.lqr.scale = 1955.0
            ret.lateralTuning.lqr.ki = 0.0315
            ret.lateralTuning.lqr.dcGain = 0.002237852961363602
            ret.lateralTuning.lqr.a = [0., 1., -0.22619643, 1.21822268]
            ret.lateralTuning.lqr.b = [-1.92006585e-04, 3.95603032e-05]
            ret.lateralTuning.lqr.c = [1., 0.]
            ret.lateralTuning.lqr.k = [-110.73572306, 451.22718255]
            ret.lateralTuning.lqr.l = [0.3233671, 0.3185757]
        elif lateral_control == 'PID':
            ret.lateralTuning.init('pid')
            ret.minEnableSpeed = -1
            ret.mass = 1616. + STD_CARGO_KG
            ret.wheelbase = 2.60096
            ret.steerRatio = 16.8
            ret.steerRatioRear = 0.
            ret.centerToFront = 2.0828  # ret.wheelbase * 0.4 # wild guess
            tire_stiffness_factor = 1.0
            # still working on improving lateral
            # ret.steerRateCost = 0.5
            ret.steerActuatorDelay = 0.
            ret.lateralTuning.pid.kpBP, ret.lateralTuning.pid.kiBP = [[10., 41.0], [10., 41.0]]
            ret.lateralTuning.pid.kpV, ret.lateralTuning.pid.kiV = [[0.14, 0.24], [0.01, 0.021]]
            # ret.lateralTuning.pid.kdBP = [0.]
            # ret.lateralTuning.pid.kdV = [0.5]
            ret.lateralTuning.pid.kf = 1.  # for get_steer_feedforward_bolt()
        else:
            params = Params()
            ret.lateralTuning.init('torque')

            try:
              torque_lat_accel_factor = ntune_torque_get('latAccelFactor')  # LAT_ACCEL_FACTOR
              torque_friction = ntune_torque_get('friction')  # FRICTION
            except:
              torque_lat_accel_factor = float(
                    Decimal(params.get("TorqueMaxLatAccel", encoding="utf8")) * Decimal('0.1'))  # LAT_ACCEL_FACTOR
              torque_friction = float(
                    Decimal(params.get("TorqueFriction", encoding="utf8")) * Decimal('0.001'))  # FRICTION
            CarInterfaceBase.configure_torque_tune(ret.lateralTuning, torque_lat_accel_factor, torque_friction)
            """

        # TODO: get actual value, for now starting with reasonable value for
        # civic and scaling by mass and wheelbase
        ret.rotationalInertia = scale_rot_inertia(ret.mass, ret.wheelbase)

        # TODO: start from empirically derived lateral slip stiffness for the civic and scale by
        # mass and CG position, so all cars will have approximately similar dyn behaviors
        ret.tireStiffnessFront, ret.tireStiffnessRear = scale_tire_stiffness(ret.mass, ret.wheelbase, ret.centerToFront,
                                                                             tire_stiffness_factor=tire_stiffness_factor)

        # longitudinal
        # --- 서울 시내용 longitudinal tuning ---
        """
        [안전 적용 & 미세조정 가이드]

        - 먼저 한산한 구간에서 0→ 50→ 0 km/h 반복해보며 급가속/급감속 흔적이 있는지 확인.
        - 시내에서 붙는 느낌이 너무 무디다면 kpV의 0/5/10km/h 지점을 각각 +0.02씩 올려보세요.
        - 고속에서 가속이 답답하면 50~80km/h 지점 kpV만 +0.02~+0.04 범위로 소폭 보강.
        - 감속 시 엔진브레이크가 덜 느껴진다면 kiV(25/130 구간)를 각각 -0.01씩 낮춰 재테스트.
        - 가능한 경우, kfV(feedforward)도 -0.02~-0.05 범위에서 추가 감쇠하면 “급히 당기는 느낌”이 더 줄어듭니다.
        
        ret.longitudinalTuning.kpBP = [0., 5. * CV.KPH_TO_MS, 10. * CV.KPH_TO_MS, 20. * CV.KPH_TO_MS,
                                       30. * CV.KPH_TO_MS, 50. * CV.KPH_TO_MS, 60. * CV.KPH_TO_MS,
                                       80. * CV.KPH_TO_MS, 130. * CV.KPH_TO_MS]
        ret.longitudinalTuning.kpV = [0.82, 0.76, 0.68, 0.63, 0.58, 0.53, 0.48, 0.43, 0.39]
        ret.longitudinalTuning.kiBP = [0., 25. * CV.KPH_TO_MS, 130. * CV.KPH_TO_MS]
        ret.longitudinalTuning.kiV = [0.16, 0.12, 0.08]
        ret.longitudinalActuatorDelayLowerBound = 0.05  # 값을 줄이면 액츄에이터의 지연시간이 감소하여 보다 빠른 응답
        ret.longitudinalActuatorDelayUpperBound = 0.1
        
        """
        # ------------------------------
        # 안정적이고 인간같은 감속 중심 튜닝 (kfBP 없음)
        # ------------------------------
        """
        # 속도 브레이크포인트 (m/s)
        ret.longitudinalTuning.kpBP = [
            0., 5. * CV.KPH_TO_MS, 10. * CV.KPH_TO_MS, 20. * CV.KPH_TO_MS,
                30. * CV.KPH_TO_MS, 50. * CV.KPH_TO_MS, 60. * CV.KPH_TO_MS,
                80. * CV.KPH_TO_MS, 130. * CV.KPH_TO_MS
        ]

        # 비례게인(kp)
        # - 저속: 적당히 반응하지만 과민하지 않게 (사람처럼 반응 후 부드럽게)
        # - 중/고속: 자연스럽게 완만하게 반응
        ret.longitudinalTuning.kpV = [
            1.10,  # 0 km/h   (민첩성 유지)
            1.05,  # 5 km/h
            1.00,  # 10 km/h
            0.92,  # 20 km/h
            0.85,  # 30 km/h
            0.60,  # 50 km/h
            0.55,  # 60 km/h
            0.48,  # 80 km/h
            0.40  # 130 km/h
        ]

        # 적분 브레이크포인트 (m/s)
        ret.longitudinalTuning.kiBP = [
            0., 25. * CV.KPH_TO_MS, 130. * CV.KPH_TO_MS
        ]

        # 적분게인(ki) — 감속 시 목표를 천천히 맞추도록 보강 (저속에서 특히)
        # ki를 키우면 '지속적 오차'를 줄여서 가속 명령을 일정하게 만들어 브레이크 사용을 줄임
        ret.longitudinalTuning.kiV = [
            0.20,  # 0 km/h (기존보다 올려 출발/저속에서 잔여오차 보정)
            0.12,  # 25 km/h
            0.06  # 130 km/h
        ]

        # 액추에이터 지연 — 약간 더 보수적으로 해서 과도한 명령 억제
        ret.longitudinalActuatorDelayLowerBound = 0.04
        ret.longitudinalActuatorDelayUpperBound = 0.10
        """

        ret.longitudinalTuning.kpBP = [0., 5. * CV.KPH_TO_MS, 10. * CV.KPH_TO_MS, 20. * CV.KPH_TO_MS,
                                       30. * CV.KPH_TO_MS, 50. * CV.KPH_TO_MS, 60. * CV.KPH_TO_MS,
                                       80. * CV.KPH_TO_MS, 130. * CV.KPH_TO_MS]
        ret.longitudinalTuning.kpV = [0.82, 0.76, 0.68, 0.63, 0.58, 0.53, 0.48, 0.43, 0.39]
        ret.longitudinalTuning.kiBP = [0., 25. * CV.KPH_TO_MS, 130. * CV.KPH_TO_MS]
        ret.longitudinalTuning.kiV = [0.16, 0.12, 0.08]
        ret.longitudinalActuatorDelayLowerBound = 0.15
        ret.longitudinalActuatorDelayUpperBound = 0.15

        ret.stopAccel = -2.0
        ret.stoppingDecelRate = 0.8
        ret.vEgoStopping = 0.5
        ret.vEgoStarting = 0.5
        ret.stoppingControl = True

        ret.steerLimitTimer = 0.4
        ret.radarTimeStep = 0.0667  # GM radar runs at 15Hz instead of standard 20Hz

        return ret

    def _update(self, c: car.CarControl) -> car.CarState:
        pass

    # returns a car.CarState
    def update(self, c, can_strings):
        self.cp.update_strings(can_strings)
        self.cp_loopback.update_strings(can_strings)

        ret = self.CS.update(self.cp, self.cp_loopback)

        ret.canValid = self.cp.can_valid and self.cp_loopback.can_valid
        ret.cruiseState.enabled = ret.cruiseState.available

        buttonEvents = []

        if self.CS.cruise_buttons != self.CS.prev_cruise_buttons and self.CS.prev_cruise_buttons != CruiseButtons.INIT:
            be = car.CarState.ButtonEvent.new_message()
            be.type = ButtonType.unknown
            if self.CS.cruise_buttons != CruiseButtons.UNPRESS:
                be.pressed = True
                but = self.CS.cruise_buttons
            else:
                be.pressed = False
                but = self.CS.prev_cruise_buttons
            if but == CruiseButtons.RES_ACCEL:
                if not (ret.cruiseState.enabled and ret.standstill):
                    be.type = ButtonType.accelCruise  # Suppress resume button if we're resuming from stop so we don't adjust speed.
            elif but == CruiseButtons.DECEL_SET:
                be.type = ButtonType.decelCruise
            elif but == CruiseButtons.CANCEL:
                be.type = ButtonType.cancel
            elif but == CruiseButtons.MAIN:
                be.type = ButtonType.altButton3
            buttonEvents.append(be)

        ret.buttonEvents = buttonEvents
        # TODO: JJS Move this to appropriate place (check other brands)
        EXTRA_GEARS = [GearShifter.sport, GearShifter.low, GearShifter.eco, GearShifter.manumatic]
        events = self.create_common_events(ret, extra_gears=EXTRA_GEARS, pcm_enable=self.CS.CP.pcmCruise)

        # --- 앞차 거리 + 급가속 억제 통합 ---
        if hasattr(ret, 'dRel') and ret.dRel is not None and hasattr(ret, 'vRel') and ret.vRel is not None:
            # 목표 거리: 속도에 따라 최소 5m, 최대 7m
            target_gap = max(5.0, min(ret.vEgo * 1.2, 7.0))
            # 거리 기반 비율: 1보다 크면 1로 제한
            gap_ratio = min(ret.dRel / target_gap, 1.0)
            # 상대속도 기반 가속 억제: 앞차와 가까워지면 0~1 사이 비율
            rel_factor = max(0.0, min(1.0, 1 - ret.vRel / 5.0))
            # 최종 가속 조정: 거리 + 상대속도 반영
            accel_mod = gap_ratio * 0.6 + 0.4
            accel_mod *= rel_factor
            # 엑셀 페달 최소화 + 급가속 억제
            c.accel = np.clip(c.accel * accel_mod, -3.0, 1.2)
        elif hasattr(ret, 'dRel') and ret.dRel is not None:
            # 상대속도 정보 없으면 거리 기반만 적용
            target_gap = max(5.0, min(ret.vEgo * 1.2, 7.0))
            gap_ratio = min(ret.dRel / target_gap, 1.0)
            accel_mod = gap_ratio * 0.6 + 0.4
            c.accel = np.clip(c.accel * accel_mod, -3.0, 1.2)

        if self.CP.enableGasInterceptor:
            if not self.CS.main_on:  # lat dis-engage
                for b in ret.buttonEvents:
                    if (b.type == ButtonType.decelCruise and not b.pressed) and not self.CS.adaptive_Cruise:
                        self.CS.adaptive_Cruise = True
                        self.CS.enable_lkas = True
                        events.add(EventName.buttonEnable)
                        break
                    if (b.type == ButtonType.accelCruise and not b.pressed) and not self.CS.adaptive_Cruise:
                        self.CS.adaptive_Cruise = True
                        self.CS.enable_lkas = True
                        events.add(EventName.buttonEnable)
                        break
                    if (b.type == ButtonType.cancel and b.pressed) and self.CS.adaptive_Cruise:
                        self.CS.adaptive_Cruise = False
                        self.CS.enable_lkas = False
                        # events.add(EventName.buttonEnable)
                        events.add(EventName.buttonCancel)
                        break
                    if (b.type == ButtonType.altButton3 and b.pressed):  # and self.CS.adaptive_Cruise
                        self.CS.adaptive_Cruise = False
                        self.CS.enable_lkas = True
                        events.add(EventName.buttonEnable)  # 어느 이벤트가 먼저인지 확인
                        break
            else:  # lat engage
                self.CS.adaptive_Cruise = False
                self.CS.enable_lkas = True

        else:
            if self.CS.main_on:  # wihtout pedal case
                self.CS.adaptive_Cruise = False
                self.CS.enable_lkas = True

        ###

        ret.events = events.to_msg()

        # copy back carState packet to CS
        self.CS.out = ret.as_reader()

        return self.CS.out

    def apply(self, c, controls):
        hud_control = c.hudControl
        hud_v_cruise = hud_control.setSpeed
        if hud_v_cruise > 70:
            hud_v_cruise = 0

        # For Openpilot, "enabled" includes pre-enable.
        # In GM, PCM faults out if ACC command overlaps user gas.
        # Does not apply when no built-in ACC
        # TODO: This isn't working right... should maybe use unsafe blah blah
        # pedal was disengaging
        if not self.CP.enableGasInterceptor or self.CP.carFingerprint in NO_ASCM:
            enabled = c.enabled  # and not self.CS.out.gasPressed
        else:
            enabled = c.enabled

        new_actuators, can_sends = self.CC.update(c, enabled, self.CS, self.frame,
                                                  controls,
                                                  c.actuators,
                                                  hud_v_cruise, hud_control.lanesVisible,
                                                  hud_control.leadVisible, hud_control.visualAlert)

        self.frame += 1
        return new_actuators, can_sends
