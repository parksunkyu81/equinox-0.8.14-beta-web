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
import cereal.messaging as messaging

ButtonType = car.CarState.ButtonEvent.Type
EventName = car.CarEvent.EventName
GearShifter = car.CarState.GearShifter


def get_steer_feedforward_sigmoid(desired_angle, v_ego, ANGLE, ANGLE_OFFSET, SIGMOID_SPEED, SIGMOID, SPEED):
    x = ANGLE * (desired_angle + ANGLE_OFFSET)
    sigmoid = x / (1 + fabs(x))
    return (SIGMOID_SPEED * sigmoid * v_ego) + (SIGMOID * sigmoid) + (SPEED * v_ego)

class CarInterface(CarInterfaceBase):

    def __init__(self, CP, CarController, CarState):
        # 원래 부모 초기화 먼저
        super().__init__(CP, CarController, CarState)

        # controlsd에서 쓸 수 있게 저장할 snapshot 버퍼
        # (stallDemandOpenroad 등 custom 필드도 여기서 접근 가능하게)
        dat = messaging.new_message('controlsState')
        # 안전하게 초기화
        dat.valid = False
        # 커스텀 필드 기본값 (capnp에 필드 추가되어 있다고 가정)
        try:
            dat.controlsState.stallDemandOpenroad = False
        except Exception:
            pass

        self.controlsState = dat.controlsState

        # --- UI 페달 플래시 상태( stallDemandOpenroad 펄스 시 0↔130% 토글 ) ---
        self._stall_ui_flash_until = 0.0   # 플래시 종료 시각(sec_since_boot)
        self._stall_ui_flash_period = 0.18 # 토글 주기(초). 0.15~0.20 권장
        self._stall_ui_last_phase = -1     # 중복 put 방지

        # --- adaptive_Cruise OFF->ON 펄스(시각화 전용) 상태 ---
        self._ac_prev_stall_flag = False
        self._ac_pulse_until = 0.0      # 전체 펄스 창 종료 시각
        self._ac_off_until = 0.0        # OFF 유지 종료 시각(초반 OFF 구간)
        self._ac_cool_last_t = 0.0      # 재트리거 쿨다운 기준
        self._AC_PULSE_WIN_S = 1.50     # 전체 펄스 길이(OFF 후 ON까지 보이는 총 창) 1.5s
        self._AC_OFF_HOLD_S = 0.60      # OFF 유지 구간(처음 0.6s 동안 False로 유지)
        self._AC_ON_HOLD_S = 0.40       # ON 구간 0.4초 유지  (신규)
        self._AC_COOLDOWN_S = 0.80      # 재트리거 쿨다운(스팸 방지)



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
        #ret.steerRateCost = 0.35  # def : 2.0

        # steerActuatorDelay, steerMaxV 커질수록 인으로 붙고, scale 작을수록 인으로 붙는다.
        # steeractuatordelay는 계산된 주행곡선을 좀더 빠르게 혹은 느리게 반영할지를 결정합니다
        ret.steerActuatorDelay = max(ntune_common_get('steerActuatorDelay'), 0.1)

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

        lateral_control = Params().get("LateralControl", encoding='utf-8')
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


        # TODO: get actual value, for now starting with reasonable value for
        # civic and scaling by mass and wheelbase
        ret.rotationalInertia = scale_rot_inertia(ret.mass, ret.wheelbase)

        # TODO: start from empirically derived lateral slip stiffness for the civic and scale by
        # mass and CG position, so all cars will have approximately similar dyn behaviors
        ret.tireStiffnessFront, ret.tireStiffnessRear = scale_tire_stiffness(ret.mass, ret.wheelbase, ret.centerToFront,
                                                                             tire_stiffness_factor=tire_stiffness_factor)

        # longitudinal
        # GPT recommand code
        # 가속감이 줄어들고, 더 부드러운 가속 및 감속이 가능해지며, 연비가 개선
        """ret.longitudinalTuning.kpBP = [0., 5. * CV.KPH_TO_MS, 10. * CV.KPH_TO_MS, 20. * CV.KPH_TO_MS,
                                       30. * CV.KPH_TO_MS, 50. * CV.KPH_TO_MS, 60. * CV.KPH_TO_MS,
                                       80. * CV.KPH_TO_MS, 130. * CV.KPH_TO_MS]
        #ret.longitudinalTuning.kpV = [0.86, 0.79, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4]  # Reduced kpV values for smoother acceleration
        ret.longitudinalTuning.kpV = [0.81, 0.75, 0.67, 0.62, 0.57, 0.52, 0.47, 0.43, 0.39]
        ret.longitudinalTuning.kiBP = [0., 25. * CV.KPH_TO_MS, 130. * CV.KPH_TO_MS]
        #ret.longitudinalTuning.kiV = [0.18, 0.13, 0.1]  # [0.1, 0.075, 0.05] Ki 값을 높이면 시스템이 오차를 빠르게 보상하려고 하여 반응이 빨라짐
        ret.longitudinalTuning.kiV = [0.16, 0.12, 0.08]
        ret.longitudinalActuatorDelayLowerBound = 0.05  # 값을 줄이면 액츄에이터의 지연시간이 감소하여 보다 빠른 응답
        ret.longitudinalActuatorDelayUpperBound = 0.1"""

        # ------------------------------
        # Longitudinal PID Tuning (1~40km/h +10%, 40~100km/h -10%)
        # ------------------------------
        ret.longitudinalTuning.kpBP = [
            0.,
            5. * CV.KPH_TO_MS,
            10. * CV.KPH_TO_MS,
            20. * CV.KPH_TO_MS,
            30. * CV.KPH_TO_MS,
            40. * CV.KPH_TO_MS,
            50. * CV.KPH_TO_MS,
            60. * CV.KPH_TO_MS,
            70. * CV.KPH_TO_MS,
            80. * CV.KPH_TO_MS,
            90. * CV.KPH_TO_MS,
            100. * CV.KPH_TO_MS,
            110. * CV.KPH_TO_MS,
            130. * CV.KPH_TO_MS
        ]

        ret.longitudinalTuning.kpV = [
            0.79,  # 0
            0.77,  # 5
            0.73,  # 10
            0.66,  # 20
            0.59,  # 30
            0.53,  # 40
            0.46,  # 50 (원래값 유지)
            0.43,  # 60
            0.41,  # 70
            0.38,  # 80
            0.36,  # 90
            0.34,  # 100
            0.32,  # 110
            0.30  # 130
        ]

        # ki는 유지 (원하시면 같은 비율로 미세조정 가능)
        ret.longitudinalTuning.kiBP = [0., 25. * CV.KPH_TO_MS, 130. * CV.KPH_TO_MS]
        ret.longitudinalTuning.kiV = [0.14, 0.11, 0.072]

        ret.longitudinalActuatorDelayLowerBound = 0.05
        ret.longitudinalActuatorDelayUpperBound = 0.1

        # 기타
        ret.steerLimitTimer = 0.4
        ret.radarTimeStep = 0.0667  # GM radar runs at 15Hz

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

        # ---- controlsState 스냅샷 유지 ----
        # 여기서는 canValid 같은 최소 기본 값만 채워주고
        # 진짜 중요한 stallDemandOpenroad 값은 controlsd가 loop에서 덮어쓴다.
        dat = messaging.new_message('controlsState')
        dat.valid = ret.canValid

        # 이전 루프에서 controlsd가 박아둔 stallDemandOpenroad 값이 있으면 유지
        try:
            prev_flag = bool(getattr(self.controlsState, "stallDemandOpenroad"))
        except Exception:
            prev_flag = False

        try:
            dat.controlsState.stallDemandOpenroad = prev_flag
        except Exception:
            pass

        # 최신 스냅샷을 계속 CarInterface 안에 들고 있게 함
        self.controlsState = dat.controlsState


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

        # if ret.vEgo < self.CP.minEnableSpeed:
        #  events.add(EventName.belowEngageSpeed)
        # if self.CS.park_brake:
        #  events.add(EventName.parkBrake)
        # if ret.cruiseState.standstill:
        #  events.add(EventName.resumeRequired)
        # if (self.CS.CP.carFingerprint not in NO_ASCM) and self.CS.pcm_acc_status == AccState.FAULTED:
        #  events.add(EventName.accFaulted)
        # if ret.vEgo < self.CP.minSteerSpeed:
        #  events.add(car.CarEvent.EventName.belowSteerSpeed)

        # handle button presses
        # for b in ret.buttonEvents:
        # do enable on both accel and decel buttons
        #  if b.type in (ButtonType.accelCruise, ButtonType.decelCruise) and not b.pressed:
        #    events.add(EventName.buttonEnable)
        # do disable on button down
        #  if b.type == ButtonType.cancel and b.pressed:
        #    events.add(EventName.buttonCancel)

        ###

        if self.CP.enableGasInterceptor:
            # 가속 페달 장착 차량
            for b in ret.buttonEvents:
                if (b.type in [ButtonType.decelCruise, ButtonType.accelCruise]) and not b.pressed:
                    self.CS.adaptive_Cruise = True
                    self.CS.enable_lkas = True
                    events.add(EventName.buttonEnable)
                    break
                if (b.type == ButtonType.cancel and b.pressed):
                    self.CS.adaptive_Cruise = False
                    self.CS.enable_lkas = False
                    events.add(EventName.buttonCancel)
                    break
                if (b.type == ButtonType.altButton3 and b.pressed):
                    # MAIN 버튼은 단순히 main_on 플래그를 토글하는 역할로만 두고
                    # adaptive_Cruise 상태는 main_on 상태에 맞춰 아래에서 반영
                    break

            # MAIN 상태에 따라 adaptiveCruise 반영
            if self.CS.main_on:
                self.CS.adaptive_Cruise = False
                self.CS.enable_lkas = True
            else:
                self.CS.adaptive_Cruise = True
                self.CS.enable_lkas = True

        else:
            # 페달 없는 차량
            if self.CS.main_on:
                self.CS.adaptive_Cruise = True
                self.CS.enable_lkas = True
            else:
                self.CS.adaptive_Cruise = False
                self.CS.enable_lkas = True

        # ------------------------------------------------------------
        # 최후 방어 로직 (멍때림 방지 재시동 킥) - adaptive_Cruise OFF->ON 펄스 시각화

        # 1) controlsd가 발행한 실제 플래그를 읽는다
        try:
          stall_flag = bool(getattr(self.controlsState, "stallDemandOpenroad", False))
        except Exception:
          stall_flag = False

        # 2) 시간원(항상 유효한 공용 타임)
        try:
          from common.realtime import sec_since_boot
          now_t = float(sec_since_boot())
        except Exception:
          now_t = 0.0

        # 3) 상승엣지 감지 + 쿨다운
        rising = (stall_flag and not self._ac_prev_stall_flag)
        cooldown_ok = ((now_t - self._ac_cool_last_t) >= self._AC_COOLDOWN_S)

        if rising and cooldown_ok:
            # OFF 0.6s + ON 0.4s = 총 1.0s
            self._ac_off_until = now_t + float(self._AC_OFF_HOLD_S)
            self._ac_pulse_until = now_t + float(self._AC_OFF_HOLD_S + getattr(self, "_AC_ON_HOLD_S", 0.40))
            self._ac_cool_last_t = now_t

        # 4) 실제 표시 강제(시각화 전용): 현재 펄스 창 안이면 self.CS.adaptive_Cruise를 덮어씀
        try:
          base_ac = bool(self.CS.adaptive_Cruise)  # 원래 상태(참고)
        except Exception:
          base_ac = True

        if now_t < self._ac_pulse_until:
          # 펄스 창 안
          if now_t < self._ac_off_until:
            # 초반 OFF 구간(예: 0.6s): False로 강제 → 운전자에게 "OFF"가 눈에 잘 보임
            self.CS.adaptive_Cruise = False
          else:
            # 후반 ON 구간: True로 강제 → OFF에서 ON으로 전환이 눈에 보임
            self.CS.adaptive_Cruise = True
        else:
          # 펄스 창 바깥: 원래 상태 유지(여기선 건드리지 않음)
          # (필요 시 base_ac를 다시 대입해 복원할 수 있으나, self.CS는 매 프레임 갱신되므로 생략)
          pass

        # 5) 직전 상태 갱신
        self._ac_prev_stall_flag = bool(stall_flag)


        # ------------------------------------------------------------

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
