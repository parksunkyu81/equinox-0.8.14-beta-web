from cereal import car
from common.numpy_fast import clip, interp
from common.realtime import DT_CTRL
from selfdrive.controls.lib.drive_helpers import CONTROL_N, apply_deadzone
from selfdrive.controls.lib.pid import PIDController
from selfdrive.modeld.constants import T_IDXS

LongCtrlState = car.CarControl.Actuators.LongControlState

# ISO 기반 최소/최대 가속
ACCEL_MIN_ISO = -3.5
ACCEL_MAX_ISO = 2.0

# ------------------------------
# 상수값으로 구간별 가속 최적화
# ------------------------------
ACCEL_MIN = -4.5           # 엔진브레이크 최대
ACCEL_MAX = 2.0            # 최대 가속
ACCEL_RISE_RATE_LOW = 2.5  # 1~30 km/h 빠른 가속
ACCEL_RISE_RATE_HIGH = 0.5 # 30+ km/h 안정적 가속
ACCEL_FALL_RATE = 3.0      # 감속 시 최대 엔진브레이크
CITY_VTARGET_BOOST_MIN = 0.015
CITY_VTARGET_BOOST_MAX = 0.025
CITY_SPEED_KPH_MIN = 10
CITY_SPEED_KPH_MAX = 60
DEADZONE_ADD = 0.10

# Equinox 2020 Diesel + Comma Pedal config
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
    """차량 파라미터 기반 튜닝 설정 선택"""
    return EQUINOX_DIESEL_PEDAL_CONFIG.copy()

def long_control_state_trans(CP, active, long_control_state, v_ego, v_target,
                             v_target_future, brake_pressed, cruise_standstill):
    """LongControl 상태 전환"""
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
        """도심 주행 시 앞차 간격 타이트하게"""
        kph = v_ego * 3.6
        if kph <= self.cfg["CITY_SPEED_KPH_MIN"] or kph >= self.cfg["CITY_SPEED_KPH_MAX"]:
            return 0.0
        frac = (kph - self.cfg["CITY_SPEED_KPH_MIN"]) / (self.cfg["CITY_SPEED_KPH_MAX"] - self.cfg["CITY_SPEED_KPH_MIN"])
        return self.cfg["CITY_VTARGET_BOOST_MIN"] + frac * (self.cfg["CITY_VTARGET_BOOST_MAX"] - self.cfg["CITY_VTARGET_BOOST_MIN"])

    def _rate_limit(self, desired, last, v_ego):
        """
        가속 command rate 제한
        - 저속: 빠르게
        - 고속: 안정적
        """
        kph = v_ego * 3.6
        rise_rate = self.cfg["ACCEL_RISE_RATE_LOW"] if kph <= 30 else self.cfg["ACCEL_RISE_RATE_HIGH"]
        dv_max_up = rise_rate * DT_CTRL
        dv_max_dn = self.cfg["ACCEL_FALL_RATE"] * DT_CTRL
        if desired > last:
            return min(desired, last + dv_max_up)
        else:
            return max(desired, last - dv_max_dn)

    def update(self, active, CS, long_plan, accel_limits, t_since_plan):
        """LongControl 업데이트 (상태 전환 + PID + rate limit 적용)"""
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

        # ISO 안전 범위 clip
        a_target = clip(a_target, ACCEL_MIN_ISO, ACCEL_MAX_ISO)

        # 가속 제한 합치기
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

            # Rate-limit 적용 (구간별 최적화)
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

            # 최종 clip + rate-limit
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
        return clip(output_accel, accel_limits[0], accel_limits[1])