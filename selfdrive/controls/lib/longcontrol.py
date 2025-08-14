from cereal import car
from common.numpy_fast import clip, interp
from common.realtime import DT_CTRL
from selfdrive.controls.lib.drive_helpers import CONTROL_N, apply_deadzone
from selfdrive.controls.lib.pid import PIDController
from selfdrive.modeld.constants import T_IDXS

LongCtrlState = car.CarControl.Actuators.LongControlState

# ISO base limits
ACCEL_MIN_ISO = -3.5
ACCEL_MAX_ISO = 2.0

"""
    - 엔진브레이크 더 강하게: EQUINOX_DIESEL_PEDAL_CONFIG["ACCEL_MIN"]을 -4.5까지
    - 가속 더 부드럽게: ACCEL_RISE_RATE를 0.4~0.5
    - 시내 간격 더 타이트: CITY_VTARGET_BOOST_MAX를 0.03(3%)
"""
# Equinox 2020 Diesel + Comma Pedal tuned values
EQUINOX_DIESEL_PEDAL_CONFIG = {
  "ACCEL_MIN": -4.2,
  "ACCEL_MAX": 1.0,
  "ACCEL_RISE_RATE": 0.5,
  "ACCEL_FALL_RATE": 3.0,
  "CITY_VTARGET_BOOST_MIN": 0.015,
  "CITY_VTARGET_BOOST_MAX": 0.025,
  "CITY_SPEED_KPH_MIN": 10,
  "CITY_SPEED_KPH_MAX": 60,
  "DEADZONE_ADD": 0.10,
}


def get_long_tuning_config(CP):
  """
  Pick tuning config based on car params.
  Applies Equinox Diesel + Comma Pedal config when detected,
  otherwise keeps safe base defaults.
  """
  config = BASE_CONFIG.copy()
  try:
    car_name = (getattr(CP, "carName", "") or "").lower()
    powertrain = (getattr(CP, "powertrain", "") or "").lower()
    has_pedal = bool(getattr(CP, "commaPedal", False) or getattr(CP, "hasCommaPedal", False))
  except Exception:
    car_name, powertrain, has_pedal = "", "", False

  if "equinox" in car_name and "diesel" in powertrain and has_pedal:
    config.update(EQUINOX_DIESEL_PEDAL_CONFIG)

  return config


def long_control_state_trans(CP, active, long_control_state, v_ego, v_target,
                             v_target_future, brake_pressed, cruise_standstill):
  accelerating = v_target_future > v_target
  stopping_condition = (v_ego < 2.0 and cruise_standstill) or \
                       (v_ego < CP.vEgoStopping and
                        (v_target_future < CP.vEgoStopping and not accelerating))

  starting_condition = v_target_future > CP.vEgoStarting and accelerating and not cruise_standstill

  if not active:
    long_control_state = LongCtrlState.off
  else:
    if long_control_state == LongCtrlState.off:
      long_control_state = LongCtrlState.pid
    elif long_control_state == LongCtrlState.pid:
      if stopping_condition:
        long_control_state = LongCtrlState.stopping
    elif long_control_state == LongCtrlState.stopping:
      if starting_condition:
        long_control_state = LongCtrlState.pid

  return long_control_state


class LongControl:
  def __init__(self, CP):
    self.CP = CP
    self.cfg = get_long_tuning_config(CP)

    self.long_control_state = LongCtrlState.off
    self.pid = PIDController((CP.longitudinalTuning.kpBP, CP.longitudinalTuning.kpV),
                             (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             k_f=CP.longitudinalTuning.kf, rate=1 / DT_CTRL)
    self.v_pid = 0.0
    self.last_output_accel = 0.0

    # internal state for rate limiting
    self._last_cmd_accel = 0.0
    self._last_v_target = 0.0

  def reset(self, v_pid):
    self.pid.reset()
    self.v_pid = v_pid
    self._last_cmd_accel = 0.0
    self._last_v_target = v_pid

  def _city_vtarget_boost(self, v_ego):
    """Tighten following distance in city speeds by slightly boosting v_target."""
    kph = v_ego * 3.6
    if kph <= self.cfg["CITY_SPEED_KPH_MIN"] or kph >= self.cfg["CITY_SPEED_KPH_MAX"]:
      return 0.0
    frac = (kph - self.cfg["CITY_SPEED_KPH_MIN"]) / (self.cfg["CITY_SPEED_KPH_MAX"] - self.cfg["CITY_SPEED_KPH_MIN"])
    return self.cfg["CITY_VTARGET_BOOST_MIN"] + frac * (self.cfg["CITY_VTARGET_BOOST_MAX"] - self.cfg["CITY_VTARGET_BOOST_MIN"])

  def _rate_limit(self, desired, last, rise_rate, fall_rate):
    """Limit the rate of accel command changes (smooth accel, faster decel)."""
    dv_max_up = rise_rate * DT_CTRL
    dv_max_dn = fall_rate * DT_CTRL
    if desired > last:
      return min(desired, last + dv_max_up)
    else:
      return max(desired, last - dv_max_dn)

  def update(self, active, CS, long_plan, accel_limits, t_since_plan):
    """Update longitudinal control. This updates the state machine and runs a PID loop"""
    # 1) Interpolate long plan
    speeds = long_plan.speeds
    if len(speeds) == CONTROL_N:
      v_target = interp(t_since_plan, T_IDXS[:CONTROL_N], speeds)
      a_target = interp(t_since_plan, T_IDXS[:CONTROL_N], long_plan.accels)

      v_target_lower = interp(self.CP.longitudinalActuatorDelayLowerBound + t_since_plan, T_IDXS[:CONTROL_N], speeds)
      a_target_lower = 2 * (v_target_lower - v_target) / self.CP.longitudinalActuatorDelayLowerBound - a_target

      v_target_upper = interp(self.CP.longitudinalActuatorDelayUpperBound + t_since_plan, T_IDXS[:CONTROL_N], speeds)
      a_target_upper = 2 * (v_target_upper - v_target) / self.CP.longitudinalActuatorDelayUpperBound - a_target
      a_target = min(a_target_lower, a_target_upper)

      v_target_future = speeds[-1]
    else:
      v_target = 0.0
      v_target_future = 0.0
      a_target = 0.0

    # 2) Safe clip for a_target per ISO
    a_target = clip(a_target, ACCEL_MIN_ISO, ACCEL_MAX_ISO)

    # 3) Merge requested accel limits with tuned limits
    req_min, req_max = accel_limits
    tuned_min = self.cfg["ACCEL_MIN"]
    tuned_max = self.cfg["ACCEL_MAX"]
    accel_limits = (max(req_min, tuned_min), min(req_max, tuned_max))

    self.pid.neg_limit = accel_limits[0]
    self.pid.pos_limit = accel_limits[1]

    # 4) State transition
    output_accel = self.last_output_accel
    self.long_control_state = long_control_state_trans(self.CP, active, self.long_control_state, CS.vEgo,
                                                       v_target, v_target_future, CS.brakePressed,
                                                       CS.cruiseState.standstill)

    if self.long_control_state == LongCtrlState.off or CS.gasPressed or CS.brakePressed:
      self.reset(CS.vEgo)
      output_accel = 0.0

    # 5) PID tracking
    elif self.long_control_state == LongCtrlState.pid:
      # City following tightening
      boost = self._city_vtarget_boost(CS.vEgo)
      if boost > 0.0:
        v_target *= (1.0 + boost)

      # Ramp target speed up gently (avoid sudden accel); allow fast target drop
      v_target_ramped = self._rate_limit(v_target, self._last_v_target,
                                         rise_rate=self.cfg["ACCEL_MAX"],
                                         fall_rate=10.0)
      self._last_v_target = v_target_ramped
      self.v_pid = v_target_ramped

      # Slightly enlarge deadzone to improve comfort & fuel economy
      deadzone = interp(CS.vEgo, self.CP.longitudinalTuning.deadzoneBP,
                        [v + self.cfg["DEADZONE_ADD"] for v in self.CP.longitudinalTuning.deadzoneV])

      # Prevent overshoot near stop
      prevent_overshoot = (not self.CP.stoppingControl and
                           CS.vEgo < 1.5 and v_target_future < 0.7 and v_target_future < self.v_pid)
      freeze_integrator = prevent_overshoot

      error = self.v_pid - CS.vEgo
      error_deadzone = apply_deadzone(error, deadzone)
      cmd = self.pid.update(error_deadzone, speed=CS.vEgo, feedforward=a_target,
                            freeze_integrator=freeze_integrator)

      if prevent_overshoot:
        cmd = min(cmd, 0.0)

      # Clip and rate-limit accel command: slow accel, faster decel (engine braking feel)
      cmd = clip(cmd, accel_limits[0], accel_limits[1])
      cmd = self._rate_limit(cmd, self._last_cmd_accel,
                             rise_rate=self.cfg["ACCEL_RISE_RATE"],
                             fall_rate=self.cfg["ACCEL_FALL_RATE"])
      self._last_cmd_accel = cmd
      output_accel = cmd

    # 6) Stopping: decel more assertively to leverage engine braking
    elif self.long_control_state == LongCtrlState.stopping:
      decel_rate = self.CP.stoppingDecelRate * (1.5 if self.cfg["ACCEL_MIN"] < -4.0 else 1.0)
      if not CS.standstill or output_accel > self.CP.stopAccel:
        output_accel -= decel_rate * DT_CTRL

      output_accel = clip(output_accel, accel_limits[0], accel_limits[1])
      output_accel = self._rate_limit(output_accel, self._last_cmd_accel,
                                      rise_rate=self.cfg["ACCEL_RISE_RATE"],
                                      fall_rate=self.cfg["ACCEL_FALL_RATE"])
      self._last_cmd_accel = output_accel
      self.reset(CS.vEgo)

    # 7) Final output
    self.last_output_accel = output_accel
    final_accel = clip(output_accel, accel_limits[0], accel_limits[1])
    return final_accel