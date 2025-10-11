#!/usr/bin/env python3
import os
import math
import numpy as np
from numbers import Number
from math import sqrt

from cereal import car, log
from common.numpy_fast import clip, interp, mean
from common.realtime import sec_since_boot, config_realtime_process, Priority, Ratekeeper, DT_CTRL
from common.profiler import Profiler
from common.params import Params, put_nonblocking
import cereal.messaging as messaging
from common.conversions import Conversions as CV
from selfdrive.swaglog import cloudlog
from selfdrive.boardd.boardd import can_list_to_can_capnp
from selfdrive.car.car_helpers import get_car, get_startup_event, get_one_can
from selfdrive.controls.lib.lane_planner import CAMERA_OFFSET
from selfdrive.controls.lib.drive_helpers import update_v_cruise, initialize_v_cruise
from selfdrive.controls.lib.drive_helpers import get_lag_adjusted_curvature
from selfdrive.controls.lib.longcontrol import LongControl
from selfdrive.controls.lib.latcontrol_pid import LatControlPID
from selfdrive.controls.lib.latcontrol_indi import LatControlINDI
from selfdrive.controls.lib.latcontrol_lqr import LatControlLQR
from selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from selfdrive.controls.lib.latcontrol_angle import LatControlAngle
from selfdrive.controls.lib.events import Events, ET
from selfdrive.controls.lib.alertmanager import AlertManager, set_offroad_alert
from selfdrive.controls.lib.vehicle_model import VehicleModel
from selfdrive.locationd.calibrationd import Calibration
from selfdrive.hardware import HARDWARE, TICI, EON
from selfdrive.manager.process_config import managed_processes

from selfdrive.ntune import ntune_common_get, ntune_common_enabled, ntune_scc_get, ntune_torque_get
from selfdrive.road_speed_limiter import road_speed_limiter_get_max_speed, road_speed_limiter_get_active, \
    get_road_speed_limiter
from selfdrive.controls.lib.drive_helpers import V_CRUISE_MAX, V_CRUISE_MIN, CONTROL_N
from selfdrive.car.gm.values import SLOW_ON_CURVES, MIN_CURVE_SPEED
# from decimal import Decimal
from selfdrive.controls.lib.dynamic_follow.df_manager import dfManager
from math import copysign

MIN_SET_SPEED_KPH = V_CRUISE_MIN
MAX_SET_SPEED_KPH = V_CRUISE_MAX

SOFT_DISABLE_TIME = 3  # seconds
LDW_MIN_SPEED = 31 * CV.MPH_TO_MS
LANE_DEPARTURE_THRESHOLD = 0.1

REPLAY = "REPLAY" in os.environ
SIMULATION = "SIMULATION" in os.environ
NOSENSOR = "NOSENSOR" in os.environ
IGNORE_PROCESSES = {"rtshield", "uploader", "deleter", "loggerd", "logmessaged", "tombstoned",
                    "logcatd", "proclogd", "clocksd", "updated", "timezoned", "manage_athenad",
                    "statsd", "shutdownd"} | \
                   {k for k, v in managed_processes.items() if not v.enabled}

ACTUATOR_FIELDS = set(car.CarControl.Actuators.schema.fields.keys())

ThermalStatus = log.DeviceState.ThermalStatus
State = log.ControlsState.OpenpilotState
PandaType = log.PandaState.PandaType
Desire = log.LateralPlan.Desire
LaneChangeState = log.LateralPlan.LaneChangeState
LaneChangeDirection = log.LateralPlan.LaneChangeDirection
EventName = car.CarEvent.EventName
ButtonEvent = car.CarState.ButtonEvent
SafetyModel = car.CarParams.SafetyModel

IGNORED_SAFETY_MODES = [SafetyModel.silent, SafetyModel.noOutput]
CSID_MAP = {"0": EventName.roadCameraError, "1": EventName.wideRoadCameraError, "2": EventName.driverCameraError}

USE_SPEED_TR_ONLY = False  # ← True면 이번 폴백 전용 경로 사용, False면 이전 경로(minTR, globalDfMod 파라메타 사용)

class Controls:

    def kph_to_clu(self, kph):
        speed_conv_to_clu = CV.MS_TO_KPH if self.is_metric else CV.MS_TO_MPH
        return int(kph * CV.KPH_TO_MS * speed_conv_to_clu)

    def __init__(self, sm=None, pm=None, can_sock=None, CI=None):
        config_realtime_process(4 if TICI else 3, Priority.CTRL_HIGH)

        # Setup sockets
        self.pm = pm
        if self.pm is None:
            self.pm = messaging.PubMaster(['sendcan', 'controlsState', 'carState',
                                           'carControl', 'carEvents', 'carParams'])

        self.camera_packets = ["roadCameraState", "driverCameraState"]
        if TICI:
            self.camera_packets.append("wideRoadCameraState")

        params = Params()
        self.joystick_mode = params.get_bool("JoystickDebugMode")
        joystick_packet = ['testJoystick'] if self.joystick_mode else []

        self.sm = sm
        if self.sm is None:
            ignore = ['driverCameraState', 'managerState'] if SIMULATION else None
            self.sm = messaging.SubMaster(
                ['deviceState', 'pandaStates', 'peripheralState', 'modelV2', 'liveCalibration',
                 'driverMonitoringState', 'longitudinalPlan', 'lateralPlan', 'liveLocationKalman', 'dynamicFollowData',
                 'managerState', 'liveParameters', 'radarState', 'roadLimitSpeed',
                 'liveTorqueParameters'] + self.camera_packets + joystick_packet,
                ignore_alive=ignore, ignore_avg_freq=['radarState', 'longitudinalPlan'])

        self.df_manager = dfManager()

        self.can_sock = can_sock
        if can_sock is None:
            can_timeout = None if os.environ.get('NO_CAN_TIMEOUT', False) else 100
            self.can_sock = messaging.sub_sock('can', timeout=can_timeout)

        if TICI:
            self.log_sock = messaging.sub_sock('androidLog')

        if CI is None:
            # wait for one pandaState and one CAN packet
            print("Waiting for CAN messages...")
            get_one_can(self.can_sock)

            self.CI, self.CP = get_car(self.can_sock, self.pm.sock['sendcan'])
        else:
            self.CI, self.CP = CI, CI.CP

        # read params
        # self.is_live_torque = params.get_bool('IsLiveTorque')
        self.is_live_torque = True
        self.is_metric = params.get_bool("IsMetric")
        self.is_ldw_enabled = params.get_bool("IsLdwEnabled")
        openpilot_enabled_toggle = params.get_bool("OpenpilotEnabledToggle")
        passive = params.get_bool("Passive") or not openpilot_enabled_toggle

        # detect sound card presence and ensure successful init
        sounds_available = HARDWARE.get_sound_card_online()

        car_recognized = self.CP.carName != 'mock'

        controller_available = self.CI.CC is not None and not passive and not self.CP.dashcamOnly
        self.read_only = not car_recognized or not controller_available or self.CP.dashcamOnly
        if self.read_only:
            safety_config = car.CarParams.SafetyConfig.new_message()
            safety_config.safetyModel = car.CarParams.SafetyModel.noOutput
            self.CP.safetyConfigs = [safety_config]

        # Write CarParams for radard
        cp_bytes = self.CP.to_bytes()
        params.put("CarParams", cp_bytes)
        put_nonblocking("CarParamsCache", cp_bytes)

        self.CC = car.CarControl.new_message()
        self.AM = AlertManager()
        self.events = Events()

        self.LoC = LongControl(self.CP)
        self.VM = VehicleModel(self.CP)

        if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
            self.LaC = LatControlAngle(self.CP, self.CI)
        elif self.CP.lateralTuning.which() == 'pid':
            self.LaC = LatControlPID(self.CP, self.CI)
        elif self.CP.lateralTuning.which() == 'indi':
            self.LaC = LatControlINDI(self.CP, self.CI)
        elif self.CP.lateralTuning.which() == 'lqr':
            self.LaC = LatControlLQR(self.CP, self.CI)
        elif self.CP.lateralTuning.which() == 'torque':
            self.LaC = LatControlTorque(self.CP, self.CI)

        self.initialized = False
        self.state = State.disabled
        self.enabled = False
        self.active = False
        self.can_rcv_error = False
        self.soft_disable_timer = 0
        self.v_cruise_kph = 255
        self.v_cruise_kph_last = 0
        self.max_speed_clu = 0.
        self.curve_speed_ms = 0.
        self.v_cruise_kph_limit = 0
        self.applyMaxSpeed = 0
        self.roadLimitSpeedActive = 0
        self.roadLimitSpeed = 0
        self.roadLimitSpeedLeftDist = 0
        self.engine_brake_speed = 0.

        self.slow_on_curves = Params().get_bool('SccSmootherSlowOnCurves')
        self.safe_distance_speed = Params().get_bool('SafeDistanceSpeed')

        self.min_set_speed_clu = self.kph_to_clu(MIN_SET_SPEED_KPH)
        self.max_set_speed_clu = self.kph_to_clu(MAX_SET_SPEED_KPH)

        self.speed_conv_to_ms = CV.KPH_TO_MS if self.is_metric else CV.MPH_TO_MS
        self.speed_conv_to_clu = CV.MS_TO_KPH if self.is_metric else CV.MS_TO_MPH

        self.slowing_down = False
        self.slowing_down_alert = False
        self.slowing_down_sound_alert = False
        self.active_cam = False
        self.over_speed_limit = False

        # scc smoother
        self.is_cruise_enabled = False
        self.applyMaxSpeed = 0

        self.mismatch_counter = 0
        self.cruise_mismatch_counter = 0
        self.can_rcv_error_counter = 0
        self.last_blinker_frame = 0
        self.distance_traveled = 0
        self.last_functional_fan_frame = 0
        self.events_prev = []
        self.current_alert_types = [ET.PERMANENT]
        self.logged_comm_issue = False
        self.button_timers = {ButtonEvent.Type.decelCruise: 0, ButtonEvent.Type.accelCruise: 0}
        self.last_actuators = car.CarControl.Actuators.new_message()

        self.steer_limited = False
        self.desired_curvature = 0.0
        self.desired_curvature_rate = 0.0
        self.comma_pedal = 0.0

        # scc smoother
        self.is_cruise_enabled = False
        self.applyMaxSpeed = 0
        self.fused_accel = 0.
        self.lead_drel = 0.

        self.left_lane_visible = False
        self.right_lane_visible = False

        self.wide_camera = TICI and params.get_bool('EnableWideCamera')
        self.disable_op_fcw = params.get_bool('DisableOpFcw')

        # Live torque
        self.torque_latAccelFactor = 0.
        self.torque_latAccelOffset = 0.
        self.torque_friction = 0.
        self.totalBucketPoints = 0.
        self.torque_liveValid = False
        self.bucketPointsStr = ""

        # 초기 이전 토크 값
        self.steering_torque_prev = 0.0
        self.max_steer_torque = 300

        # TODO: no longer necessary, aside from process replay
        self.sm['liveParameters'].valid = True

        self.startup_event = get_startup_event(car_recognized, controller_available, len(self.CP.carFw) > 0)

        if not sounds_available:
            self.events.add(EventName.soundsUnavailable, static=True)
        if not car_recognized:
            self.events.add(EventName.carUnrecognized, static=True)
            if len(self.CP.carFw) > 0:
                set_offroad_alert("Offroad_CarUnrecognized", True)
            else:
                set_offroad_alert("Offroad_NoFirmware", True)
        elif self.read_only:
            self.events.add(EventName.dashcamMode, static=True)
        elif self.joystick_mode:
            self.events.add(EventName.joystickDebug, static=True)
            self.startup_event = None

        # NDA
        # if self.slowing_down_sound_alert:
        #    self.slowing_down_sound_alert = False
        #    self.events.add(EventName.slowingDownSpeedSound, static=True)
        # elif self.slowing_down_alert:
        #    self.events.add(EventName.slowingDownSpeed, static=True)

        # controlsd is driven by can recv, expected at 100Hz
        self.rk = Ratekeeper(100, print_delay_threshold=None)
        self.prof = Profiler(False)  # off by default

    # ================== EB 함수 시작 ======================== #
    # 레벨별 엔진브레이크 통합 처리
    # - EB ON 시 가속/콤마페달 감쇠, EB OFF 직후 소프트 리커버리
    # - 레벨별 속도가중 스케일(저/중/고), a_max/jerk 캡(도심/고속)
    # - 기존 코드와의 호환: self.sm['dynamicFollowData'].engineBrake, Params("EngineBrakeLevel")
    # Author: PSK
    # ======================================================= #

    def _to_float(self, x, default=0.0):
        try:
            xv = float(x)
            if math.isnan(xv) or math.isinf(xv):
                return default
            return xv
        except Exception:
            return default

    def _lerp(self, x, x0, x1, y0, y1):
        """안전 선형보간: 인자 캐스팅/클램프/비정상 구간 보호."""
        x =  self._to_float(x, x0)
        x0 = self._to_float(x0, 0.0)
        x1 = self._to_float(x1, 1.0)
        y0 = self._to_float(y0, 0.0)
        y1 = self._to_float(y1, y0)
        if x1 <= x0:
            return y0
        t = (x - x0) / (x1 - x0)
        if t < 0.0: t = 0.0
        if t > 1.0: t = 1.0
        return y0 + t * (y1 - y0)

    def _speed_scaled_pedal_gain(self, level: int, v_kph: float) -> float:
        """
        콤마페달 100%를 L2(중속) 기준으로,
        레벨별 저/중/고속 스케일을 선형 보간해 반환.
          - L1: 0.85 / 0.90 / 0.95
          - L2: 0.95 / 1.00 / 1.05
          - L3: 1.05 / 1.12 / 1.18
        구간: ≤45kph→저속, 45~80→중속, ≥80→고속(110kph에서 hi 수렴)
        """
        PROF = {
            1: (0.85, 0.90, 0.95),
            2: (0.95, 1.00, 1.05),
            3: (1.05, 1.12, 1.18),
        }
        lo, mid, hi = PROF.get(max(1, min(3, int(level))), (0.95, 1.00, 1.05))
        vk = self._to_float(v_kph, 0.0)
        if vk <= 45.0:
            return lo
        elif vk <= 80.0:
            return self._lerp(vk, 45.0, 80.0, lo, mid)
        else:
            return self._lerp(vk, 80.0, 110.0, mid, hi)

    def _level_caps(self, level: int, is_highway: bool, v_kph: float):
        """
        레벨/환경별 a_max, jerk_max (m/s^2, m/s^3).
        속도에 따라 선형 보간(30/60/100 기준을 45/80/110 보간구간으로 근사).
        레벨·도로·속도를 보고, 가속/감속 최대치와 가속변화율 한계를 부드럽게 정해
        급격한 명령을 막고 승차감·안정성을 확보하는 안전 커브를 만들어 줍니다.
        """
        CAP = {
            1: {"CITY": dict(a=(1.0, 1.1, 1.2), jerk=0.6),
                "HW": dict(a=(1.2, 1.3, 1.4), jerk=0.6)},
            2: {"CITY": dict(a=(1.2, 1.3, 1.4), jerk=0.8),
                "HW": dict(a=(1.4, 1.5, 1.6), jerk=0.8)},
            3: {"CITY": dict(a=(1.4, 1.6, 1.8), jerk=1.1),
                "HW": dict(a=(1.6, 1.7, 1.9), jerk=1.1)},
        }
        env = "HW" if is_highway else "CITY"
        prof = CAP.get(max(1, min(3, int(level))), CAP[2])[env]
        a30, a60, a100 = prof["a"]
        vk = self._to_float(v_kph, 0.0)
        if vk <= 45.0:
            a_max = a30
        elif vk <= 80.0:
            a_max = self._lerp(vk, 45.0, 80.0, a30, a60)
        else:
            a_max = self._lerp(vk, 80.0, 110.0, a60, a100)
        return float(a_max), float(self._to_float(prof["jerk"], 0.8))

    def _slew_limit(self, curr: float, prev: float, jerk_max: float, dt: float) -> float:
        """
        jerk 상한으로 accel slew 제한. (|Δa| ≤ jerk_max * dt)
        """
        lim = max(0.0, self._to_float(jerk_max, 0.8) * max(1e-3, self._to_float(dt, 0.02)))
        da = self._to_float(curr) - self._to_float(prev)
        if da > lim:
            return self._to_float(prev) + lim
        if da < -lim:
            return self._to_float(prev) - lim
        return self._to_float(curr)

    def _eb_strength_scale(self, level: int, v_kph: float) -> float:
        """
        EB ON일 때 레벨·속도별 추가 감쇠 스케일(1.0보다 작음).
        - 저속일수록 더 강하게 억제(= 더 작은 값), 고속으로 갈수록 조금 완화.
        - Level1: [0.94(저속) → 0.97(고속)]
        - Level2: [0.90       → 0.94]
        - Level3: [0.86       → 0.92]
        """
        try:
            vk = float(v_kph)
        except Exception:
            vk = 0.0
        vk = max(0.0, vk)

        if level == 1:
            lo, hi = 0.90, 0.94
        elif level == 2:
            lo, hi = 0.86, 0.92
        else:
            lo, hi = 0.82, 0.90

        # 0 km/h → lo (강하게), 120 km/h → hi (약하게)
        return self._lerp(vk, 0.0, 120.0, lo, hi)

    # ======================== EB 함수 시작 ================================== #
    def apply_engine_brake_level(self, actuators, is_highway: bool, dt: float = 0.02):
        """
        도시/고속 통합 롱컨 튜닝 (도심 런치·중속 추종·멍때림 방지 강화판)

        핵심:
          - 도심 정지->출발(선행 있을 때): 즉시 반응(런치 on) + 바닥가속/저크 하한 상향
          - 도심 1~20 km/h, 선행 있을 때만: +10% 가속 증폭
          - 도심 25~45 km/h 추종: +12% 증폭(선행 있을 때), 바닥 0.16 m/s², 저크 하한 상향
          - TR 바이어스 저속 캡(≤35 km/h: ≤0.12)로 과도한 억제 방지
          - Hesitation Watchdog: '가야 하는데 못 가는' 상태 0.5s 지속 시 0.20 m/s² 킥 + 저크 하한 1.25 적용
          - Lead Sticky: 저속 리드 토글 완화(0.40s 유지)
          - Zero-hold 예외(도심/선행): +0.16 m/s²까지 허용
          - 언더어시스트 도심 지연 소폭 단축

        모든 안전 가드(브레이크/제로홀드/ISO 상한/저크 캡) 유지
        Outputs:
          - actuators.accel (m/s^2)
          - self.comma_pedal (UI only)
          - self.comma_pedal_target (UI target 1.00~1.20)
        """

        # =================== Config / Vehicle Mode ===================
        MANUAL_BRAKE_MODE = True
        COAST_ONLY_MAX = 0.60
        USE_SPEED_TR_ONLY = bool(getattr(self, "USE_SPEED_TR_ONLY", False))

        # --- 브레이크 안전 가드 ---
        BRAKE_ZERO_HOLD_S = 0.35
        if not hasattr(self, "_brake_last_t"):
            self._brake_last_t = -1.0

        # --- 시나리오 파라미터 ---
        CITY_LAUNCH_MAX_KPH = 23.0
        HW_RESUME_MAX_KPH = 60.0
        CITY_LAUNCH_FLOOR = 0.30  # 도심 정지 출발 바닥가속 강화
        HW_RESUME_FLOOR = 0.18
        CITY_LAUNCH_JERK_FLOOR = 1.35  # 초기 응답성↑
        HW_RESUME_JERK_FLOOR = 1.10
        QUICK_LAUNCH_MAX_S = 3.0

        # 도심 중속 추종 강화
        FOLLOW_ZONE_MIN_KPH = 25.0
        FOLLOW_ZONE_MAX_KPH = 45.0
        FOLLOW_GAIN_MUL = 1.12
        FOLLOW_ACCEL_FLOOR = 0.16
        FOLLOW_JERK_FLOOR = 1.15

        # Zero-hold 도심/선행 예외
        ZERO_HOLD_LEAD_ACCEL_MAX = 0.16  # +0.16 m/s²

        # --- Hesitation Watchdog / Lead Sticky ---
        HESIT_WIN_S = 0.50
        HESIT_KPH_MIN = 1.0
        HESIT_KPH_MAX = 35.0
        HESIT_ERR_KPH = 1.5
        HESIT_ACCEL_MAX = 0.05
        HESIT_KICK_ACCEL = 0.20
        HESIT_JERK_FLOOR = 1.25
        LEAD_STICKY_HOLD_S = 0.40

        # =================== Utils ===================
        def _to_float(x, default=0.0):
            try:
                return float(x)
            except Exception:
                return float(default)

        def _safe_ratio(num, den, default=0.0):
            try:
                d = float(den);
                d = d if abs(d) > 1e-6 else 1.0
                return float(num) / d
            except Exception:
                return float(default)

        def _slew_limit(target: float, prev: float, jerk_limit: float, dt_: float) -> float:
            if not jerk_limit or jerk_limit <= 0.0: return target
            max_delta = float(jerk_limit) * float(dt_)
            return prev + max(-max_delta, min(max_delta, target - prev))

        # 브레이크 신호 통합
        def _brake_active_now():
            try:
                cs = getattr(self, "car_state", None)
                if cs is not None:
                    for k in ("brakePressed", "brakeLights", "brake", "brakePressedRaw"):
                        if hasattr(cs, k) and getattr(cs, k) is not None and bool(getattr(cs, k)): return True
            except Exception:
                pass
            try:
                cs = self.sm.get('carState', None)
                if cs is not None:
                    for k in ("brakePressed", "brakeLights"):
                        v = getattr(cs, k, None) if hasattr(cs, k) else (
                            cs.get(k, None) if isinstance(cs, dict) else None)
                        if v is not None and bool(v): return True
            except Exception:
                pass
            return False

        # 저속 디젤 보정
        def _speed_scaled_pedal_gain(eb_level: int, v_kph: float) -> float:
            base = [1.00, 1.05, 1.08, 1.12][max(0, min(3, eb_level))]
            return max(1.08, base) if v_kph <= 12.0 else base

        # 속도 구간 상한/저크
        def _level_caps(eb_level: int, is_hw: bool, v_kph: float):
            if v_kph < 12.0:
                a_max = 1.95
            elif v_kph < 40.0:
                a_max = 1.80
            else:
                a_max = 1.65 if is_hw else 1.75
            a_max *= [1.00, 0.99, 0.96, 0.93][max(0, min(3, eb_level))]
            jerk = 1.15 if v_kph < 20.0 else (1.10 if v_kph < 60.0 else 1.00)
            return a_max, jerk

        # ISO 한계
        A_POS_HARD_MAX = 1.90
        A_NEG_HARD_MAX = (COAST_ONLY_MAX if MANUAL_BRAKE_MODE else 3.50)

        # =================== Persistent State ===================
        if not hasattr(self, "_eb_last_state"): self._eb_last_state = False
        if not hasattr(self, "_eb_release_t"):  self._eb_release_t = -1.0
        if not hasattr(self, "_accel_prev"):    self._accel_prev = _to_float(getattr(actuators, "accel", 0.0), 0.0)
        if not hasattr(self, "_had_lead_prev"): self._had_lead_prev = False
        if not hasattr(self, "_lead_loss_active"): self._lead_loss_active = False
        if not hasattr(self, "_lead_loss_t0"):  self._lead_loss_t0 = -1.0
        if not hasattr(self, "_launch_active"): self._launch_active = False
        if not hasattr(self, "_launch_t0"):     self._launch_t0 = -1.0
        if not hasattr(self, "_tr_i"):          self._tr_i = 0.0
        if not hasattr(self, "_v_prev_kph"):    self._v_prev_kph = 0.0
        if not hasattr(self, "_lead_drel_prev"): self._lead_drel_prev = None
        if not hasattr(self, "_under_asst_on"):
            self._under_asst_on = False
            self._under_asst_t0 = -1.0
            self._under_asst_hyst_ok_t = -1.0
            self._auto_boost_scale = 1.0
            self._grade_on_t = -1.0
            self._cap_sat_t = -1.0

        # PATCH 상태
        if not hasattr(self, "_hesit_t0"): self._hesit_t0 = -1.0
        if not hasattr(self, "_lead_last_true_t"): self._lead_last_true_t = -1.0

        # 시나리오 상태
        if not hasattr(self, "_city_quick_launch_active"):
            self._city_quick_launch_active = False
            self._city_ql_t0 = -1.0
        if not hasattr(self, "_hw_resume_boost_active"):
            self._hw_resume_boost_active = False
            self._hw_resume_t0 = -1.0

        # 시간
        try:
            from common.realtime import sec_since_boot
            now_s = _to_float(sec_since_boot(), 0.0)
        except Exception:
            import time as _time
            now_s = _to_float(_time.monotonic(), 0.0)

        # =================== Inputs / Params ===================
        try:
            engine_brake_raw = bool(self.sm['dynamicFollowData'].engineBrake)
        except Exception:
            engine_brake_raw = False

        try:
            engine_brake_on = bool(self.sm['dynamicFollowData'].engineBrake)
        except Exception:
            engine_brake_on = False
        if MANUAL_BRAKE_MODE: engine_brake_on = False

        try:
            from common.params import Params
            P = Params()
            eb_level = int(P.get("EngineBrakeLevel", encoding="utf8") or 2)
        except Exception:
            P = None;
            eb_level = 2
        eb_level = max(0, min(3, eb_level))
        if eb_level == 0:
            engine_brake_on = False
            self._eb_last_state = False
            self._eb_release_t = -1.0

        try:
            v_mps = _to_float(getattr(self.car_state, "vEgo", getattr(self, "v_ego", 0.0)), 0.0)
        except Exception:
            v_mps = _to_float(getattr(self, "v_ego", 0.0), 0.0)
        v_kph = v_mps * 3.6

        def _get_target_speed_kph():
            for name in ("v_cruise_kph", "vCruise_kph", "set_speed_kph", "cruise_set_speed_kph"):
                if hasattr(self, name):
                    try:
                        return float(getattr(self, name))
                    except Exception:
                        pass
            try:
                cs = self.sm.get('controlsState', None)
                if cs is not None:
                    for key in ('vCruiseKph', 'v_cruise_kph', 'vCruise', 'v_cruise'):
                        if hasattr(cs, key) and getattr(cs, key) is not None: return float(getattr(cs, key))
                        if isinstance(cs, dict) and cs.get(key) is not None:  return float(cs[key])
            except Exception:
                pass
            return None

        v_target_kph = _get_target_speed_kph()
        if not hasattr(self, "_v_target_cached"): self._v_target_cached = None
        if v_target_kph is not None:
            self._v_target_cached = float(v_target_kph)
        elif self._v_target_cached is not None:
            v_target_kph = self._v_target_cached
        speed_err = (v_target_kph - v_kph) if (v_target_kph is not None) else None

        def _get_float_param(name, default):
            try:
                v = P.get(name, encoding="utf8")  # type: ignore
                return float(v) if v not in (None, "") else default
            except Exception:
                return default

        try:
            boost_pct = _get_float_param("AccelBoost", None)
            if boost_pct is None: boost_pct = _get_float_param("accelBoost", 0.0)
        except Exception:
            boost_pct = 0.0
        boost_pct = max(-20.0, min(20.0, float(boost_pct)))
        user_boost_scale = 1.0 + 0.02 * boost_pct

        raw_accel_in = _to_float(getattr(actuators, "accel", 0.0), 0.0)

        # =================== Base Gain & EB Soft Release ===================
        base_gain = 1.0 if eb_level == 0 else _speed_scaled_pedal_gain(eb_level, v_kph)
        eb_gain, soft_gain = 1.0, 1.0
        SOFT_RELEASE_S = 0.20

        if engine_brake_on and not MANUAL_BRAKE_MODE: eb_gain = 0.95
        if (not engine_brake_on) and self._eb_last_state: self._eb_release_t = now_s
        if self._eb_release_t >= 0.0 and (now_s - self._eb_release_t) <= SOFT_RELEASE_S:
            soft_gain = 0.99 if v_kph > 5.0 else 1.0

        if (speed_err is not None) and (speed_err > 1.0) and (raw_accel_in > 0.0):
            eb_gain, soft_gain = 1.0, 1.0
            base_gain = max(1.0, base_gain)

        if (v_kph <= 20.0) or getattr(self, "_launch_active", False):
            eb_gain = 1.0;
            base_gain = max(1.0, base_gain)

        final_gain = max(0.75, min(1.28, base_gain * eb_gain * soft_gain))
        if user_boost_scale < 1.0: final_gain = min(final_gain, 1.18)

        # =================== Read TR/Lead ===================
        def _read_tr_info():
            lead_present, tr, v_rel, d_rel = False, None, None, None
            try:
                dfd = self.sm.get('dynamicFollowData', None)
                if dfd is not None:
                    for k in ('currentTR', 'desiredTR', 'tr', 'thw', 'thwRef'):
                        val = getattr(dfd, k, None) if hasattr(dfd, k) else (
                            dfd.get(k, None) if isinstance(dfd, dict) else None)
                        if val is not None: tr = float(val); break
            except Exception:
                pass
            try:
                rs = self.sm.get('radarState', None)
                if rs is not None:
                    lead = rs.leadOne if hasattr(rs, 'leadOne') else (
                        rs.get('leadOne', None) if isinstance(rs, dict) else None)
                    if lead is not None:
                        d_rel = getattr(lead, 'dRel', None)
                        v_rel = getattr(lead, 'vRel', None)
                        if d_rel is None and isinstance(lead, dict): d_rel = lead.get('dRel', None)
                        if v_rel is None and isinstance(lead, dict): v_rel = lead.get('vRel', None)
                        d_rel = float(d_rel) if d_rel is not None else None
                        v_rel = float(v_rel) if v_rel is not None else None
                        if v_mps > 0.3 and (d_rel is not None):
                            if tr is None: tr = max(0.0, float(d_rel) / max(1e-3, v_mps))
                            lead_present = True
            except Exception:
                pass
            for topic in ('longitudinalPlan', 'dynamicFollowData'):
                try:
                    msg = self.sm.get(topic, None)
                    if msg is not None:
                        for k in ('hasLead', 'hasLead1', 'hasLead2', 'leadDetected', 'leadValid'):
                            val = getattr(msg, k, None) if hasattr(msg, k) else (
                                msg.get(k, None) if isinstance(msg, dict) else None)
                            if bool(val): lead_present = True; raise StopIteration
                except StopIteration:
                    break
                except Exception:
                    pass
            return lead_present, tr, v_rel, d_rel

        lead_present, tr_s, v_rel, d_rel = _read_tr_info()

        # 출발 힌트
        drel_go = False
        try:
            if (self._lead_drel_prev is not None) and (d_rel is not None):
                drel_go = (float(d_rel) - float(self._lead_drel_prev) > 0.30)
        except Exception:
            drel_go = False
        vrel_go = (v_rel is not None) and (float(v_rel) > 0.05)

        # --- Lead Sticky ---
        if lead_present:
            self._lead_last_true_t = now_s
        lead_sticky = bool(lead_present or (not is_highway and (self._lead_last_true_t >= 0.0) and (
                    now_s - self._lead_last_true_t <= LEAD_STICKY_HOLD_S)))

        # =================== Launch / Lead-loss ===================
        LEAD_LOSS_HOLD_S = 0.60
        ACCEL_FLOOR_LOSS = 0.04
        LAUNCH_MAX_S = 3.50
        LAUNCH_V_EXIT_KPH = 22.0
        START_MIN_KPH = 1.0
        START_MAX_KPH = 22.0
        START_BOOST_SCALE = 1.35

        had_lead_prev = bool(self._had_lead_prev)
        just_lost_lead = (had_lead_prev and not lead_present)
        if just_lost_lead and ((speed_err is None) or (speed_err > 0.5) or (v_kph < 40.0)):
            self._lead_loss_active = True;
            self._lead_loss_t0 = now_s
        if self._lead_loss_active and ((now_s - self._lead_loss_t0) > LEAD_LOSS_HOLD_S):
            self._lead_loss_active = False

        lead_departed_now = (lead_sticky and v_kph < 1.0 and (vrel_go or drel_go))
        just_departed = (self._v_prev_kph < 0.5 and v_kph >= 1.0)
        LAUNCH_FALLBACK_GATE = ((speed_err is not None and speed_err > 1.5) and v_kph <= 2.0 and raw_accel_in > 0.05)

        if (lead_departed_now or just_departed or LAUNCH_FALLBACK_GATE) and (not self._launch_active):
            self._launch_active = True;
            self._launch_t0 = now_s
        if self._launch_active:
            if (now_s - self._launch_t0 > LAUNCH_MAX_S) or (v_kph > LAUNCH_V_EXIT_KPH):
                self._launch_active = False

        # 도심 즉시 출발(정지+선행 출발 시) → 런치 on
        if (not is_highway):
            standstill = (v_kph < 1.0 and self._v_prev_kph < 1.0)
            lead_go = bool(lead_sticky and (vrel_go or drel_go))
            if standstill and lead_go and (not self._launch_active):
                self._launch_active = True;
                self._launch_t0 = now_s

        # 도심 퀵런치 / 고속 재가속 트리거
        if (not is_highway):
            standstill = (v_kph < 1.0 and self._v_prev_kph < 1.0)
            lead_go = bool(lead_sticky and (vrel_go or drel_go))
            if (standstill and lead_go) and (not self._city_quick_launch_active):
                self._city_quick_launch_active = True;
                self._city_ql_t0 = now_s
        if self._city_quick_launch_active:
            if (now_s - self._city_ql_t0 > QUICK_LAUNCH_MAX_S) or (v_kph > CITY_LAUNCH_MAX_KPH) or (not lead_sticky):
                self._city_quick_launch_active = False

        if is_highway:
            eb_like = bool(engine_brake_raw or (_to_float(self._accel_prev, 0.0) < -0.05) or (
                        _to_float(getattr(self, "a_ego", 0.0), 0.0) < -0.05))
            if eb_like and lead_present and vrel_go and (v_kph < HW_RESUME_MAX_KPH) and (
            not self._hw_resume_boost_active):
                self._hw_resume_boost_active = True;
                self._hw_resume_t0 = now_s
        if self._hw_resume_boost_active:
            if (now_s - self._hw_resume_t0 > QUICK_LAUNCH_MAX_S) or (not lead_present) or (v_kph > HW_RESUME_MAX_KPH):
                self._hw_resume_boost_active = False

        # =================== Under-speed / Grade Assist ===================
        under_kph = max(0.0, float(v_target_kph or 0.0) - float(v_kph))
        a_ego = _to_float(getattr(self, "a_ego", 0.0), 0.0)

        a_max_soft, jerk_max = _level_caps(max(1, eb_level), bool(is_highway), v_kph)
        prev_acc = _to_float(self._accel_prev, 0.0)
        cap_ratio = _safe_ratio(prev_acc, a_max_soft, 0.0)
        grade_like = (a_ego < -0.05)
        cap_saturated = (cap_ratio >= 0.92)

        if grade_like:
            if self._grade_on_t < 0.0: self._grade_on_t = now_s
        else:
            self._grade_on_t = -1.0

        if cap_saturated:
            if self._cap_sat_t < 0.0: self._cap_sat_t = now_s
        else:
            self._cap_sat_t = -1.0

        grade_confirm = ((self._grade_on_t >= 0.0) and (now_s - self._grade_on_t >= 0.30)) or \
                        ((self._cap_sat_t >= 0.0) and (now_s - self._cap_sat_t >= 0.30))

        denom = max(30.0, float(v_target_kph or 30.0))
        ratio = under_kph / denom
        SEVERE_KPH, SEVERE_RATIO = 4.5, 0.10
        MILD_KPH, MILD_RATIO = 2.0, 0.05

        delay_s = 0.30 if ((under_kph >= SEVERE_KPH) or (ratio >= SEVERE_RATIO)) else 0.45
        if bool(is_highway) and grade_confirm: delay_s = 0.12
        # 도심 지연 더 짧게
        if not is_highway:
            delay_s = max(0.18, delay_s - 0.08)

        trigger = (under_kph >= MILD_KPH and ratio >= MILD_RATIO) or grade_confirm
        severe = (under_kph >= SEVERE_KPH or ratio >= SEVERE_RATIO) or (grade_confirm and under_kph >= 3.0)

        if trigger:
            if self._under_asst_t0 < 0.0: self._under_asst_t0 = now_s
            if (now_s - self._under_asst_t0) >= delay_s:
                self._under_asst_on = True;
                self._under_asst_hyst_ok_t = now_s
        else:
            if self._under_asst_hyst_ok_t >= 0.0:
                if under_kph < 0.8 and (now_s - self._under_asst_hyst_ok_t) >= 0.5:
                    self._under_asst_on = False
                    self._under_asst_t0 = -1.0
                    self._under_asst_hyst_ok_t = -1.0
                    self._auto_boost_scale = 1.0
            else:
                self._under_asst_t0 = -1.0
                self._auto_boost_scale = 1.0

        if self._under_asst_on:
            target_scale = 1.0 + min(0.050 * under_kph, 0.40)
            alpha = 0.60 if severe or grade_confirm else 0.40
            self._auto_boost_scale = (1.0 - alpha) * getattr(self, "_auto_boost_scale", 1.0) + alpha * target_scale
            engine_brake_on = False
        else:
            self._auto_boost_scale = 1.0

        auto_boost_scale = self._auto_boost_scale

        # =================== TR Target / Bias ===================
        def _desired_tr_fallback(v_kph_: float, is_hw: bool) -> float:
            base_city, base_hw = 1.20, 1.60
            v_term = 0.25 * (v_kph_ / 100.0)
            return (base_hw if is_hw else base_city) + v_term

        def _desired_tr_prev_path():
            try:
                dfd = self.sm.get('dynamicFollowData', None)
                desired_tr = None
                if dfd is not None:
                    for k in ('desiredTR', 'trDesired', 'targetTR'):
                        val = getattr(dfd, k, None) if hasattr(dfd, k) else (
                            dfd.get(k, None) if isinstance(dfd, dict) else None)
                        if val is not None: desired_tr = float(val); break
            except Exception:
                desired_tr = None
            if desired_tr is None:
                desired_tr = _desired_tr_fallback(v_kph, bool(is_highway))
            CITY_TR_FACTOR = 1.00 if is_highway else 0.80
            desired_tr *= CITY_TR_FACTOR
            try:
                PP = P if P is not None else Params()
                _min_tr = float(PP.get("minTR", encoding="utf8") or 1.0)
                _gdf = float(PP.get("globalDfMod", encoding="utf8") or 1.0)
            except Exception:
                _min_tr, _gdf = 1.0, 1.0
            desired_tr = max(_min_tr, desired_tr * _gdf)
            return max(0.50, min(3.00, desired_tr))

        def _desired_tr_speed_only():
            base = _desired_tr_fallback(v_kph, bool(is_highway))
            CITY_TR_FACTOR = 1.00 if is_highway else 0.80
            desired = base * CITY_TR_FACTOR
            return max(0.50, min(3.00, desired))

        desired_tr = _desired_tr_speed_only() if USE_SPEED_TR_ONLY else _desired_tr_prev_path()
        tr_error = 0.0 if (tr_s is None or not lead_present) else float(desired_tr - tr_s)

        TR_DEADBAND = 0.05
        Kp_tr, Ki_tr, I_CLAMP = 0.32, 0.045, 0.22
        BIAS_POS_MAX, BIAS_POS_MIN = 0.42, 0.00

        if abs(tr_error) <= TR_DEADBAND:
            self._tr_i *= 0.8
        else:
            if tr_error > 0.0:
                self._tr_i = max(-I_CLAMP, min(I_CLAMP, self._tr_i + Ki_tr * tr_error * dt))
            else:
                self._tr_i *= 0.5

        tr_ctrl_bias = 0.0
        if (tr_error > TR_DEADBAND) and (v_kph > 20.0):
            tr_ctrl_bias = max(BIAS_POS_MIN, min(BIAS_POS_MAX, Kp_tr * tr_error + self._tr_i))
            # 도심 중속 구간 캡
            if (not is_highway) and (FOLLOW_ZONE_MIN_KPH <= v_kph <= FOLLOW_ZONE_MAX_KPH):
                tr_ctrl_bias = min(tr_ctrl_bias, 0.24)

        # TR 바이어스 저속 캡(전체 저속 보호)
        if (not is_highway) and (v_kph <= 35.0):
            tr_ctrl_bias = min(tr_ctrl_bias, 0.12)

        # 런치 중 저속에서는 TR 바이어스 제거
        if self._launch_active and (v_kph <= 12.0):
            tr_ctrl_bias = 0.0

        # =================== Gain -> Bias ===================
        after_gain = raw_accel_in * final_gain
        after_bias = after_gain - tr_ctrl_bias
        scaled_accel = after_bias

        # -------- 도심 선행 출발/저속 증폭 --------
        if (not is_highway) and (scaled_accel > 0.0):
            # 1~20 km/h, 선행 있을 때만 +10%
            if 1.0 <= v_kph <= 20.0 and lead_sticky and scaled_accel >= 0.02:
                scaled_accel *= 1.10
            # 도심 중속 추종(25~45), 선행 있을 때 +12% (기본 24~80 +5% 대신 상호배타)
            elif lead_sticky and (FOLLOW_ZONE_MIN_KPH <= v_kph <= FOLLOW_ZONE_MAX_KPH) and scaled_accel >= 0.02:
                scaled_accel = max(scaled_accel * FOLLOW_GAIN_MUL, FOLLOW_ACCEL_FLOOR)

        # 사용자 부스트/언더어시스트 상호작용
        eff_user_scale = user_boost_scale
        if self._launch_active and (v_kph <= START_MAX_KPH):
            eff_user_scale = 1.0
        elif self._under_asst_on and eff_user_scale < 1.0:
            eff_user_scale = max(0.85, eff_user_scale)
        if scaled_accel > 0.0 and eff_user_scale != 1.0:
            scaled_accel *= eff_user_scale

        # 수동 브레이크 모드시 음(-)가속은 코스트 한도 내
        if scaled_accel < 0.0 and MANUAL_BRAKE_MODE:
            scaled_accel = max(scaled_accel, -COAST_ONLY_MAX)

        # =================== Hesitation Watchdog ===================
        _extra_jerk_floor = False
        if (not is_highway) and (HESIT_KPH_MIN <= v_kph <= HESIT_KPH_MAX) and (speed_err is not None):
            need_go = (speed_err >= HESIT_ERR_KPH)
            accel_small = (scaled_accel <= HESIT_ACCEL_MAX)
            if need_go and accel_small and lead_sticky:
                if self._hesit_t0 < 0.0: self._hesit_t0 = now_s
                if (now_s - self._hesit_t0) >= HESIT_WIN_S:
                    scaled_accel = max(scaled_accel, HESIT_KICK_ACCEL)
                    _extra_jerk_floor = True
            else:
                self._hesit_t0 = -1.0
        else:
            self._hesit_t0 = -1.0

        # -------------------- 바닥 가속(런치/도심/고속 재가속) --------------------
        LEAD_START_ACCEL_FLOOR = 0.22
        if (self._launch_active and v_kph < START_MAX_KPH) and (scaled_accel < LEAD_START_ACCEL_FLOOR):
            scaled_accel = LEAD_START_ACCEL_FLOOR
        if self._city_quick_launch_active and (v_kph <= CITY_LAUNCH_MAX_KPH) and (scaled_accel < CITY_LAUNCH_FLOOR):
            scaled_accel = CITY_LAUNCH_FLOOR
        if self._hw_resume_boost_active and (v_kph <= HW_RESUME_MAX_KPH) and (scaled_accel < HW_RESUME_FLOOR):
            scaled_accel = HW_RESUME_FLOOR
        if (not is_highway) and lead_sticky and (FOLLOW_ZONE_MIN_KPH <= v_kph <= FOLLOW_ZONE_MAX_KPH) and (
                scaled_accel < FOLLOW_ACCEL_FLOOR):
            scaled_accel = FOLLOW_ACCEL_FLOOR

        # =================== Jerk 설정 ===================
        a_max_soft, jerk_max = _level_caps(max(1, eb_level), bool(is_highway), v_kph)
        jerk_pos_scale = 1.0
        if (tr_error > TR_DEADBAND) and (v_kph > 40.0): jerk_pos_scale *= 0.95
        if self._under_asst_on: jerk_pos_scale *= (1.10 if user_boost_scale >= 1.0 else 0.92)
        if self._launch_active and (1.0 <= v_kph <= START_MAX_KPH): jerk_pos_scale *= 1.55

        LAUNCH_JERK_FLOOR = 1.20
        UNDER_JERK_FLOOR = 1.12
        DEFAULT_JERK_FLOOR = 0.90
        JERK_POS_SOFTCAP = 1.28

        jerk_floor = (LAUNCH_JERK_FLOOR if self._launch_active else (
            UNDER_JERK_FLOOR if self._under_asst_on else DEFAULT_JERK_FLOOR))
        if self._city_quick_launch_active:
            jerk_floor = max(jerk_floor, CITY_LAUNCH_JERK_FLOOR)
        elif self._hw_resume_boost_active:
            jerk_floor = max(jerk_floor, HW_RESUME_JERK_FLOOR)
        if (not is_highway) and lead_sticky and (FOLLOW_ZONE_MIN_KPH <= v_kph <= FOLLOW_ZONE_MAX_KPH):
            jerk_floor = max(jerk_floor, FOLLOW_JERK_FLOOR)
        if _extra_jerk_floor:
            jerk_floor = max(jerk_floor, HESIT_JERK_FLOOR)

        jerk_pos_eff = min(max(jerk_floor, float(jerk_max) * float(jerk_pos_scale)), JERK_POS_SOFTCAP)

        prev = _to_float(self._accel_prev, 0.0)
        accel_slewed = _slew_limit(scaled_accel, prev, jerk_pos_eff if scaled_accel >= prev else jerk_max, dt)

        # 언더어시스트 활성 시 상한 확장
        if self._under_asst_on and user_boost_scale >= 1.0:
            a_max_soft *= (1.06 if severe else 1.03)

        a_pos_max = a_max_soft
        a_neg_max = (COAST_ONLY_MAX if MANUAL_BRAKE_MODE else a_max_soft)

        if (engine_brake_on and not MANUAL_BRAKE_MODE) and (v_kph > 20.0) and (not self._launch_active):
            a_pos_max *= [1.00, 0.96, 0.92, 0.88][max(0, min(3, eb_level))]
            if tr_error > TR_DEADBAND: a_pos_max *= 0.92

        if (user_boost_scale < 1.0) and not (self._launch_active and v_kph <= START_MAX_KPH):
            a_pos_max *= max(0.85, user_boost_scale)

        # 도심 중속 추종 시 상한 약간 확장(ISO 내)
        if (not is_highway) and lead_sticky and (FOLLOW_ZONE_MIN_KPH <= v_kph <= FOLLOW_ZONE_MAX_KPH):
            a_pos_max = min(A_POS_HARD_MAX, a_pos_max * 1.18)

        # =================== ★ 브레이크 안전 가드 ===================
        brake_now = _brake_active_now()
        if brake_now:
            self._brake_last_t = now_s
            self._launch_active = False
            self._under_asst_on = False
            self._auto_boost_scale = 1.0
            self._city_quick_launch_active = False
            self._hw_resume_boost_active = False
            engine_brake_on = False
            accel_slewed = min(0.0, accel_slewed)
            accel_slewed = max(-COAST_ONLY_MAX, accel_slewed)

        # Zero-hold: 도심/선행 출발 시 예외(+0.16 m/s²), 그 외 0 고정
        elif (self._brake_last_t >= 0.0) and ((now_s - self._brake_last_t) <= BRAKE_ZERO_HOLD_S):
            self._city_quick_launch_active = False
            self._hw_resume_boost_active = False
            lead_go_zero = (not is_highway) and lead_sticky and (vrel_go or drel_go)
            if lead_go_zero and accel_slewed > 0.0:
                accel_slewed = min(accel_slewed, ZERO_HOLD_LEAD_ACCEL_MAX)
            else:
                if accel_slewed > 0.0: accel_slewed = 0.0

        # =================== Hill/UI Target ===================
        HILL_BASE = 1.08
        HILL_MAX = 1.20
        HILL_FULL_KPH = 9.0

        need_up = max(0.0, under_kph / HILL_FULL_KPH)
        need_up += 0.5 * max(0.0, -_to_float(getattr(self, "a_ego", 0.0), 0.0))
        need_up = max(0.0, min(1.0, need_up))

        hill_boost_scale = 1.0
        comma_target = None
        if self._under_asst_on or grade_confirm:
            hill_target = HILL_BASE + (HILL_MAX - HILL_BASE) * need_up
            hill_boost_scale = max(1.0, hill_target / HILL_BASE)
            try:
                comma_target = min(HILL_MAX, hill_target)
                self.comma_pedal_target = comma_target
            except Exception:
                comma_target = None
        else:
            self.comma_pedal_target = None

        BOOST_UI_MAX = 1.15
        BOOST_UI_MIN = 1.00
        GAMMA = 1.0
        ui_boost_scale = 1.0
        if comma_target is not None:
            ui_prog = (comma_target - HILL_BASE) / max(1e-6, (HILL_MAX - HILL_BASE))
            ui_prog = max(0.0, min(1.0, ui_prog)) ** GAMMA
            ui_boost_scale = BOOST_UI_MIN + (BOOST_UI_MAX - BOOST_UI_MIN) * ui_prog

        under_spd = (speed_err is not None) and (speed_err > 0.5) and (after_bias > 0.0)
        base_boost = max(self._auto_boost_scale, hill_boost_scale) if (
                    under_spd or self._under_asst_on or grade_confirm) else 1.0
        launch_boost_on = bool(self._launch_active) and (START_MIN_KPH <= v_kph <= START_MAX_KPH)
        start_boost_scale = START_BOOST_SCALE if launch_boost_on else 1.0
        final_boost_scale = max(base_boost, start_boost_scale, ui_boost_scale)

        # =================== Caps / Apply ===================
        a_pos_max = min(a_pos_max, A_POS_HARD_MAX)
        a_neg_max_eff = min(a_neg_max, A_NEG_HARD_MAX)
        accel_boosted = accel_slewed
        accel_capped = min(a_pos_max, max(-a_neg_max_eff, accel_boosted))
        if MANUAL_BRAKE_MODE and brake_now and accel_capped < -COAST_ONLY_MAX:
            accel_capped = -COAST_ONLY_MAX

        # UI
        try:
            self.comma_pedal = _to_float(getattr(self, "comma_pedal", 0.0), 0.0) * final_gain
            if brake_now:
                self.comma_pedal = 1.00
                self.comma_pedal_target = 1.00
            elif tr_error > TR_DEADBAND and accel_slewed > 0.0:
                self.comma_pedal *= 0.9
            if self._city_quick_launch_active:
                self.comma_pedal_target = max(1.00, min(1.15, 1.00 + (v_kph / max(1.0, CITY_LAUNCH_MAX_KPH)) * 0.15))
            elif self._hw_resume_boost_active:
                self.comma_pedal_target = max(1.00, min(1.10, 1.00 + (v_kph / max(1.0, HW_RESUME_MAX_KPH)) * 0.10))
        except Exception:
            pass

        actuators.accel = accel_capped

        # =================== Update State ===================
        self._accel_prev = _to_float(actuators.accel, accel_capped)
        self._eb_last_state = bool(engine_brake_on)
        self._had_lead_prev = bool(lead_present)
        self._v_prev_kph = float(v_kph)
        self._lead_drel_prev = float(d_rel) if d_rel is not None else self._lead_drel_prev

    # ================== EB 함수 종료 ======================================== #

    def reset(self):
        self.max_speed_clu = 0.
        self.curve_speed_ms = 0.
        self.slowing_down = False
        self.slowing_down_alert = False
        self.slowing_down_sound_alert = False

    def get_lead(self, sm):
        radar = sm['radarState']
        if radar.leadOne.status:
            return radar.leadOne
        return None

    """def cal_curve_speed(self, sm, v_ego, frame):

        lateralPlan = sm['lateralPlan']
        if len(lateralPlan.curvatures) == CONTROL_N:
            curv = lateralPlan.curvatures[-1]
            a_y_max = 2.975 - v_ego * 0.0375  # ~1.85 @ 75mph, ~2.6 @ 25mph
            v_curvature = sqrt(a_y_max / max(abs(curv), 1e-4))
            model_speed = v_curvature * 0.85 * ntune_scc_get("sccCurvatureFactor")

            if model_speed < v_ego:
                self.curve_speed_ms = float(max(model_speed, MIN_CURVE_SPEED))
            else:
                self.curve_speed_ms = 255.

            if np.isnan(self.curve_speed_ms):
                self.curve_speed_ms = 255.
        else:
            self.curve_speed_ms = 255."""

    def cal_curve_speed(self, sm, v_ego, frame):

        lateralPlan = sm['lateralPlan']
        if len(lateralPlan.curvatures) == CONTROL_N:
            curv = lateralPlan.curvatures[-1]

            # 기존 최대 횡가속 a_y_max
            a_y_max = 2.975 - v_ego * 0.0375  # ~1.85 @ 75mph, ~2.6 @ 25mph
            v_curvature = sqrt(a_y_max / max(abs(curv), 1e-4))

            # 민감도를 전반적으로 높이기 위해 계수 낮춤 (0.85 → 0.7)
            factor = 0.7
            model_speed = v_curvature * 0.7 * factor

            # 현재 속도보다 여유 있게 감속 개입 (3 m/s 여유)
            if model_speed < (v_ego - 3.0):
                self.curve_speed_ms = float(max(model_speed, MIN_CURVE_SPEED))
            else:
                self.curve_speed_ms = 255.

            if np.isnan(self.curve_speed_ms):
                self.curve_speed_ms = 255.

        else:
            self.curve_speed_ms = 255.

    # [크루즈 MAX 속도 설정] #
    def cal_max_speed(self, frame: int, vEgo, sm, CS):

        road_speed_limiter = get_road_speed_limiter()

        apply_limit_speed, road_limit_speed, left_dist, first_started, max_speed_log = \
            road_speed_limiter_get_max_speed(vEgo, self.is_metric)

        # print("apply_limit_speed : ", apply_limit_speed)
        # print("road_limit_speed : ", road_limit_speed)
        # print("left_dist : ", left_dist)
        # print("first_started : ", first_started)
        # print("max_speed_log : ", max_speed_log)

        curv_limit = 0
        # min_curve_speed = 0.
        # if float((CS.vEgo * 3.6) > 10.):
        #    min_curve_speed = float((CS.vEgo * 3.6) - 10.)  # km 변환
        self.cal_curve_speed(sm, vEgo, frame)
        if self.slow_on_curves and SLOW_ON_CURVES and self.curve_speed_ms >= MIN_CURVE_SPEED:
            max_speed_clu = min(self.v_cruise_kph * CV.KPH_TO_MS, self.curve_speed_ms) * self.speed_conv_to_clu
            curv_limit = int(max_speed_clu)
        else:
            max_speed_clu = self.kph_to_clu(self.v_cruise_kph)

        if road_speed_limiter.roadLimitSpeed is not None:
            camSpeedFactor = clip(road_speed_limiter.roadLimitSpeed.camSpeedFactor, 1.0, 1.1)
            self.over_speed_limit = road_speed_limiter.roadLimitSpeed.camLimitSpeedLeftDist > 0 and \
                                    0 < road_limit_speed * camSpeedFactor < vEgo + 2
        else:
            self.over_speed_limit = False

        max_speed_log = ""

        if apply_limit_speed >= self.kph_to_clu(V_CRUISE_MIN):  # 크루즈 최저 속도보다 큰 경우 설정

            # 크루즈 초기 설정 속도 (PSK)
            # controls.v_cruise_kph : 크루즈 설정 속도
            if first_started:
                self.max_speed_clu = vEgo
                # self.max_speed_clu = self.v_cruise_kph

            max_speed_clu = min(max_speed_clu, apply_limit_speed)

            # if self.v_cruise_kph > apply_limit_speed:
            if vEgo > apply_limit_speed:
                if not self.slowing_down_alert and not self.slowing_down:
                    self.slowing_down_sound_alert = True
                    self.slowing_down = True
                self.slowing_down_alert = True
            else:
                self.slowing_down_alert = False
        else:
            self.slowing_down_alert = False
            self.slowing_down = False


        self.update_max_speed(int(max_speed_clu + 0.5), CS,
                              curv_limit != 0 and curv_limit == int(max_speed_clu))
        # print("update_max_speed() value : ", self.max_speed_clu)

        return road_limit_speed, left_dist, max_speed_log

    def update_max_speed(self, max_speed, CS, limited_curv):
        if not CS.cruiseState.enabled or self.max_speed_clu <= 0:
            self.max_speed_clu = max_speed
        else:
            kp = 0.02 if limited_curv else 0.01
            error = max_speed - self.max_speed_clu
            self.max_speed_clu = self.max_speed_clu + error * kp

    def update_events(self, CS):
        """Compute carEvents from carState"""

        self.events.clear()

        # Add startup event
        if self.startup_event is not None:
            self.events.add(self.startup_event)
            self.startup_event = None

        # Don't add any more events if not initialized
        if not self.initialized:
            self.events.add(EventName.controlsInitializing)
            return

        self.events.add_from_msg(CS.events)
        self.events.add_from_msg(self.sm['driverMonitoringState'].events)

        # Create events for battery, temperature, disk space, and memory
        # if EON and (self.sm['peripheralState'].pandaType != PandaType.uno) and \
        #        self.sm['deviceState'].batteryPercent < 1 and self.sm['deviceState'].chargingError:
        # at zero percent battery, while discharging, OP should not allowed
        #    self.events.add(EventName.lowBattery)
        # if EON and (self.sm['peripheralState'].pandaType != PandaType.uno) and \
        #        self.sm['deviceState'].batteryPercent < 30:
        # at zero percent battery, while discharging, OP should not allowed
        #    self.events.add(EventName.lowBattery)
        if self.sm['deviceState'].thermalStatus >= ThermalStatus.red:
            self.events.add(EventName.overheat)
        if self.sm['deviceState'].freeSpacePercent < 7 and not SIMULATION:
            # under 7% of space free no enable allowed
            self.events.add(EventName.outOfSpace)
        # TODO: make tici threshold the same
        if self.sm['deviceState'].memoryUsagePercent > (90 if TICI else 65) and not SIMULATION:
            self.events.add(EventName.lowMemory)

        # TODO: enable this once loggerd CPU usage is more reasonable
        cpus = list(self.sm['deviceState'].cpuUsagePercent)[:(-1 if EON else None)]
        if max(cpus, default=0) > 95 and not SIMULATION:
            self.events.add(EventName.highCpuUsage)

        # EB 장치 활성화, Accel 신호값 = 0, 또는 EB 장치 활성화한 경우
        #if CS.vEgo > 0.0 and (bool(self.sm['dynamicFollowData'].forceAccelZero) or
        #                    bool(self.sm['dynamicFollowData'].engineBrake)):
        #    self.events.add(EventName.slowingDownSpeed)

        # Alert if fan isn't spinning for 5 seconds
        if self.sm['peripheralState'].pandaType in (PandaType.uno, PandaType.dos):
            if self.sm['peripheralState'].fanSpeedRpm == 0 and self.sm['deviceState'].fanSpeedPercentDesired > 50:
                if (self.sm.frame - self.last_functional_fan_frame) * DT_CTRL > 5.0:
                    self.events.add(EventName.fanMalfunction)
            else:
                self.last_functional_fan_frame = self.sm.frame

        # Handle calibration status
        cal_status = self.sm['liveCalibration'].calStatus
        if cal_status != Calibration.CALIBRATED:
            if cal_status == Calibration.UNCALIBRATED:
                self.events.add(EventName.calibrationIncomplete)
            else:
                self.events.add(EventName.calibrationInvalid)

        # Handle lane change
        if self.sm['lateralPlan'].laneChangeState == LaneChangeState.preLaneChange:
            direction = self.sm['lateralPlan'].laneChangeDirection
            if (CS.leftBlindspot and direction == LaneChangeDirection.left) or \
                    (CS.rightBlindspot and direction == LaneChangeDirection.right):
                self.events.add(EventName.laneChangeBlocked)
            elif self.sm['lateralPlan'].autoLaneChangeEnabled and self.sm['lateralPlan'].autoLaneChangeTimer > 0:
                self.events.add(EventName.autoLaneChange)
            else:
                if direction == LaneChangeDirection.left:
                    self.events.add(EventName.preLaneChangeLeft)
                else:
                    self.events.add(EventName.preLaneChangeRight)
        elif self.sm['lateralPlan'].laneChangeState in (LaneChangeState.laneChangeStarting,
                                                        LaneChangeState.laneChangeFinishing):
            self.events.add(EventName.laneChange)

        # if not CS.canValid:
        #    self.events.add(EventName.canError)

        for i, pandaState in enumerate(self.sm['pandaStates']):
            # All pandas must match the list of safetyConfigs, and if outside this list, must be silent or noOutput
            if i < len(self.CP.safetyConfigs):
                safety_mismatch = pandaState.safetyModel != self.CP.safetyConfigs[i].safetyModel or \
                                  pandaState.safetyParam != self.CP.safetyConfigs[i].safetyParam or \
                                  pandaState.alternativeExperience != self.CP.alternativeExperience
            else:
                safety_mismatch = pandaState.safetyModel not in IGNORED_SAFETY_MODES

            if safety_mismatch or self.mismatch_counter >= 200:
                self.events.add(EventName.controlsMismatch)

            if log.PandaState.FaultType.relayMalfunction in pandaState.faults:
                self.events.add(EventName.relayMalfunction)

        # Check for HW or system issues
        if len(self.sm['radarState'].radarErrors):
            self.events.add(EventName.radarFault)
        elif not self.sm.valid["pandaStates"]:
            self.events.add(EventName.usbError)
        # self.sm.all_checks()
        # self.sm.all_alive_and_valid()
        elif not self.sm.all_checks() or self.can_rcv_error:
            self.events.add(EventName.commIssue)
            if not self.logged_comm_issue:
                invalid = [s for s, valid in self.sm.valid.items() if not valid]
                not_alive = [s for s, alive in self.sm.alive.items() if not alive]
                cloudlog.event("commIssue", invalid=invalid, not_alive=not_alive, can_error=self.can_rcv_error,
                               error=True)
                self.logged_comm_issue = True
        else:
            self.logged_comm_issue = False

        if not self.sm['liveParameters'].valid:
            self.events.add(EventName.vehicleModelInvalid)
        if not self.sm['lateralPlan'].mpcSolutionValid and not (EventName.turningIndicatorOn in self.events.names):
            self.events.add(EventName.plannerError)
        if not self.sm['liveLocationKalman'].sensorsOK and not NOSENSOR:
            if self.sm.frame > 5 / DT_CTRL:  # Give locationd some time to receive all the inputs
                self.events.add(EventName.sensorDataInvalid)
        if not self.sm['liveLocationKalman'].posenetOK:
            self.events.add(EventName.posenetInvalid)
        if not self.sm['liveLocationKalman'].deviceStable:
            self.events.add(EventName.deviceFalling)

        if not REPLAY:
            # Check for mismatch between openpilot and car's PCM
            cruise_mismatch = CS.cruiseState.enabled and (not self.enabled or not self.CP.pcmCruise)
            self.cruise_mismatch_counter = self.cruise_mismatch_counter + 1 if cruise_mismatch else 0
            if self.cruise_mismatch_counter > int(3. / DT_CTRL):
                self.events.add(EventName.cruiseMismatch)

        # Check for FCW (브레이크! 추돌위험)
        stock_long_is_braking = self.enabled and not self.CP.openpilotLongitudinalControl and CS.aEgo < -1.25
        model_fcw = self.sm['modelV2'].meta.hardBrakePredicted and not CS.brakePressed and not stock_long_is_braking
        planner_fcw = self.sm['longitudinalPlan'].fcw and self.enabled
        if not self.disable_op_fcw and (planner_fcw or model_fcw):
            self.events.add(EventName.fcw)

        if TICI:
            for m in messaging.drain_sock(self.log_sock, wait_for_one=False):
                try:
                    msg = m.androidLog.message
                    if any(err in msg for err in ("ERROR_CRC", "ERROR_ECC", "ERROR_STREAM_UNDERFLOW", "APPLY FAILED")):
                        csid = msg.split("CSID:")[-1].split(" ")[0]
                        evt = CSID_MAP.get(csid, None)
                        if evt is not None:
                            self.events.add(evt)
                except UnicodeDecodeError:
                    pass

        # TODO: fix simulator
        if not SIMULATION:
            # if not NOSENSOR:
            #  if not self.sm['liveLocationKalman'].gpsOK and (self.distance_traveled > 1000):
            #    # Not show in first 1 km to allow for driving out of garage. This event shows after 5 minutes
            #    self.events.add(EventName.noGps)
            if not self.sm.all_alive(self.camera_packets):
                self.events.add(EventName.cameraMalfunction)
            if self.sm['modelV2'].frameDropPerc > 20:
                self.events.add(EventName.modeldLagging)
            if self.sm['liveLocationKalman'].excessiveResets:
                self.events.add(EventName.localizerMalfunction)

            # Check if all manager processes are running
            not_running = {p.name for p in self.sm['managerState'].processes if not p.running}
            if self.sm.rcv_frame['managerState'] and (not_running - IGNORE_PROCESSES):
                self.events.add(EventName.processNotRunning)

        # Only allow engagement with brake pressed when stopped behind another stopped car
        speeds = self.sm['longitudinalPlan'].speeds
        if len(speeds) > 1:
            v_future = speeds[-1]
        else:
            v_future = 100.0
        # if CS.brakePressed and v_future >= self.CP.vEgoStarting \
        #  and self.CP.openpilotLongitudinalControl and CS.vEgo < 0.3:
        #  self.events.add(EventName.noTarget)

        self.df_manager.update()

    def data_sample(self):
        """Receive data from sockets and update carState"""

        # Update carState from CAN
        can_strs = messaging.drain_sock_raw(self.can_sock, wait_for_one=True)
        CS = self.CI.update(self.CC, can_strs)

        self.sm.update(0)

        if not self.initialized:
            all_valid = CS.canValid and self.sm.all_checks()
            if all_valid or self.sm.frame * DT_CTRL > 3.5 or SIMULATION:
                if not self.read_only:
                    self.CI.init(self.CP, self.can_sock, self.pm.sock['sendcan'])
                self.initialized = True

                if REPLAY and self.sm['pandaStates'][0].controlsAllowed:
                    self.state = State.enabled

                Params().put_bool("ControlsReady", True)

        # Check for CAN timeout
        if not can_strs:
            self.can_rcv_error_counter += 1
            self.can_rcv_error = True
        else:
            self.can_rcv_error = False

        # When the panda and controlsd do not agree on controls_allowed
        # we want to disengage openpilot. However the status from the panda goes through
        # another socket other than the CAN messages and one can arrive earlier than the other.
        # Therefore we allow a mismatch for two samples, then we trigger the disengagement.
        if not self.enabled:
            self.mismatch_counter = 0

        # All pandas not in silent mode must have controlsAllowed when openpilot is enabled
        if self.enabled and any(not ps.controlsAllowed for ps in self.sm['pandaStates']
                                if ps.safetyModel not in IGNORED_SAFETY_MODES):
            self.mismatch_counter += 1

        self.distance_traveled += CS.vEgo * DT_CTRL

        return CS

    def state_transition(self, CS):
        """Compute conditional state transitions and execute actions on state transitions"""

        self.v_cruise_kph_last = self.v_cruise_kph

        self.CP.pcmCruise = self.CI.CP.pcmCruise

        # if stock cruise is completely disabled, then we can use our own set speed logic
        # if CS.adaptiveCruise:
        # update_v_cruise(v_cruise_kph, buttonEvents, button_timers, enabled, metric):
        if not self.CP.pcmCruise:
            if CS.adaptiveCruise:
                self.v_cruise_kph = update_v_cruise(self.v_cruise_kph, CS.buttonEvents, self.button_timers,
                                                    self.enabled, self.is_metric)
        elif CS.cruiseState.enabled:
            self.v_cruise_kph = CS.cruiseState.speed * CV.MS_TO_KPH

        # decrement the soft disable timer at every step, as it's reset on
        # entrance in SOFT_DISABLING state
        self.soft_disable_timer = max(0, self.soft_disable_timer - 1)

        self.current_alert_types = [ET.PERMANENT]

        # ENABLED, PRE ENABLING, SOFT DISABLING
        if self.state != State.disabled:
            # user and immediate disable always have priority in a non-disabled state
            if self.events.any(ET.USER_DISABLE):
                self.state = State.disabled
                self.current_alert_types.append(ET.USER_DISABLE)

            elif self.events.any(ET.IMMEDIATE_DISABLE):
                self.state = State.disabled
                self.current_alert_types.append(ET.IMMEDIATE_DISABLE)

            else:
                # ENABLED
                if self.state == State.enabled:
                    if self.events.any(ET.SOFT_DISABLE):
                        self.state = State.softDisabling
                        self.soft_disable_timer = int(0.5 / DT_CTRL)
                        self.current_alert_types.append(ET.SOFT_DISABLE)

                # SOFT DISABLING
                elif self.state == State.softDisabling:
                    if not self.events.any(ET.SOFT_DISABLE):
                        # no more soft disabling condition, so go back to ENABLED
                        self.state = State.enabled

                    elif self.soft_disable_timer > 0:
                        self.current_alert_types.append(ET.SOFT_DISABLE)

                    elif self.soft_disable_timer <= 0:
                        self.state = State.disabled

                # PRE ENABLING
                elif self.state == State.preEnabled:
                    if not self.events.any(ET.PRE_ENABLE):
                        self.state = State.enabled
                    else:
                        self.current_alert_types.append(ET.PRE_ENABLE)

        # DISABLED
        elif self.state == State.disabled:
            if self.events.any(ET.ENABLE):
                if self.events.any(ET.NO_ENTRY):
                    self.current_alert_types.append(ET.NO_ENTRY)

                else:
                    if self.events.any(ET.PRE_ENABLE):
                        self.state = State.preEnabled
                    else:
                        self.state = State.enabled
                    self.current_alert_types.append(ET.ENABLE)
                    if not self.CP.pcmCruise:
                        self.v_cruise_kph = initialize_v_cruise(CS.vEgo, CS.buttonEvents, self.v_cruise_kph_last)

        # Check if actuators are enabled
        self.active = self.state == State.enabled or self.state == State.softDisabling
        if self.active:
            self.current_alert_types.append(ET.WARNING)

        # Check if openpilot is engaged
        self.enabled = self.active or self.state == State.preEnabled

    def state_control(self, CS):
        """Given the state, this function returns an actuators packet"""

        # Update VehicleModel
        params = self.sm['liveParameters']
        x = max(params.stiffnessFactor, 0.1)
        # sr = max(params.steerRatio, 0.1)

        if ntune_common_enabled('useLiveSteerRatio'):
            sr = max(params.steerRatio, 0.1)
        else:
            sr = max(ntune_common_get('steerRatio'), 0.1)

        self.VM.update_params(x, sr)

        # Update Torque Params
        if self.CP.lateralTuning.which() == 'torque':
            if self.is_live_torque:
                torque_params = self.sm['liveTorqueParameters']

                if (torque_params.latAccelFactorFiltered > 0) and (self.sm.valid['liveTorqueParameters']):
                    # print("torqued active ==========================")
                    self.torque_latAccelFactor = torque_params.latAccelFactorFiltered
                    self.torque_latAccelOffset = torque_params.latAccelOffsetFiltered
                    self.torque_friction = torque_params.frictionCoefficientFiltered
                    self.totalBucketPoints = torque_params.totalBucketPoints

                    # Lateral Controller(차선 제어 알고리즘)에 실시간으로 새 토크 파라미터 적용
                    self.LaC.update_live_torque_params(torque_params.latAccelFactorFiltered,
                                                       torque_params.latAccelOffsetFiltered,
                                                       torque_params.frictionCoefficientFiltered,
                                                       torque_params.totalBucketPoints)


            else:
                self.torque_latAccelFactor = ntune_torque_get('latAccelFactor')  # LAT_ACCEL_FACTOR
                self.torque_friction = ntune_torque_get('friction')  # FRICTION
                self.torque_latAccelOffset = 1
                self.LaC.update_live_torque_params(self.torque_latAccelFactor, self.torque_latAccelOffset,
                                                   self.torque_friction)

        lat_plan = self.sm['lateralPlan']
        long_plan = self.sm['longitudinalPlan']

        CC = car.CarControl.new_message()
        CC.enabled = self.enabled
        # Check which actuators can be enabled
        CC.latActive = self.active and not CS.steerFaultTemporary and not CS.steerFaultPermanent and \
                       CS.vEgo > self.CP.minSteerSpeed and not CS.standstill \
                       and abs(CS.steeringAngleDeg) < self.CP.maxSteeringAngleDeg
        CC.longActive = self.active and not self.events.any(ET.OVERRIDE) and self.CP.openpilotLongitudinalControl

        actuators = CC.actuators
        actuators.longControlState = self.LoC.long_control_state

        # actuators = car.CarControl.Actuators.new_message()
        # actuators.longControlState = self.LoC.long_control_state

        if CS.leftBlinker or CS.rightBlinker:
            self.last_blinker_frame = self.sm.frame

        # State specific actions

        if not self.active:
            self.LaC.reset()
            self.LoC.reset(v_pid=CS.vEgo)

        if not CS.cruiseState.enabled:
            self.LoC.reset(v_pid=CS.vEgo)

        if not self.joystick_mode:
            # accel PID loop
            pid_accel_limits = self.CI.get_pid_accel_limits(self.CP, CS.vEgo, self.v_cruise_kph * CV.KPH_TO_MS)
            t_since_plan = (self.sm.frame - self.sm.rcv_frame['longitudinalPlan']) * DT_CTRL

            #actuators.accel = self.LoC.update(self.active, CS, long_plan, pid_accel_limits, t_since_plan)
            acc = self.LoC.update(self.active, CS, long_plan, pid_accel_limits, t_since_plan)
            actuators.accel = float(acc)
            self.comma_pedal = max(0.0, min(100.0, (actuators.accel * 100.0)))
            # ======================================================================================= #

            # --- 속도별 가속 보정 적용 [PSK] --- #
            """v_kph = CS.vEgo * 3.6  # m/s → km/h 변환

            if 1 <= v_kph <= 30:
                actuators.accel *= 1.1  # 20% 감소
            #elif 40 <= v_kph < 70:
            #    actuators.accel *= 0.90  # 10% 감소
            elif 70 <= v_kph <= 100:
                actuators.accel *= 1.1  # 15% 감소

            # 액츄에이터 제한 적용
            actuators.accel = clip(actuators.accel, -3.0, 2.0)"""

            # 엔진브레이크 적용 accel = 0.0 (20250908)
            """if bool(self.sm['dynamicFollowData'].engineBrake):
                if int(Params().get("EngineBrakeLevel", encoding="utf8")) == 0:
                    actuators.accel *= 1.0  # 0% 감소
                    self.comma_pedal *= 1.0  # 0% 감소
                elif int(Params().get("EngineBrakeLevel", encoding="utf8")) == 1:
                    actuators.accel *= 0.80  # 20% 감소
                    self.comma_pedal *= 0.80  # 20% 감소
                elif int(Params().get("EngineBrakeLevel", encoding="utf8")) == 2:
                    actuators.accel *= 0.85  # 15% 감소
                    self.comma_pedal *= 0.85  # 15% 감소
                elif int(Params().get("EngineBrakeLevel", encoding="utf8")) == 3:
                    actuators.accel *= 0.90  # 10% 감소
                    self.comma_pedal *= 0.90  # 10% 감소"""

            self.apply_engine_brake_level(actuators, is_highway=bool(self.sm['roadLimitSpeed'].isHighway), dt=0.02)

            # 엔진브레이크 적용 accel = 0.0 (20250908)
            """if bool(self.sm['dynamicFollowData'].engineBrake):
                if int(Params().get("EngineBrakeLevel", encoding="utf8")) == 0:
                    actuators.accel *= 1.0  # 0% 감소
                    self.comma_pedal *= 1.0  # 0% 감소
                else:   # 1,2,3 Level
                    actuators.accel *= 0.70  # 30% 감소
                    self.comma_pedal *= 0.70  # 30% 감소 """

            # ======================================================================================= #

            # Steering PID loop and lateral MPC
            # lat_active = self.active and not CS.steerFaultTemporary and not CS.steerFaultPermanent and \
            #             CS.vEgo > self.CP.minSteerSpeed and not CS.standstill \
            #             and abs(CS.steeringAngleDeg) < self.CP.maxSteeringAngleDeg

            self.desired_curvature, self.desired_curvature_rate = get_lag_adjusted_curvature(self.CP, CS.vEgo,
                                                                                             lat_plan.psis,
                                                                                             lat_plan.curvatures,
                                                                                             lat_plan.curvatureRates)

            actuators.steer, actuators.steeringAngleDeg, lac_log = self.LaC.update(CC.latActive, CS, self.VM, params,
                                                                                   self.last_actuators,
                                                                                   self.steer_limited,
                                                                                   self.desired_curvature,
                                                                                   self.desired_curvature_rate,
                                                                                   self.sm['liveLocationKalman'])
        else:
            lac_log = log.ControlsState.LateralDebugState.new_message()
            if self.sm.rcv_frame['testJoystick'] > 0 and self.active:
                actuators.accel = 4.0 * clip(self.sm['testJoystick'].axes[0], -1, 1)

                steer = clip(self.sm['testJoystick'].axes[1], -1, 1)
                # max angle is 45 for angle-based cars (최대 각도 45도)
                actuators.steer, actuators.steeringAngleDeg = steer, steer * 45.

                lac_log.active = True
                lac_log.steeringAngleDeg = CS.steeringAngleDeg
                lac_log.output = steer
                lac_log.saturated = abs(steer) >= 0.9

        # Send a "steering required alert" if saturation count has reached the limit (조향 제어 초과)
        if lac_log.active and lac_log.saturated and not CS.steeringPressed:
            dpath_points = lat_plan.dPathPoints
            if len(dpath_points):
                # Check if we deviated from the path
                # TODO use desired vs actual curvature
                left_deviation = actuators.steer > 0 and dpath_points[0] < -0.20
                right_deviation = actuators.steer < 0 and dpath_points[0] > 0.20

                if left_deviation or right_deviation:
                    self.events.add(EventName.steerSaturated)

        # Ensure no NaNs/Infs
        for p in ACTUATOR_FIELDS:
            attr = getattr(actuators, p)
            if not isinstance(attr, Number):
                continue

            if not math.isfinite(attr):
                cloudlog.error(f"actuators.{p} not finite {actuators.to_dict()}")
                setattr(actuators, p, 0.0)

        return actuators, lac_log

    def update_button_timers(self, buttonEvents):
        # increment timer for buttons still pressed
        for k in self.button_timers:
            if self.button_timers[k] > 0:
                self.button_timers[k] += 1

        for b in buttonEvents:
            if b.type.raw in self.button_timers:
                self.button_timers[b.type.raw] = 1 if b.pressed else 0

    def calculate_steering_torque(self, lateral_acceleration, latAccelFactor, friction,
                                  steering_torque_prev, max_torque=300) -> float:
        """
        횡가속도 기반 조향 토크 계산 함수

        Args:
          lateral_acceleration: 차량 횡가속도 (m/s²)
          latAccelFactor: 횡가속도에 대한 조향 민감도
          friction: 조향 마찰 계수
          steering_torque_prev: 이전 프레임 조향 토크 (방향 판단용)
          max_torque: 최대 조향 토크 제한

        Returns:
          조향 토크 명령 (float)
        """

        # print("lateral_acceleration ==================== ", lateral_acceleration)
        # print("latAccelFactor ==================== ", latAccelFactor)
        # print("friction ==================== ", friction)
        # print("steering_torque_prev ==================== ", steering_torque_prev)
        # print("max_torque ==================== ", max_torque)

        # 횡가속도 비례 기본 토크
        desired_torque = latAccelFactor * lateral_acceleration
        # print("desired_torque ==================== ", desired_torque)

        # 이전 토크 방향 기준 마찰 보상 (+/-)
        sign_prev = 1 if steering_torque_prev >= 0 else -1
        friction_compensation = friction * sign_prev
        # print("friction_compensation ==================== ", friction_compensation)

        # 마찰 보상 적용
        steering_torque_cmd = desired_torque - friction_compensation
        # print("steering_torque_cmd 1 ==================== ", steering_torque_cmd)

        # 최대 토크 제한
        steering_torque_cmd = max(-max_torque, min(max_torque, steering_torque_cmd))

        # print("steering_torque_cmd 2 ==================== ", steering_torque_cmd)
        return steering_torque_cmd

    # ------------------------------
    # 엔진브레이크 드롭폭 계산 함수
    # ------------------------------
    def calc_engine_brake_drop(self, v_ego):
        """현재 속도별 권장 드롭 폭(kph)을 리턴"""
        if v_ego < 11:  # ~40 km/h
            return 7.0  # 평균값 (6~8kph)
        elif v_ego < 22:  # ~80 km/h
            return 10.0  # 평균값 (8~12kph)
        else:  # 80km/h 이상
            return 13.0  # 평균값 (12~15kph)

    def publish_logs(self, CS, start_time, actuators, lac_log):
        """Send actuators and hud commands to the car, send controlsstate and MPC logging"""

        CC = car.CarControl.new_message()
        CC.enabled = self.enabled
        CC.active = self.active
        CC.actuators = actuators

        orientation_value = self.sm['liveLocationKalman'].orientationNED.value
        if len(orientation_value) > 2:
            CC.roll = orientation_value[0]
            CC.pitch = orientation_value[1]

        CC.cruiseControl.cancel = self.CP.pcmCruise and not self.enabled and CS.cruiseState.enabled
        if self.joystick_mode and self.sm.rcv_frame['testJoystick'] > 0 and self.sm['testJoystick'].buttons[0]:
            CC.cruiseControl.cancel = True

        hudControl = CC.hudControl
        hudControl.setSpeed = float(self.v_cruise_kph * CV.KPH_TO_MS)
        hudControl.speedVisible = self.enabled
        hudControl.lanesVisible = self.enabled
        hudControl.leadVisible = self.sm['longitudinalPlan'].hasLead

        right_lane_visible = self.sm['lateralPlan'].rProb > 0.5
        left_lane_visible = self.sm['lateralPlan'].lProb > 0.5

        totalCameraOffset = self.sm['lateralPlan'].totalCameraOffset

        if self.sm.frame % 100 == 0:
            self.right_lane_visible = right_lane_visible
            self.left_lane_visible = left_lane_visible

        hudControl.rightLaneVisible = self.right_lane_visible
        hudControl.leftLaneVisible = self.left_lane_visible

        recent_blinker = (self.sm.frame - self.last_blinker_frame) * DT_CTRL < 5.0  # 5s blinker cooldown
        ldw_allowed = self.is_ldw_enabled and CS.vEgo > LDW_MIN_SPEED and not recent_blinker \
                      and not self.active and self.sm['liveCalibration'].calStatus == Calibration.CALIBRATED

        model_v2 = self.sm['modelV2']
        desire_prediction = model_v2.meta.desirePrediction
        if len(desire_prediction) and ldw_allowed:
            right_lane_visible = self.sm['lateralPlan'].rProb > 0.5
            left_lane_visible = self.sm['lateralPlan'].lProb > 0.5
            l_lane_change_prob = desire_prediction[Desire.laneChangeLeft - 1]
            r_lane_change_prob = desire_prediction[Desire.laneChangeRight - 1]

            lane_lines = model_v2.laneLines
            l_lane_close = left_lane_visible and (lane_lines[1].y[0] > -(1.08 + CAMERA_OFFSET))
            r_lane_close = right_lane_visible and (lane_lines[2].y[0] < (1.08 - CAMERA_OFFSET))

            hudControl.leftLaneDepart = bool(l_lane_change_prob > LANE_DEPARTURE_THRESHOLD and l_lane_close)
            hudControl.rightLaneDepart = bool(r_lane_change_prob > LANE_DEPARTURE_THRESHOLD and r_lane_close)

        if hudControl.rightLaneDepart or hudControl.leftLaneDepart:
            self.events.add(EventName.ldw)

        clear_event_types = set()
        if ET.WARNING not in self.current_alert_types:
            clear_event_types.add(ET.WARNING)
        if self.enabled:
            clear_event_types.add(ET.NO_ENTRY)

        alerts = self.events.create_alerts(self.current_alert_types,
                                           [self.CP, self.sm, self.is_metric, self.soft_disable_timer])
        self.AM.add_many(self.sm.frame, alerts)
        current_alert = self.AM.process_alerts(self.sm.frame, clear_event_types)
        if current_alert:
            hudControl.visualAlert = current_alert.visual_alert

        if not self.read_only and self.initialized:
            # send car controls over can
            self.last_actuators, can_sends = self.CI.apply(CC, self)
            self.pm.send('sendcan', can_list_to_can_capnp(can_sends, msgtype='sendcan', valid=CS.canValid))
            CC.actuatorsOutput = self.last_actuators
            self.steer_limited = abs(CC.actuators.steer - CC.actuatorsOutput.steer) > 1e-2

        force_decel = (self.sm['driverMonitoringState'].awarenessStatus < 0.) or \
                      (self.state == State.softDisabling)

        # Curvature & Steering angle
        params = self.sm['liveParameters']

        steer_angle_without_offset = math.radians(CS.steeringAngleDeg - params.angleOffsetDeg)
        curvature = -self.VM.calc_curvature(steer_angle_without_offset, CS.vEgo, params.roll)

        # NDA Add.. (PSK)
        road_limit_speed, left_dist, max_speed_log = self.cal_max_speed(self.sm.frame, CS.vEgo, self.sm, CS)

        # 조향 토크 계산 (PSK) =========================== #
        # liveLocationKalman 메시지에서 yaw rate와 roll 가져오기
        kalman = self.sm['liveLocationKalman']
        # yaw_rate = kalman.angularVelocityCalibrated.value[2]  # Z축 각속도 (rad/s)
        # roll = kalman.orientationNED.value[0]  # 롤 (rad)
        yaw_rate = kalman.angularVelocityCalibrated.value[2] if len(kalman.angularVelocityCalibrated.value) > 2 else 0.0
        roll = kalman.orientationNED.value[0] if len(kalman.orientationNED.value) > 0 else 0.0

        # 중력 가속도 상수
        GRAVITY = 9.81

        # 횡가속도 계산
        lateral_accel = CS.vEgo * yaw_rate - np.sin(roll) * GRAVITY

        # 조향 토크 계산
        torque_cmd = self.calculate_steering_torque(
            lateral_accel,
            self.torque_latAccelFactor,
            self.torque_friction,
            self.steering_torque_prev,
            self.max_steer_torque
        )
        # ============================================= #

        # controlsState
        dat = messaging.new_message('controlsState')
        dat.valid = CS.canValid
        controlsState = dat.controlsState
        if current_alert:
            controlsState.alertText1 = current_alert.alert_text_1
            controlsState.alertText2 = current_alert.alert_text_2
            controlsState.alertSize = current_alert.alert_size
            controlsState.alertStatus = current_alert.alert_status
            controlsState.alertBlinkingRate = current_alert.alert_rate
            controlsState.alertType = current_alert.alert_type
            controlsState.alertSound = current_alert.audible_alert

        controlsState.canMonoTimes = list(CS.canMonoTimes)
        controlsState.longitudinalPlanMonoTime = self.sm.logMonoTime['longitudinalPlan']
        controlsState.lateralPlanMonoTime = self.sm.logMonoTime['lateralPlan']
        controlsState.enabled = self.enabled
        controlsState.active = self.active
        controlsState.curvature = curvature
        controlsState.state = self.state
        controlsState.engageable = not self.events.any(ET.NO_ENTRY)
        controlsState.longControlState = self.LoC.long_control_state
        controlsState.vPid = float(self.LoC.v_pid)

        # Cruise SET
        # kph [applyMaxSpeed, cruiseMaxSpeed]
        controlsState.applyMaxSpeed = float(
            clip(self.v_cruise_kph, MIN_SET_SPEED_KPH, self.max_speed_clu * self.speed_conv_to_ms * CV.MS_TO_KPH))
        controlsState.cruiseMaxSpeed = self.v_cruise_kph

        """if bool(self.sm['dynamicFollowData'].engineBrake):
            v_ego_kph = CS.vEgo * CV.MS_TO_KPH  # v_ego는 보통 m/s 단위 → kph 변환
            drop_kph = self.calc_engine_brake_drop(v_ego_kph)
            self.engine_brake_speed = float(max(MIN_SET_SPEED_KPH, v_ego_kph - drop_kph))
            if controlsState.applyMaxSpeed >= self.engine_brake_speed:
                controlsState.applyMaxSpeed = self.engine_brake_speed
                self.engine_brake_active = True
            else:
                self.engine_brake_active = False"""

        """if bool(self.sm['dynamicFollowData'].engineBrake):
            if controlsState.applyMaxSpeed >= self.engine_brake_speed:
                # 콤마 페달 비활성화
                cs_send.carState.adaptiveCruise = True
            else:
                cs_send.carState.adaptiveCruise = False"""



        if controlsState.applyMaxSpeed == controlsState.cruiseMaxSpeed:
            controlsState.vCruise = float(controlsState.cruiseMaxSpeed)
        elif controlsState.applyMaxSpeed < controlsState.cruiseMaxSpeed:
            controlsState.vCruise = float(controlsState.applyMaxSpeed)

        controlsState.upAccelCmd = float(self.LoC.pid.p)
        controlsState.uiAccelCmd = float(self.LoC.pid.i)
        controlsState.ufAccelCmd = float(self.LoC.pid.f)
        controlsState.cumLagMs = -self.rk.remaining * 1000.
        controlsState.startMonoTime = int(start_time * 1e9)
        controlsState.forceDecel = bool(force_decel)
        controlsState.canErrorCounter = self.can_rcv_error_counter
        controlsState.angleSteers = steer_angle_without_offset * CV.RAD_TO_DEG

        # NDA
        controlsState.roadLimitSpeedActive = road_speed_limiter_get_active()
        controlsState.roadLimitSpeed = road_limit_speed
        controlsState.roadLimitSpeedLeftDist = left_dist

        controlsState.steerRatio = self.VM.sR
        controlsState.steerActuatorDelay = ntune_common_get('steerActuatorDelay')

        controlsState.sccGasFactor = ntune_scc_get('sccGasFactor')
        controlsState.sccBrakeFactor = ntune_scc_get('sccBrakeFactor')
        controlsState.sccCurvatureFactor = ntune_scc_get('sccCurvatureFactor')

        # Live Torque
        controlsState.torqueLiveValid = bool(self.sm['liveTorqueParameters'].liveValid)
        controlsState.latAccelFactor = float(self.sm['liveTorqueParameters'].latAccelFactorFiltered)
        controlsState.latAccelOffset = float(self.sm['liveTorqueParameters'].latAccelOffsetRaw)
        controlsState.friction = float(self.sm['liveTorqueParameters'].frictionCoefficientFiltered)
        controlsState.totalBucketPoints = float(self.sm['liveTorqueParameters'].totalBucketPoints)
        controlsState.torqueCmd = float(torque_cmd)
        controlsState.bucketPoints = self.sm['liveTorqueParameters'].bucketPoints

        # Dynamic TR
        # controlsState.cruiseGap = int(Params().get("cruiseGap", encoding="utf8"))
        controlsState.minTR = float(Params().get("minTR", encoding="utf8"))
        #print("minTR ========= : ", float(Params().get("minTR", encoding="utf8")))
        # controlsState.dynamicTRMode = int(self.sm['longitudinalPlan'].dynamicTRMode)
        controlsState.dynamicTRMode = Params().get("DynamicTRGap", encoding="utf8")
        controlsState.globalDfMod = float(Params().get("globalDfMod", encoding="utf8"))
        #print("globalDfMod ========= : ", float(Params().get("globalDfMod", encoding="utf8")))
        # self.sm['liveTorqueParameters']
        controlsState.dynamicTRValue = float(self.sm['dynamicFollowData'].mpcTR)
        # engine brake is active (20250819)
        controlsState.engineBrake = bool(self.sm['dynamicFollowData'].engineBrake)
        # drive accel, brake data collection
        controlsState.brakeBias = float(self.sm['dynamicFollowData'].brakeBias)
        controlsState.accelBias = float(self.sm['dynamicFollowData'].accelBias)
        # accel profile (20250830)
        controlsState.accelProfile = Params().get("AccelControl", encoding="utf8")
        #print("accelProfile ============= : ", Params().get("AccelControl", encoding="utf8"))


        # comma pedal degree (20250826)
        controlsState.commaPedalPercent = float(self.comma_pedal)
        #print(f"comma_pedal={self.comma_pedal:.2f}")

        # is highway check (20250909)
        controlsState.isHighway = bool(self.sm['roadLimitSpeed'].isHighway)

        #  accel force zero (20250914)
        controlsState.forceAccelZero = bool(self.sm['dynamicFollowData'].forceAccelZero)

        controlsState.engineBrakeLevel = int(Params().get("EngineBrakeLevel", encoding="utf8"))

        controlsState.totalCameraOffset = totalCameraOffset

        lat_tuning = self.CP.lateralTuning.which()
        if self.joystick_mode:
            controlsState.lateralControlState.debugState = lac_log
        elif self.CP.steerControlType == car.CarParams.SteerControlType.angle:
            controlsState.lateralControlState.angleState = lac_log
        elif lat_tuning == 'pid':
            controlsState.lateralControlState.pidState = lac_log
        elif lat_tuning == 'lqr':
            controlsState.lateralControlState.lqrState = lac_log
        elif lat_tuning == 'indi':
            controlsState.lateralControlState.indiState = lac_log
        elif lat_tuning == 'torque':
            controlsState.lateralControlState.torqueState = lac_log

        self.pm.send('controlsState', dat)

        # live Torque
        # print("m['liveTorqueParameters'].liveValid ====== ",float(self.sm['liveTorqueParameters'].liveValid))
        # print("m['liveTorqueParameters'].latAccelFactorRaw ====== ",float(self.sm['liveTorqueParameters'].latAccelFactorRaw))
        # print("m['liveTorqueParameters'].latAccelOffsetRaw ====== ",float(self.sm['liveTorqueParameters'].latAccelOffsetRaw))
        # print("m['liveTorqueParameters'].frictionCoefficientRaw ====== ",float(self.sm['liveTorqueParameters'].frictionCoefficientRaw))
        # print("m['liveTorqueParameters'].latAccelFactorFiltered ====== ",float(self.sm['liveTorqueParameters'].latAccelFactorFiltered))
        # print("m['liveTorqueParameters'].latAccelOffsetFiltered ====== ",float(self.sm['liveTorqueParameters'].latAccelOffsetFiltered))
        # print("m['liveTorqueParameters'].frictionCoefficientFiltered ====== ",float(self.sm['liveTorqueParameters'].frictionCoefficientFiltered))
        # print("m['liveTorqueParameters'].totalBucketPoints ====== ",float(self.sm['liveTorqueParameters'].totalBucketPoints))

        # carState
        car_events = self.events.to_msg()
        cs_send = messaging.new_message('carState')
        cs_send.valid = CS.canValid
        cs_send.carState = CS
        cs_send.carState.events = car_events

        """if bool(self.sm['dynamicFollowData'].engineBrake):
            cs_send.carState.adaptiveCruise = False
            cs_send.carState.gas = 0.0
        else:
            cs_send.carState.adaptiveCruise = True"""


        self.pm.send('carState', cs_send)

        # carEvents - logged every second or on change
        if (self.sm.frame % int(1. / DT_CTRL) == 0) or (self.events.names != self.events_prev):
            ce_send = messaging.new_message('carEvents', len(self.events))
            ce_send.carEvents = car_events
            self.pm.send('carEvents', ce_send)
        self.events_prev = self.events.names.copy()

        # carParams - logged every 50 seconds (> 1 per segment)
        if (self.sm.frame % int(50. / DT_CTRL) == 0):
            cp_send = messaging.new_message('carParams')
            cp_send.carParams = self.CP
            self.pm.send('carParams', cp_send)

        # carControl
        cc_send = messaging.new_message('carControl')
        cc_send.valid = CS.canValid
        cc_send.carControl = CC
        self.pm.send('carControl', cc_send)

        # copy CarControl to pass to CarInterface on the next iteration
        self.CC = CC

    def step(self):
        start_time = sec_since_boot()
        self.prof.checkpoint("Ratekeeper", ignore=True)

        # Sample data from sockets and get a carState
        CS = self.data_sample()
        self.prof.checkpoint("Sample")

        self.update_events(CS)

        if not self.read_only and self.initialized:
            # Update control state
            self.state_transition(CS)
            self.prof.checkpoint("State transition")

        # Compute actuators (runs PID loops and lateral MPC)
        actuators, lac_log = self.state_control(CS)

        self.prof.checkpoint("State Control")

        # Publish data
        self.publish_logs(CS, start_time, actuators, lac_log)
        self.prof.checkpoint("Sent")

        self.update_button_timers(CS.buttonEvents)

    def controlsd_thread(self):
        while True:
            self.step()
            self.rk.monitor_time()
            self.prof.display()


def main(sm=None, pm=None, logcan=None):
    controls = Controls(sm, pm, logcan)
    controls.controlsd_thread()


if __name__ == "__main__":
    main()