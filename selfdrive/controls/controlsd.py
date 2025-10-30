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

import datetime
from datetime import timezone, timedelta

KST = timezone(timedelta(hours=9))

try:
  from .camera_lead_tracker import CameraLeadTracker   # package-relative
except ImportError:
  from selfdrive.controls.camera_lead_tracker import CameraLeadTracker  # fallback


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

# 언덕 에서 가속 상승 비율 (20%)
EBUpAutoBoostGain = 1.20
EBUpAutoPosCap = 1.20

class Controls:

    def kph_to_clu(self, kph):
        speed_conv_to_clu = CV.MS_TO_KPH if self.is_metric else CV.MS_TO_MPH
        return int(kph * CV.KPH_TO_MS * speed_conv_to_clu)

    # --- RoadStatus 읽기: normal/uphill/downhill/lowspeed ---
    def _read_road_status_hint(self) -> str:
        try:
            P = Params()
            s = (P.get("RoadStatus", encoding="utf8") or "normal").strip().lower()
        except Exception:
            s = "normal"
        mapping = {"일반도로": "normal", "오르막": "uphill", "내리막": "downhill", "저속": "lowspeed"}
        return mapping.get(s, s if s in ("normal", "uphill", "downhill", "lowspeed") else "normal")

    # --- 저속 힌트 시 크루즈 세트 속도 강제(기본 20 km/h, Param로 덮어쓰기 가능) ---
    def _maybe_set_lowspeed_cruise(self, is_highway: bool):
        try:
            desired = float(Params().get("LowSpeedCruiseSetKph", encoding="utf8") or 20.0)
        except Exception:
            desired = 20.0
        desired = float(clip(desired, MIN_SET_SPEED_KPH, MAX_SET_SPEED_KPH))
        road_status = self._read_road_status_hint()
        cond = (road_status == "lowspeed") and (not is_highway)
        # 진입 시 1회만 강제 세트(사용자 버튼 입력을 계속 덮어쓰지 않도록 래치)
        if cond:
            if not getattr(self, "_lowspeed_cruise_latched", False) or abs(self.v_cruise_kph - desired) > 0.4:
                self.v_cruise_kph = desired
                self._lowspeed_cruise_latched = True
        else:
            self._lowspeed_cruise_latched = False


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

        # Camera-only fast-GO tracker (uses modelV2.leads only)
        self.cam_lead = CameraLeadTracker(
            prob_min=0.20,       # raise to 0.25~0.35 in bad visibility
            vrel_th=0.004,       # m/s threshold for positive relative speed
            drel_rise_th=0.05,   # m growth within short window
            present_ttl_s=0.35,  # tolerate short flickers
            vkph_go_max=15.0     # only at standstill/very low speed
        )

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
        self.comma_pedal_target = 0.0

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

        # -------- Corner boost 상태 추적 -------- (2025-10-29)
        # 고속 코너에서 더 깊은 핸들(조향 토크) 허용을 위한 힌트.
        #  - _corner_last_sign: 직전 프레임에서의 곡률 부호(우회전/-좌회전)
        #  - _corner_same_dir_time: 같은 방향으로 계속 굽어온 누적 시간[s]
        # 이걸로 "안정적으로 한쪽으로 돈다" 를 감지해서 LaC에 boost 힌트를 내려준다.
        self._corner_last_sign = 0.0
        self._corner_same_dir_time = 0.0

        # 저속 프리로드용 상태
        #  - 저속 코너(교차로 우/좌회전 등)에서 "초입 굼뜸"만 줄여주는 모드
        #  - 핸들을 깊게/세게까지는 안 열고, 시작 반응만 살짝 밀어준다.
        #  - high-speed 부스트(lvl1/lvl2)와는 독립적으로 관리
        self._lowspd_same_dir_time = 0.0
        self._lowspd_last_sign = 0.0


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
        self.commaPedalStatus = "Default"

        self.roadStatus = ""
        self.stallDemandOpenroad = False

        # -------- Stall 원인 카운터/요약 로거 --------
        # 누적 카운터(프로세스 생존 동안 누적; 요약 JSON은 주기적으로 저장)
        self._cause_counts = defaultdict(int)
        self._cause_last_flush_s = 0.0
        self._cause_day_dir = None
        self._cause_dirty = False

    # ============ 원인 카운터/요약 로거 유틸 ============ #
    def _cause_logger_daydir(self):
        import os, datetime
        try:
            if self._cause_day_dir is None:
                day = datetime.datetime.now().strftime("%Y-%m-%d")
                base = "/data/openpilot/eb_logs"
                path = os.path.join(base, day)
                os.makedirs(path, exist_ok=True)
                self._cause_day_dir = path
        except Exception:
            self._cause_day_dir = None
        return self._cause_day_dir

    def _cause_write_jsonl(self, fname: str, row: dict):
        import json, os
        d = self._cause_logger_daydir()
        if not d: return
        try:
            with open(os.path.join(d, fname), "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception:
            pass

    def _cause_write_summary(self):
        import json, os, time, datetime
        d = self._cause_logger_daydir()
        if not d: return
        now = time.time()
        if (now - self._cause_last_flush_s) < 5.0 and not self._cause_dirty:
            return
        payload = {
            "ts_epoch": now,
            "ts_event": datetime.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
            "counts": dict(self._cause_counts),
        }
        try:
            with open(os.path.join(d, "stall_summary.json"), "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            self._cause_last_flush_s = now
            self._cause_dirty = False
        except Exception:
            pass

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

    def _tag_stall_causes(self, **kw) -> dict:
        """
        near-zero 가속(stall) 순간의 원인 후보에 대해 간단한 휴리스틱 태깅을 수행.
        호출부에서 모두 named-args로 넘기므로 **kw 로 받고, 누락 시 안전 기본값 사용.
        """

        def _f(name, default=0.0):
            v = kw.get(name, default)
            try:
                return float(v)
            except Exception:
                return float(default)

        def _b(name, default=False):
            v = kw.get(name, default)
            try:
                return bool(v)
            except Exception:
                return bool(default)

        # ---- inputs (필요한 값만 안전 추출) ----
        is_highway = _b("is_highway", False)
        city_launch_window = _b("city_launch_window", False)
        brake_now = _b("brake_now", False)
        engine_brake_on = _b("engine_brake_on", False)
        lead_sticky = _b("lead_sticky", False)
        under_asst_on = _b("under_asst_on", False)

        zero_hold_plus = _f("zero_hold_plus", 0.18)
        eb_release_t = _f("eb_release_t", -1.0)
        now_s = _f("now_s", 0.0)

        after_gain = _f("after_gain", 0.0)
        tr_ctrl_bias = _f("tr_ctrl_bias", 0.0)
        after_bias = _f("after_bias", 0.0)
        scaled_accel = _f("scaled_accel", 0.0)
        accel_slewed = _f("accel_slewed", 0.0)
        accel_capped = _f("accel_capped", 0.0)

        a_max = _f("a_max", 1.6)
        a_pos_max = _f("a_pos_max", a_max)
        a_neg_max = _f("a_neg_max", a_max)
        COAST_ONLY_MAX = _f("COAST_ONLY_MAX", 0.60)

        jerk_floor = _f("jerk_floor", 1.0)
        jerk_max = _f("jerk_max", 1.5)
        soft_gain_pre = _f("soft_gain_pre", 1.0)

        EB_RESUME_FLOOR = _f("EB_RESUME_FLOOR", 0.18)
        launch_floor = _f("launch_floor", 0.28)

        desired_tr = _f("desired_tr", 1.2)      # 앞차 멈춘 TR 값
        tr_s = kw.get("tr_s", None)
        try:
            tr_s = float(tr_s) if tr_s is not None else None
        except Exception:
            tr_s = None
        tr_error = kw.get("tr_error", None)
        try:
            tr_error = float(tr_error) if tr_error is not None else None
        except Exception:
            tr_error = None

        boost_pct = _f("boost_pct", 0.0)
        eb_level = int(kw.get("eb_level", 2))

        # ---- heuristics ----
        eps = 1e-6

        # 브레이크가 켜져 있으면 stall 원인 분석은 의미 낮음(우선 표기만)
        brake_gate = bool(brake_now)

        # 제로홀드 게이트(브레이크 해제 직후 + 소폭 가속 뚜껑)
        zero_hold_window = (eb_release_t >= 0.0) and ((now_s - eb_release_t) <= 0.35)
        zero_hold_gate = (zero_hold_window and (after_bias > 0.0) and (accel_capped <= zero_hold_plus + eps))

        # TR 바이어스가 실질적으로 +가속을 깎았는지
        tr_bias_limit = (tr_ctrl_bias > 0.02) and (after_gain - after_bias > 0.01)

        # 양가속 상한(a_pos_max) 또는 coast-only 상한에 걸렸는지
        a_pos_cap = (accel_capped >= a_pos_max - 1e-3) or (
                    a_pos_max <= COAST_ONLY_MAX + 1e-3 and accel_capped >= COAST_ONLY_MAX - 1e-3)

        # jerk slew에 걸렸는지(요청 대비 slewed 차이가 의미 있게 남아 있음)
        jerk_cap = (abs(accel_slewed - scaled_accel) > 0.02)

        # EB soft 감쇠 영향(soft_gain_pre<1)으로 체감 저하
        eb_soft = (soft_gain_pre < 0.999)

        # EB-Resume/Launch 바닥 히트
        eb_resume_floor_hit = (is_highway and (-0.01 < scaled_accel < EB_RESUME_FLOOR + 1e-6))
        launch_floor_hit = (city_launch_window and (scaled_accel <= launch_floor + 1e-6))

        # 언더스피드 게이트
        under_asst_gate = bool(under_asst_on)

        # 리드 영향(너무 타이트한 TR 요구 or 리드가 있어 TR bias 발생)
        lead_pressure = bool(lead_sticky and ((tr_error is not None and tr_error > 0.05) or tr_ctrl_bias > 0.02))

        # 지배적 원인(dominant) 간단 선정(우선순위)
        dominant = None
        if brake_gate:
            dominant = "brake_active"
        elif zero_hold_gate:
            dominant = "zero_hold_gate"
        elif a_pos_cap:
            dominant = "a_pos_cap"
        elif jerk_cap:
            dominant = "jerk_cap"
        elif tr_bias_limit:
            dominant = "tr_bias_limit"
        elif eb_resume_floor_hit:
            dominant = "eb_resume_floor"
        elif launch_floor_hit:
            dominant = "launch_floor"
        elif under_asst_gate:
            dominant = "under_speed_assist"
        elif eb_soft:
            dominant = "eb_soft"
        elif lead_pressure:
            dominant = "lead_pressure"
        else:
            dominant = "unknown"

        return {
            "brake_active": bool(brake_gate),
            "zero_hold_gate": bool(zero_hold_gate),
            "tr_bias_limit": bool(tr_bias_limit),
            "a_pos_cap": bool(a_pos_cap),
            "jerk_cap": bool(jerk_cap),
            "eb_soft": bool(eb_soft),
            "eb_resume_floor": bool(eb_resume_floor_hit),
            "launch_floor": bool(launch_floor_hit),
            "under_speed_gate": bool(under_asst_gate),
            "lead_pressure": bool(lead_pressure),
            "dominant": str(dominant),
            # 참고용 수치(디버그)
            "_dbg": {
                "after_gain": after_gain, "tr_bias": tr_ctrl_bias, "after_bias": after_bias,
                "scaled": scaled_accel, "slewed": accel_slewed, "capped": accel_capped,
                "a_pos_max": a_pos_max, "jerk_floor": jerk_floor, "jerk_max": jerk_max,
                "soft_gain_pre": soft_gain_pre, "zero_hold_plus": zero_hold_plus,
                "EB_RESUME_FLOOR": EB_RESUME_FLOOR, "launch_floor": launch_floor,
                "tr_error": tr_error if tr_error is not None else None,
                "boost_pct": boost_pct, "eb_level": eb_level
            }
        }
    # ======================== EB 함수 시작 ================================== #
    def apply_engine_brake_level(self, actuators, is_highway: bool, v_kph: float, dt: float = 0.02):
        """
        v3+: SNG 즉시반응 + UI 하트비트 + >100% 표시 + GO 민감도/부스트 체감 보강 + 브레이크등 그레이스(확장)

        - SNG(GO) 즉시 오버라이드: 앞차 출발 감지 시 EB 강제 해제 + 바닥가속(≤0.9s)
        - Gap-Coast: 간격 여유 시 EB 성향(코스팅) 유지
        - Under-speed: v_target 미약/없어도 저속 vRel>0.05면 허용
        - UI 하트비트: Params에 0.30s 주기로 상태 재기록 (UI 정지 방지)
        - UI 스케일 분리: CommaPedalTargetRaw(0.00~1.25), CommaPedalTargetPct(0~150) 동시 제공
        - 부스트: 초기 프레임/저가속에서도 양(+)가속 성분에 항상 적용, GO/SNG에서 pos-cap 완화
        - CHANGED:
          * 브레이크 페달/브레이크등 분리 판정
          * GO 직후 제동등 지연 무시 그레이스(최대 0.9s)
          * FIX: '의도(부스트/플래너/언더어시스트/GO)' 기반 그레이스를 브레이크등 클램프에도 공통 적용
          * REMOVED: EB_GO_RELEASE_GRACE(가속 그레이스 타이머) 전면 제거
        - 평지 언더스피드나 “오르막 확정 전” 상태도 주기적으로(0.30s) 기록
           (/data/openpilot/eb_logs/<YYYY-MM-DD>/under_asst_pretrigger.jsonl)
        - 비전 기반 즉시 GO + EB/Sticky 차단 + 바닥가속 0.45로, 앞차가 움직이면 즉시 출발하도록 설계 (2025-10-22)
        - NEW: RoadStatus 통합(수동 힌트) — normal/uphill/downhill/lowspeed
        """

        import os, json, datetime, math

        # --- Conversions (openpilot Conversions 사용, 실패시 폴백) ---
        try:
            from common.conversions import Conversions as CV
            RAD_TO_DEG = CV.RAD_TO_DEG
            MS_TO_KPH = CV.MS_TO_KPH
        except Exception:
            RAD_TO_DEG = 180.0 / math.pi
            MS_TO_KPH = 3.6

        # ---------- 로깅 토글 ----------
        LOG_UNDER_ASST = True
        LOG_ACCEL_ZERO = True
        LOG_LEAD_GO = True

        # [PATCH] 새 튜닝 상수들 (완화/킥)
        ZERO_HOLD_S = 0.20
        MIN_POS_AFTER_RELEASE = 0.22

        # ================= [초반 가속 설정] ============================= #
        GO_LAUNCH_MIN_ACCEL = 1.10     # 수정: 즉발 가속 강화, 앞차 출발할 때 첫 박자 반응이 너무 약해
        GO_JERK_FLOOR = 2.60           # 초반 “끌어올리는 속도(반응속도)” 강화
        # === Lead-departure conditional boost ===
        GO_LEAD_EXTRA_BOOST = 0.30     # 리드가 움직일 땐 확실하게 같이 쏴줘, 리드 출발 확인 시 +30%
        GO_LEAD_BOOST_MAX_S = 3.00     # 출발 후 3s만, 그 추가 가속을 얼마나 오래 유지하냐
        # ============================================================== #

        STALL_POS_THRESH, STALL_NEG_THRESH = 0.03, -0.02

        STALL_A_POS_HARD_MAX = 1.90
        UI_COMMA_PDEDAL_MAX = 1.30

        # ===== Camera fast GO (SNG) thresholds =====
        CAM_GO_PROB_MIN = 0.18  # 0.28 → 0.18 (정지에서 리드가 약한 환경 배려)
        CAM_GO_VREL_TH = 0.003  # 0.004 → 0.003
        CAM_GO_DREL_RISE = 0.03  # 0.05 → 0.03 (0.25s 윈도에서 3cm만 늘어나도 GO)
        CAM_GO_WINDOW_MAX_S = 3.0  # GO 유지 최대 시간
        CAM_GO_VKPH_MAX = 15.0    # 12 → 15 (초저속 구간 넓혀주기)

        # ==================== [STALL RECOVERY PARAMS] ====================
        # Speed bands for the stall recovery "kick"
        STALL_KICK_MIN_SPEED = 10.0   # kph, below this considered low-speed
        # BUGFIX (2025-10-26):
        # 기존에는 STALL_KICK_MAX_SPEED = 70.0 으로 제한되어 있어서
        # 80~100km/h 주행 중에도 accel_capped가 거의 0.0 근처에 묶이면
        # stall kicker가 아예 작동하지 않았다.
        # 그 결과 콤마페달 목표치가 0% 근처로 떨어지고 차가 "안 나가는" 느낌이 발생.
        # 고속에서도 최소 양()가속 바닥을 허용하도록 상한을 올린다.
        STALL_KICK_MAX_SPEED = 110.0  # kph, allow stall-kick on highway too

        # Low-speed tuning (more assertive to avoid hesitation)
        STALL_KICK_DEBOUNCE_LOW = 0.60  # s of continuous stall before arming kick
        STALL_KICK_WINDOW_LOW = 0.80  # s duration to keep the kick floor
        STALL_KICK_MIN_ACCEL_LOW = 0.22  # m/s^2 minimum positive accel during kick
        STALL_KICK_JERK_FLOOR_LOW = 1.20  # m/s^3 minimum jerk during kick

        # Mid-speed tuning (gentler)
        STALL_KICK_DEBOUNCE_MID = 0.80
        STALL_KICK_WINDOW_MID = 0.60
        STALL_KICK_MIN_ACCEL_MID = 0.18
        STALL_KICK_JERK_FLOOR_MID = 1.00

        # 플래너 푸시 임계값(플래너 의도를 "가속화하고 싶어함"으로 처리)
        PLANNER_PUSH_TH = 0.05  # m/s^2
        # ================================================================

        if not hasattr(self, "_cam_drel_hist"):
            self._cam_drel_hist = []  # (t, d_rel) 최근 0.25s 보관

        def _camera_fast_go(now_s, v_kph, brake_pedal):  # <<< 추가 (내부 헬퍼로)
            """정차/초저속에서 카메라 리드만으로 즉시 GO를 여는 경로"""
            try:
                m2 = self.sm.get('modelV2', None)
                if m2 is None or len(m2.leads) == 0:
                    return False
                # 가장 prob 높은 리드를 사용
                L0 = max(m2.leads, key=lambda L: float(getattr(L, 'prob', 0.0) or 0.0))
                prob = float(getattr(L0, 'prob', 0.0) or 0.0)
                if prob < CAM_GO_PROB_MIN:
                    return False

                d_rel = float(getattr(L0, 'x', 0.0))  # 거리(+가 늘면 앞차가 멀어짐=출발)
                v_rel = float(getattr(L0, 'v', 0.0))  # 상대속도(+면 앞차가 멀어짐)

                # 최근 0.25s 창으로 d_rel 상승량 측정
                self._cam_drel_hist.append((now_s, d_rel))
                self._cam_drel_hist = [(t, x) for (t, x) in self._cam_drel_hist if (now_s - t) <= 0.25]
                drel_rise = 0.0
                if len(self._cam_drel_hist) >= 2:
                    drel_rise = self._cam_drel_hist[-1][1] - self._cam_drel_hist[0][1]

                # 정차/초저속 + 페달 미밟음 + (작은 v_rel 양수 or d_rel 상승) → 즉시 GO
                if (v_kph <= CAM_GO_VKPH_MAX) and (not brake_pedal) and (
                        (v_rel > CAM_GO_VREL_TH) or (drel_rise > CAM_GO_DREL_RISE)):
                    return True
            except Exception:
                pass
            return False

        # ---------- 유틸 ----------
        def _today_dir_name():
            return datetime.datetime.now().strftime("%Y-%m-%d")

        def _ensure_day_dir(base="/data/openpilot/eb_logs"):
            try:
                day = os.path.join(base, _today_dir_name())
                os.makedirs(day, exist_ok=True)
                return day
            except Exception:
                return None

        def _write_jsonl(dirpath, fname, data):
            if not dirpath: return
            try:
                with open(os.path.join(dirpath, fname), "a", encoding="utf-8") as f:
                    f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
            except Exception:
                pass

        # ---------- 내부 상태 ----------
        for name, default in (
                ("_log_enable_under_asst", True),
                ("_log_enable_accel_zero", True),
                ("_log_enable_lead_go", True),
        ):
            if not hasattr(self, name): setattr(self, name, default)

        for name, default in (
                ("_eb_last_state", False), ("_eb_release_t", -1.0),
                ("_accel_prev", float(getattr(actuators, "accel", 0.0))),
                ("_launch_active", False), ("_launch_t0", -1.0),
                ("_hw_eb_resume_active", False), ("_hw_eb_resume_t0", -1.0), ("_eb_state_prev", False),
                ("_under_asst_on", False), ("_under_asst_t0", -1.0), ("_auto_boost_scale", 1.0),
                ("_under_log_dir", None), ("_under_log_last_t", -1.0), ("_under_session_t0", -1.0),
                ("_under_auto_peak", 1.0), ("_under_last_end_t", -10.0),
                ("_leadgo_active", False), ("_leadgo_t0", -1.0), ("_leadgo_dir", None),
                ("_lead_stop_t0", -1.0), ("_lead_stop_confirm", False),
                ("_go_after_lead_active", False), ("_go_after_lead_t0", -1.0),
                ("_lead_drel_prev", None), ("_go_drel_hist", []),
                ("_lead_go_t0", -1.0), ("_my_depart_t0", -1.0),
                ("_leadgo_sample_last_t", -1.0), ("_leadgo_samples", 0),
                ("_leadgo_peak_scaled", 0.0), ("_leadgo_peak_capped", 0.0),
                ("_leadgo_peak_auto", 1.0),
                ("_go_detect_t0", -1.0),
                ("_go_active_t0", -1.0),
                ("_last_comma_pedal_status", None),
                ("_last_comma_pedal_target", None),
                ("_ui_params_last_put_t", -1.0),
                ("_eb_eco_hold_t0", -1.0),
                ("_intent_go_t0", -1.0),
                ("_stall_kick_t0", -1.0), ("_stall_kicked_t0", -1.0),
                ("_stall_kick_active", False), ("_stall_kick_floor_eff", 0.0),
                # ★ 추가: lead-go 로깅 안정화용 상태
                ("_go_trigger_prev", False),
                ("_lead_go_logged", False),

                # ★ PATCH [EB LATCH STATE INIT]:
                # EB 래치(= 강제로 accel을 0 근처에 묶어두는 안전 클램프)가
                # 이전 프레임에서 살아있을 수 있으므로, 상태를 항상 갖고 있도록 초기화.
                ("_force_accel_zero_latched", False),  # 래치 활성 여부
                ("_fz_latch_frames", 0),  # 래치를 몇 프레임 더 유지할지
                ("_eb_min_release_t", 0.0),  # 최소 홀드 끝나는 시각(초). 이 전엔 절대 양(+)가속 허용 X

        ):
            if not hasattr(self, name): setattr(self, name, default)

        def _to_float(x, d=0.0):
            try:
                return float(x)
            except:
                return float(d)

        # ---------- EB 상태 ----------
        # 리드가 없을 땐 EB 성향이 절대 적용되지 않음
        try:
            engine_brake_on = bool(self.sm['dynamicFollowData'].engineBrake)
        except Exception:
            engine_brake_on = False

        # ★ 이중 가드: lead 없으면 EB 무효화 (잔류/스테일 신호 차단)
        try:
            lp = self.sm.get('longitudinalPlan', None)
            has_lead = bool(getattr(lp, 'hasLead', False)) if lp is not None else None
            if has_lead is False:
                engine_brake_on = False
        except Exception:
            pass

        # ---------- 파라미터 ----------
        try:
            from common.params import Params
            P = Params()
            eb_level = int(P.get("EngineBrakeLevel", encoding="utf8"))
        except:
            P = None
            eb_level = 2
        eb_level = max(0, min(3, eb_level))

        def _get_float_param(name, default):
            try:
                v = P.get(name, encoding="utf8")  # type: ignore
                return float(v) if v not in (None, "") else default
            except:
                return default

        def _get_bool_param(name, default):
            try:
                v = P.get(name, encoding="utf8")  # type: ignore
                if v in (None, ""): return default
                s = str(v).strip().lower()
                if s in ("1", "true", "t", "y", "yes", "on"):  return True
                if s in ("0", "false", "f", "n", "no", "off"): return False
                return default
            except:
                return default

        # 사용자 부스트
        try:
            boost_pct = _get_float_param("AccelBoost", None)
            if boost_pct is None: boost_pct = _get_float_param("accelBoost", 0.0)
        except:
            boost_pct = 0.0
        boost_pct = max(-20.0, min(20.0, float(boost_pct)))
        u = boost_pct / 20.0

        # Sticky/튜닝
        # ECO_STICKY_ON = _get_bool_param("EBSmartHold", True) if P else True
        # ECO_STICKY_HOLD_CITY = _get_float_param("EBSmartHoldS_City", 2.0) if P else 2.0
        # ECO_STICKY_HOLD_HWY = _get_float_param("EBSmartHoldS_Hwy", 1.2) if P else 1.2

        # EB가 꺼진 뒤에도 일정 시간 코스팅 성향을 유지하는 ‘스마트 홀드(Sticky EB)’
        ECO_STICKY_ON = _get_bool_param("EBSmartHold", False) if P else False  # 기본 OFF 권장
        ECO_STICKY_HOLD_CITY = _get_float_param("EBSmartHoldS_City", 0.8) if P else 0.8
        ECO_STICKY_HOLD_HWY = _get_float_param("EBSmartHoldS_Hwy", 0.5) if P else 0.5

        ECO_GO_RAWACC_TH = _get_float_param("EBGoRawAccTh", 0.05) if P else 0.05
        ECO_GO_SPEEDERR_KPH = _get_float_param("EBGoSpeedErrKph", 2.5) if P else 2.5
        ECO_COAST_ONLY_MAX = _get_float_param("EBCoastOnlyMax", 0.75) if P else 0.75
        ECO_POS_SCALE_EXTRA = _get_float_param("EBPosCapExtra", 0.95) if P else 0.95

        # 언더어시스트 자동 부스트/캡 (빠진 상수 보강)
        EBUpAutoBoostGain = _get_float_param("EBUpAutoBoostGain", 1.10)
        EBUpAutoPosCap = _get_float_param("EBUpAutoPosCap", 1.25)

        # RoadStatus 통합: normal/uphill/downhill/lowspeed
        def _read_road_status():
            try:
                if hasattr(self, "_road_status") and callable(self._road_status):
                    s = self._road_status()
                else:
                    try:
                        s = (P.get("RoadStatus", encoding="utf8") if P else "") or "normal"
                    except Exception:
                        s = "normal"
                s = str(s).strip().lower()
                mapping = {"일반도로": "normal", "오르막": "uphill", "내리막": "downhill", "저속": "lowspeed"}
                return mapping.get(s, s if s in ("normal", "uphill", "downhill", "lowspeed") else "normal")
            except Exception:
                return "normal"

        # 토글 반영
        self._log_enable_under_asst = LOG_UNDER_ASST
        self._log_enable_accel_zero = LOG_ACCEL_ZERO
        self._log_enable_lead_go = LOG_LEAD_GO

        accel_gain_coef = 1 + 0.12 * u
        jerk_floor_add = (0.20 * max(u, 0)) - (0.08 * max(-u, 0))
        launch_floor = max(0.24, min(0.40, 0.32 + 0.06 * u))
        pos_cap_gain = 1 + (0.06 * max(u, 0)) - (0.04 * max(-u, 0))
        zero_hold_plus = max(0.12, min(0.28, 0.18 + 0.07 * max(u, 0) - 0.08 * max(-u, 0)))

        # ---------- 속도/시간 ----------
        v_kph = _to_float(v_kph, 0.0)
        v_mps = v_kph / 3.6

        def _get_target_speed_kph():
            # 1) 내부/컨트롤스테이트에 있는 크루즈 설정값 우선 사용
            for name in ("v_cruise_kph", "vCruise_kph", "set_speed_kph", "cruise_set_speed_kph"):
                if hasattr(self, name):
                    try:
                        v = float(getattr(self, name))
                        if 0.0 <= v < 200.0:
                            return v
                    except Exception:
                        pass

            try:
                cs = self.sm.get('controlsState', None)
                if cs is not None:
                    for key in ('vCruiseKph', 'v_cruise_kph', 'vCruise', 'v_cruise'):
                        v = None
                        if hasattr(cs, key):
                            v = getattr(cs, key)
                        elif isinstance(cs, dict):
                            v = cs.get(key)
                        if v is not None:
                            v = float(v)
                            if 0.0 <= v < 200.0:
                                return v
            except Exception:
                pass

            # 2) 폴백: 롱플랜의 근미래 속도 예측 사용 (m/s → kph)
            try:
                lp = self.sm.get('longitudinalPlan', None)
                if lp is not None:
                    speeds = None
                    if hasattr(lp, 'speeds'):
                        speeds = lp.speeds
                    elif isinstance(lp, dict):
                        speeds = lp.get('speeds')

                    if speeds:
                        # 앞 1~3개 중 유효값만 골라 보수적으로 최소값 사용
                        head = speeds[:3] if len(speeds) >= 3 else speeds
                        cand_ms = [float(s) for s in head if s is not None and float(s) >= 0.0]
                        if cand_ms:
                            v_ms = min(cand_ms)
                            v_kph = v_ms * MS_TO_KPH
                            if 0.0 <= v_kph < 200.0:
                                return v_kph
            except Exception:
                pass

            # 3) 끝까지 못 구하면 None
            return None

        v_target_kph = _get_target_speed_kph()
        speed_err = (v_target_kph - v_kph) if (v_target_kph is not None) else None
        if not hasattr(self, "_v_target_cached"): self._v_target_cached = None
        if v_target_kph is not None:
            self._v_target_cached = float(v_target_kph)
        elif self._v_target_cached is not None:
            v_target_kph = self._v_target_cached
            speed_err = (v_target_kph - v_kph)

        raw_accel_in = _to_float(getattr(actuators, "accel", 0.0), 0.0)

        try:
            from common.realtime import sec_since_boot
            now_s = _to_float(sec_since_boot(), 0.0)
        except:
            import time as _time
            now_s = _to_float(_time.monotonic(), 0.0)

        # ---- guard defaults used later in logging ----
        intent_go_flag = False

        # ---------- 브레이크(분리 판정) ----------
        def _brake_pedal_now():
            try:
                cs = getattr(self, "car_state", None)
                if cs is not None:
                    for k in ("brakePressedRaw", "brakePressed"):
                        if hasattr(cs, k) and getattr(cs, k): return True
            except:
                pass
            try:
                cs2 = self.sm.get('carState', None)
                if cs2 is not None:
                    v = getattr(cs2, "brakePressed", None) if hasattr(cs2, "brakePressed") else \
                        (cs2.get("brakePressed", None) if isinstance(cs2, dict) else None)
                    if v: return True
            except:
                pass
            return False

        def _brake_light_now():
            try:
                cs = getattr(self, "car_state", None)
                if cs is not None and hasattr(cs, "brakeLights") and getattr(cs, "brakeLights"):
                    return True
            except:
                pass
            try:
                cs2 = self.sm.get('carState', None)
                if cs2 is not None:
                    v = getattr(cs2, "brakeLights", None) if hasattr(cs2, "brakeLights") else \
                        (cs2.get("brakeLights", None) if isinstance(cs2, dict) else None)
                    return bool(v)
            except:
                pass
            return False

        brake_pedal = _brake_pedal_now()
        brake_light = _brake_light_now()

        # --- DRIVER BRAKE (pedal OR light)
        driver_brake = brake_pedal

        # 브레이크 입력이 들어오면 어떤 출발/런치 윈도우도 즉시 종료
        if driver_brake:
            self._go_after_lead_active = False
            self._go_detect_t0 = -1.0
            self._go_active_t0 = -1.0

        # [SAFETY] 브레이크 페달을 밟으면 그레이스 자체를 무효화. 시간도 과도해 0.30s로 단축
        GO_BRAKE_LIGHT_GRACE = 0.30
        go_grace_active = (getattr(self, "_go_detect_t0", -1.0) >= 0.0) and \
                          ((now_s - self._go_detect_t0) <= GO_BRAKE_LIGHT_GRACE) and \
                          (not brake_pedal)

        # [SAFETY] 12km/h 이하 ‘크리프/감속’ 구간에서는
        # - 브레이크 중이거나 목표속도 이상(=속도오차 ≤ 0)이면 양()가속을 원천 차단
        if v_kph <= 12.0 and (brake_pedal or (speed_err is not None and speed_err <= 0.0)):
            raw_accel_in = min(raw_accel_in, 0.0)

        # --- Camera-based instant GO (정차/초저속) ---
        cam_go = False
        try:
            cam = self.cam_lead.update(self.sm.get('modelV2', None), v_kph, driver_brake, now_s)
            cam_go = bool(cam.get("go_now", False))
        except Exception:
            cam_go = False

        if not cam_go:
            try:
                cam_go = _camera_fast_go(now_s, v_kph, driver_brake)
            except Exception:
                pass

        if cam_go:
            if self._go_detect_t0 < 0.0:
                self._go_detect_t0 = now_s
            go_grace_active = True  # 첫 프레임부터 즉시 적용

            if not self._go_after_lead_active:
                self._go_after_lead_active = True
                self._go_active_t0 = now_s
            engine_brake_on = False

        # EB-Resume: GO 윈도우 중엔 켜지 않도록 가드(권장)
        EB_RESUME_MAX_S, EB_RESUME_FLOOR, EB_RESUME_JERK_FLOOR = 2.0, 0.18, 1.20
        if is_highway and getattr(self, "_eb_state_prev", False) and (not engine_brake_on) and (
        not self._go_after_lead_active):
            self._hw_eb_resume_active = True
            self._hw_eb_resume_t0 = now_s
        if self._hw_eb_resume_active and ((now_s - self._hw_eb_resume_t0) > EB_RESUME_MAX_S or engine_brake_on):
            self._hw_eb_resume_active = False

        # ---------- 리드/TR ----------
        def _get_mpcTR(msg, default=None):
            if msg is None: return default
            try:
                v = getattr(msg, 'mpcTR', None)
                if v is not None: return float(v)
            except:
                pass
            if isinstance(msg, dict):
                v = msg.get('mpcTR', None)
                if v is not None:
                    try:
                        return float(v)
                    except:
                        pass
            return default

        def _read_tr_info():
            """
            비전 기반 즉시 GO:
            - modelV2.leads[0]의 v(상대속도), x(거리)를 직접 사용(가능하면 이것을 최우선)
            - 없으면 longitudinalPlan의 speeds/accels로 프록시 보강

            Returns:
                lead_present (bool), tr (float|None), v_rel (float|None), d_rel (None)
            """
            lead_present, tr, v_rel, d_rel = False, None, None, None
            now_local = now_s  # 외부 now_s 사용

            # 0) modelV2 기반 즉시 리드/상대속도
            try:
                m2 = self.sm.get('modelV2', None)
                if m2 is not None and hasattr(m2, 'leads') and len(m2.leads) > 0:
                    L0 = max(m2.leads, key=lambda L: float(getattr(L, 'prob', 0.0) or 0.0))
                    prob = float(getattr(L0, 'prob', 0.0) or 0.0)
                    if prob >= 0.20:  # 0.35 → 0.20
                        lead_present = True
                        xv = getattr(L0, 'x', None)
                        vv = getattr(L0, 'v', None)
                        # x(거리), v(상대속도) 안전 캐스트
                        try:
                            d_rel = float(xv) if xv is not None else None
                        except:
                            d_rel = None
                        try:
                            v_rel = float(vv) if vv is not None else None
                        except:
                            v_rel = None
                        # v가 없으면 x 미분으로 프록시
                        if v_rel is None and d_rel is not None:
                            if not hasattr(self, "_mlead_x_prev"):
                                self._mlead_x_prev, self._mlead_t_prev = d_rel, now_local
                            else:
                                dt = max(1e-3, now_local - float(getattr(self, "_mlead_t_prev", now_local)))
                                v_rel_proxy = (d_rel - float(getattr(self, "_mlead_x_prev", d_rel))) / dt
                                v_rel = float(v_rel_proxy)
                                self._mlead_x_prev, self._mlead_t_prev = d_rel, now_local
                    else:
                        # >>> 여기 기존의 "확률 낮으면 상태 초기화" 부분을 아래로 교체하세요
                        ttl = getattr(self, "_mlead_t_prev", None)
                        if ttl is not None and (now_local - float(ttl)) <= 0.30:
                            pass  # 최근 값 잠깐 더 믿음 (최대 0.3s 유지)
                        else:
                            self._mlead_x_prev = None
                            self._mlead_t_prev = None
            except Exception:
                pass

            def _get(obj, name, default=None):
                try:
                    if hasattr(obj, name):
                        return getattr(obj, name)
                    if isinstance(obj, dict):
                        return obj.get(name, default)
                except Exception:
                    pass
                return default

            # 1) TR 읽기 (있으면 사용)
            try:
                dfd = self.sm.get('dynamicFollowData', None)
                if dfd is not None:
                    tr = _get_mpcTR(dfd, default=None)
            except Exception:
                pass

            # 2) 플래너 기반 보강(모델 값이 없을 때만)
            try:
                lp = self.sm.get('longitudinalPlan', None)
                cs = self.sm.get('carState', None)
                v_now = float(_get(cs, 'vEgo', 0.0))  # m/s

                if lp is not None:
                    has_lead = bool(_get(lp, 'hasLead', False))
                    if has_lead:
                        lead_present = True

                    speeds = list(_get(lp, 'speeds', [])) or []
                    accels = list(_get(lp, 'accels', [])) or []

                    i0, i1 = 0, min(6, len(speeds) - 1)

                    go_by_speed = False
                    if speeds and i1 > i0:
                        v_future_peak = max(speeds[i0:i1 + 1])
                        go_by_speed = (v_future_peak - v_now) > 0.10  # 완화

                    go_by_accel = False
                    if accels:
                        a_future_peak = max(accels[:min(6, len(accels))])
                        go_by_accel = a_future_peak > 0.03  # 완화

                    if v_rel is None:
                        planner_go = bool(go_by_speed or go_by_accel)
                        if planner_go:
                            v_rel = 0.03  # 플래너 프록시

            except Exception:
                pass

            return lead_present, tr, v_rel, d_rel

        lead_present, tr_s, v_rel, d_rel = _read_tr_info()

        # ====== ★ PATCH [EB LATCH RELEASE GUARD - 앞차 위협 없으면 즉시 풀기] ★ ==========
        #
        # self._force_accel_zero_latched :
        #   - 다른 곳에서 급제동/위협 상황 때문에 "양(+)가속 금지" 래치를 켜뒀을 수 있음.
        #   - 이 상태가 오래 지속되면 앞차 없어졌는데 accel이 0으로 묶여서 차가 안 나가는 현상 발생.
        #
        # 규칙:
        #   - 최소 홀드 시간(self._eb_min_release_t) 지나고,
        #   - 리드가 없거나, 리드가 충분히 멀고/안위협이면
        #   => 래치를 바로 해제.
        #
        # 여기서 "위협 없음" 판정:
        #   d_rel > 40m, v_rel >= -0.5m/s(우리가 빠르게 추돌하는 중 아님),
        #   TTC > 4s 또는 TTC가 무한대(추돌 예측 안됨)
        # ===============================================================================
        if getattr(self, "_force_accel_zero_latched", False):
            # 프레임 유지 카운터 먼저 줄인다 (0까지 카운트다운)
            self._fz_latch_frames = max(0, int(getattr(self, "_fz_latch_frames", 0)) - 1)

            # TTC 계산 (v_rel < 0 이면 우리가 더 빠르게 접근 중)
            ttc_val = math.inf
            try:
                if (d_rel is not None) and (v_rel is not None) and (v_rel < 0.0) and (-v_rel > 0.1):
                    ttc_val = float(d_rel) / float(-v_rel)
            except Exception:
                ttc_val = math.inf

            no_lead_anymore = (not lead_present)
            lead_far_and_safe = (
                    (d_rel is not None and d_rel > 40.0) and
                    (v_rel is not None and v_rel >= -0.5) and
                    (
                            (math.isfinite(ttc_val) and ttc_val > 4.0) or
                            (not math.isfinite(ttc_val))
                    )
            )

            if (now_s >= float(getattr(self, "_eb_min_release_t", 0.0))) and (no_lead_anymore or lead_far_and_safe):
                # 래치 강제 즉시 해제
                self._force_accel_zero_latched = False
                self._fz_latch_frames = 0
                # (해제되면 이후 로직에서 accel 양(+)을 다시 낼 수 있게 됨)

        # 리드 정지 확인(도심 저속에서만) — d_rel 없이 v_rel만으로 안정 판정
        LEAD_STOP_DB_VREL = 0.03  # m/s 상대속도 문턱
        if (not is_highway) and lead_present and (v_kph < 5.0):
            cond_vrel = (v_rel is None) or (abs(float(v_rel)) <= LEAD_STOP_DB_VREL)
            if cond_vrel:
                if self._lead_stop_t0 < 0.0:
                    self._lead_stop_t0 = now_s
                self._lead_stop_confirm = ((now_s - self._lead_stop_t0) >= 0.80)
            else:
                self._lead_stop_t0 = -1.0
                self._lead_stop_confirm = False
        else:
            self._lead_stop_t0 = -1.0
            self._lead_stop_confirm = False

        # ---------- GO-AFTER-LEAD ----------
        # 비전(SNG) 민감도 상향
        GO_VREL_TH, GO_DREL_RISE, GO_RISE_WIN = 0.010, 0.15, 0.25
        SNG_VREL_TH, SNG_DREL_RISE, SNG_RISE_WIN = 0.003, 0.08, 0.20

        go_trigger = False
        drel_rise = None

        if lead_present and (v_rel is not None):
            if v_rel > GO_VREL_TH: go_trigger = True
            if (v_kph < 3.0) and (v_rel > SNG_VREL_TH): go_trigger = True

        planner_push = (raw_accel_in is not None) and (raw_accel_in > PLANNER_PUSH_TH)
        if planner_push: go_trigger = True

        # ## ★ PATCH: SNG 즉시 출발 빠른 경로
        # controls_enabled 대신 self.enabled(현재 OP 활성화 여부) 사용
        if (v_kph < 2.0) and bool(getattr(self, "enabled", True)) and (not brake_pedal) and (
                (raw_accel_in is not None and raw_accel_in > PLANNER_PUSH_TH) or
                (speed_err is not None and speed_err > 0.5)  # 1.0 → 0.5
        ):
            if self._go_detect_t0 < 0.0:
                self._go_detect_t0 = now_s
            if not self._go_after_lead_active:
                self._go_after_lead_active = True
                self._go_active_t0 = now_s

        if lead_present and (d_rel is not None):
            hist = getattr(self, "_go_drel_hist", [])
            hist.append((now_s, float(d_rel)))
            hist = [(t, x) for (t, x) in hist if (now_s - t) <= max(GO_RISE_WIN, SNG_RISE_WIN)]
            setattr(self, "_go_drel_hist", hist)
            drel_rise = (hist[-1][1] - hist[0][1]) if len(hist) >= 2 else 0.0
            if drel_rise > GO_DREL_RISE: go_trigger = True
            if (v_kph < 3.0) and (drel_rise > SNG_DREL_RISE): go_trigger = True

        # ★★★ 라이징엣지에서만 시작 로그 기록 ★★★
        go_rising = bool(go_trigger) and not bool(getattr(self, "_go_trigger_prev", False))
        if go_rising:
            self._go_detect_t0 = now_s
            # 정지(SNG) 즉시 윈도우 오픈  EB/Sticky 즉시 해제
            if v_kph <= 2.5 and not self._go_after_lead_active:
                self._go_after_lead_active = True
                self._go_active_t0 = now_s
            engine_brake_on = False
            self._eb_eco_hold_t0 = -1.0  # sticky 끊기
            if LOG_LEAD_GO:
                if getattr(self, "_leadgo_dir", None) is None:
                    self._leadgo_dir = _ensure_day_dir()
                _write_jsonl(self._leadgo_dir, "lead_go_start.jsonl", {
                    "event": "lead_go_start", "t": now_s, "v_kph": float(v_kph),
                    "v_rel": float(v_rel) if v_rel is not None else None,
                    "d_rel": float(d_rel) if d_rel is not None else None,
                    "drel_rise_in_win": float(drel_rise) if drel_rise is not None else None,
                    "boost_user_pct": float(boost_pct),
                    "auto_boost_scale": float(getattr(self, "_auto_boost_scale", 1.0)),
                    "lead_stop_confirm": bool(self._lead_stop_confirm)
                })
            self._lead_go_t0 = now_s
            self._lead_go_logged = True

        # 엣지 검출용 상태 저장
        self._go_trigger_prev = bool(go_trigger)

        # 즉시 반응: 디바운스 0
        GO_DEBOUNCE_S = 0.0
        # 정지/초저속 출발 반응 강화: 진입 허용속도 상향(최소 20)
        GO_ENTRY_MAX_KPH = max(20.0, _get_float_param("GoEntryMaxKph", 20.0))
        eff_debounce = 0.0 if v_kph <= 2.0 else GO_DEBOUNCE_S

        if (self._go_detect_t0 >= 0.0) \
                and ((now_s - self._go_detect_t0) >= eff_debounce) \
                and (v_kph <= GO_ENTRY_MAX_KPH) \
                and (not self._go_after_lead_active):
            self._go_after_lead_active = True
            self._go_active_t0 = now_s

        # 윈도우 종료
        if self._go_after_lead_active and (((now_s - self._go_active_t0) > 3.0) or (v_kph > 25.0)):
            self._go_after_lead_active = False
            self._go_detect_t0 = -1.0
            self._go_active_t0 = -1.0

            if LOG_LEAD_GO and getattr(self, "_lead_go_logged", False):
                if getattr(self, "_leadgo_dir", None) is None:
                    self._leadgo_dir = _ensure_day_dir()

                # 여기서 last_known_d_rel_at_depart, self._my_depart_t0 등은
                # 위쪽에서 이미 업데이트/기록해놨다고 가정
                _write_jsonl(self._leadgo_dir, "lead_go_end.jsonl", {
                    "event": "lead_go_end",
                    "t": now_s,
                    "v_kph": float(v_kph),
                    "my_depart_delay_s": (
                        None if getattr(self, "_my_depart_t0", -1.0) < 0.0
                        else (self._my_depart_t0 - self._go_active_t0)
                    ),
                    "gap_at_depart_m": getattr(self, "_d_rel_at_my_depart", None)
                })

            self._lead_go_logged = False
            self._lead_go_t0 = -1.0

        if d_rel is not None: self._lead_drel_prev = float(d_rel)

        # ---------- 런치 ----------
        LAUNCH_MAX_S, LAUNCH_V_EXIT_KPH = 3.5, 23.0
        standstill = (v_kph < 2.5 and getattr(self, "_v_prev_kph", 0.0) < 2.5)
        just_departed = (getattr(self, "_v_prev_kph", 0.0) < 0.5 and v_kph >= 1.0)
        just_brake_release = (self._eb_release_t >= 0.0) and ((now_s - self._eb_release_t) <= 0.5)
        if ((lead_present and (v_rel is not None and v_rel > 0.05) and (
                standstill or just_brake_release)) or just_departed) and (not self._launch_active):
            self._launch_active = True
            self._launch_t0 = now_s
        if self._launch_active and ((now_s - self._launch_t0) > LAUNCH_MAX_S or v_kph > LAUNCH_V_EXIT_KPH):
            self._launch_active = False

        # ---------- 게인/소프트 ----------
        def _speed_scaled_pedal_gain(eb_level_, v_kph_):
            return 1.08 if v_kph_ <= 12.0 else 1.0

        base_gain = 1.0 if eb_level == 0 else _speed_scaled_pedal_gain(eb_level, v_kph)
        eb_gain, soft_gain = 1.0, 1.0
        if engine_brake_on:
            eb_gain = 0.95
        else:
            if getattr(self, "_eb_last_state", False) and (not engine_brake_on):
                self._eb_release_t = now_s
            if self._eb_release_t >= 0.0 and (now_s - self._eb_release_t) <= 0.80:
                soft_gain = 0.95
            if self._hw_eb_resume_active and is_highway:
                soft_gain = 1.0

        if (speed_err is not None) and (speed_err > ECO_GO_SPEEDERR_KPH) and (raw_accel_in > ECO_GO_RAWACC_TH):
            eb_gain = 1.0
            soft_gain = 1.0
            base_gain = max(1.0, base_gain)
        if (v_kph <= 20.0) or getattr(self, "_launch_active", False):
            eb_gain = 1.0
            base_gain = max(1.0, base_gain)

        soft_gain_pre = soft_gain
        final_gain = max(0.70, min(1.25, base_gain * eb_gain * soft_gain))
        if (1.0 + 0.02 * boost_pct) < 1.0:
            final_gain = min(final_gain, 1.15)

        # ---------- 파이프라인 ----------
        gain_for_pipeline = final_gain if (not is_highway or soft_gain_pre == 1.0) else (
                final_gain / max(1e-3, soft_gain_pre))
        after_gain = raw_accel_in * gain_for_pipeline
        scaled_accel = after_gain

        go_window = bool(self._go_after_lead_active)
        # ## ★ PATCH: GO 윈도우 가속 바닥 보강 (2배로 상향: 0.45 → 0.90)
        if go_window:
            if soft_gain_pre < 0.999:
                after_gain = raw_accel_in * (final_gain / max(1e-3, soft_gain_pre))
            # --- Lead-departure conditional +20% launch (first 0.9s only) ---
            lead_departing = bool(
                lead_present and (
                        (v_rel is not None and v_rel > 0.0) or
                        (drel_rise is not None and drel_rise > 0.02)  # 20cm/0.25s 수준
                )
            )
            launch_gain = 1.0
            if self._go_after_lead_active and ((now_s - self._go_active_t0) <= GO_LEAD_BOOST_MAX_S) and lead_departing:
                launch_gain = (1.0 + GO_LEAD_EXTRA_BOOST)
            GO_LAUNCH_MIN_ACCEL_EFF = GO_LAUNCH_MIN_ACCEL * launch_gain
            GO_JERK_FLOOR_EFF = GO_JERK_FLOOR * launch_gain

            # ⬇︎ ‘효과값’으로 바닥/저크 적용
            if after_gain < GO_LAUNCH_MIN_ACCEL_EFF:
                after_gain = GO_LAUNCH_MIN_ACCEL_EFF
            # jerk 바닥도 함께 끌어올려 초반 반응을 빠르게
            _jf = locals().get("jerk_floor", None)
            if _jf is None:
                _jf = 0.0
            jerk_floor = max(float(_jf), GO_JERK_FLOOR_EFF)

            engine_brake_on = False
            scaled_accel = after_gain

            # 대신 "캡 가중치"만 기록해 둡니다 (없으면 만들고 있으면 곱해 누적)
            try:
                pos_cap_gain = max(1.0, pos_cap_gain) * launch_gain
            except NameError:
                pos_cap_gain = launch_gain

            if after_gain < GO_LAUNCH_MIN_ACCEL:
                after_gain = GO_LAUNCH_MIN_ACCEL  # 초기 바닥가속 2배 상향
            engine_brake_on = False
            scaled_accel = after_gain

        # ---------- Boost 적용(양가속만) ----------
        if accel_gain_coef != 1.0:
            pos = max(0.0, scaled_accel)
            neg = min(0.0, scaled_accel)
            k_extra = (1.0 + 0.06 * max(u, 0)) if (go_window or (v_kph < 3.0)) else 1.0
            pos = pos * accel_gain_coef * k_extra
            scaled_accel = pos + neg

        # ---------- Under-speed + Uphill 보정 ----------
        def _controls_enabled():
            try:
                cs = self.sm.get('controlsState', None)
                if cs is None: return True
                for k in ("enabled", "controlsEnabled"):
                    if hasattr(cs, k): return bool(getattr(cs, k))
                    if isinstance(cs, dict) and k in cs: return bool(cs[k])
            except:
                pass
            return True

        controls_enabled = _controls_enabled()
        standstill_like = (v_kph < 2.0)
        debounce_ok = ((now_s - getattr(self, "_under_last_end_t", -10.0)) >= 2.0)

        valid_target = (v_target_kph is not None) and (0.0 < v_target_kph < 190.0)
        if not valid_target:
            v_target_kph = None

        # 아래 언더 계산도 가드
        under_kph = max(0.0, v_target_kph - v_kph) if v_target_kph is not None else 0.0
        ratio = (under_kph / max(1.0, v_target_kph)) if v_target_kph is not None else 0.0

        # ----------------- 오르막 정보 읽기 -----------------
        def _get_uphill_state_fallback():
            """
            pitch_deg_local이 0/None이어도 차량 거동 기반으로 언덕(상승) 추정.
            - orientationNED 기반 pitch 자동 인덱스 학습/락 포함
            - radarState가 있으면 앞차(거리/상대속도)로 서러것 오탐 억제
            Returns:
              is_up (bool), pitch_deg_local (float), grade_pct (float), meta (dict)
            """
            import math
            from collections import deque

            # ── 1) orientationNED 3축(rad) 취득 ─────────────────────────
            ori_vals = None
            try:
                kalman = self.sm.get('liveLocationKalman', None)
                if kalman is not None and hasattr(kalman, "orientationNED"):
                    v = getattr(kalman.orientationNED, "value", None)
                    if v is not None and len(v) >= 3:
                        ori_vals = [float(v[0]), float(v[1]), float(v[2])]
            except Exception:
                ori_vals = None

            # ── 2) 실주행 기반 pitch 인덱스 자동 학습/락 ─────────────────
            if not hasattr(self, "_ori_hist"):
                self._ori_hist = [deque(maxlen=300), deque(maxlen=300), deque(maxlen=300)]  # ≈15s@20Hz
            if not hasattr(self, "_steer_hist"):
                self._steer_hist = deque(maxlen=300)
            if not hasattr(self, "_pitch_idx_locked"):
                self._pitch_idx_locked = False
            if not hasattr(self, "PITCH_IDX"):
                self.PITCH_IDX = 1  # 기본 가정: (roll, pitch, yaw) = (0,1,2)

            # 히스토리 업데이트(도 단위)
            if ori_vals is not None:
                ori_deg = [ov * RAD_TO_DEG for ov in ori_vals]
                for i in range(3):
                    self._ori_hist[i].append(ori_deg[i])

            # 조향각(abs) 히스토리(roll 배제용)
            steer_deg = None
            try:
                cs = self.sm.get('carState', None)
                if cs is not None:
                    if hasattr(cs, "steeringAngleDeg") and cs.steeringAngleDeg is not None:
                        steer_deg = float(cs.steeringAngleDeg)
                    elif hasattr(cs, "steeringAngle") and cs.steeringAngle is not None:
                        steer_deg = float(cs.steeringAngle)
            except Exception:
                pass
            if steer_deg is not None:
                self._steer_hist.append(abs(steer_deg))

            def _pearson_abs(x, y):
                n = min(len(x), len(y))
                if n < 40:
                    return 1.0
                xs, ys = list(x)[-n:], list(y)[-n:]
                mx = sum(xs) / n;
                my = sum(ys) / n
                vx = sum((xi - mx) ** 2 for xi in xs)
                vy = sum((yi - my) ** 2 for yi in ys)
                if vx <= 1e-6 or vy <= 1e-6:
                    return 1.0
                cov = sum((xs[k] - mx) * (ys[k] - my) for k in range(n))
                r = cov / math.sqrt(vx * vy)
                return abs(r)

            def _total_drift(x):
                xs = list(x)
                if len(xs) < 5:
                    return 1e9
                return sum(abs(xs[i] - xs[i - 1]) for i in range(1, len(xs)))

            pitch_idx_used = int(self.PITCH_IDX)

            if (not self._pitch_idx_locked) and all(len(h) >= 120 for h in self._ori_hist):
                steer_ready = (len(self._steer_hist) >= 120 and sum(self._steer_hist) > 5.0)
                drifts = [_total_drift(self._ori_hist[i]) for i in range(3)]
                maxd = max(drifts) if max(drifts) > 0 else 1.0
                scores = []
                for i in range(3):
                    drift_norm = drifts[i] / maxd if maxd > 0 else 1.0  # yaw 크면 ↑
                    corr = _pearson_abs(self._ori_hist[i], self._steer_hist) if steer_ready else 0.5  # roll 크면 ↑
                    scores.append(0.6 * corr + 0.4 * drift_norm)  # 낮을수록 pitch 후보
                pitch_idx_suggest = int(min(range(3), key=lambda i: scores[i]))
                best, worst = min(scores), max(scores)
                pitch_idx_conf = float(0.0 if worst <= 1e-6 else (worst - best) / max(1e-6, worst))
                if pitch_idx_conf >= 0.45:
                    self.PITCH_IDX = pitch_idx_suggest
                    self._pitch_idx_locked = True
                    pitch_idx_used = self.PITCH_IDX
                else:
                    pitch_idx_used = int(self.PITCH_IDX)

            # ── 3) pitch(rad) → deg, grade(%) ───────────────────────────
            try:
                pitch_rad = float(ori_vals[pitch_idx_used]) if ori_vals is not None else 0.0
            except Exception:
                pitch_rad = 0.0
            pitch_deg_local = pitch_rad * RAD_TO_DEG
            try:
                grade_pct = math.tan(pitch_rad) * 100.0
            except Exception:
                grade_pct = 0.0

            # ── 4) 임계/속도 상한 + 히스테리시스 ─────────────────────────
            def _get_float_param_local(name, default):
                try:
                    return float(P.get(name, encoding="utf8")) if P else default
                except Exception:
                    return default

            UPHILL_PITCH_ENTER = _get_float_param_local("EBUpPitchEnter", 1.6)  # °
            UPHILL_PITCH_EXIT = _get_float_param_local("EBUpPitchExit", 1.2)  # °
            UPHILL_MAX_VKPH = _get_float_param_local("EBUpMaxVkph", 90.0)  # kph

            if not hasattr(self, "_grade_up"):
                self._grade_up = False
            if pitch_deg_local >= UPHILL_PITCH_ENTER:
                self._grade_up = True
            elif pitch_deg_local <= UPHILL_PITCH_EXIT:
                self._grade_up = False

            # 속도(kph) (보조)
            v_kph_local = float(v_kph)

            is_up = bool(self._grade_up) and (v_kph_local <= UPHILL_MAX_VKPH)

            meta = {
                "enter_deg": float(UPHILL_PITCH_ENTER),
                "exit_deg": float(UPHILL_PITCH_EXIT),
                "max_vkph": float(UPHILL_MAX_VKPH),
                "source": "kalman",
                "pitch_idx_used": int(self.PITCH_IDX),
                "pitch_idx_locked": bool(getattr(self, "_pitch_idx_locked", False)),
            }

            return bool(is_up), float(pitch_deg_local or 0.0), float(grade_pct), meta

        def _dyn_uphill_thresholds(vk):
            if vk <= 20.0:
                enter, exit = 1.1, 0.7
            elif vk <= 60.0:
                t = (vk - 20.0) / 40.0
                enter = 1.1 + 0.3 * t
                exit = 0.7 + 0.3 * t
            else:
                enter, exit = 1.6, 1.2
            return float(enter), float(exit)

        UPHILL_CONFIRM_S = 0.30
        UPHILL_MAX_VKPH = 90.0

        is_uphill, pitch_deg, grade_pct, uphill_meta = _get_uphill_state_fallback()
        enter_deg, exit_deg = _dyn_uphill_thresholds(v_kph)

        grade_enter_ok = (grade_pct is not None) and (grade_pct >= 2.8)
        grade_exit_ok = (grade_pct is not None) and (grade_pct >= 3.0)

        # RoadStatus 힌트 읽기
        road_status = _read_road_status()
        self.roadStatus = road_status

        if not hasattr(self, "_uph_confirm_t0"): self._uph_confirm_t0 = -1.0
        uph_candidate = (((pitch_deg >= enter_deg) or grade_enter_ok) and (v_kph <= UPHILL_MAX_VKPH)) \
                        or (road_status == "uphill")

        if uph_candidate:
            if self._uph_confirm_t0 < 0.0: self._uph_confirm_t0 = now_s
            confirmed = (now_s - self._uph_confirm_t0) >= UPHILL_CONFIRM_S
        else:
            self._uph_confirm_t0 = -1.0
            confirmed = False

        is_uphill = bool(confirmed) or (getattr(self, "_grade_up", False) and (pitch_deg > exit_deg or grade_exit_ok))

        # RoadStatus 강제 반영
        if road_status == "uphill":
            is_uphill = True
            self._grade_up = True
        elif road_status == "downhill":
            self._downhill_coast_on = True
        #elif road_status == "lowspeed" and not is_highway:
            # 저속 힌트: GO 디바운스 약간 완화 (더 빨리 출발)
        #    GO_DEBOUNCE_S = min(GO_DEBOUNCE_S, 0.03)


        if not hasattr(self, "_grade_up"): self._grade_up = False
        if confirmed:
            self._grade_up = True
        elif (pitch_deg <= exit_deg) and (not grade_exit_ok) and (road_status != "uphill"):
            self._grade_up = False

        uphill_meta = {"source": "fallback_kalman+dyn+roadstatus", "enter_deg": enter_deg, "exit_deg": exit_deg,
                       "confirm_s": UPHILL_CONFIRM_S, "grade_enter_pct": 3.5, "grade_exit_pct": 2.5,
                       "road_status": road_status}

        UPHILL_MIN_UNDER_KPH = _get_float_param("EBUpMinUnderKph", 1.0)
        UPHILL_REQUIRE_POS_ACCEL = _get_bool_param("EBUpRequirePosAccel", True)

        # ============ Downhill detect (내리막 감지 & 코스팅 모드) ============
        DNHILL_ON = True
        DNH_ENTER = -1.3
        DNH_EXIT = -0.8
        DNH_CONFIRM_S = 0.30
        DNH_MIN_VKPH = 25.0
        DNH_COAST_ONLY_MAX = 0.45
        DNH_SPEED_ERR_TOL = 0.3

        if not hasattr(self, "_dnh_confirm_t0"): self._dnh_confirm_t0 = -1.0
        if not hasattr(self, "_downhill_coast_on"): self._downhill_coast_on = False

        dnh_candidate = DNHILL_ON and (v_kph >= DNH_MIN_VKPH) and (pitch_deg <= DNH_ENTER)
        if dnh_candidate:
            if self._dnh_confirm_t0 < 0.0: self._dnh_confirm_t0 = now_s
            dnh_confirmed = ((now_s - self._dnh_confirm_t0) >= DNH_CONFIRM_S)
        else:
            self._dnh_confirm_t0 = -1.0
            dnh_confirmed = False

        # 히스테리시스: 진입은 ENTER, 해제는 EXIT 기준
        if dnh_confirmed or (road_status == "downhill"):
            self._downhill_coast_on = True
        elif pitch_deg >= DNH_EXIT and (road_status != "downhill"):
            self._downhill_coast_on = False
        # ================================================================

        under_kph = max(0.0, float(v_target_kph or 0.0) - float(v_kph))
        ratio = under_kph / max(1.0, float(v_target_kph or 0.0))

        SEVERE_KPH, SEVERE_RATIO = 5.0, 0.12
        MILD_KPH, MILD_RATIO = 2.0, 0.06

        # 정차시(standstill_like) 일반 평지에서는 pretrigger 로그 생략
        base_under = (v_target_kph is not None) and (under_kph >= MILD_KPH) and (ratio >= MILD_RATIO)
        if standstill_like and not is_uphill:
            base_under = False

        severe = (under_kph >= SEVERE_KPH) or (ratio >= SEVERE_RATIO)
        delay_s = 0.5 if severe else 1.0  # 언더가 심하면(≥5 km/h 또는 비율 ≥0.12) 지연을 0.5초, 아니면 1.0초로 잡습니다.

        pos_acc_intent = (not UPHILL_REQUIRE_POS_ACCEL) or (
                (raw_accel_in is not None and raw_accel_in > 0.02) or
                (scaled_accel > 0.02) or
                (v_target_kph is not None and (v_target_kph - v_kph) > 0.5)
        )
        uphill_trigger = (
                is_uphill and
                ((under_kph >= UPHILL_MIN_UNDER_KPH) or
                 ((v_target_kph is None) and lead_present and (v_rel is not None) and (v_rel > 0.05))) and
                pos_acc_intent
        )

        # ✅ 최종 트리거
        trigger = uphill_trigger

        if is_uphill and (v_target_kph is None) and lead_present and (v_rel is not None) and (v_rel > 0.05) and (
                v_kph < 30.0):
            trigger = True
            severe = True
            delay_s = 0.7

        if (not controls_enabled) or standstill_like or (not debounce_ok):
            trigger = False

        # --- Under-speed pretrigger logging ---
        if LOG_UNDER_ASST and (not self._under_asst_on) and base_under:
            if not hasattr(self, "_under_pre_last_t"):
                self._under_pre_last_t = -1.0
            if (self._under_pre_last_t < 0.0) or ((now_s - self._under_pre_last_t) >= 0.30):
                self._under_pre_last_t = now_s

                try:
                    dirpath = getattr(self, "_under_log_dir", None)
                except Exception:
                    dirpath = None
                if not dirpath:
                    dirpath = _ensure_day_dir()
                    try:
                        self._under_log_dir = dirpath
                    except Exception:
                        pass

                _write_jsonl(dirpath, "under_asst_pretrigger.jsonl", {
                    "t": now_s,
                    "is_highway": bool(is_highway),
                    "v_kph": float(v_kph),
                    "v_target_kph": float(v_target_kph) if v_target_kph is not None else None,
                    "under_kph": float(under_kph),
                    "ratio": float(ratio),
                    "is_uphill": bool(is_uphill),
                    "pitch_deg": round(float(pitch_deg), 2),
                    "grade_pct": round(float(grade_pct), 2),
                    "pos_acc_intent": bool(pos_acc_intent),
                    "controls_enabled": bool(controls_enabled),
                    "standstill_like": bool(standstill_like),
                    "debounce_ok": bool(debounce_ok),
                    "trigger_would_engage": bool(trigger),
                    "pending_since_s": (now_s - self._under_asst_t0) if getattr(self, "_under_asst_t0",
                                                                                -1.0) >= 0.0 else None,
                    "delay_s": float(delay_s),
                    "pitch_deg": float(pitch_deg),
                    "EBUpPitchEnterEff": float(enter_deg),
                    "EBUpPitchEnterParam": float(_get_float_param("EBUpPitchEnter", 1.6)),
                    "EBUpMinUnderKph": float(UPHILL_MIN_UNDER_KPH),
                    "road_status": road_status,
                    "note": "base under-speed detected; assist not engaged (flat or waiting confirm)"
                })

        # 언더어시스트 on/off
        under_prev = bool(self._under_asst_on)
        if trigger:
            if self._under_asst_t0 < 0.0:
                self._under_asst_t0 = now_s
            if (now_s - self._under_asst_t0) >= delay_s:
                self._under_asst_on = True
        else:
            self._under_asst_t0 = -1.0
            _UP_MAX = 90.0
            force_off_uphill = (not is_uphill) or (v_kph > _UP_MAX)
            if force_off_uphill \
                    or (under_kph < 0.8) \
                    or ((not valid_target) and (v_target_kph is not None)) \
                    or standstill_like \
                    or (not controls_enabled):
                if self._under_asst_on:
                    self._under_last_end_t = now_s
                self._under_asst_on = False

        # 언더 로깅 유틸
        def _ensure_under_dir():
            return _ensure_day_dir() if LOG_UNDER_ASST else None

        def _under_write_jsonl(fname, data):
            if LOG_UNDER_ASST: _write_jsonl(getattr(self, "_under_log_dir", None), fname, data)

        if LOG_UNDER_ASST and self._under_asst_on and (not under_prev):
            self._under_log_dir = _ensure_under_dir()
            self._under_session_t0 = now_s
            _under_write_jsonl("under_asst_meta.jsonl", {
                "event": "start", "t": now_s, "v_kph": float(v_kph),
                "v_target_kph": float(v_target_kph) if v_target_kph is not None else None,
                "under_kph": float(under_kph), "ratio": float(ratio),
                "delay_s": float(delay_s), "severe": bool(severe),
                "note": "Under-speed assist engaged; EB disabled in this window.",
                "uphill": {
                    "is_uphill": bool(is_uphill),
                    "pitch_deg": round(float(pitch_deg), 2),
                    "grade_pct": round(float(grade_pct), 2),
                    "src": (uphill_meta.get("source") if isinstance(uphill_meta, dict) else ""),
                    "road_status": road_status
                }
            })
        if LOG_UNDER_ASST and self._under_asst_on:
            if (self._under_log_last_t < 0.0) or ((now_s - self._under_log_last_t) >= 0.10):
                self._under_log_last_t = now_s
                _under_write_jsonl("under_asst_samples.jsonl", {
                    "t": now_s, "is_highway": bool(is_highway),
                    "v_kph": float(v_kph), "v_target_kph": float(v_target_kph) if v_target_kph is not None else None,
                    "under_kph": float(under_kph), "ratio": float(ratio),
                    "boost": {"user_pct": float(boost_pct),
                              "auto_scale": float(getattr(self, "_auto_boost_scale", 1.0))},
                    "flags": {"EB_on": bool(engine_brake_on), "under_asst": True},
                    "pitch_deg": round(float(pitch_deg), 2),
                    "grade_pct": round(float(grade_pct), 2),
                    "is_uphill": bool(is_uphill),
                    "uphill_trigger": bool(uphill_trigger),
                    "pos_acc_intent": bool(pos_acc_intent),
                    "road_status": road_status
                })
        if LOG_UNDER_ASST and (not self._under_asst_on) and under_prev:
            dur = max(0.0, now_s - (self._under_session_t0 if self._under_session_t0 >= 0 else now_s))
            _under_write_jsonl("under_asst_summary.jsonl", {
                "event": "end", "t": now_s, "dur_s": float(dur),
                "peak_auto_boost_scale": float(getattr(self, "_under_auto_peak", 1.0))
            })
            self._under_log_dir = None
            self._under_log_last_t = -1.0
            self._under_session_t0 = -1.0
            self._under_auto_peak = 1.0

        # ---------- TR/도심 보정 ----------
        def _desired_tr_fallback(v_kph_, is_hw):
            base_city, base_hw = 1.20, 1.60
            return (base_hw if is_hw else base_city) + 0.25 * (v_kph_ / 100.0)

        desired_tr = None
        try:
            dfd = self.sm.get('dynamicFollowData', None)
            if dfd is not None: desired_tr = _get_mpcTR(dfd, default=None)
        except:
            desired_tr = None
        if desired_tr is None: desired_tr = _desired_tr_fallback(v_kph, bool(is_highway))
        if not is_highway:
            desired_tr *= 0.72
            desired_tr = max(0.0, desired_tr - (0.12 * max(0.0, 1.0 - min(v_kph, 35.0) / 35.0)))
            if lead_present: desired_tr = min(0.85, desired_tr)

        # RoadStatus: 저속 힌트 시 살짝 보수화, TR 타이트화 끄기
        #if road_status == "lowspeed" and not is_highway:
        #    desired_tr = max(0.6, desired_tr - 0.05)

        city_launch_window = (not is_highway) and self._launch_active and (v_kph <= 23.0) and lead_present

        # ---------- Sticky EB ----------
        raw_push = (raw_accel_in is not None) and (raw_accel_in > ECO_GO_RAWACC_TH)
        spderr_push = (speed_err is not None) and (speed_err > ECO_GO_SPEEDERR_KPH)
        strong_go_intent = (raw_push and spderr_push) or go_window or city_launch_window or self._under_asst_on

        if ECO_STICKY_ON:
            if engine_brake_on:
                self._eb_eco_hold_t0 = now_s
            else:
                if self._eb_eco_hold_t0 < 0.0 and getattr(self, "_eb_state_prev", False) and (not strong_go_intent):
                    self._eb_eco_hold_t0 = now_s
                if strong_go_intent: self._eb_eco_hold_t0 = -1.0
        else:
            self._eb_eco_hold_t0 = -1.0

        eb_sticky_s = ECO_STICKY_HOLD_HWY if is_highway else ECO_STICKY_HOLD_CITY
        eb_sticky_active = ECO_STICKY_ON and (self._eb_eco_hold_t0 >= 0.0) and (
                (now_s - self._eb_eco_hold_t0) <= eb_sticky_s)

        # ---------- Gap-Coast ----------
        gap_coast_on = False
        if lead_present and (d_rel is not None):
            need_dist = max(2.0, (float(tr_s) if tr_s is not None else desired_tr) * v_mps + 0.5)
            if (d_rel >= need_dist) and (v_kph < 25.0) and (not go_window) and (not city_launch_window) and (
                    not self._under_asst_on):
                gap_coast_on = True

        # ---------- EB 유효 플래그 ----------
        eb_effective_on = (engine_brake_on or eb_sticky_active or gap_coast_on) \
                          and (not go_window) and (not city_launch_window) and (not self._under_asst_on) \
                          and (getattr(self, "_eb_go_release_t0", -1.0) < 0.0)

        # ---------- (REMOVED) EB Go-Release ----------
        intent_go_now = (
                go_window or
                ((v_kph < 3.0) and bool(getattr(self, "_lead_stop_confirm", False))) or
                self._under_asst_on or
                raw_push or
                (planner_push and (v_kph < 5.0))
        )

        # 의도 타이머
        intent_go_from_boost = (scaled_accel > 0.12) or (after_gain > 0.12) or (
                accel_gain_coef > 1.0 and (scaled_accel > 0.06 or after_gain > 0.06))
        if intent_go_now or intent_go_from_boost:
            if self._intent_go_t0 < 0.0:
                self._intent_go_t0 = now_s
        else:
            if self._intent_go_t0 >= 0.0 and (now_s - self._intent_go_t0) > 0.90:
                self._intent_go_t0 = -1.0

        go_grace_active = go_grace_active or (self._intent_go_t0 >= 0.0 and (now_s - self._intent_go_t0) <= 0.90)

        intent_go_flag = bool(
            intent_go_now or intent_go_from_boost or go_window or city_launch_window or self._under_asst_on
        )

        # ---------- Downhill coasting enforcement ----------
        self.downhill_effective = False
        if (
            self._downhill_coast_on
            and not (go_window or city_launch_window or self._under_asst_on or brake_pedal or go_grace_active)
        ):
            if v_target_kph is None:
                ok_to_coast = False
            else:
                # (완화) 목표속도보다 확실히 빠른 상황에서만 코스팅 허용 + 속도 히스테리시스
                already_fast_enough = (v_kph >= (v_target_kph + 0.3))
                planner_not_pushing = not (
                            (raw_accel_in is not None and raw_accel_in > PLANNER_PUSH_TH) or (scaled_accel > 0.06))
                ok_to_coast = already_fast_enough and planner_not_pushing and (v_kph > 20.0)

            if ok_to_coast:
                # 양()가속을 0으로 클램프 → 코스팅/약한 감속만 허용
                scaled_accel = min(scaled_accel, 0.0)
                self.downhill_effective = True

        # ---------- Slew/Jerk & Caps ----------
        def _level_caps_local(eb_level_, is_hw, v_kph_):
            if v_kph_ < 12.0:
                a_max = 1.95
            elif v_kph_ < 40.0:
                a_max = 1.80
            else:
                a_max = 1.65 if is_hw else 1.75
            a_max *= [1.00, 0.99, 0.96, 0.93][max(0, min(3, eb_level_))]
            jerk = 1.15 if v_kph_ < 20.0 else (1.10 if v_kph_ < 60.0 else 1.00)
            return a_max, jerk

        a_max, jerk_max = _level_caps_local(max(1, eb_level), bool(is_highway), v_kph)
        jerk_floor = max(0.90, (1.10 if v_kph < 20.0 else (1.00 if v_kph >= 60.0 else 1.10)) + jerk_floor_add)

        if city_launch_window:                       jerk_floor = max(jerk_floor, 1.35); a_max = min(1.90, a_max * pos_cap_gain)
        if go_window:                                 jerk_floor = max(jerk_floor, GO_JERK_FLOOR); a_max = min(1.90, a_max * pos_cap_gain)
        if self._hw_eb_resume_active and is_highway:  jerk_floor = max(jerk_floor, EB_RESUME_JERK_FLOOR)
        if self._under_asst_on and v_kph < 20.0:      jerk_floor = max(jerk_floor, 1.30)

        # ★ 여기 추가 (slew 계산 이전) ★
        if self._under_asst_on and not brake_pedal:
            UPHILL_JERK_MIN = _get_float_param("UPHILL_JERK_MIN", 1.25)
            jerk_floor = max(jerk_floor, UPHILL_JERK_MIN)

        # Auto boost on uphill under-speed
        if self._under_asst_on and scaled_accel > 0.0:
            auto_gain = EBUpAutoBoostGain
            scaled_accel *= auto_gain
            # 추적용 peak
            self._auto_boost_scale = max(getattr(self, "_auto_boost_scale", 1.0), float(auto_gain))
            self._under_auto_peak = max(getattr(self, "_under_auto_peak", 1.0), float(auto_gain))

        prev = _to_float(self._accel_prev, 0.0)
        JERK_UP_GAIN, JERK_DN_GAIN = 1.6, 1.2
        jerk_up = jerk_floor * JERK_UP_GAIN
        jerk_max_dn = jerk_max * JERK_DN_GAIN
        if (scaled_accel >= prev):
            accel_slewed = prev + max(-float(jerk_max_dn) * dt, min(float(jerk_up) * dt, scaled_accel - prev))
        else:
            accel_slewed = prev + max(-float(jerk_max_dn) * dt, min(float(jerk_max_dn) * dt, scaled_accel - prev))

        # EB 유효 시 +가속 상한 축소 & 코스팅 확대
        if eb_effective_on and not (self._hw_eb_resume_active and is_highway):
            pos_scale_tbl = [1.00, 0.95, 0.90, 0.85]
            a_pos_base = a_max if (v_kph <= 20.0 or city_launch_window or go_window) else a_max * pos_scale_tbl[
                eb_level]
            a_pos_max = a_pos_base * ECO_POS_SCALE_EXTRA
            a_neg_max = a_max
        else:
            if engine_brake_on and not (self._hw_eb_resume_active and is_highway):
                pos_scale_tbl = [1.00, 0.95, 0.90, 0.85]
                a_pos_max = a_max if (v_kph <= 20.0 or city_launch_window or go_window) else a_max * pos_scale_tbl[
                    eb_level]
                a_neg_max = a_max
            else:
                a_pos_max, a_neg_max = a_max, a_max

        if self._under_asst_on:
            a_pos_max *= EBUpAutoPosCap

        if ((1.0 + 0.02 * boost_pct) < 1.0) and (not city_launch_window) and (not go_window):
            a_pos_max *= max(0.80, (1.0 + 0.02 * boost_pct))

        boosting_ui = (u > 0.0) and (go_window or city_launch_window or (v_kph < 3.0))
        if boosting_ui:
            a_pos_max *= (1.0 + 0.06 * min(1.0, u))

        # (DOWNHILL) 내리막 코스팅일 땐 +가속 상한 0으로 고정
        if self.downhill_effective:
            if getattr(self, "_stall_kick_active", False):
                # 킥 창에서는 아주 약한 회복 가속이라도 허용
                a_pos_max = max(a_pos_max, float(getattr(self, "_stall_kick_floor_eff", 0.20)))
            else:
                a_pos_max = 0.0
        A_POS_HARD_MAX = STALL_A_POS_HARD_MAX
        COAST_ONLY_MAX = (DNH_COAST_ONLY_MAX if self.downhill_effective
                          else (ECO_COAST_ONLY_MAX if eb_effective_on else 0.60))
        a_pos_max = min(a_pos_max, A_POS_HARD_MAX)

        # ★ 여기 추가 (accel_capped 계산 이전) ★
        if self._under_asst_on and not brake_pedal:
            UPHILL_MIN_POS_MAX = _get_float_param("UPHILL_MIN_POS_MAX", 0.90)
            a_pos_max = max(a_pos_max, UPHILL_MIN_POS_MAX)

        accel_capped = min(a_pos_max, max(-a_neg_max, accel_slewed))
        if accel_capped < 0.0:
            accel_capped = max(accel_capped, -COAST_ONLY_MAX)

        # ---------- 브레이크/제로홀드 ----------

        # === Uphill Assist: hard floor ===
        UPHILL_MIN_ACCEL = _get_float_param("UPHILL_MIN_ACCEL", 0.70)  # 최소 +가속 보장 (m/s^2)
        UPHILL_MIN_POS_MAX = _get_float_param("UPHILL_MIN_POS_MAX", 0.90)  # a_pos_max 하한
        UPHILL_JERK_MIN = _get_float_param("UPHILL_JERK_MIN", 1.20)  # jerk 하한

        # 언더 어시스트가 켜져 있고, 운전자가 브레이크 페달은 밟지 않는 동안만 강제
        if self._under_asst_on and not brake_pedal:
            # 1) 언덕 보조 중엔 코스팅 상한을 사실상 해제(양(+)가속만 보장; 음(-)가속 제한엔 영향 없음)
            COAST_ONLY_MAX = 9e9

            # 2) 상한과 jerk 하한을 끌어올려 '질식' 방지
            a_pos_max = max(a_pos_max, UPHILL_MIN_POS_MAX)
            jerk_floor = max(jerk_floor, UPHILL_JERK_MIN)

            # 3) 바닥 가속 보장:
            #    목표 대비 언더가 있거나(under_kph>0) 목표속도가 현재보다 크면(speed_err>0.5) 최소 가속을 보장
            need_up = ((speed_err is not None and speed_err > 0.5) or (under_kph > 0.0))
            if need_up and accel_capped < UPHILL_MIN_ACCEL:
                accel_capped = min(a_pos_max, max(accel_capped, UPHILL_MIN_ACCEL))

        if brake_pedal:
            self._eb_last_state = True
            self._eb_release_t = now_s
            self._launch_active = False
            self._hw_eb_resume_active = False
            self._go_after_lead_active = False
            self._go_after_lead_t0 = -1.0
            # [SAFETY] 브레이크 페달 중 절대 가속 금지(2차 게이트, 내부 파이프라인용도 0~음수로 고정)
            accel_capped = max(-0.60, min(0.0, accel_capped))
            scaled_accel = min(0.0, scaled_accel)
            # GO 그레이스 무시(페달 직접 입력이 우선)
            go_grace_active = False
        else:
            self._eb_last_state = False

            # 브레이크등 상태와 무관하게 출발 의도/제로홀드 처리만 남김
            intent_go = ((v_target_kph is not None and (v_target_kph - v_kph) > 1.0) or
                         (lead_present and (v_rel is not None and v_rel > 0.05)) or
                         go_window or city_launch_window or self._under_asst_on)

            # ★ 여기 추가 (캡핑 직전) ★
            if self._under_asst_on and (self._eb_release_t >= 0.0) and ((now_s - self._eb_release_t) <= ZERO_HOLD_S):
                zero_hold_plus = max(0.10, zero_hold_plus - 0.10)

            # 브레이크 해제 직후 제로홀드 완충만 적용
            if (self._eb_release_t >= 0.0) and ((now_s - self._eb_release_t) <= ZERO_HOLD_S):
                if is_highway or (not intent_go):
                    if accel_capped > 0.0:
                        accel_capped = min(accel_capped, max(zero_hold_plus, MIN_POS_AFTER_RELEASE))

        # [PATCH v2] Stall-Kicker (저속 즉발은 유지, 고속 순항 끊김 방지)
        #
        # - 고속(예: >60km/h)에서는 "진짜로 가속 의도 있는 상황"이 아니면 stall_kick 금지.
        #   planner가 살짝만 (0.02~0.04 m/s^2) 요구하는 건 정상 크루즈 보정이지 stall 아님.
        # - 이렇게 안 하면 고속에서 accel을 톡-톡-톡 밀었다 끊었다 반복하면서
        #   탑승자가 '가속이 계속 끊긴다'라고 느끼게 된다.
        #
        # 정의:
        #   near_zero_accel_strict : accel_capped 이 사실상 0에 묶여있다 (<=0.02 m/s^2 정도)
        #   planner_push_hard     : 플래너/언더어시스트가 확실히 "밀어!" 하고 있다
        #                           (raw_accel_in 충분히 큼 or 언더어시스트/도심런치/리드GO 등)
        #
        near_zero_accel_loose  = (STALL_NEG_THRESH < float(accel_capped) <= STALL_POS_THRESH)
        near_zero_accel_strict = (float(accel_capped) <= 0.02)

        # 기본 의지(저속/언더/리드출발 등)
        base_go_intent = (
            go_window or
            city_launch_window or
            self._under_asst_on
        )

        # 플래너가 요구한 양()가속 (raw_accel_in은 planner의 원하는 가속에 가깝다)
        raw_push = (raw_accel_in is not None and raw_accel_in > 0.03)
        raw_push_hard = (raw_accel_in is not None and raw_accel_in > 0.07)

        # 크루즈 타겟 대비 현재 속도 차이(우리가 너무 느리다)
        speed_gap_big = (
            (controls_enabled and
             v_target_kph is not None and
             (v_target_kph - v_kph) >= 3.0)
        )

        # 종합: 저속/도심 쪽에서는 기존 기준 유지, 고속 쪽은 더 강하게 필터
        if v_kph < 60.0:
            demand_go_strong = (base_go_intent or raw_push or speed_gap_big)
            kick_gate = near_zero_accel_loose and demand_go_strong and (v_kph <= STALL_KICK_MAX_SPEED)
        else:
            # 고속: 진짜 막혀있고(planner accel 거의 0으로 눌림), planner가 세게 밀 의지(raw>0.07)까지 있어야만 킥
            demand_go_strong = (base_go_intent or raw_push_hard or (speed_gap_big and raw_push_hard))
            kick_gate = near_zero_accel_strict and demand_go_strong and (v_kph <= STALL_KICK_MAX_SPEED)

        if (not brake_pedal) and kick_gate:
            # 속도대역 별로 약간 다른 튜닝 사용하되,
            # 중속/고속 영역은 debounce 를 좀 더 길게 잡아서 톡톡 반복을 줄인다.
            if v_kph < STALL_KICK_MIN_SPEED:
                _deb, _win = STALL_KICK_DEBOUNCE_LOW, STALL_KICK_WINDOW_LOW
                _jerk_floor, _min_acc = STALL_KICK_JERK_FLOOR_LOW, STALL_KICK_MIN_ACCEL_LOW
                _pos_cap_floor = 1.25
            else:
                # mid/high band
                _deb = max(STALL_KICK_DEBOUNCE_MID, 1.00)   # 기존 0.80 → 최소 1.00초 버텨야 킥
                _win = STALL_KICK_WINDOW_MID               # 유지시간은 기존과 비슷
                _jerk_floor, _min_acc = STALL_KICK_JERK_FLOOR_MID, STALL_KICK_MIN_ACCEL_MID
                _pos_cap_floor = 1.10

            if self._stall_kick_t0 < 0.0:
                self._stall_kick_t0 = now_s
            if (now_s - self._stall_kick_t0) >= _deb:
                if self._stall_kicked_t0 < 0.0:
                    self._stall_kicked_t0 = now_s
                    # kick이 들어가면 GO 래치도 살짝 켜서 출발보정과 동일한 상한을 사용
                    self._go_after_lead_active = True
                    self._go_active_t0 = now_s
                if (now_s - self._stall_kicked_t0) <= _win:
                    jerk_floor = max(jerk_floor, _jerk_floor)
                    a_pos_max = min(A_POS_HARD_MAX, max(a_pos_max, _pos_cap_floor))
                    accel_capped = max(accel_capped, _min_acc)
                else:
                    self._stall_kicked_t0 = -1.0
        else:
            # stall_kick 비활성/리셋
            self._stall_kick_t0 = -1.0
            if (self._stall_kicked_t0 >= 0.0) and (brake_pedal or not demand_go_strong):
                self._stall_kicked_t0 = -1.0

        # ---------- UI 힌트/하트비트 ----------
        target_norm = 0.0
        status = "대기 상태"

        if city_launch_window:
            status = "도심 출발 모드"
        elif self._hw_eb_resume_active and is_highway:
            status = "고속도로 엔진브레이크 재개 활성"
        elif self._under_asst_on:
            status = "오르막 -> 언더스피드 보조 활성"
        elif self.downhill_effective:
            status = "내리막길 -> 콤마 페달 비활성화"
        elif self._go_after_lead_active:
            status = "앞차 출발 부스트"
        elif lead_present and (v_kph < 3.0) and (not brake_pedal):
            status = "대기 상태"
        elif (v_kph < 1.0) and self._lead_stop_confirm and (not brake_pedal):
            status = "출발 준비"
        elif gap_coast_on:
            status = "간격 여유 코스팅"
        else:
            status = "일반 주행"

        cmd_norm = 0.0
        if 'a_pos_max' in locals() and a_pos_max > 1e-6:
            cmd_norm = max(0.0, float(accel_capped)) / max(0.10, float(a_pos_max))
        target_norm = min(UI_COMMA_PDEDAL_MAX, 1.00 + 0.30 * min(1.0, cmd_norm))
        if cmd_norm < 0.05 and not (bool(self._go_after_lead_active) or city_launch_window):
            status = "가속 명령 없음(플래너)"

        # --- UI 상태 디바운스 ---
        if not hasattr(self, "_ui_status_prev"):
            self._ui_status_prev = status
            self._ui_status_prev_t = now_s

        DEBOUNCE_S = 0.25
        if status != self._ui_status_prev:
            if (now_s - self._ui_status_prev_t) < DEBOUNCE_S:
                status = self._ui_status_prev
            else:
                self._ui_status_prev = status
                self._ui_status_prev_t = now_s

        def _assign_attr(obj, name, value):
            try:
                setattr(obj, name, value)
                return True
            except Exception:
                return False

        changed = (getattr(self, "_last_comma_pedal_status", None) != status) or \
                  (getattr(self, "_last_comma_pedal_target", None) != float(target_norm))

        _assign_attr(self, "comma_pedal_target", float(target_norm))
        _assign_attr(self, "comma_pedal_target_raw", float(target_norm))
        _assign_attr(self, "commaPedalStatus", status)

        pct = int(round(min(150.0, max(0.0, cmd_norm * 150.0))))
        # [SAFETY/UI] 브레이크 ‘신호’가 있으면 그레이스/속도 조건 불문, UI/목표 퍼센트도 0으로
        if brake_pedal:
            pct = 0
            target_norm = 0.0
            status = "브레이크 중(안전게이트)"

        _assign_attr(self, "comma_pedal_target_pct", int(pct))

        heartbeat_due = (getattr(self, "_ui_params_last_put_t", -1.0) < 0.0) or \
                        ((now_s - getattr(self, "_ui_params_last_put_t", 0.0)) >= 0.30)

        if P is not None and (changed or heartbeat_due):
            try:
                P.put("CommaPedalStatus", status)
                P.put("CommaPedalTarget", str(pct))
                P.put("CommaPedalTargetPct", str(pct))
                P.put("CommaPedalTargetRaw", f"{float(target_norm):.3f}")
                _assign_attr(self, "_ui_params_last_put_t", now_s)
            except Exception:
                pass

        if changed:
            _assign_attr(self, "_last_comma_pedal_target", float(target_norm))
            _assign_attr(self, "_last_comma_pedal_status", status)

        # [accel_capped/a_pos_max/a_neg_max/jerk_floor/jerk_max] 가 최종 결정된 뒤 (2025-10-30) ================= #

        # ============== [STALL 원인 카운트 및 이벤트 로깅] ============== #
        try:
          # 1) stall 판정 (가속이 거의 0 근처에 묶일 때)
          near_zero_accel_log = (STALL_NEG_THRESH < float(accel_capped) <= STALL_POS_THRESH)
          stall_now_log = (near_zero_accel_log and (not brake_pedal))

          if stall_now_log:
            # 2) 원인 휴리스틱 태깅
            causes = self._tag_stall_causes(
              is_highway=is_highway,
              city_launch_window=(v_kph <= 20.0),
              brake_now=brake_pedal,
              engine_brake_on=engine_brake_on,
              zero_hold_plus=zero_hold_plus,
              eb_release_t=getattr(self, "_eb_release_t", -1.0),
              now_s=now_s,
              after_gain=float(locals().get("after_gain", 0.0)),
              tr_ctrl_bias=float(locals().get("tr_ctrl_bias", 0.0)),
              after_bias=float(locals().get("after_bias", 0.0)),
              scaled_accel=float(locals().get("scaled_accel", 0.0)),
              accel_slewed=float(locals().get("accel_slewed", 0.0)),
              accel_capped=float(locals().get("accel_capped", 0.0)),
              a_max=float(locals().get("a_max", 1.6)),
              a_pos_max=float(locals().get("a_pos_max", 1.6)),
              a_neg_max=float(locals().get("a_neg_max", 1.6)),
              COAST_ONLY_MAX=float(locals().get("COAST_ONLY_MAX", 0.60)),
              jerk_floor=float(locals().get("jerk_floor", 1.0)),
              jerk_max=float(locals().get("jerk_max", 1.5)),
              soft_gain_pre=float(locals().get("soft_gain_pre", 1.0)),
              EB_RESUME_FLOOR=float(locals().get("EB_RESUME_FLOOR", 0.18)),
              launch_floor=float(locals().get("launch_floor", 0.28)),
              desired_tr=float(locals().get("desired_tr", 1.2)),
              tr_s=tr_s if 'tr_s' in locals() else None,
              tr_error=locals().get("tr_error", None),
              boost_pct=float(locals().get("boost_pct", 0.0)),
              eb_level=int(locals().get("eb_level", 2)),
              under_asst_on=bool(getattr(self, "_under_asst_on", False)),
              lead_sticky=bool(locals().get("lead_present", False))
            )

            # 3) 표준 카테고리 매핑/카운트
            # 기본 키: planner_zero / longcontrol_slew / eb_effect / downhill_coast / a_pos_cap / jerk_cap / tr_bias_limit
            # - planner_zero: 플래너가 실질적 +가속 의지 없음(추정) → dominant가 unknown이고 raw_accel_in≈0, a_pos_max 여유
            planner_zero = (
              (causes.get("dominant") == "unknown") and
              (abs(float(locals().get("raw_accel_in", 0.0))) < 0.02) and
              (float(locals().get("a_pos_max", 1.4)) >= 1.2)
            )
            longcontrol_slew = bool(causes.get("jerk_cap", False))
            eb_effect = bool(causes.get("zero_hold_gate", False) or
                             causes.get("eb_resume_floor", False) or
                             causes.get("launch_floor", False) or
                             causes.get("eb_soft", False))
            # downhill_coast: 내리막 힌트 + coast 상한/EB 영향
            road_status = "downhill"
            try:
              road_status = self._read_road_status_hint()
            except Exception:
              pass
            downhill_coast = (road_status == "downhill") and (
              engine_brake_on or
              (float(locals().get("COAST_ONLY_MAX", 0.60)) <= 0.65 and float(locals().get("accel_capped", 0.0)) >= float(locals().get("COAST_ONLY_MAX", 0.60)) - e-3)
            )

            if planner_zero:            self._cause_counts["planner_zero"] += 1
            if longcontrol_slew:        self._cause_counts["longcontrol_slew"] += 1
            if eb_effect:               self._cause_counts["eb_effect"] += 1
            if downhill_coast:          self._cause_counts["downhill_coast"] += 1
            if causes.get("a_pos_cap"): self._cause_counts["a_pos_cap"] += 1
            if causes.get("jerk_cap"):  self._cause_counts["jerk_cap"] += 1
            if causes.get("tr_bias_limit"): self._cause_counts["tr_bias_limit"] += 1
            self._cause_dirty = True

            # 4) 이벤트 JSONL (KST)
            self._cause_write_jsonl("stall_events.jsonl", {
              "ts_event": datetime.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
              "t": now_s,
              "v_kph": float(v_kph),
              "engine_brake_on": bool(engine_brake_on),
              "road_status": road_status,
              "dominant": causes.get("dominant"),
              "planner_zero": bool(planner_zero),
              "longcontrol_slew": bool(longcontrol_slew),
              "eb_effect": bool(eb_effect),
              "downhill_coast": bool(downhill_coast),
              "a_pos_cap": bool(causes.get("a_pos_cap")),
              "jerk_cap": bool(causes.get("jerk_cap")),
              "tr_bias_limit": bool(causes.get("tr_bias_limit")),
              "dbg": causes.get("_dbg", {})
            })

          # 5) 요약 JSON 주기 저장
          self._cause_write_summary()
        except Exception:
          # 로깅 관련 에러는 주행 영향 없도록 무시
          pass
        # ================================================================ #

        # ---------- Accel Zero 로깅 ----------
        def _ensure_stall_dir():
            return _ensure_day_dir() if LOG_ACCEL_ZERO else None

        def _stall_write(fname, data):
            if LOG_ACCEL_ZERO: _write_jsonl(getattr(self, "_stall_log_dir", None), fname, data)

        zero_hold_window = (self._eb_release_t >= 0.0) and ((now_s - self._eb_release_t) <= 0.35)

        snap = {
            "t": now_s,
            "is_highway": bool(is_highway),
            "v_kph": float(v_kph),
            "v_target": float(v_target_kph) if v_target_kph is not None else None,

            # 가속 파이프라인 값들
            "raw_in": float(raw_accel_in),
            "scaled": float(scaled_accel),
            "slewed": float(accel_slewed),
            "capped": float(accel_capped),

            # 제한/제어 상태
            "a_max": float(a_max),
            "a_pos_max": float(a_pos_max),
            "a_neg_max": float(a_neg_max),
            "jerk_floor": float(jerk_floor),
            "jerk_max": float(jerk_max),

            # 윈도우/상태 플래그들 (왜 가속이 눌렸는지 판단용)
            "launch": bool(city_launch_window),                # 도심 출발 부스트/런치 구간인지
            "go_window": bool(go_window),                      # 앞차 출발 따라가기 활성 창
            "under_asst": bool(self._under_asst_on),           # 업힐 언더스피드 보조 켜짐
            "eb_effective_on": bool(eb_effective_on),          # EB/스티키/gap-coast로 양가속 억제 중인지
            "gap_coast_on": bool(gap_coast_on),                # 간격 넉넉 → 코스팅 모드인지
            "downhill_effective": bool(getattr(self, "downhill_effective", False)),
            "zero_hold_window": bool(zero_hold_window),        # 브레이크 막 뗀 직후 안전 완충인지

            # 운전자/차량 입력
            "brake_pedal": bool(brake_pedal),
            "brake_light": bool(brake_light),

            # 의도 플래그
            "go_grace_active": bool(go_grace_active),          # '이제 가도 돼' 판단 직후 안전 그레이스
            "EB_on": bool(engine_brake_on),                    # DF 엔진브레이크 활성 신호

            # 부스트/표시 관련
            "boost_pct": float(boost_pct),
            "auto_boost": float(getattr(self, "_auto_boost_scale", 1.0)),
            "ui_status": status,
            "ui_target_norm": float(target_norm),

            # 환경 힌트
            "road_status": road_status,
        }

        if LOG_ACCEL_ZERO:

            # near-zero 가속 판정 (예외 안전 가드)
            try:
                near_zero_accel_log = (STALL_NEG_THRESH < float(accel_capped) <= STALL_POS_THRESH)
            except Exception:
                near_zero_accel_log = False

            # ===================== [ ACCEL RESUME BOOST TUNING CONST ] =====================
            # 오픈로드에서 "이제 가야 하는데 아직도 멍때림" 상태(stall_demand_openroad = True)일 때만 쓰는 부스트.
            #
            # 1) jerk 완화(초기 재가속 응답 빨리 올리기)
            #    - jerk_max(가속 변화율 상한)을 최소 이 값까지 끌어올린다.
            #    - jerk_floor(바닥 jerk)도 살짝 올려서 accel slewing이 너무 느리게 시작하지 않게 한다.
            RESUME_JERK_MAX_MIN = 1.8  # m/s^3 이상은 허용해줘. (보통 ~1.0~1.2였던 것보다 적극적)
            RESUME_JERK_FLOOR_MIN = 1.2  # m/s^3. 너무 낮은 jerk_floor면 accel이 천천히만 기어오르므로 바닥을 올림.

            # 2) 킥 가속 바닥
            #    - planner_zero(플래너가 0 가속이라고 주장)인데 stall_demand_openroad도 True이면
            #      최소 가속 바닥을 더 세게 준다.
            STALL_KICK_ACCEL_OPENROAD_STRONG = 0.60  # m/s^2, 기본 0.40보다 세게. (≈2.16 km/h/s 정도)

            # 3) EB 해제 조건
            #    - EB(엔진브레이크/감속 끌기) 잔류가 켜져 있으면 초반 1~2초 동안 가속이 너무 굼뜸.
            #      stall_demand_openroad면 EB를 강제로 내려줌.
            #    - 이때 기록용 타임스탬프를 남겨서 UI나 로그에서 "우리가 EB 강제해제했다" 흔적 볼 수 있게 함.

            # 오픈로드(앞차 없어도)에서 "가야 하는데 안가는" 상황:
            #  - 크루즈 목표속도 존재
            #  - 현재 속도가 타겟보다 확실히 느림
            #  - 운전자가 브레이크로 막고 있는 건 아님
            #  - 완전 정지(런치 구간)는 제외, 주행 중 멍때림만 잡고 싶음
            #
            # speed_err_th:
            #   1 km/h 또는 목표속도의 2% 중 더 큰 값으로 문턱을 둬서
            #   고속 순항 중 약간의 오차로는 멍때림으로 안 찍히게 함
            """speed_err_th = max(1.0, 0.02 * float(v_target_kph or 0.0))
            stall_demand_openroad = (
                    (v_target_kph is not None) and
                    (speed_err is not None) and
                    (speed_err > speed_err_th) and
                    (v_kph > 5.0) and
                    (not brake_pedal)
            )

            self.stallDemandOpenroad = bool(stall_demand_openroad)"""

            #
            # --- STALL / 멍때림 감지 (개선버전) ---
            #
            # 목표:
            #  1) 신호출발/저속(2~6 km/h)에서도 "안 나감"을 잡는다.
            #  2) gap_coast_on 때문에 매 프레임 리셋되는 문제를 완화한다.
            #  3) hold_ok가 한 번 True가 되면 짧게라도 래치해서
            #     복구 킥(가속 바닥 / EB해제)이 확실히 실행되게 한다.
            #  4) v_target_kph / speed_err가 애매한 planner_zero 상황도 커버한다.
            #

            STALL_MIN_V_KPH        = 2.0   # 기존 8.0 → 2.0 : 정지 직후의 진짜 "멍때림"도 감지
            STALL_SPEED_ERR_ABS_K  = 1.0   # 최소 1 km/h 이상 차이
            STALL_SPEED_ERR_PCT    = 0.02  # 또는 타겟의 2% 이상 차이
            STALL_ACCEL_NEAR_ZERO  = 0.05  # m/s^2 이하이면 사실상 엑셀 안 밟는다고 간주
            STALL_MIN_HOLD_S       = 1.2   # 연속 유지 시간 문턱
            STALL_LATCH_KEEP_S     = 2.0   # 한 번 멍때림으로 인정하면 최소 이 시간은 강제 킥 허용

            now_s = sec_since_boot()

            # (1) 속도차 임계값 계산 (타깃이 있을 때만 의미)
            speed_err_th = max(
                STALL_SPEED_ERR_ABS_K,
                STALL_SPEED_ERR_PCT * float(v_target_kph or 0.0)
            )

            # (2) 일반적인 "뒤쳐지고 있는데 안 밟음" 케이스
            stall_now_openroad_raw = (
                (v_target_kph is not None) and
                (speed_err is not None) and
                (speed_err > speed_err_th) and           # 충분히 뒤쳐짐
                (v_kph > STALL_MIN_V_KPH) and             # 그냥 완전 정지는 제외(2km/h 미만은 제외)
                (not brake_pedal) and                     # 운전자가 막고 있는 게 아님
                (abs(accel_capped) <= STALL_ACCEL_NEAR_ZERO)  # 가속 거의 0
            )

            # (3) planner_zero / 목표속도 불명 but 진짜 나가야 하는데 안 나감
            #     (예: 신호 풀렸는데 accel=0으로 얼어붙음)
            # intent_go_flag / go_window / city_launch_window 같은
            # "지금 출발해야 해" 류 신호가 이미 위쪽 로직에 있다면 활용.
            stall_now_planner_zero_raw = (
                (v_kph > STALL_MIN_V_KPH) and
                (not brake_pedal) and
                (abs(accel_capped) <= STALL_ACCEL_NEAR_ZERO) and
                (
                    getattr(self, "_go_after_lead_active", False) or
                    city_launch_window or
                    intent_go_flag or
                    getattr(self, "_stall_force_go_window", False)
                )
            )

            stall_now_raw_any = (stall_now_openroad_raw or stall_now_planner_zero_raw)

            # (4) gap_coast_on은 "저속 완전 여유 추종이라 일부러 안 밟는 중"일 때만 예외로 쳐서 오발 킥 방지.
            #     고속이나 교통 풀리는 타이밍까지 무조건 면제하면 항상 리셋돼서 교착을 못 푼다.
            if gap_coast_on and (v_kph < 25.0):
                stall_now_raw_any = False

            # (5) 히스테리시스 타이머 (_stall_or_t0)
            if stall_now_raw_any:
                # 타이머 시작 or 유지
                if not hasattr(self, "_stall_or_t0") or (self._stall_or_t0 < 0.0):
                    self._stall_or_t0 = now_s
            else:
                # stall_raw가 끊기면 즉시 리셋하지 않고,
                # 이미 래치된 경우는 유지해줘야 한다.
                if not getattr(self, "_stall_latched", False):
                    self._stall_or_t0 = -1.0

            # hold_ok: raw 상태가 STALL_MIN_HOLD_S 이상 연속으로 유지됐는지?
            hold_ok = (
                hasattr(self, "_stall_or_t0") and
                (self._stall_or_t0 >= 0.0) and
                ((now_s - self._stall_or_t0) >= STALL_MIN_HOLD_S)
            )

            # (6) 래치 로직: 한 번 hold_ok 되면 일정 시간 동안은 유지
            if hold_ok and not getattr(self, "_stall_latched", False):
                self._stall_latched = True
                self._stall_latched_t0 = now_s

            stall_latch_alive = (
                getattr(self, "_stall_latched", False) and
                ((now_s - getattr(self, "_stall_latched_t0", now_s)) <= STALL_LATCH_KEEP_S)
            )

            # 래치 수명 끝났으면 자동 해제
            if getattr(self, "_stall_latched", False) and not stall_latch_alive:
                self._stall_latched = False

            stall_demand_openroad = bool(hold_ok or stall_latch_alive)

            # 외부/다른 모듈에서 읽을 수 있게 전달
            self.stallDemandOpenroad = bool(stall_demand_openroad)

            # === RESUME BOOST TRIGGER =========================================
            # stall_demand_openroad = True 라는 건
            # "도로가 열려 있고, 브레이크도 안 밟았고, 목표 속도와 실제 속도 차이가 큰데
            #  가속이 제대로 안 나오고 그 상태가 1.2초 이상 지속됨" 을 의미.
            #
            # 이 경우 초반 복귀 가속이 너무 굼뜨는 현상을 줄이기 위해
            #   1) EB 잔류 강제 해제
            #   2) jerk 상한/바닥 완화
            #   3) 킥 가속 바닥 상향
            #
            resume_boost_active = stall_demand_openroad    # "진짜 멍때림"이라고 인정한 상황만 부스트 모드로 들어간다

            # ------------------------------------------------------------------
            # (1) EB 잔류 강제 해제
            # EB가 아직 켜져 있으면 초반에 accel_capped가 0.3~0.4 m/s^2에서 버벅.
            # "이제 가야 해" 상황이면 EB를 끊어버리자.
            if resume_boost_active and eb_effective_on:  # EB를 강제로 False로 내려서 엔진브레이크 잡아끄는 꼬리 힘을 끊어준다.
                eb_effective_on = False
                # 선택사항: 로그용 타임스탬프 찍기
                try:
                    self._eb_forced_release_t = now_s
                except Exception:
                    pass

            # ------------------------------------------------------------------
            # (2) jerk 제한 완화
            # jerk_floor / jerk_max 는 이 루프 위쪽에서 계산되어 왔을 거야.
            # 여기서 최소 한도만 올려줘서 accel slewing이 좀 더 빠르게 치고 올라갈 수 있게 함.
            # jerk_max / jerk_floor를 최소값 이상으로 끌어올려서
            # accel slewing이 0.3~0.4 m/s²에서 더 빠르게 0.5~0.6 m/s² 이상으로 치고 올라갈 수 있게 한다.
            if resume_boost_active:
                try:
                    jerk_max = max(jerk_max, RESUME_JERK_MAX_MIN)
                    jerk_floor = max(jerk_floor, RESUME_JERK_FLOOR_MIN)
                except Exception:
                    # 만약 jerk_max / jerk_floor 가 아직 안 정의된 스코프라면
                    # 그냥 조용히 패스 (안 터지게)
                    pass

            # ------------------------------------------------------------------
            # (3) 킥 가속 강화
            # planner_zero 상황(planner가 raw 가속 = 0.0 내고 있음)에선
            # 기존 STALL_KICK_ACCEL_OPENROAD(보통 ~0.40 m/s²)를 넣어줬을 거야.
            # stall_demand_openroad까지 True면 "확실히 가야 해"니까 그 바닥을 더 세게 준다.
            #
            # 아래 로직은 기존 stall-kick/launch 쪽 코드 근처에 들어갈 수 있게
            # accel_capped 바닥 보정 변수를 준비하는 식으로 작성.
            planner_zero = (
                    (scaled_accel <= 0.02) and
                    (a_pos_max >= 1.3) and
                    ((jerk_max - jerk_floor) >= 0.05) and
                    (not eb_effective_on)  # EB 이미 위에서 강제로 False 처리될 수 있음
            )

            stall_kick_floor = 0.0
            if planner_zero and resume_boost_active:
                # 오픈로드 멍때림 복구 부스트 버전
                stall_kick_floor = STALL_KICK_ACCEL_OPENROAD_STRONG # 기존 planner_zero 킥(보통 0.40 m/s²)을 stall 상황에선 0.60 m/s²까지 상향
            elif planner_zero:
                # 기존 기본 킥 (네가 쓰던 값, 예: 0.40 m/s^2)
                stall_kick_floor = max(stall_kick_floor, 0.40)

            # stall_kick_floor 가 양수면 accel_capped 바닥을 끌어올림
            if stall_kick_floor > 0.0:
                try:
                    accel_capped = max(accel_capped, stall_kick_floor) # 실제 출력 바닥을 올려준다
                except Exception:
                    pass

            # ----------------------------------------------------------------------


            # 우리가 방금 구한 값을 CarInterface 쪽 snapshot에도 실시간 반영
            # 이렇게 하면 controlsd.py 어디서든 self.CI.controlsState.stallDemandOpenroad 로 읽을 수 있음
            ci = getattr(self, "CI", None)

            if ci is not None and hasattr(ci, "controlsState"):
                try:
                    ci.controlsState.stallDemandOpenroad = bool(stall_demand_openroad)
                except Exception:
                    pass

            # 최종 스톨 판정:
            #  - 원래 intent_go_flag (앞차/플래너/언더어시스트 등 "지금 가야 해" 의도)
            #  - 또는 위의 stall_demand_openroad (앞차 없어도 명백히 가속해야 하는 상황)
            stall_now_log = (
                near_zero_accel_log and
                (intent_go_flag or stall_demand_openroad) and
                (not brake_pedal)
            )

            if stall_now_log and not getattr(self, "_stall_active", False):
                self._stall_log_dir = _ensure_stall_dir()
                self._stall_active = True
                self._stall_t0 = now_s
            if getattr(self, "_stall_active", False):
                try:
                    if hasattr(self, "_tag_stall_causes") and callable(self._tag_stall_causes):
                        causes = self._tag_stall_causes(
                            is_highway=is_highway, city_launch_window=city_launch_window, brake_now=brake_pedal,
                            engine_brake_on=engine_brake_on, zero_hold_plus=zero_hold_plus,
                            eb_release_t=self._eb_release_t,
                            now_s=now_s, after_gain=raw_accel_in * final_gain, tr_ctrl_bias=0.0,
                            after_bias=scaled_accel,
                            scaled_accel=scaled_accel, accel_slewed=accel_slewed, accel_capped=accel_capped,
                            a_max=a_max, a_pos_max=a_pos_max, a_neg_max=a_neg_max, COAST_ONLY_MAX=0.60,
                            jerk_floor=jerk_floor, jerk_max=jerk_max, soft_gain_pre=soft_gain_pre,
                            EB_RESUME_FLOOR=EB_RESUME_FLOOR, launch_floor=launch_floor,
                            desired_tr=desired_tr, tr_s=tr_s if 'tr_s' in locals() else None,
                            tr_error=None, lead_sticky=bool(lead_present),
                            under_asst_on=self._under_asst_on, boost_pct=boost_pct, eb_level=eb_level
                        )

                        # -----------------------------------------
                        # OPENROAD STALL 특화 라벨링
                        # 플래너가 명백히 accel을 안 주고 멍때리는 경우를
                        # "unknown" 대신 "planner_zero"로 태깅
                        # -----------------------------------------
                        try:
                            dom = causes.get("dominant", "unknown")
                            lead_press = bool(causes.get("lead_pressure", False))
                            jerk_cap = bool(causes.get("jerk_cap", False))
                            a_cap = bool(causes.get("a_pos_cap", False))

                            if (dom == "unknown"
                                    and stall_demand_openroad  # 열린 도로 멍때림 감지됐고
                                    and (float(raw_accel_in or 0.0) == 0.0)  # 플래너 요구가 0.0
                                    and not brake_pedal
                                    and not lead_press
                                    and not jerk_cap
                                    and not a_cap):
                                causes["dominant"] = "planner_zero"
                        except Exception:
                            pass

                    else:
                        causes = None
                except Exception:
                    causes = None

                # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
                # 여기서 "planner_zero" 강제 킥 넣는다
                # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
                try:
                    if causes is not None:
                        dom = causes.get("dominant", "unknown")

                        # 우리가 새로 집어넣은 라벨: planner_zero
                        # (= 플래너가 accel=0.0 으로 버티고 있는 멍때림 상황)
                        if dom == "planner_zero":
                            STALL_KICK_ACCEL_OPENROAD = 0.40  # m/s^2 정도 가속 요청
                            accel_capped = max(accel_capped, STALL_KICK_ACCEL_OPENROAD)

                            # 디버깅/온스크린 표시용
                            ui_status = "planner_zero_kick"

                            # snap에도 override를 반영해주고 싶다면 여기서 snap 수정
                            # (snap이 이 블록 위에서 만들어졌다고 가정)
                            snap["capped"] = float(accel_capped)
                            snap["ui_status"] = ui_status
                except Exception:
                    pass
                # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

                # 1) 즉시 스냅샷 기록
                _stall_write("accel_zero_snapshots.jsonl", snap)

                # 2) stall 구간 상세 기록 (원인 추정  왜 가속이 막혔는지 힌트)
                rec = dict(snap)
                if causes is not None:
                    rec["causes"] = causes

                # 사람 읽기 좋은 절대 시각(로컬 시간)
                try:
                    rec["ts_event"] = datetime.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")
                except Exception:
                    # 혹시 datetime 문제 나면 비워두되 필드는 남기자
                    rec["ts_event"] = None

                # 추가: 가속 억제 원인 힌트 묶어서 남김
                rec["stall_reason_hint"] = {
                    "downhill_effective": bool(getattr(self, "downhill_effective", False)),
                    "zero_hold_window": bool(zero_hold_window),
                    "eb_effective_on": bool(eb_effective_on),
                    "gap_coast_on": bool(gap_coast_on),
                    "under_asst": bool(self._under_asst_on),
                    "go_window": bool(go_window),
                    "city_launch_window": bool(city_launch_window),
                    "brake_pedal": bool(brake_pedal),
                    "intent_go_flag": bool(intent_go_flag),
                    "stall_demand_openroad": bool(stall_demand_openroad),
                }

                _stall_write("accel_zero_causes.jsonl", rec)

            if getattr(self, "_stall_active", False) and not stall_now_log:
                dur = max(0.0, now_s - (getattr(self, "_stall_t0", now_s)))
                rec = dict(snap)
                rec["stall_duration_s"] = float(dur)

                # 종료 시점에도 같은 힌트를 넣어서, 끝났을 때 어떤 상태였는지 복구 가능하게
                rec["stall_reason_hint"] = {
                    "downhill_effective": bool(getattr(self, "downhill_effective", False)),
                    "zero_hold_window": bool(zero_hold_window),
                    "eb_effective_on": bool(eb_effective_on),
                    "gap_coast_on": bool(gap_coast_on),
                    "under_asst": bool(self._under_asst_on),
                    "go_window": bool(go_window),
                    "city_launch_window": bool(city_launch_window),
                    "brake_pedal": bool(brake_pedal),
                    "intent_go_flag": bool(intent_go_flag),
                    "stall_demand_openroad": bool(stall_demand_openroad),  # ★ 추가 추천
                }

                _stall_write("accel_zero_stall_end.jsonl", rec)
                self._stall_active = False
                self._stall_t0 = -1.0
                self._stall_log_dir = None


        # ===================== [STALL RECOVERY: 멍때림 즉시 회복] =====================
        # 조건:
        #  - 브레이크 페달 X
        #  - 목표속도보다 확실히 느림(v_target - v_kph > 0.5 kph)
        #  - 파이프라인 최종 가속(accel_capped)이 사실상 0 (near-zero)
        #  - 플래너가 밀고 있거나(>PLANNER_PUSH_TH), 내리막 코스팅 강제 중
        try:
            near_zero_accel = (STALL_NEG_THRESH < float(accel_capped) <= STALL_POS_THRESH)
        except Exception:
            near_zero_accel = False
        under_target = (v_target_kph is not None) and (v_kph < (v_target_kph - 0.5))
        planner_push = (raw_accel_in is not None) and (raw_accel_in > PLANNER_PUSH_TH)
        kick_eligible = (
            (not brake_pedal) and
            near_zero_accel and
            under_target and
            (
                planner_push or
                getattr(self, "downhill_effective", False) or
                getattr(self, "_under_asst_on", False) or
                bool(getattr(self, "_go_after_lead_active", False))
            )
        )

        # ============================================================
        # HARD DRIVE LATCH (anti-zombie / anti-"멍때림")
        # ------------------------------------------------------------
        # 목표보다 확실히 느린데 accel이 0 근처로 눌려 있고,
        # planner는 가라고 하는데(=kick_eligible),
        # 차가 멍때리면 여기서 강제로 "지금은 반드시 밀어" 모드로 래치.
        #
        # 이 모드가 켜져 있는 동안:
        #  - accel_capped 는 최소 kick_floor_hold 이상으로 유지
        #  - jerk_floor / a_pos_max도 하한선 이상 확보
        #  - EB / gap_coast 같은 연비/편안함 제한은 일시적으로 무시
        # 해제 조건:
        #  - 브레이크 밟으면 즉시 해제
        #  - 속도 오차 거의 사라지면 해제
        #  - 타임아웃(약 2초) 지나면 해제
        # ============================================================

        DRIVE_LATCH_TIMEOUT_S = 2.0
        DRIVE_LATCH_SPEED_ERR_OK = 0.2   # kph 이하로 차이가 줄면 정상 복귀

        # 속도오차(kph)
        spd_err_now = 0.0
        if (v_target_kph is not None):
            spd_err_now = float(v_target_kph - v_kph)

        # 래치 상태 init
        if not hasattr(self, "_force_drive_mode"):
            self._force_drive_mode = False
            self._force_drive_t0 = -1.0

        # 래치 진입
        if (not self._force_drive_mode) and kick_eligible:
            self._force_drive_mode = True
            self._force_drive_t0 = now_s

        # 래치 해제 조건 체크
        if self._force_drive_mode:
            time_in_force = now_s - float(self._force_drive_t0)
            if brake_pedal \
               or (spd_err_now <= DRIVE_LATCH_SPEED_ERR_OK) \
               or (time_in_force >= DRIVE_LATCH_TIMEOUT_S):
                self._force_drive_mode = False
                self._force_drive_t0 = -1.0

        # ------------------------------
        # 이제 실제로 accel/jerk/a_pos_max를 수정
        # ------------------------------

        # 기본 kick 파라미터 (속도대역별 튜닝 그대로 재사용)
        if v_kph < 30.0:
            kick_debounce = 0.6
            kick_window  = 0.8
            kick_floor   = 0.22
            kick_jerk    = 1.20
            kick_cap_min = 1.25
        else:
            kick_debounce = 0.8
            kick_window  = 0.6
            kick_floor   = 0.20    # 0.18 → 0.20 살짝 상향
            kick_jerk    = 1.00
            kick_cap_min = 1.10

        # 기존 stall_kick_t0 / stall_kicked_t0 기반 단발 킥 로직 대신
        # 래치가 켜져 있으면 바로 floor 강제.
        if self._force_drive_mode:
            # jerk 하한
            try:
                jerk_floor = max(jerk_floor, kick_jerk)
            except NameError:
                pass

            # 양()가속 상한 캡이 너무 낮으면 조금 열어줌
            try:
                a_pos_max = max(a_pos_max, kick_cap_min)
            except NameError:
                pass

            # 실제 가속 바닥 강제
            accel_capped = max(accel_capped, kick_floor)

            # 내부 상태로도 표시해둬서 디버깅 가능하게
            self._stall_kick_active = True
            self._stall_kick_floor_eff = accel_capped
        else:
            # 래치 꺼진 경우: 기존 stall_kick_active 플래그/기억은 리셋
            self._stall_kick_active = False
            self._stall_kick_floor_eff = 0.0

        if v_kph <= STALL_KICK_MIN_SPEED:
            kick_debounce = STALL_KICK_DEBOUNCE_LOW
            kick_window = STALL_KICK_WINDOW_LOW
            kick_floor = STALL_KICK_MIN_ACCEL_LOW
            kick_jerk = STALL_KICK_JERK_FLOOR_LOW
        elif v_kph <= STALL_KICK_MAX_SPEED:
            kick_debounce = STALL_KICK_DEBOUNCE_MID
            kick_window = STALL_KICK_WINDOW_MID
            kick_floor = STALL_KICK_MIN_ACCEL_MID
            kick_jerk = STALL_KICK_JERK_FLOOR_MID

        # 디바운스: 멍때림이 일정 시간 지속될 때만 킥 무장
        if kick_eligible:
            if self._stall_kick_t0 < 0.0:
                self._stall_kick_t0 = now_s
            if (now_s - self._stall_kick_t0) >= kick_debounce and not self._stall_kick_active:
                self._stall_kicked_t0 = now_s
                self._stall_kick_active = True
                self._stall_kick_floor_eff = float(kick_floor)
        else:
            self._stall_kick_t0 = -1.0

        # 킥 활성 창: kick_window 동안 최소 가속/저크 바닥 보장
        if self._stall_kick_active and (now_s - self._stall_kicked_t0) <= kick_window:
            # 바닥 가속 보장(스케일전/후 둘 다 보호)
            after_gain = max(after_gain, self._stall_kick_floor_eff)
            scaled_accel = max(scaled_accel, self._stall_kick_floor_eff)
            try:
                jerk_floor = max(jerk_floor, kick_jerk)
            except NameError:
                pass
        else:
            # 창 종료
            if self._stall_kick_active and (now_s - self._stall_kicked_t0) > kick_window:
                self._stall_kick_active = False
                self._stall_kicked_t0 = -1.0
                self._stall_kick_floor_eff = 0.0
        # ======================================================================

        # 브레이크 들어오면 킥 즉시 종료(안전)
        if brake_pedal and self._stall_kick_active:
            self._stall_kick_active = False
            self._stall_kicked_t0 = -1.0
            self._stall_kick_floor_eff = 0.0

        # ============================================================
        # [COMMA PEDAL FLOOR OVERRIDE]
        # 콤마 페달이 "밟고 있다"고 판단되면 accel이 0 근처로 꺼지는 걸 금지.
        # 브레이크만이 최우선, 그 외 eco/gap_coast/EB 제한보다 운전 의도(페달)가 우선.
        # ------------------------------------------------------------
        # 1) 현재 브레이크 중이면 무시 (안전)
        # 2) 페달 pct 기반으로 최소 가속 플로어를 단계별로 만든다.
        #    예) pct  0~19  => floor 0.00 (아무것도 보장 X)
        #        pct 20~39  => floor 0.15 m/s^2
        #        pct 40~59  => floor 0.25 m/s^2
        #        pct >=60   => floor 0.35 m/s^2
        # 3) 저속일 땐 floor를 살짝 깎아서 과격한 튀어나감을 방지한다.
        # 4) 목표속도보다 이미 빠르거나 거의 다 왔으면 굳이 밀 필요 없으니 스킵.
        # ============================================================

        try:
            pedal_pct = float(getattr(self, "comma_pedal_target_pct", 0))
        except Exception:
            pedal_pct = 0.0

        # 속도 오차(목표보다 느린가? 느리면 밀어도 됨)
        speed_err_now = 0.0
        if (v_target_kph is not None):
            speed_err_now = float(v_target_kph - v_kph)

        need_push = (speed_err_now > 0.5)  # 목표보다 충분히 느리다 = 더 가야 할 이유 존재

        if (not brake_pedal) and need_push:
            pedal_floor = 0.0
            if pedal_pct >= 60.0:
                pedal_floor = 0.35
            elif pedal_pct >= 40.0:
                pedal_floor = 0.25
            elif pedal_pct >= 20.0:
                pedal_floor = 0.15

            # 저속( <10km/h )에서는 너무 세게 튀지 않도록 상한 완화
            if v_kph < 10.0:
                pedal_floor = min(pedal_floor, 0.25)

            # 이제 accel_capped가 이 바닥보다 작으면 끌어올린다.
            # -> 이게 바로 "멍때리지 마라" 우선순위
            if pedal_floor > 0.0:
                accel_capped = max(accel_capped, pedal_floor)

                # jerk / a_pos_max 하한도 같이 살짝 열어줘야 실제로 반영됨
                # stall_kick 때 하던 값들을 재사용한다 (안전한 수준)
                try:
                    jerk_floor = max(jerk_floor, 1.0)
                except Exception:
                    pass
                try:
                    # 고속이라고 너무 낮은 상한으로 막혀있으면 답답하니까 최소 1.1 보장
                    a_pos_max = max(a_pos_max, 1.10)
                except Exception:
                    pass

        # ---------- APPLY ----------
        # (launch 동안만) 양()가속 상한을 살짝 개방 (하드 맥스는 지킴)
        try:
            a_pos_max = min(STALL_A_POS_HARD_MAX,
                            a_pos_max * max(1.0, locals().get("pos_cap_gain", 1.0)))
        except NameError:
            pass

        # 최종 accel 적용. force_drive_mode면 위에서 accel_capped 이미 올려놨다.
        actuators.accel = float(min(a_pos_max, max(-a_neg_max, accel_capped)))

        # (멍때림 완화) 재출발 방해를 줄이기 위해 저속 경계 하향 (2025-10-30)
        LOW_SPEED_ANTI_BUMP_KPH = 12.0

        # (선택) 리드 근접 게이트 (조건을 더 보수적으로)
        near_lead_close = False
        try:
            _has_lead = bool(lead_present)
            _vr = float(v_rel) if v_rel is not None else None
            _dr = float(d_rel) if d_rel is not None else None
            _tr = float(tr_s) if tr_s is not None else None
            _ttc = (_dr / (-_vr)) if (
                        _has_lead and _vr is not None and _dr is not None and _vr < 0.0 and (-_vr) > 0.1) else None
            # 저속(≤8 kph)에서만 강하게, 그 외엔 완화 (2025-10-30)
            if v_kph <= 8.0:
                near_lead_close = bool(_has_lead and (
                        (_ttc is not None and _ttc < 1.6) or
                        (_dr is not None and _tr is not None and _dr < max(0.5, 0.85 * _tr))
                ))
            else:
                near_lead_close = bool(_has_lead and (_ttc is not None and _ttc < 1.2))

        except Exception:
            pass

        # (핵심) 근접-가드는 하드 0만(액추에이터) 적용, 내부 파이프라인은 건드리지 않음 (2025-10-30)
        if (v_kph <= LOW_SPEED_ANTI_BUMP_KPH) and (driver_brake or near_lead_close) \
                and not (go_window or go_grace_active or city_launch_window):
            if actuators.accel > 0.0:
                actuators.accel = 0.0

        # [SAFETY] 페달만 하드게이트, 브레이크등은 저속(<7kph) 무시
        if brake_pedal:
            if actuators.accel > 0.0:
                actuators.accel = 0.0
        self._accel_prev = float(actuators.accel)
        self._v_prev_kph = float(v_kph)
        self._eb_state_prev = bool(engine_brake_on)

    # ========================= EB 함수 종료 ================================= #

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
            model_speed = v_curvature * 0.7

            # 현재 속도보다 여유 있게 감속 개입 (3 m/s 여유)
            if model_speed < (v_ego - 3.0):
                self.curve_speed_ms = float(max(model_speed, MIN_CURVE_SPEED))
            else:
                self.curve_speed_ms = 255.

            if np.isnan(self.curve_speed_ms):
                self.curve_speed_ms = 255.

        else:
            self.curve_speed_ms = 255.

    # [크루즈 MAX 속도 설정] START ============================================================== #
    def cal_max_speed(self, frame: int, vEgo, sm, CS):
        """
        커브 제한 속도 계산을 cal_max_speed에 통합.
        - 커브 제한 하강을 '하강만 레이트 제한' + 소프트밴드로 부드럽게 적용
        - 커브 구간에서 횡가속(ay) 기반 최대 12% 추가 감속(CORNER_SLOW_PCT) 램프 적용
        - 운전자가 브레이크 직접 제어(+ 콤마페달 가속) 환경에서 고속 커브 진입시 '확 잡히는' 느낌 완화
        - 반환값/동작은 기존 cal_max_speed와 동일
        """
        from math import sqrt

        # 커브에서 약 10% 정도의 추가 감속을 적용하기 위한 상수값
        CORNER_SLOW_PCT = 0.12  # 최대 10% 추가 감속 (0.0~0.20 권장)
        CORNER_SLOW_MIN_AY = 0.8  # m/s^2: 이 수준의 횡가속부터 서서히 감속 시작
        CORNER_SLOW_MAX_AY = 2.0  # m/s^2: 여기서 10% 풀로 적용

        # ===== 1) 커브 기반 모델 속도 계산 + 하강만 레이트 제한 =====
        lateralPlan = sm['lateralPlan']
        if len(lateralPlan.curvatures) == CONTROL_N:
            curv = float(lateralPlan.curvatures[-1])

            # 기존 최대 횡가속 모델 (vEgo: m/s)
            a_y_max = 2.975 - vEgo * 0.0375
            v_curvature = sqrt(a_y_max / max(abs(curv), 1e-4))

            # 기존 민감도(유지)
            factor = 0.7
            model_speed = v_curvature * 0.7 * factor  # m/s

            # [CORNER-10%] 횡가속 기반 추가 감속 램프
            # ay_now = v^2 * |curv|
            ay_now = (vEgo * vEgo) * abs(curv)

            def _ramp_unit(x, lo, hi):
                if hi <= lo:
                    return 1.0 if x >= hi else 0.0
                t = (x - lo) / (hi - lo)
                return 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)

            slow_scale = _ramp_unit(ay_now, CORNER_SLOW_MIN_AY, CORNER_SLOW_MAX_AY)  # 0.0~1.0
            model_speed_adj = model_speed * (1.0 - CORNER_SLOW_PCT * slow_scale)

            # 제한 후보(없으면 255 유지): 현재속도 대비 3 m/s 여유가 있을 때만 제한
            if model_speed_adj < (vEgo - 3.0):
                target_ms = float(max(model_speed_adj, MIN_CURVE_SPEED))
            else:
                target_ms = 255.0
        else:
            target_ms = 255.0

        # 필터 상태 초기화
        if not hasattr(self, "_curve_ms_filt"):
            self._curve_ms_filt = target_ms

        # 제한 해제는 즉시 반영, 하강만 레이트 제한
        if target_ms >= 255.0:
            self._curve_ms_filt = 255.0
            self.curve_speed_ms = 255.0
        else:
            # 고속일수록 더 천천히 떨어지게 (km/h/s): 60→120km/h에서 7→5
            v_kph_now = vEgo * CV.MS_TO_KPH
            max_fall_kph_s = interp(v_kph_now, [60.0, 80.0, 120.0], [7.0, 6.0, 5.0])
            max_fall_ms_step = max_fall_kph_s * CV.KPH_TO_MS * DT_CTRL

            if self._curve_ms_filt > target_ms:
                self._curve_ms_filt = max(target_ms, self._curve_ms_filt - max_fall_ms_step)
            else:
                self._curve_ms_filt = target_ms

            self.curve_speed_ms = float(self._curve_ms_filt)

        # ===== 2) 도로 제한속도 모듈 조회 =====
        road_speed_limiter = get_road_speed_limiter()
        apply_limit_speed, road_limit_speed, left_dist, first_started, max_speed_log = \
            road_speed_limiter_get_max_speed(vEgo, self.is_metric)
        # apply_limit_speed: 클러스터 단위 (m/s→CLU 변환계수: self.speed_conv_to_clu)

        # 카메라 제한 과속 여부 계산(통일된 단위 사용)
        rl = road_speed_limiter.roadLimitSpeed
        if rl is not None:
            camSpeedFactor = clip(rl.camSpeedFactor, 1.0, 1.1)
            rl_ms = rl.camLimitSpeed * CV.KPH_TO_MS
            self.over_speed_limit = (rl.camLimitSpeedLeftDist > 0) and (0 < rl_ms * camSpeedFactor < (vEgo + 2.0))
        else:
            self.over_speed_limit = False

        # ===== 3) 커브 제한 적용 (소프트밴드로 부드럽게) → 클러스터 단위 계산 =====
        if self.slow_on_curves and SLOW_ON_CURVES and self.curve_speed_ms >= MIN_CURVE_SPEED:
            # 소프트밴드(km/h): 60→120km/h에서 6→9
            v_kph_now = vEgo * CV.MS_TO_KPH
            softband_kph = interp(v_kph_now, [60.0, 80.0, 100.0, 120.0], [6.0, 7.0, 8.0, 9.0])
            curve_limit_ms = float(self.curve_speed_ms + softband_kph * CV.KPH_TO_MS)

            # 크루즈 설정속도(v_cruise_kph)를 m/s로 변환 후 커브 제한과 최소 선택
            cruise_ms = self.v_cruise_kph * CV.KPH_TO_MS
            max_speed_ms = min(cruise_ms, curve_limit_ms)

            max_speed_clu = max_speed_ms * self.speed_conv_to_clu
            curv_limit_flag = True
        else:
            # 커브 제한 미적용: 단순히 크루즈 설정속도 사용
            max_speed_clu = self.kph_to_clu(self.v_cruise_kph)
            curv_limit_flag = False

        # ===== 4) 도로제한속도 적용 및 알림/초기화 =====
        min_set_speed_clu = self.kph_to_clu(V_CRUISE_MIN)
        if apply_limit_speed >= min_set_speed_clu:
            # 초기 진입 보정(단위 수정: CLU를 사용)
            if first_started:
                self.max_speed_clu = vEgo * self.speed_conv_to_clu  # ← 단위 일치

            # 최종 상한: 도로제한 vs 커브/크루즈
            max_speed_clu = min(max_speed_clu, apply_limit_speed)

            # 감속 알림 판단(단위 일치: vEgo[m/s] vs apply_limit_speed[CLU] → m/s로 환산)
            apply_limit_speed_ms = apply_limit_speed / max(1e-6, self.speed_conv_to_clu)
            if vEgo > apply_limit_speed_ms:
                if not self.slowing_down_alert and not self.slowing_down:
                    self.slowing_down_sound_alert = True
                    self.slowing_down = True
                self.slowing_down_alert = True
            else:
                self.slowing_down_alert = False
        else:
            self.slowing_down_alert = False
            self.slowing_down = False

        # ===== 5) 출력 갱신 =====
        self.update_max_speed(int(max_speed_clu + 0.5), CS, curv_limit_flag and (int(max_speed_clu) != 0))

        return road_limit_speed, left_dist, (max_speed_log or "")

    # [크루즈 MAX 속도 설정] END ============================================================ #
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
        # ⬇︎ 저속 힌트일 때 20 km/h로 한 번 세트
        try:
            is_highway_now = bool(self.sm['roadLimitSpeed'].isHighway)
        except Exception:
            is_highway_now = False
        self._maybe_set_lowspeed_cruise(is_highway_now)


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

                    # 막 활성화될 때도 조건 성립 시 20 km/h로 초기 세트
                    try:
                        is_highway_now = bool(self.sm['roadLimitSpeed'].isHighway)
                    except Exception:
                        is_highway_now = False
                    self._maybe_set_lowspeed_cruise(is_highway_now)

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
            try:
                acc = float(acc)
                if not math.isfinite(acc):
                    acc = 0.0
            except Exception:
                acc = 0.0
            actuators.accel = acc
            self.comma_pedal = max(0.0, min(100.0, (actuators.accel * 100.0)))
            # [SAFETY] 브레이크 페달 중엔 절대 가속 금지(1차 게이트)
            if getattr(CS, "brakePressed", False) and actuators.accel > 0.0:
                actuators.accel = 0.0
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

            # 호출부
            self.apply_engine_brake_level(
                actuators,
                is_highway=bool(self.sm['roadLimitSpeed'].isHighway),
                v_kph=float(CS.vEgo * 3.6),
                dt=0.02
            )
            # [SAFETY-POST] 브레이크 신호가 있는 한, 어떤 경로로도 가속이 살아남지 못하게 2차 게이트
            if getattr(CS, "brakePressed", False) and actuators.accel > 0.0:
                actuators.accel = 0.0
                self.comma_pedal = 0.0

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

            self.desired_curvature, self.desired_curvature_rate = get_lag_adjusted_curvature(
                self.CP, CS.vEgo,
                lat_plan.psis,
                lat_plan.curvatures,
                lat_plan.curvatureRates,
            )

            # -------- 코너 부스트 / 저속 프리로드 판정 --------
            #
            # 공통 아이디어:
            #   - desired_curvature 부호가 계속 같으면 "같은 방향으로 계속 돌고 있음"
            #   - 누적 시간으로 '안정된 코너'임을 본다.
            #   - 운전자가 직접 억지로 꺾는 중(CS.steeringPressed)면 절대 확대 안 함.
            #
            # 고속/중고속(L1/L2): 깊이/레이트까지 더 허용 (+30%, +50%)
            #   → 고속 램프 / 고속도로 곡률 유지 상황만.
            #
            # 저속 프리로드(low_speed_preload): "초입 굼뜸만 줄이기"
            #   → 시내·국도 저속 코너 진입에서 핸들이 먼저 잘 물려주게,
            #     하지만 스티어 한계(각/토크)는 안 풀어줌.
            #
            vkph = CS.vEgo * CV.MS_TO_KPH
            curv = self.desired_curvature
            curv_sign = 1.0 if curv > 0.0 else (-1.0 if curv < 0.0 else 0.0)

            # ===== 고속/중고속 부스트 누적 타이머 =====
            if (
                curv_sign != 0.0 and
                curv_sign == self._corner_last_sign and
                CC.latActive and
                (not CS.steeringPressed) and
                vkph > 40.0
            ):
                # 같은 방향으로 계속 굽고 있고, 조향은 우리가 맡은 상태
                self._corner_same_dir_time += DT_CTRL
            else:
                self._corner_same_dir_time = 0.0
            self._corner_last_sign = curv_sign

            # 곡률 절대값이 커질수록(반경 작을수록) 더 큰 부스트 허용.
            # 예시 스케일:
            CURV_TH_LVL1 = 0.0008   # 레벨1(약 +30%) 시작 곡률
            CURV_TH_LVL2 = 0.0012   # 레벨2(약 +50%) 시작 곡률 (더 타이트/램프급)

            boost_lvl1 = (
                (self._corner_same_dir_time > 0.15) and  # 약 150ms 이상 같은 방향 유지
                (abs(curv) > CURV_TH_LVL1) and
                (vkph > 60.0) and                       # 고속/중고속 영역
                (vkph < 150.0)
            )
            boost_lvl2 = (
                (self._corner_same_dir_time > 0.30) and  # 약 300ms 이상
                (abs(curv) > CURV_TH_LVL2) and
                (vkph > 80.0) and                        # 더 높은 속도/램프
                (vkph < 150.0)
            )

            # ===== 저속 프리로드 전용 누적 타이머 =====
            # 저속 코너(교차로 턴 등)에서 "초입 굼뜸"만 없애고 싶다.
            #  - 속도대: 대략 15~40 km/h
            #  - 조향 같은 방향으로 최소 50~100ms 이상 유지
            #  - 운전자 개입 없을 때만
            #  - 여기서는 '깊게 더 꺾기' 허용 안 함 (그건 위험)
            if (
                curv_sign != 0.0 and
                curv_sign == self._lowspd_last_sign and
                CC.latActive and
                (not CS.steeringPressed) and
                vkph > 15.0 and    # 완전 정지/크리핑은 제외
                vkph < 40.0        # 시내/국도 중저속 코너 영역
            ):
                self._lowspd_same_dir_time += DT_CTRL
            else:
                self._lowspd_same_dir_time = 0.0
            self._lowspd_last_sign = curv_sign

            LOWSPD_CURV_TH = 0.0010  # 저속에서도 "확실히 코너다"라고 볼 곡률
            low_speed_preload = (
                (self._lowspd_same_dir_time > 0.05) and   # ~50ms 이상 한 방향으로 굽기 시작
                (abs(curv) > LOWSPD_CURV_TH) and
                (vkph > 15.0) and
                (vkph < 40.0) and
                CC.latActive and
                (not CS.steeringPressed)
            )

            # LatControlTorque 쪽에 부스트/프리로드 힌트 내려주기
            #  - boost_lvl1 / boost_lvl2 : 중/고속 코너에서 깊이/각속도 한계까지 살짝 열어줌
            #  - low_speed_preload      : 저속 코너 초입에서만 "굼뜸 방지 킥"만 줌
            #  - curv_sign              : 어느 방향(좌/우)로 힘을 줄건지
            if hasattr(self.LaC, "update_corner_boost_state"):
                self.LaC.update_corner_boost_state(
                    boost_lvl1,
                    boost_lvl2,
                    low_speed_preload,
                    curv_sign,
                )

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

        # 횡가속도 비례 기본 토크
        desired_torque = latAccelFactor * lateral_acceleration

        # 이전 토크 방향 기준 마찰 보상 (+/-)
        sign_prev = 1 if steering_torque_prev >= 0 else -1
        friction_compensation = friction * sign_prev

        # 마찰 보상 적용
        steering_torque_cmd = desired_torque - friction_compensation

        # 최대 토크 제한
        steering_torque_cmd = max(-max_torque, min(max_torque, steering_torque_cmd))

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

        # ★ 여기가 핵심: 우리가 계산한 stall_demand_openroad 를 캡넙 메시지에 싱크
        try:
            dat.controlsState.stallDemandOpenroad =bool(self.stallDemandOpenroad)
        except Exception:
            # 필드가 capnp에 없으면 여기서 예외나올 수 있음
            pass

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
        controlsState.commaPedalPercent = float(getattr(self, "comma_pedal_target_pct", 0.0))
        #print(f"comma_pedal={self.comma_pedal:.2f}")

        # is highway check (20250909)
        controlsState.isHighway = bool(self.sm['roadLimitSpeed'].isHighway)
        #  accel force zero (20250914)
        controlsState.forceAccelZero = bool(self.sm['dynamicFollowData'].forceAccelZero)
        controlsState.engineBrakeLevel = int(Params().get("EngineBrakeLevel", encoding="utf8"))
        # accel zero status (20251028)
        controlsState.stallDemandOpenroad = bool(self.stallDemandOpenroad)
        # comma pedal status (20251017)
        controlsState.commaPedalStatus = self.commaPedalStatus
        # Road status (20251022)
        controlsState.roadStatus = self.roadStatus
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

        # publish 한 그대로를 CarInterface에도 다시 복사해서
        # "source of truth"를 동일하게 유지 (디버그/로깅 일관성)
        try:
            self.CI.controlsState = dat.controlsState
        except Exception:
            pass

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