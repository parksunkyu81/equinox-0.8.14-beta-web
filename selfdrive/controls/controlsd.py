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
from collections import Counter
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

# === 임시 스위치: 차량이 임시 멍때리는 현상이 발생할때 가속 복귀 기능  === (2025-11-12)
tripwireStallWhenMoving = False

class Controls:

    def kph_to_clu(self, kph):
        speed_conv_to_clu = CV.MS_TO_KPH if self.is_metric else CV.MS_TO_MPH
        return int(kph * CV.KPH_TO_MS * speed_conv_to_clu)

    def _go_tracker_params(self):
        return {
            "present_ttl_s": 0.18,  # 0.35 → 0.18
            "prob_min": 0.15,  # 0.20 → 0.15
            "drel_rise_th": 0.03,  # 0.05 → 0.03
            "vrel_th": 0.003,  # 0.004 → 0.003
        }

    # ==== [SAFE GUARDS · Controls] ==============================================
    def _refresh_planner_hints(self, *args, **kwargs):
        """
        일부 브랜치에서 호출하지만 정의가 없을 수 있는 훅을 안전 무시.
        """
        return None

    def _safe_now_s(self):
        try:
            from common.realtime import sec_since_boot
            return float(sec_since_boot())
        except Exception:
            import time as _t
            return float(_t.monotonic())

    def _ensure_runtime_defaults(self):
        """
        주기적으로 불러도 무해한 '기본값 보장' 가드.
        예외로 루프가 보수 경로로 빠지지 않게 최소 속성들을 항상 확보.
        """
        # 콤마페달/표시 관련
        if not hasattr(self, "_ui_pedal_pct"): self._ui_pedal_pct = 0.0
        if not hasattr(self, "_ui_pedal_up_rate"): self._ui_pedal_up_rate = 150.0
        if not hasattr(self, "_ui_pedal_down_rate"): self._ui_pedal_down_rate = 300.0

        # stall 펄스 자동 종료 타이머(있으면 유지, 없으면 비활성)
        now_s = self._safe_now_s()
        if getattr(self, "stallDemandOpenroad", False):
            t0 = getattr(self, "_stall_openroad_pulse_t0", None)
            hold_s = float(getattr(self, "_STALL_PULSE_HOLD_S", 0.80))  # 기본 0.80s 유지
            if (t0 is None) or (now_s - float(t0) >= hold_s):
                self.stallDemandOpenroad = False

    # (권장) 메인 루프(주기 실행 지점)에서 한 줄로 호출:
    #   self._ensure_runtime_defaults()
    # ============================================================================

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
        p = self._go_tracker_params()
        present_ttl_s = p["present_ttl_s"]
        prob_min = p["prob_min"]
        drel_rise_th = p["drel_rise_th"]
        vrel_th = p["vrel_th"]

        self.cam_lead = CameraLeadTracker(
            prob_min=prob_min,
            vrel_th=vrel_th,
            drel_rise_th=drel_rise_th,
            present_ttl_s=present_ttl_s,
            vkph_go_max=15.0
        )
        # === EB/GO tune state (anti-flap & soft-kick) ===
        self._eb_on_prev = False
        self._eb_last_end_t = -1.0
        # hysteresis windows (s)
        self._EB_MIN_REENTER_S = 0.80
        self._SOFT_RELEASE_KICK_WINDOW_S = 0.60
        self._SOFT_RELEASE_KICK_ACCEL = 0.32

        # EB 디바운스(최소 지속/최소 OFF) 추가
        self._eb_last_start_t = -1.0
        self._EB_MIN_ON_S = 0.50  # EB ON 최소 지속
        self._EB_MIN_OFF_S = 0.80  # EB OFF 후 재진입 최소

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

        # --- UI 콤마페달 퍼센트 슬루(상승 50% 가속) ---
        # 화면에 보이는 퍼센트만 빠르게(상승 150 %/s) 반응하도록 별도 상태를 둔다.
        # 주행 제어에는 영향 X (표시 전용).
        self._ui_pedal_pct = 0.0          # 화면에 표시될 퍼센트(0~100)
        self._ui_pedal_up_rate = 150.0    # %/s, 기존 100 가정 → +50% 빠르게
        self._ui_pedal_down_rate = 300.0  # %/s, 하강은 보기 좋게 더 빠르게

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

        self.comma_pedal_target = 0.0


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

        # 콤마 페달 상태 비정상 동작 최후 보정 (2025-10-31)
        self.stallDemandOpenroad = False

        # -------- Stall 원인 카운터/요약 로거 --------
        # 누적 카운터(프로세스 생존 동안 누적; 요약 JSON은 주기적으로 저장)
        # Counter() 또는 dict()가 되어야 정상 집계/덤프가 가능
        self._cause_counts = Counter()
        self._cause_last_flush_s = 0.0
        self._cause_day_dir = None
        self._cause_dirty = False

        # --- 가속중 멍때림 직결 트립와이어 상태 ---
        self._tw_hist = []  # (t, v_ego, accel_des, pedal)
        self._TW_MIN_V_START = 3.5  # m/s (≈12.6 km/h)
        self._TW_MIN_SINCE_GO = 1.5  # s
        self._TW_WIN_S = 1.20  # s
        self._TW_DV_MAX = 0.12  # m/s
        self._TW_PEDAL_MIN = 0.1
        self._TW_ACCEL_MIN = 0.22  # m/s^2
        self._TW_DEMAND_MIN = 0.70  # 비율
        self._TW_CONSEC_REQ = 2  # 연속 창 수
        self._TW_COOLDOWN_S = 5.0  # s
        self._STALL_PULSE_HOLD_S = 0.80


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
            # 원인 태깅 누락 방지: dominant/gates 없으면 보강
            if ("dominant" not in row) and hasattr(self, "_tag_stall_causes") and callable(self._tag_stall_causes):
                try:
                    row.update(self._tag_stall_causes())
                except Exception:
                    row.setdefault("dominant", "unknown")
            with open(os.path.join(d, fname), "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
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

        # --- launch_floor 완화 게이트(의도/여유가 있으면 launch_floor로 라벨링하지 않음) ---
        # 이 함수 스코프 안에는 intent/여유 신호가 직접 없으므로, 보수적으로 추정:
        #  - jerk 여유, a_pos 여유, EB-Resume 해제 상태에서 after_gain이 바닥 근처라면 '출발 의도'로 취급

        import math

        finite_ok = all(
            math.isfinite(v) for v in (jerk_max, jerk_floor, a_pos_max, scaled_accel, EB_RESUME_FLOOR, zero_hold_plus)
        )

        _relaxed_launch = (
                (jerk_max - jerk_floor) >= 0.05 and
                (a_pos_max >= 1.30) and
                (scaled_accel <= max(EB_RESUME_FLOOR, zero_hold_plus) + 0.02)
        )
        if _relaxed_launch:
            launch_floor_hit = False

        # 지배적 원인(dominant) 간단 선정(우선순위)
        dominant = None
        if brake_gate:
            dominant = "brake_active"
        elif zero_hold_gate:
            dominant = "zero_hold_gate"
        elif jerk_cap:
            dominant = "jerk_cap"
        elif a_pos_cap:
            dominant = "a_pos_cap"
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

    def _lead_present_from_model(self) -> bool:
        """
        modelV2 기반 '앞차 존재' 여부만 판단 (파라미터 없음).
        - leadsV3가 있으면 우선 사용, 없으면 구버전 leads 사용
        - 가장 확률(prob)이 높은 리드만 고려
        - x(거리)와 vRel(상대속도)에 간단한 sanity 필터 적용
        튜닝값(옵션, 없으면 기본값 사용):
          self._LEAD_PROB_TH      (default 0.50)
          self._LEAD_X_MAX        (default 120.0 m)
          self._LEAD_VREL_ABS_MAX (default 50.0 m/s)
        """
        prob_th = float(getattr(self, "_LEAD_PROB_TH", 0.50))
        x_max = float(getattr(self, "_LEAD_X_MAX", 120.0))
        vrel_abs_max = float(getattr(self, "_LEAD_VREL_ABS_MAX", 50.0))

        try:
            mv2 = self.sm['modelV2']  # SubMaster에 'modelV2' 구독되어 있어야 함
            leads = getattr(mv2, 'leadsV3', None)
            if not leads:
                leads = getattr(mv2, 'leads', None)
            if not leads:
                return False

            best_prob = 0.0
            for ld in leads:
                prob = float(getattr(ld, 'prob', 0.0))
                x = float(getattr(ld, 'x', 9e9))
                v_rel = float(getattr(ld, 'vRel', getattr(ld, 'v', 0.0)))

                # 앞에 있고(0<x), 너무 멀지 않고, 상대속도도 비정상적이지 않은 후보만
                if not (0.0 < x <= x_max):
                    continue
                if abs(v_rel) > vrel_abs_max:
                    continue

                if prob > best_prob:
                    best_prob = prob

            return bool(best_prob >= prob_th)
        except Exception:
            return False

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
            try:
                acc = float(acc)
                if not math.isfinite(acc):
                    acc = 0.0
            except Exception:
                acc = 0.0

            #actuators.accel = acc
            #self.comma_pedal = max(0.0, min(100.0, (actuators.accel * 100.0)))

            actuators.accel = acc

            # --- helper margins for planner-zero detection & lead departure ---
            # a_pos_max: 방금 위에서 받아온 PID 가속 상한
            #try:
            #    a_pos_max = float(pid_accel_limits[1])
            #except Exception:
            #    a_pos_max = 1.6

            # 최종 가속을 상한으로 정규화 → 0.0~1.25 범위
            #self.comma_pedal_target = max(0.0, min(1.25, float(actuators.accel) / max(1e-3, a_pos_max)))

            try:
                a_pos_max = float(pid_accel_limits[1])
            except Exception:
                a_pos_max = 1.6

            # UI 착시 방지: 프레임 pos_limit가 과소일 때는 넉넉한 기준으로 정규화
            # 진짜로 상한이 낮아서 천천히 가고 있다. 정직하게 보여준다.(2025-11-12)
            a_pos_ref = max(a_pos_max, 0.80)   # m/s^2 기준 하한
            self.comma_pedal_target_raw = float(actuators.accel)   # 절대값(로그용)
            self.comma_pedal_target = max(0.0, min(1.25, self.comma_pedal_target_raw / max(1e-3, a_pos_ref)))

            # [DEBUG] 페달 100% 근처인데 체감 가속이 더딘 프레임 로깅 (2025-11-12)
            try:
                v_err = max(0.0, float(getattr(self.LoC, "v_pid", CS.vEgo)) - float(CS.vEgo))
                if (self.comma_pedal_target >= 0.99) and (v_err >= 0.30):
                    # 파일 로깅 (/data/openpilot/eb_logs/pedal100_but_slow_gain.log)
                    import os, json
                    from datetime import datetime  # KST는 파일 상단에서 선언됨
                    log_dir = "/data/openpilot/eb_logs"
                    os.makedirs(log_dir, exist_ok=True)
                    rec = {
                        "ts": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                        "event": "PEDAL100_BUT_SLOW_GAIN",
                        "accel": float(actuators.accel),
                        "accel_max": float(a_pos_max),
                        "state": str(self.LoC.long_control_state),
                        "v_err": float(v_err),
                        "v_kph": float(CS.vEgo * 3.6),
                    }
                    with open(os.path.join(log_dir, "pedal100_but_slow_gain.log"), "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass


            # jerk 여유: LoC에 노출된 값이 있으면 사용, 없으면 안전 기본값
            jerk_floor = getattr(self.LoC, "jerk_min", 1.0)
            jerk_max = getattr(self.LoC, "jerk_max", 1.5)
            jerk_margin_ok = ((jerk_max - jerk_floor) >= 0.05)
            accel_headroom = (a_pos_max >= 1.30)

            # 현재 가속 명령이 사실상 0인지 (플래너-제로 근접)
            near_zero_accel = (-0.02 <= float(actuators.accel) <= 0.02)
            planner_zero = (near_zero_accel and accel_headroom and jerk_margin_ok)

            # 저속 브레이크 중 울컥 방지: 12 km/h 이하에서 브레이크 들어오면 +가속 금지
            #if CS.brakePressed and (CS.vEgo * CV.MS_TO_KPH <= 12.0):
            #    actuators.accel = min(0.0, float(actuators.accel))

            # 저속 브레이크 중 울컥 방지: 12 km/h 이하에서 브레이크 들어오면 +가속 금지 (2025-11-12)
            # (버그수정) 브레이크 스위치 튕김으로 순간 accel=0 클립되는 현상을 막기 위해 디바운스(≥0.10s) 적용
            try:
                now_s = self._safe_now_s()
                if not hasattr(self, "_brk_state_prev"):
                    self._brk_state_prev = CS.brakePressed
                    self._brk_state_t0 = now_s
                # 상태 변하면 타임스탬프 갱신
                if CS.brakePressed != self._brk_state_prev:
                    self._brk_state_prev = CS.brakePressed
                    self._brk_state_t0 = now_s
                brk_true_dur = (now_s - self._brk_state_t0) if CS.brakePressed else 0.0
            except Exception:
                brk_true_dur = 0.0
            if CS.brakePressed and (CS.vEgo * CV.MS_TO_KPH <= 12.0) and (brk_true_dur >= 0.10):
                actuators.accel = min(0.0, float(actuators.accel))


            # ---------- STALL/PLANNER-ZERO RECOVERY (open-road) ----------
            # 조건: 브레이크 X, EB X, 플래너 가속 ~0, 도로 여건이 GO 쪽(리드 출발/언더/리드 v_rel>0)
            if not getattr(self, "_stall_guard_inited", False):
                self._stall_guard_inited = True
                self._stall_t0 = -1.0
                self._stall_kick_t0 = -1.0

            # --- EB 원신호 ---
            eb_on_raw = False
            try:
                eb_on_raw = bool(self.sm['dynamicFollowData'].engineBrake)
            except Exception:
                eb_on_raw = False

            # === EB 플랩 감지 / 격리(Quarantine) ===
            now_s = sec_since_boot()
            if not hasattr(self, "_eb_raw_prev"):
                self._eb_raw_prev = eb_on_raw
            if not hasattr(self, "_eb_edge_times"):
                from collections import deque
                self._eb_edge_times = deque()
            if not hasattr(self, "_eb_quarantine_until"):
                self._eb_quarantine_until = -1.0

            if eb_on_raw != self._eb_raw_prev:
                # 엣지 기록
                self._eb_edge_times.append(now_s)
                self._eb_raw_prev = eb_on_raw
                # 창에서 오래된 엣지 제거
                EB_FLAP_WINDOW_S = 5.0
                while self._eb_edge_times and (now_s - self._eb_edge_times[0]) > EB_FLAP_WINDOW_S:
                    self._eb_edge_times.popleft()
                # 과다 엣지 → 격리 시작
                # (6~8 이상이면 현실적으로 잦은 플랩. 튜닝 여지: 6~10)
                EB_FLAP_EDGE_N = 8
                if len(self._eb_edge_times) >= EB_FLAP_EDGE_N:
                    EB_QUARANTINE_S = 1.8
                    self._eb_quarantine_until = now_s + EB_QUARANTINE_S


            # 디바운스 + 격리 적용된 EB 유효 신호
            now_s = sec_since_boot()
            eb_on = eb_on_raw
            # ON 에지
            if eb_on_raw and not self._eb_on_prev:
                self._eb_last_start_t = now_s
            # OFF 에지
            if (not eb_on_raw) and self._eb_on_prev:
                self._eb_last_end_t = now_s

            # 최소 ON 보장
            if self._eb_on_prev and not eb_on_raw:
                if (self._eb_last_start_t > 0.0) and ((now_s - self._eb_last_start_t) < self._EB_MIN_ON_S):
                    eb_on = True
            # 최소 OFF 보장(재진입 금지)
            if (not self._eb_on_prev) and eb_on_raw:
                if (self._eb_last_end_t > 0.0) and ((now_s - self._eb_last_end_t) < self._EB_MIN_OFF_S):
                    eb_on = False
            self._eb_on_prev = eb_on_raw

            # 플랩 격리 창에서는 EB 무시(=False 처리)
            if self._eb_quarantine_until > 0.0 and now_s < self._eb_quarantine_until:
                eb_on = False

            # planner-zero 근접 판정 (현재 accel 명령 기준)
            near_zero_accel = (-0.02 <= float(actuators.accel) <= 0.02)

            # 리드 출발/언더 보조 신호
            lead_present = False
            v_rel = 0.0
            try:
                rs = self.sm['radarState']
                lead_present = bool(getattr(rs, "leadOne", None) and rs.leadOne.status)
                v_rel = float(getattr(rs, "leadVrel", 0.0) or 0.0)
            except Exception:
                pass

            lead_departing = bool(lead_present and (v_rel > 0.0))

            city_launch_window = (CS.vEgo * CV.MS_TO_KPH) <= 15.0
            intent_go_flag = (lead_present and (v_rel > 0.0)) or city_launch_window

            # --- GO 즉시 바닥가속 프리킥(launch_floor 우회): 0.9s ---
            if not hasattr(self, "_go_active_t0"):
                self._go_active_t0 = -1.0
            if not hasattr(self, "_go_prev_intent"):
                self._go_prev_intent = False

            now_s = sec_since_boot()

            # intent 상승 에지에서 타이머 시작 (브레이크/EB 켜진 경우 제외)
            if intent_go_flag and (not CS.brakePressed):
                if (not eb_on) and (not self._go_prev_intent):
                    self._go_active_t0 = now_s
            else:
                # 의도가 사라지면 타이머 리셋
                self._go_active_t0 = -1.0

            self._go_prev_intent = bool(intent_go_flag)

            # 윈도우 내엔 launch_floor/zero_hold보다 우선해서 최소 가속을 보장
            GO_WIN_S = 0.90
            GO_LAUNCH_MIN_ACCEL = 0.38  # m/s^2 (0.35~0.40 권장)
            GO_JERK_FLOOR_EFF = 1.20  # m/s^3
            GO_POS_LIMIT_BOOST = 1.15  # +15%

            go_age = (now_s - self._go_active_t0) if (self._go_active_t0 > 0.0) else -1.0
            if (go_age >= 0.0) and (go_age <= GO_WIN_S) and (not CS.brakePressed) and (not eb_on):
                # ① 가속 바닥 보장
                if (not math.isfinite(actuators.accel)) or (actuators.accel < GO_LAUNCH_MIN_ACCEL):
                    actuators.accel = GO_LAUNCH_MIN_ACCEL

                # ② 상한/jerk 힌트로 바닥가속이 캡에 막히지 않게
                try:
                    self.LoC.pid.pos_limit = max(self.LoC.pid.pos_limit,
                                                 GO_POS_LIMIT_BOOST * getattr(self.LoC.pid, "pos_limit", 1.0))
                except Exception:
                    pass
                try:
                    self.LoC.jerk_min = max(getattr(self.LoC, "jerk_min", 0.0), GO_JERK_FLOOR_EFF)
                except Exception:
                    pass

                # ③ EB 해제 직후 zero-hold를 의도적으로 우회 (가속>zero_hold_plus이면 효과 ↑)
                zero_hold_plus = 0.18
                if actuators.accel <= zero_hold_plus:
                    actuators.accel = zero_hold_plus + 0.02

            # EB 해제 직후 zero-hold 우회 게이트(브레이크 X + EB OFF 직후 0.35s)
            zero_hold_plus = 0.18
            zero_hold_window = (getattr(self, "_eb_last_end_t", -1.0) > 0.0) and ((now_s - self._eb_last_end_t) <= 0.35)
            zero_hold_bypass = (zero_hold_window and (not CS.brakePressed) and intent_go_flag)

            # stall 감지 타이머
            stall_now = (near_zero_accel and (not CS.brakePressed) and (not eb_on) and intent_go_flag)
            if stall_now and (self._stall_t0 < 0.0):
                self._stall_t0 = now_s
            if (not stall_now):
                self._stall_t0 = -1.0
                # STALL 종료 시 플래그 리셋
                self.stallDemandOpenroad = False

            stall_age = (now_s - self._stall_t0) if (self._stall_t0 > 0.0) else 0.0

            # 0.8s 이상 planner-zero에 머물면 최소가속 킥 + jerk/a_pos 임시 상향
            if stall_age >= 0.80:
                STALL_KICK_ACCEL = 0.40  # m/s^2
                STALL_JERK_FLOOR = 1.20  # m/s^3 (초기 프레임 안전하게)
                A_POS_TEMP_BOOST = 1.20  # +20%
                GO_LEAD_EXTRA_BOOST = 0.10  # 리드 출발시 +10%

                # 외부 방어 로직 플래그는 '실제 복구 상황'에서만 ON
                self.stallDemandOpenroad = bool(planner_zero and accel_headroom and jerk_margin_ok)

                # 킥 윈도우(0.9s) 제어(중복 킥 방지)
                if self._stall_kick_t0 < 0.0:
                    self._stall_kick_t0 = now_s
                kick_age = now_s - self._stall_kick_t0
                if kick_age <= 0.90:
                    if not CS.brakePressed:
                        if (not math.isfinite(actuators.accel)) or (actuators.accel < STALL_KICK_ACCEL):
                            actuators.accel = STALL_KICK_ACCEL

                    # 상한/jerk 힌트
                    try:
                        self.LoC.pid.pos_limit = max(self.LoC.pid.pos_limit,
                                                     A_POS_TEMP_BOOST * getattr(self.LoC.pid, "pos_limit", 1.0))
                    except Exception:
                        pass
                    try:
                        self.LoC.jerk_min = max(getattr(self.LoC, "jerk_min", 0.0), STALL_JERK_FLOOR)
                    except Exception:
                        pass

                    # 리드 출발 초기 부스트(+10%)
                    if lead_present and (v_rel > 0.0):
                        try:
                            self.LoC.pid.pos_limit = max(self.LoC.pid.pos_limit,
                                                         (1.0 + GO_LEAD_EXTRA_BOOST) *
                                                         getattr(self.LoC.pid, "pos_limit", 1.0))
                        except Exception:
                            pass
                else:
                    # 킥 윈도우 종료
                    self._stall_kick_t0 = -1.0

            # ★ Watchdog 승급: 1.20s 이상 지속 → 더 강한 킥 + PID I 리셋
            if stall_age >= 1.20:
                HARD_KICK = 0.55
                if (not CS.brakePressed) and (not eb_on):
                    if not math.isfinite(actuators.accel) or (actuators.accel < HARD_KICK):
                        actuators.accel = HARD_KICK
                try:
                    # PID windup 제거
                    if hasattr(self.LoC, "pid") and hasattr(self.LoC.pid, "reset"):
                        self.LoC.pid.reset()
                    elif hasattr(self.LoC, "reset"):
                        self.LoC.reset(v_pid=CS.vEgo)
                except Exception:
                    pass
                # 하드 스톨 구간에서도 외부에 플래그 유지
                self.stallDemandOpenroad = True

                # STALL 이벤트 로깅(원인 태깅)
                try:
                    causes = self._tag_stall_causes(
                        is_highway=bool(self.sm['roadLimitSpeed'].isHighway),
                        city_launch_window=city_launch_window, brake_now=CS.brakePressed,
                        engine_brake_on=eb_on, zero_hold_plus=0.18,
                        eb_release_t=getattr(self, "_eb_last_end_t", -1.0),
                        now_s=now_s, after_gain=float(actuators.accel),
                        a_pos_max=getattr(self.LoC.pid, "pos_limit", 1.6),
                        jerk_floor=getattr(self.LoC, "jerk_min", 1.0), jerk_max=1.5, soft_gain_pre=1.0,
                        EB_RESUME_FLOOR=0.18, launch_floor=0.28,
                        eb_level=int(Params().get("EngineBrakeLevel", encoding="utf8") or 2),
                    )
                    row = {"event": "STALL", "ts": datetime.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")}
                    row.update(causes)
                    self._cause_write_jsonl("stall_events.jsonl", row)
                except Exception:
                    pass

            # zero-hold 게이트 우회: EB 종료 직후 0.35s 동안은 작은 가속 캡 무시
            if zero_hold_bypass and (actuators.accel > 0.0) and (actuators.accel < zero_hold_plus):
                actuators.accel = zero_hold_plus
            # ---------- STALL/PLANNER-ZERO RECOVERY END ----------



            # UI/로그용 퍼센트(표시 전용 슬루): 상승 150%/s, 하강 300%/s
            target_pct = float(actuators.accel) * 100.0
            if not math.isfinite(target_pct):
                target_pct = 0.0
            # 0~100으로 표시 (물리 명령은 'actuators.accel'이므로 UI만 슬루)
            target_pct = max(0.0, min(100.0, target_pct))

            try:
                dt = DT_CTRL if math.isfinite(DT_CTRL) else 0.02
            except Exception:
                dt = 0.02

            delta = target_pct - self._ui_pedal_pct
            if delta > 0.0:
                step = min(delta, self._ui_pedal_up_rate * dt)     # 상승: 150 %/s
            else:
                step = max(delta, -self._ui_pedal_down_rate * dt)  # 하강: 300 %/s
            self._ui_pedal_pct += step
            self.comma_pedal = self._ui_pedal_pct

            # [SAFETY-POST] 브레이크 중에는 UI도 0으로 빠르게 수렴시켜 체감 개선
            if getattr(CS, "brakePressed", False) and actuators.accel > 0.0:
                actuators.accel = 0.0
                self._ui_pedal_pct = 0.0
                self.comma_pedal = 0.0

            # --- Tripwire: moving stall watchdog ---
            if tripwireStallWhenMoving:
                self._tripwire_stall_when_moving(
                    now_s=sec_since_boot(),
                    v_ego=CS.vEgo,
                    accel_des=float(actuators.accel),
                    pedal_cmd=float(self.comma_pedal_target),   # ← 정규화된 의지(0.0~1.25) 직접 사용
                    brake=bool(CS.brakePressed),
                    lead_present=self._lead_present_from_model(),  # ModelV2 사용 (레이터 없음)
                )

            # ======================================================================================= #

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

    def _tripwire_stall_when_moving(self, now_s: float, v_ego: float,
                                    accel_des: float, pedal_cmd: float,
                                    brake: bool, lead_present: bool):
        """
        P0 최적화 버전 (통합 로깅 + 히스테리시스 + 게이트 사유 기록 + NEAR-STALL + '무가속 2초' 감지)

        핵심 로직
        - EB ON, 브레이크, GO/EB-해제 직후, 쿨다운 중: 동작 금지
        - 2.0s 창에서 '실질적 속도 증가 없음' + '의지' 조건 → 라치(ON) + 쿨다운 6.0s
        - a≈0(무가속) 누적시간이 창 길이 이상이면(기본 2.0s) → 대체 트리거 허용
        - 저속/일반 속도에서 엄격도 차등
        - 히스테리시스: 창 판정이 순간 튐에도 연속성 유지(near-hold 가산/감산)

        파라미터(기본값은 getattr로 가져와 오버라이드 가능)
        - WIN_S(2.0), COOL_S(6.0), LOW_BOUND(5.0 m/s), P_MIN(1.0)
        - 저속: dv≤0.01, v_span≤0.05, pedal_ratio≥0.80
        - 일반: dv≤0.03, v_span≤0.10, pedal_ratio≥0.60 or (aN≥0.20 or pN≥1.10)
        - 히스테리시스 해제 지연 HYST_DROP=0.2s
        - 무가속 간주 임계 A_ZERO_EPS=0.02 m/s²

        로깅 (KST, 날짜별 파일):
        - 경로: /data/openpilot/eb_logs/wd_debug_YYYY_MM_DD.log (JSONL)
        - 이벤트: STALL_NEAR, TW_FIRE, STALL_GATE_BLOCK
        """
        try:
            # -------- 로컬 유틸 / KST 날짜별 로거 --------
            from datetime import datetime, timezone, timedelta
            import os, json as _json
            KST = timezone(timedelta(hours=9))

            def _wd_log(event: str, **fields):
                try:
                    ts = datetime.now(KST)
                    rec = {"ts": ts.strftime("%Y-%m-%d %H:%M:%S"), "event": event}
                    rec.update(fields)
                    # 파일 경로/이름: /data/openpilot/eb_logs/wd_debug_YYYY_MM_DD.log
                    log_dir = "/data/openpilot/eb_logs"
                    if not os.path.isdir(log_dir):
                        os.makedirs(log_dir, exist_ok=True)
                    log_path = os.path.join(log_dir, f"wd_debug_{ts.strftime('%Y_%m_%d')}.log")
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(_json.dumps(rec, ensure_ascii=False) + "\n")
                except Exception:
                    pass

            # -------- 기본 파라미터/상태 --------
            # 창/쿨다운/히스테리시스
            WIN_S = float(getattr(self, "_TW_WIN_S", 2.0))
            COOL_S = float(getattr(self, "_TW_COOL_S", 6.0))
            HYST_DROP = float(getattr(self, "_TW_HYST_DROP", 0.2))  # 해제 지연(초)
            LOW_BOUND = float(getattr(self, "_TW_LOW_BOUND", 5.0))  # m/s (~18 km/h)
            P_MIN = float(getattr(self, "_TW_PEDAL_MIN", 0.1))  # 콤마 페달 ≥1.0 기준(=100%)

            # 속도별 엄격도
            DV_MAX_LOW = float(getattr(self, "_TW_DV_MAX_LOW", 0.01))
            SPAN_MAX_LOW = float(getattr(self, "_TW_SPAN_MAX_LOW", 0.05))
            RATIO_MIN_LOW = float(getattr(self, "_TW_RATIO_MIN_LOW", 0.28))

            DV_MAX_NORM = float(getattr(self, "_TW_DV_MAX_NORM", 0.03))
            SPAN_MAX_NORM = float(getattr(self, "_TW_SPAN_MAX_NORM", 0.10))
            RATIO_MIN_NORM = float(getattr(self, "_TW_RATIO_MIN_NORM", 0.18))
            A_LAST_STRONG = float(getattr(self, "_TW_A_LAST_STRONG", 0.20))
            P_LAST_STRONG = float(getattr(self, "_TW_P_LAST_STRONG", 1.10))

            # 무가속 간주 임계 (m/s^2)
            A_ZERO_EPS = float(getattr(self, "_TW_A_ZERO_EPS", 0.02))

            # 하드 게이트 파라미터
            MIN_SINCE_GO = float(getattr(self, "_TW_MIN_SINCE_GO", 1.5))
            EB_END_GUARD = float(getattr(self, "_TW_EB_END_GUARD", 1.0))

            # 내부 상태 초기화
            if not hasattr(self, "_tw_hist"):
                self._tw_hist = []  # (t, v, a, p)
            if not hasattr(self, "_tw_near_hold_s"):
                self._tw_near_hold_s = 0.0
            if not hasattr(self, "_tw_near_logged"):
                self._tw_near_logged = False
            if not hasattr(self, "_tw_cool_until"):
                self._tw_cool_until = 0.0

            # dt 추정(히스테리시스/누적용)
            if self._tw_hist:
                _dt = max(1e-3, min(1.0, now_s - self._tw_hist[-1][0]))
            else:
                _dt = float(getattr(self, "_dt", 0.02))

            # -------- 하드 게이트 --------
            # 브레이크 중
            if brake:
                _wd_log("STALL_GATE_BLOCK", gate="brake",
                        brake=True, eb_on=bool(getattr(self, "_eb_active", False)))
                return
            # EB ON
            if bool(getattr(self, "_eb_active", False)):
                _wd_log("STALL_GATE_BLOCK", gate="EB_ON", eb_on=True)
                return
            # GO 직후 / EB 해제 직후
            if (now_s - float(getattr(self, "_go_active_t0", -9.9))) <= MIN_SINCE_GO:
                _wd_log("STALL_GATE_BLOCK", gate="since_GO_window",
                        since_go=round(now_s - float(getattr(self, "_go_active_t0", -9.9)), 2))
                return
            if (now_s - float(getattr(self, "_eb_last_end_t", -9.9))) <= EB_END_GUARD:
                _wd_log("STALL_GATE_BLOCK", gate="since_EB_end_window",
                        since_eb_end=round(now_s - float(getattr(self, "_eb_last_end_t", -9.9)), 2))
                return
            # 쿨다운
            if now_s < float(self._tw_cool_until):
                _wd_log("STALL_GATE_BLOCK", gate="cooldown",
                        cool_left_s=round(self._tw_cool_until - now_s, 2))
                return

            # -------- 히스토리 누적(2.0s 창 유지) --------

            self._tw_hist.append((now_s, float(v_ego), float(accel_des), float(pedal_cmd)))
            cutoff = now_s - WIN_S
            # 창 내로 슬라이스(앞쪽을 한 번에 재구성)
            if self._tw_hist and self._tw_hist[0][0] < cutoff:
                self._tw_hist = [(t, v, a, p) for (t, v, a, p) in self._tw_hist if t >= cutoff]

            if len(self._tw_hist) < 10:  # 20Hz 가정 시 최소표본 보호
                # near-hold 감쇠(히스테리시스)
                self._tw_near_hold_s = max(0.0, self._tw_near_hold_s - _dt / max(1e-3, HYST_DROP))
                if self._tw_near_hold_s < 0.2:
                    self._tw_near_logged = False
                return

            # -------- 창 통계 --------
            t0, v0, _, _ = self._tw_hist[0]
            tN, vN, aN, pN = self._tw_hist[-1]
            dv = vN - v0
            v_min = min(v for (_, v, _, _) in self._tw_hist)
            v_max = max(v for (_, v, _, _) in self._tw_hist)
            v_span = v_max - v_min

            a_vals = [a for (_, _, a, _) in self._tw_hist]
            p_vals = [p for (_, _, _, p) in self._tw_hist]
            a_mean = sum(a_vals) / len(a_vals)
            p_mean = sum(p_vals) / len(p_vals)


            # 콤마 페달 ≥ P_MIN 유지 비율
            pedal_samples = sum(1 for (_, _, _, p) in self._tw_hist if p >= P_MIN)
            pedal_ratio = pedal_samples / max(1, len(self._tw_hist))

            # --- 추가: a≈0(무가속) 지속 시간 적분 ---
            a_zero_s = 0.0
            for i in range(1, len(self._tw_hist)):
                t_prev, _, a_prev, _ = self._tw_hist[i - 1]
                t_cur, _, a_cur, _ = self._tw_hist[i]
                dt_i = max(0.0, t_cur - t_prev)
                # 두 샘플 모두 |a|가 작으면 그 구간을 a≈0 으로 누적
                if (abs(a_prev) <= A_ZERO_EPS) and (abs(a_cur) <= A_ZERO_EPS):
                    a_zero_s += dt_i
            a_zero_2s = (a_zero_s >= WIN_S)

            # (2) LOW↔NORM 전이: smoothstep 보간(경계 튐 방지)
            V0 = LOW_BOUND - 1.0   # 전이 시작
            V1 = LOW_BOUND + 3.0   # 전이 종료
            t  = (v_ego - V0) / max(1e-6, (V1 - V0))
            if t < 0.0: t = 0.0
            elif t > 1.0: t = 1.0
            blend = (t * t) * (3.0 - 2.0 * t)  # smoothstep(0..1)

            # ratio_min 보간
            ratio_min = RATIO_MIN_LOW + (RATIO_MIN_NORM - RATIO_MIN_LOW) * blend

            # dv/span 임계도 연속 보간(원하면 유지 가능)
            dv_max   = DV_MAX_LOW   + (DV_MAX_NORM   - DV_MAX_LOW)   * blend
            span_max = SPAN_MAX_LOW + (SPAN_MAX_NORM - SPAN_MAX_LOW) * blend

            # (3) 쿨다운/보호윈도우 해제 직후 0.1~0.2s(≈10프레임) 임시 상향으로 오발 방지
            _frames_since_cd = int(getattr(self, "_frames_since_cd", 999))
            if _frames_since_cd < 10:
                ratio_min = min(0.50, ratio_min + 0.05)

            # (4) 강한 의지(last_strong_intent)는 속도 올라갈수록만 인정
            allow_strong_intent = (blend >= 0.35)
            last_strong_intent = (aN >= A_LAST_STRONG) or (pN >= P_LAST_STRONG)

            # 단일 규칙: 기본은 pedal_ratio 기준, 필요 시 strong intent 추가 인정
            demand_ok = (pedal_ratio >= ratio_min) or (allow_strong_intent and last_strong_intent)

            # 로깅용 모드 태그(분석 편의)
            mode = "LOW" if blend < 0.5 else "NORM"

            # (5) '실질적 증가 없음' 판단(이름/결측 안전 가드)
            import math
            _dv_raw   = locals().get("dv_mps", None)
            if _dv_raw is None:
                _dv_raw = locals().get("dv", None)
            _span_raw = locals().get("v_span", None)
            if _span_raw is None:
                _span_raw = locals().get("vspan", None)
            def _num_or_none(x):
                try:
                    x = float(x)
                    return x if math.isfinite(x) else None
                except Exception:
                    return None
            _dv   = _num_or_none(_dv_raw)
            _span = _num_or_none(_span_raw)
            poor_gain = (_dv is not None and _span is not None and
                         _dv <= dv_max and _span <= span_max)
            # (선택) 디버그: 결측 원인 로깅
            if _dv is None or _span is None:
                try:
                    cloudlog.info(f"TW_CHECK poor_gain inputs missing dv={_dv_raw} span={_span_raw}")
                except Exception:
                    pass

            # -------- 히스테리시스(연속성 보장) + NEAR-STALL 로깅 --------
            inst_ok = poor_gain and (pedal_ratio >= min(RATIO_MIN_LOW, RATIO_MIN_NORM))
            if inst_ok:
                self._tw_near_hold_s += _dt
            else:
                self._tw_near_hold_s = max(0.0, self._tw_near_hold_s - _dt / max(1e-3, HYST_DROP))

            # NEAR 도달(2.0s) 1회 로깅
            if (self._tw_near_hold_s >= WIN_S) and (not self._tw_near_logged):
                self._tw_near_logged = True
                _wd_log("STALL_NEAR",
                        mode=mode,
                        v_kph=round(vN * 3.6, 1),    # "Low" : 저속 구간(18km/h), "NORM": 일반 속도 구간
                        dv_mps=round(dv, 3),     # 2초 창 동안 실질적 속도 증가가 있었는지를 보는 핵심 지표
                        v_span=round(v_span, 3),
                        pedal_ratio=round(pedal_ratio, 2),     # 운전 의지 지표. 값이 클수록 “가속 의지 있음”.
                        a_mean=round(a_mean, 3),
                        p_mean=round(p_mean, 3),
                        a_last=round(aN, 3),
                        p_last=round(pN, 3),
                        a_zero_s=round(a_zero_s, 2),       # 가속이 없었던 누적 시간
                        hold_s=round(self._tw_near_hold_s, 2),
                        lead_on=bool(lead_present))        # 앞차 유무

            if self._tw_near_hold_s < 0.2:
                self._tw_near_logged = False

            _wd_log("TW_CHECK",
                    dv_mps=round(dv, 3),
                    v_span=round(v_span, 3),
                    a_zero_s=round(a_zero_s, 2),
                    ratio_min=round(ratio_min, 2),
                    pedal_ratio=round(pedal_ratio, 2),
                    poor_gain=bool(poor_gain),
                    demand_ok=bool(demand_ok),
                    a_zero_2s=bool(a_zero_2s),
                    fire_LHS=bool(poor_gain and demand_ok),
                    fire_RHS=bool(a_zero_2s and (pedal_ratio >= ratio_min)),
                    )
            # -------- 최종 발화(라치) + 쿨다운 --------
            # 기존 poor_gain+demand_ok OR 무가속 2초 + 의지 충분
            fire = (poor_gain and demand_ok) or (a_zero_2s and (pedal_ratio >= ratio_min))
            if fire:
                self.stallDemandOpenroad = True
                self._stall_openroad_pulse_t0 = now_s
                self._tw_cool_until = now_s + COOL_S

                _wd_log("TW_FIRE",
                        mode=mode,
                        v_kph=round(vN * 3.6, 1),
                        dv_mps=round(dv, 3),
                        v_span=round(v_span, 3),
                        pedal_ratio=round(pedal_ratio, 2),
                        a_mean=round(a_mean, 3),
                        p_mean=round(p_mean, 3),
                        a_last=round(aN, 3),
                        p_last=round(pN, 3),
                        a_zero_s=round(a_zero_s, 2),
                        lead_on=bool(lead_present))
                return

            # 발화 불가 사유 로그(게이트는 위에서 기록했으므로, 여기선 조건 미충족 사유만)
            if poor_gain and (not demand_ok):
                _wd_log("STALL_GATE_BLOCK",
                        gate="demand_not_ok",  # 차가 안 빨라지긴 했지만, 운전자/시스템의 가속 의지가 기준에 못 미쳐서
                        mode=mode,
                        pedal_ratio=round(pedal_ratio, 2),
                        ratio_min=RATIO_MIN_LOW if mode == "LOW" else RATIO_MIN_NORM,
                        a_last=round(aN, 3), p_last=round(pN, 3))

            elif (not poor_gain) and (pedal_ratio >= ratio_min):
                _wd_log("STALL_GATE_BLOCK",
                        gate="gain_ok_not_met",  # 의지도 있고, 실제로도 속도가 늘었으니 STALL 라치 조건이 안 됨
                        mode=mode,
                        dv_mps=round(dv, 3),
                        v_span=round(v_span, 3),
                        dv_req=dv_max, vspan_req=span_max)

        except Exception:
            # 보호
            pass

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

        # ★ stallDemandOpenroad 싱크 (우리 계산값 유지)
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


        # comma pedal degree (20251030)
        controlsState.commaPedalPercent = float(self.comma_pedal)
        #print(f"comma_pedal={self.comma_pedal:.2f}")

        # is highway check (20250909)
        controlsState.isHighway = bool(self.sm['roadLimitSpeed'].isHighway)
        #  accel force zero (20250914)
        controlsState.forceAccelZero = bool(self.sm['dynamicFollowData'].forceAccelZero)
        controlsState.engineBrakeLevel = int(Params().get("EngineBrakeLevel", encoding="utf8"))
        # accel zero status (20251031)
        #controlsState.stallDemandOpenroad = bool(self.sm['dynamicFollowData'].stallDemandOpenroad)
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

        self._ensure_runtime_defaults()

        # Sample data from sockets and get a carState
        CS = self.data_sample()
        self.prof.checkpoint("Sample")

        self.update_events(CS)

        if not self.read_only and self.initialized:
            # Update control state
            self.state_transition(CS)
            self.prof.checkpoint("State transition")

        # Compute actuators (runs PID loops and lateral MPC)
        try:
            actuators, lac_log = self.state_control(CS)
        except Exception as e:
            # 최상단 예외 가드: 사이클 생존 + 안전 바닥가속
            try:
                import traceback, json
                tb = traceback.format_exc()
                row = {
                    "event": "EXCEPTION",
                    "ts": datetime.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                    "type": str(type(e).__name__), "msg": str(e)
                }
                self._cause_write_jsonl("exceptions.jsonl", row)
                cloudlog.event("controlsd_exception", error=True, tb=tb)
            except Exception:
                pass
            # 안전 기본값
            CC = car.CarControl.new_message()
            actuators = CC.actuators
            actuators.accel = 0.0
            lac_log = log.ControlsState.LateralDebugState.new_message()

        self.prof.checkpoint("State Control")

        # Publish data
        try:
            self.publish_logs(CS, start_time, actuators, lac_log)
        except Exception as e:
            try:
                import traceback
                cloudlog.event("publish_logs_exception", error=True, tb=traceback.format_exc())
            except Exception:
                pass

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