# 기존 import 및 클래스들은 그대로 유지
import os
import json
import time
import math
import numpy as np
import cereal.messaging as messaging
from datetime import datetime, timezone, timedelta


from common.realtime import sec_since_boot, DT_MDL
from common.numpy_fast import interp, clip, mean
from common.conversions import Conversions as CV
from cereal.messaging import SubMaster
from common.params import Params

from selfdrive.controls.lib.dynamic_follow.auto_df import predict
from selfdrive.controls.lib.dynamic_follow.df_manager import dfManager
from selfdrive.controls.lib.dynamic_follow.support import LeadData, CarData, dfData, dfProfiles
from common.data_collector import DataCollector

# module-level singleton PubMaster for dynamicFollowData to avoid MultiplePublishersError
from selfdrive.webui.openpilot_control_web import KST

_global_dynamic_follow_pubmaster = None

travis = False
DEFAULT_TR = float(Params().get("minTR", encoding="utf8"))  # 기본 TR
STYLE_FILE = "/data/df_driver_style.json"  # 운전자 성향 저장 파일
WEB_STYLE_FILE = "/data/openpilot/selfdrive/webui/static/df_driver_style.json"  # 운전자 성향 저장 파일

DEFAULT_TR_SAFETY_SCALE = float(Params().get("globalDfMod", encoding="utf8"))  # 안전 버퍼 보간 (“최종 TR”에 항상 ×1.5)

# 클래스 내부(예: Controller 클래스) 유틸: EB 로그 디렉터리/헬퍼
EB_LOG_DIR = "/data/openpilot/eb_logs"  # ★ 추가

# ==========================
# 속도-TR 매핑 테이블
# ==========================

X_VEL = [0,
         10/3.6, 20/3.6, 30/3.6, 40/3.6, 50/3.6, 60/3.6,
         70/3.6, 80/3.6,
         90/3.6, 100/3.6,
         110/3.6, 120/3.6, 130/3.6]

Y_DIST_TABLE = {
    "medium": [1.0,
               1.0, 1.0, 1.0,
               1.3, 1.35, 1.4,
               1.6, 1.8,
               2.2, 2.5,
               2.7, 2.8, 2.8],

    "long":   [1.2,
               1.2, 1.2, 1.25,
               1.3, 1.35, 1.4,
               1.6, 1.8,
               2.3, 2.6,
               2.8, 2.9, 2.9],

    "short":  [1.0,
               1.0, 1.05, 1.1,
               1.2, 1.25, 1.3,
               1.4, 1.5,
               1.9, 2.2,
               2.5, 2.7, 2.8]
}

# ---------------------------
# DistanceModController
# ---------------------------
class DistanceModController:
    def __init__(self, k_i, k_d, x_clip, mods):
        self._k_i = k_i
        self._k_d = k_d
        self._to_clip = x_clip
        self._mods = mods
        self.i = 0
        self.last_error = 0
        self.sng_boost_active = False
        self.sng_boost_until = 0.0

    def update(self, error):
        if (d := self._k_d * (error - self.last_error)) < 0:
            self.i += d

        self.i += error * DT_MDL * self._k_i
        self.i = clip(self.i, self._to_clip[0], self._to_clip[-1])
        self._slow_reset()

        fact = interp(self.i, self._to_clip, self._mods)
        self.last_error = float(error)
        return fact

    def _slow_reset(self):
        if abs(self.i) > 0.01:
            reset_time = 15
            sign = 1 if self.i > 0 else -1
            self.i -= sign * max(self._to_clip) / (reset_time / DT_MDL)


# ---------------------------
# DynamicFollow 클래스 전체
# ---------------------------
# ---------------------------
# DynamicFollow 클래스 전체 (통합/수정된 버전)
# ---------------------------
class DynamicFollow:
    def __init__(self):
        self.force_accel_zero = False
        self.engine_brake_active = False  # 엔진브레이크 상태
        self.df_profiles = dfProfiles()
        self.df_manager = dfManager()
        self.dmc_v_rel = DistanceModController(k_i=0.042, k_d=0.08, x_clip=[-1, 0, 0.66], mods=[1.15, 1., 0.95])
        self.dmc_a_rel = DistanceModController(k_i=0.042 * 1.05, k_d=0.08, x_clip=[-1, 0, 0.33], mods=[1.15, 1., 0.98])

        self.engine_brake_speed = 0.0
        self._eb_hold_until = 0.0

        # roadLimitSpeed 구독(SubMaster) – 고속도로 여부 판단에 사용
        #self.sm = messaging.SubMaster((['roadLimitSpeed']))

        # 여러 신호를 컨텍스트로 사용하므로 필요한 채널을 함께 구독
        self.sm = messaging.SubMaster([
            'roadLimitSpeed',          # isHighway, 속도제한
            'liveLocationKalman',      # pitch(grade) 등
            'liveParameters',          # roadGrade 등
            'modelV2', 'lateralPlan'   # 곡률
        ])

        # --- DF 이벤트 스케일러 상태 (기본값 튜닝) --- (20250922)
        self._df_event_scale = 1.0
        self._df_event_target = 1.0
        self._df_event_hold_until = 0.0
        self._lead_hist = []

        # 빠른 반응(EMA 강화), 더 민첩한 출발(하한 ↓), 과보수 억제(상한 ↓)
        self._event_alpha = 0.38  # (기존 0.25 권장 → 빠르게 반응)
        self._event_min = 0.90  # (기존 0.93) 출발 시 더 민첩
        self._event_max = 1.22  # (기존 1.30) 급감속/근접시 '중간 정도' 여유

        # 콤마 페달 상태 비정상 동작 최후 보정 (2025-10-31)
        self.stallDemandOpenroad = False
        # 출발 부스트 기본값(없으면 AttributeError 위험)
        self.go_launch_gain = 1.0
        self._go_launch_gain_until = 0.0

        # ------------------------------------------------------------- #

        # PubMaster (singleton pattern)
        global _global_dynamic_follow_pubmaster
        if not travis:
            try:
                if _global_dynamic_follow_pubmaster is None:
                    _global_dynamic_follow_pubmaster = messaging.PubMaster(['dynamicFollowData'])
                self.pm = _global_dynamic_follow_pubmaster
            except Exception as e:
                print(f"[DynamicFollow] PubMaster init failed: {e}")
                self.pm = None
        else:
            self.pm = None

        # 모델/예측 관련 초기화
        self.model_scales = {'v_ego': [-0.06112159043550491, 37.96522521972656],
                             'a_lead': [-3.109330892562866, 3.3612186908721924],
                             'v_lead': [0.0, 35.27671432495117],
                             'x_lead': [2.4600000381469727, 141.44000244140625]}
        self.predict_rate = 1 / 4.
        self.skip_every = round(0.25 / DT_MDL)
        self.model_input_len = round(45 / DT_MDL)

        # TR 관련 기본값
        self.TR = DEFAULT_TR
        self.v_ego_retention = 2.5
        self.v_rel_retention = 1.75

        # SNG 설정 (정지 → 출발)
        self.sng_TR = 0.9
        self.sng_start_TR = 1.2    # 1.0 -> 1.2, 앞차 인식 정시 상태 (PSK)
        self.sng_speed = getattr(self, "sng_speed", 20 / CV.MS_TO_KPH)  # 약 20 km/h
        self.sng_noise_v_threshold = 0.12  # m/s

        # 운전자 성향(브레이크/가속)
        self.driver_style = {"brake_bias": 1.0, "accel_bias": 1.0}
        self.last_style_update = sec_since_boot()
        self.style_update_interval = 300.0  # 5분
        self.brake_intensity = 0.0
        self._ensure_style_dir()
        self._load_driver_style()

        # 수집기 및 상태 변수 초기화
        self._setup_collector()
        self._setup_changing_variables()

        # --- [NEW] 멍때림(가속의지 vs EB래치) 워치독 상태/임계 ---
        self._stall_wd_t0 = -1.0  # 멍때림 후보 시작 시각(sec_since_boot)
        self._stall_wd_active = False  # 현재 멍때림 워치독 활성 중
        self._stall_wd_last_pulse = -1.0  # 최근 복구 펄스 시각(중복 방지)
        self._stall_wd_cool_until = -1.0  # 복구 후 재ARM 쿨다운 종료 시각
        self._stall_wd_count = 0  # 누적 발생 카운트(디버깅용)

        # 임계(필요 시 Params로 꺼내도 됨)
        self._STALL_WD_POS_TH = 0.020  # 플래너 accel_des 가속 의지 임계 (m/s^2)
        self._STALL_WD_CMD_TH = 0.020  # 저수준 accel_cmd 양수 임계 (m/s^2)
        self._STALL_WD_AGE_S_CITY = 0.70  # 저속/도심 멍때림 지속 허용 시간
        self._STALL_WD_AGE_S_HWY = 0.90  # 고속 멍때림 지속 허용 시간
        self._STALL_WD_COOLDOWN_S = 0.55  # 복구 후 재ARM 억제 시간
        self._STALL_WD_PULSE_S = 0.30  # stallDemandOpenroad 펄스 길이

        # --- WD 히스토리 버퍼(최근 1.2s) ---
        self._wd_hist = []  # (t, v_ego, accel_des, pedal)
        self._WD_RETENTION_S = 1.2  # 최근 1.2초만 본다

        # --- WD 튜닝 파라미터(민감도 상향) ---
        self._WD_ENABLED = True
        self._WD_MIN_V_KPH = 2.0  # 5→2: 저속에서도 감지 허용
        self._WD_WINDOW_S = 0.70  # 0.90→0.70: 더 짧게 빨리 판단
        self._WD_DV_MIN_MPS = 0.20  # 0.25→0.20: 속도 증가 요구 완화
        self._WD_AVG_A_MIN_MPS2 = 0.08  # 0.10→0.08: 평균가속 요구 완화
        self._WD_DEMAND_PCT = 0.40  # 0.50→0.40: 의지 샘플 비율 완화
        self._WD_COOLDOWN_S = 0.45  # 0.50→0.45: 재트리거 약간 빠르게
        self._WD_STRICT_LEAD_BLOCK = False  # 기본 비엄격(근접 정지만 차단)
        # 응급 트리거(강한 의지 신호 + 아주 미미한 전진) 임계
        self._WD_EMERG_WINDOW_S = 0.60
        self._WD_EMERG_PEDAL_MIN = 1.00  # 콤마페달 >= 1.0
        self._WD_EMERG_ACCEL_MIN = 0.12  # accel_des >= 0.12 m/s^2
        self._WD_EMERG_DV_MAX = 0.15  # 창 동안 dv <= 0.15 m/s면 비정상으로 간주

    # ---------------------------
    # [NEW] 안전 호출 래퍼(예외 보호 + 즉시 복구)
    # ---------------------------
    def _safe_call_with_recovery(self, fn, *, default_TR, ctx_label: str):
        """
        EB/거리 의사결정 핵심 구간을 try/except로 감싸
        예외가 터지면 EB/accel=0을 즉시 해제하고 안전 TR로 복구.
        KST 로그 + stallDemandOpenroad 1회 펄스.
        """
        try:
            return fn()
        except Exception as e:
            now_s = sec_since_boot()
            # 즉시 해제 + 짧은 쿨다운
            try:
                self.engine_brake_active = False
                self.force_accel_zero = False
                self._fz_latch_frames = 0
                self._fz_cooldown_frames = max(getattr(self, "_fz_cooldown_frames", 0),
                                               int(self._STALL_WD_COOLDOWN_S * max(20.0, min(100.0,
                                                                                             getattr(self, "loop_hz",
                                                                                                     50.0)))))
                self._eb_last_release_t = now_s
            except:
                pass

            try:
                v_ego = float(getattr(self.car_data, "v_ego", 0.0))
                lead_present = bool(getattr(self.lead_data, "status", False))
                if (v_ego < 1.0) or (lead_present and v_ego < (15 / 3.6)):
                    return float(default_TR)  # 정지/SNG/앞차면 펄스 금지
            except Exception:
                pass

            # 에피소드당 1회 펄스
            try:
                self._stall_openroad_pulse_t0 = now_s
                self.stallDemandOpenroad = True
            except:
                pass
            # KST 로그
            try:
                os.makedirs(EB_LOG_DIR, exist_ok=True)
                # 파일명 날짜도 KST(UTC+9) 기준으로
                try:
                    _KST = KST  # 상단에서 이미 정의되어 있으면 그대로 사용
                except NameError:
                    _KST = timezone(timedelta(hours=9))
                path = os.path.join(EB_LOG_DIR, f"eb_events_{datetime.now(_KST).strftime('%Y-%m-%d')}.log")
                rec = {
                    "ts": datetime.now(KST).isoformat(),
                    "event": "EB_RECOVER_FROM_EXCEPTION",
                    "ctx": ctx_label,
                    "err": f"{type(e).__name__}: {str(e)}",
                    "v_kph": round(float(getattr(self.car_data, "v_ego", 0.0)) * 3.6, 1),
                }
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except:
                pass
            return float(default_TR)

    def _wd_monitor_openroad(self):
        """
        '주행 중인데 페달/가속 의지는 높은데 속도가 안붙음'을 감지해
        stallDemandOpenroad 펄스를 짧게(TRUE) 넣는다.
        - 브레이크 중은 제외
        - EB/FZ 활성은 차단하지 않음(그게 문제일 수 있으므로)
        - 앞차는 '매우 근접+거의 정지'만 차단(옵션)
        - 저속에서도 의지가 충분하면 감지 (v_low로 과도 배제하지 않음)
        - 트리거/미트리거 모두 디버그 로그 남김
        """
        try:
            if not bool(getattr(self, "_WD_ENABLED", True)):
                return

            from common.realtime import sec_since_boot
            now = float(sec_since_boot())

            # --- 신호 수집 ---
            v_ego = float(getattr(self.car_data, "v_ego", 0.0))  # m/s
            v_kph = v_ego * 3.6
            brake = bool(getattr(self.car_data, "brake_pressed", False))

            # EB/FZ는 차단하지 않음
            lead_on = bool(getattr(self.lead_data, "status", False))
            x_lead = float(getattr(self.lead_data, "x_lead", 9e9) or 9e9)
            v_lead = float(getattr(self.lead_data, "v_lead", v_ego) or v_ego)

            accel_des = float(getattr(self, "accel_cmd_desired",
                                      getattr(self, "accel_cmd_plan",
                                              getattr(self, "accel_cmd", 0.0))))
            pedal = float(getattr(self, "comma_pedal_target",
                                  getattr(self, "comma_pedal", 0.0)))
            ui_pct = float(getattr(self, "comma_pedal_pct",
                                   getattr(self, "comma_pedal_target_pct", 0.0)))

            # --- 즉시 제외 게이트(최소화) ---
            why_not = []
            if brake:
                why_not.append("brake")
            # 출발창: 앞차 있고 아주 저속이면 제외 (더 느슨하게)
            if lead_on and v_kph < 1.5:
                why_not.append("sng_like")
            # 속도 하한은 완화: v_kph < 2.0이면 'why_not'로 기록만, 응급 트리거는 허용 가능성 열어둠
            v_min = float(getattr(self, "_WD_MIN_V_KPH", 2.0))
            very_low_speed = (v_kph < v_min)
            if very_low_speed:
                # 과거처럼 즉시 배제하지 않고, 아래 응급/일반 트리거 판단에 참여시키기 위해
                # 'v_low'를 기록만 하고 하드 배제는 하지 않음
                why_not.append("v_low_note")

            # --- 히스토리 누적 & 유지 ---
            win = float(getattr(self, "_WD_WINDOW_S", 0.70))
            if not hasattr(self, "_wd_hist"):
                self._wd_hist = []
            self._wd_hist.append((now, v_ego, accel_des, pedal, ui_pct, x_lead, v_lead))
            cutoff = now - win
            self._wd_hist = [(t, v, a, p, u, xl, vl) for (t, v, a, p, u, xl, vl) in self._wd_hist if t >= cutoff]
            if len(self._wd_hist) < 3:
                return

            # --- 윈도우 계산 ---
            t0, v0, _, _, _, _, _ = self._wd_hist[0]
            tN, vN, _, _, _, _, _ = self._wd_hist[-1]
            dt = max(1e-3, tN - t0)
            dv = vN - v0
            avg_a = dv / dt

            # 의지 판단: (페달≥1.0) or (accel_des≥0.06) or (UI≥100%)
            demand_cnt = 0
            for (_, _, a, p, u, _, _) in self._wd_hist:
                if (p >= 1.0) or (a >= 0.06) or (u >= 100.0):
                    demand_cnt += 1
            sample_cnt = len(self._wd_hist)
            demand_ratio = demand_cnt / max(1, sample_cnt)

            # 앞차 차단(옵션): 매우 근접+거의 정지일 때만
            lead_block = False
            if bool(getattr(self, "_WD_STRICT_LEAD_BLOCK", False)):
                if lead_on and ((x_lead < 4.0 and v_lead < 0.2) or (x_lead < 2.5)):
                    lead_block = True
                    why_not.append("lead_block")

            # --- 일반 트리거 임계 ---
            ok_demand = (demand_ratio >= float(getattr(self, "_WD_DEMAND_PCT", 0.40)))
            poor_gain = (dv < float(getattr(self, "_WD_DV_MIN_MPS", 0.20))) or (
                        avg_a < float(getattr(self, "_WD_AVG_A_MIN_MPS2", 0.08)))

            # --- 응급 트리거(저속 포함): 강한 의지 + 거의 움직이지 않음 ---
            e_win = float(getattr(self, "_WD_EMERG_WINDOW_S", 0.60))
            e_pedal = float(getattr(self, "_WD_EMERG_PEDAL_MIN", 1.00))
            e_accel = float(getattr(self, "_WD_EMERG_ACCEL_MIN", 0.12))
            e_dvmax = float(getattr(self, "_WD_EMERG_DV_MAX", 0.15))

            # 응급 판정용 최근 창
            e_hist = [(t, v, a, p) for (t, v, a, p, _, _, _) in self._wd_hist if t >= (now - e_win)]
            emerg_fire = False
            if len(e_hist) >= 2:
                et0, ev0, _, _ = e_hist[0]
                etN, evN, eaN, epN = e_hist[-1]
                edv = evN - ev0
                # 강한 의지(페달≥1.0 AND accel_des≥0.12) + 움직임 매우 미미
                emerg_fire = (epN >= e_pedal and eaN >= e_accel and edv <= e_dvmax)

            # --- 쿨다운 ---
            cool_until = float(getattr(self, "_stall_wd_cool_until", -1.0))
            in_cooldown = (cool_until > 0.0 and now < cool_until)
            if in_cooldown:
                why_not.append("cooldown")

            # --- 최종 판단 ---
            # 일반 트리거는 브레이크/근접리드/쿨다운/why_not 없이 ok_demand & poor_gain여야 함
            # 저속도 허용(very_low_speed일 때도 일반 트리거 가능), 다만 brake가 있으면 항상 금지
            fire_general = (not brake) and (not lead_block) and (not in_cooldown) and ok_demand and poor_gain
            # 응급 트리거는 very_low_speed에서도 허용
            fire = fire_general or ((not brake) and emerg_fire)

            # --- 로깅(트리거/미트리거 모두) ---
            try:
                import os, json
                from datetime import datetime, timezone, timedelta
                KST = timezone(timedelta(hours=9))

                base_dir = "/data/openpilot/eb_logs"
                os.makedirs(base_dir, exist_ok=True)

                now_kst = datetime.now(KST)
                date_str = now_kst.strftime("%Y_%m_%d")  # 예: 2025_11_12
                daily_file = os.path.join(base_dir, f"wd_debug_{date_str}.jsonl")

                rec = {
                    "ts": now_kst.strftime("%Y-%m-%d %H:%M:%S"),
                    "event": "WD_EVAL",
                    "fire": bool(fire),
                    "why_not": (why_not if why_not else []),
                    "v_kph": round(v_kph, 1),
                    "dv_mps": round(dv, 3),
                    "avg_a": round(avg_a, 3),
                    "demand_ratio": round(demand_ratio, 2),
                    "pedal_last": round(pedal, 3),
                    "accel_des_last": round(accel_des, 3),
                    "ui_pct_last": round(ui_pct, 1),
                    "lead_on": bool(lead_on),
                    "x_lead": round(x_lead, 2) if x_lead < 1e9 else None,
                    "v_lead": round(v_lead, 2),
                    "very_low_speed": bool(very_low_speed),
                    "emerg_fire": bool(emerg_fire),
                }

                with open(daily_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            except Exception:
                # 워치독 로깅 자체는 절대 죽지 않도록
                pass

            # --- 트리거 수행 ---
            if fire:
                self._stall_openroad_pulse_t0 = now
                self.stallDemandOpenroad = True
                cooldown_s = float(getattr(self, "_WD_COOLDOWN_S", 0.45))
                self._stall_wd_cool_until = now + cooldown_s

        except Exception:
            # 워치독 자체는 절대 죽지 않는다
            pass

    # ---------------------------
    # EB 전역 ON/OFF 파라미터 체크
    # ---------------------------
    def _eb_disabled(self) -> bool:
        """
        Params("EngineBrakeLevel")가 문자열 '0'이면 EB 완전 비활성.
        (예외 시 self.eb_level==0 여부로 보조 판단)
        """
        try:
            s = Params().get("EngineBrakeLevel", encoding="utf8")
            if isinstance(s, str) and s.strip() == "0":
                return True
        except Exception:
            pass
        return int(getattr(self, "eb_level", 0)) == 0

    def _clear_eb_state(self):
        """EB 관련 래치/쿨다운/펄스 플래그를 안전하게 초기화."""
        self.engine_brake_active = False
        self.force_accel_zero = False
        for _n in ("_fz_latch_frames", "_fz_cooldown_frames", "_fz_arm_frames",
                   "_lead_lost_frames", "_go_open_frames"):
            try:
                setattr(self, _n, 0)
            except Exception:
                pass
        try:
            self._stall_openroad_pulse_t0 = -1.0
            self._stall_openroad_pulsed_epoch = False
            self.stallDemandOpenroad = False
        except Exception:
            pass

    # ---------------------------
    # Collector 설정
    # ---------------------------
    def _setup_collector(self):
        self.sm_collector = SubMaster(['liveTracks'])
        self.log_auto_df = False
        if not isinstance(self.log_auto_df, bool):
            self.log_auto_df = False
        self.data_collector = DataCollector(file_path='/data/df_data',
                                            keys=['v_ego', 'a_ego', 'a_lead', 'v_lead', 'x_lead',
                                                  'left_lane_speeds', 'middle_lane_speeds', 'right_lane_speeds',
                                                  'left_lane_distances', 'middle_lane_distances',
                                                  'right_lane_distances', 'profile', 'time'],
                                            log_data=self.log_auto_df)

    # ---------------------------
    # 변화 변수 초기화
    # ---------------------------
    def _setup_changing_variables(self):
        self.TR = DEFAULT_TR
        self.user_profile = self.df_profiles.to_idx[Params().get("DynamicTRGap", encoding="utf8")]
        self.model_profile = self.df_profiles.to_idx[Params().get("DynamicTRGap", encoding="utf8")]

        self.last_effective_profile = self.user_profile
        self.profile_change_time = 0

        self.sng = False
        self.car_data = CarData()
        self.lead_data = LeadData()
        self.df_data = dfData()

        self.last_cost = 0.0
        self.last_predict_time = 0.0
        self.auto_df_model_data = []
        self.is_auto_profile = True      # medium, long, short 프로파일 선택 (DEF : Auto)
        self._get_live_params()

    def _update_df_event_scale(self, ctx, v_ego, a_ego, x_lead, v_lead, a_lead, v_rel):
        """
        반환: event_dfscale (0.90 ~ 1.22)
        - 출발: 더 민첩(0.90) / 유지 짧게
        - 급감속/근접: 중간 정도 여유(1.12~1.18) / 유지도 짧게
        - 전체 반응: EMA 강하게(빠른 응답)
        """
        import math
        now = sec_since_boot()
        v_ego = float(v_ego or 0.0)
        v_kph = v_ego * 3.6
        x_lead = float(x_lead if x_lead is not None else 9e9)
        v_lead = float(v_lead if v_lead is not None else v_ego)
        a_lead = float(a_lead if a_lead is not None else 0.0)
        v_rel = float(v_rel if v_rel is not None else (v_lead - v_ego))

        # 0.6s 히스토리(조금 더 빠르게 반응)
        if not hasattr(self, "_lead_hist"):
            self._lead_hist = []
        self._lead_hist.append((now, v_lead))
        self._lead_hist = [(t, v) for (t, v) in self._lead_hist if now - t <= 0.6]
        vlead_drop = 0.0
        if len(self._lead_hist) >= 2:
            vlead_drop = self._lead_hist[0][1] - self._lead_hist[-1][1]  # +면 감소

        tgt, hold_s = 1.0, 0.0

        # ① 앞차 정지→출발: 더 민첩
        lead_was_stopped = (len(self._lead_hist) >= 3) and all(abs(v) < 0.12 for (_, v) in self._lead_hist[:-1])
        lead_now_moving = (abs(v_lead) > 0.25)
        if lead_was_stopped and lead_now_moving and v_kph < 25.0:
            tgt = 0.90  # 더 민첩
            hold_s = 0.8  # 유지 짧게
            # 출발 직후 base보다 살짝 낮출 수 있게 1.0초 제한 완화 플래그
            self._df_allow_below_base_until = max(getattr(self, "_df_allow_below_base_until", 0.0), now + 1.0)

        # ② 앞차 급감속: 중간 정도 여유
        if (a_lead <= -0.60) or (vlead_drop >= 1.20):
            tgt = max(tgt, 1.18 if x_lead < 25.0 else 1.12)
            hold_s = max(hold_s, 1.5)

        # ③ 근접/닫힘 or TTC 짧음: 중간 정도 여유
        ttc = (x_lead / (-v_rel)) if (v_rel < -1e-3) else math.inf
        if (x_lead < 15.0 and v_rel < -0.5) or (math.isfinite(ttc) and ttc < 3.0):
            tgt = max(tgt, 1.15)
            hold_s = max(hold_s, 1.0)

        # ④ 내리막: 약한 보수
        grade = ctx.get("grade", None)
        try:
            if grade is not None and float(grade) <= -0.03:
                tgt = max(tgt, 1.08)
                hold_s = max(hold_s, 1.5)
        except Exception:
            pass

        # ⑤ 신호/정체: 중간 보수
        red_dist = ctx.get("red_dist", None)
        try:
            if red_dist is not None and float(red_dist) < max(12.0, v_ego * 2.0):
                tgt = max(tgt, 1.15)
                hold_s = max(hold_s, 1.5)
        except Exception:
            pass

        jam = ctx.get("jam_factor", None)
        try:
            if jam is not None and float(jam) >= 6.0:
                tgt = max(tgt, 1.08)
                hold_s = max(hold_s, 1.5)
        except Exception:
            pass

        # hold & 목표 반영
        if tgt != 1.0:
            self._df_event_target = float(tgt)
            self._df_event_hold_until = max(self._df_event_hold_until, now + float(hold_s))
        else:
            if now >= self._df_event_hold_until:
                self._df_event_target = 1.0

        # EMA & 클램프 (빠른 반응)
        alpha = float(getattr(self, "_event_alpha", 0.38))
        self._df_event_scale = (1.0 - alpha) * self._df_event_scale + alpha * self._df_event_target
        lo = float(getattr(self, "_event_min", 0.90))
        hi = float(getattr(self, "_event_max", 1.22))
        self._df_event_scale = max(lo, min(hi, self._df_event_scale))

        return float(self._df_event_scale)

    # ---------------------------
    # 메인 업데이트
    # ---------------------------
    def update(self, CS):

        # SubMaster 최신화 (컨텍스트 신호 사용 전)
        try:
            self.sm.update(0)
        except Exception:
            pass

        # stallDemandOpenroad 자동 타임아웃 처리 (진입 즉시)
        try:
            if getattr(self, "stallDemandOpenroad", False):
                t0 = float(getattr(self, "_stall_openroad_pulse_t0", -1.0))
                from common.realtime import sec_since_boot
                now = float(sec_since_boot())
                pulse_s = float(getattr(self, "_STALL_WD_PULSE_S", 0.30))
                if (t0 < 0.0) or ((now - t0) >= pulse_s):
                    self.stallDemandOpenroad = False
        except Exception:
            # 방어적으로 무시
            pass

        # live params, car 상태, 프로파일 갱신
        self._get_live_params()
        self._update_car(CS)
        self._get_profiles()

        # --- 워치독: 페달/가속 의지 vs 실제 속도 상승 감시 (2025-11-12) 테스트 확인 ---
        self._wd_monitor_openroad()

        # 운전자 성향 갱신
        self._update_driver_style(CS)

        if self.log_auto_df:
            self._gather_data()

        if not self.lead_data.status:
            # ★ no-lead 즉시 EB/FZ 해제 (잔류 방지)
            self.engine_brake_active = False
            self.force_accel_zero   = False
            try:
                self._eb_last_release_t = sec_since_boot()
            except Exception:
                pass
            # TR은 부드럽게 기본값으로 복귀
            prev = getattr(self, "TR", DEFAULT_TR)
            self.TR = 0.7 * prev + 0.3 * DEFAULT_TR
        else:
            self._store_df_data()
            self.TR = self._get_TR()

        if not travis:
            self._send_cur_state()

        return self.TR

    # ---------------------------
    # dfManager 연동
    # ---------------------------
    def _get_profiles(self):
        df_out = self.df_manager.update()
        self.user_profile = df_out.user_profile
        self.is_auto_profile = bool(getattr(df_out, "is_auto", False))
        if self.is_auto_profile:
            self._get_pred()

    # ---------------------------
    # 유틸: 안전한 float 변환
    # ---------------------------
    def _as_float(self, val, default):
        try:
            f = float(val)
            if not math.isfinite(f):
                return float(default)
            return f
        except Exception:
            return float(default)

    # ---------------------------
    # 데이터 수집(로그용)
    # ---------------------------
    def _gather_data(self):
        self.sm_collector.update(0)
        if self.car_data.cruise_enabled:
            self.data_collector.update([self.car_data.v_ego,
                                        self.car_data.a_ego,
                                        self.lead_data.a_lead,
                                        self.lead_data.v_lead,
                                        self.lead_data.x_lead,
                                        self.user_profile,
                                        sec_since_boot()])

    # ---------------------------
    # 정규화 (모델 입력)
    # ---------------------------
    def _norm(self, x, name):
        return interp(x, self.model_scales[name], [0, 1])

    # ---------------------------
    # 상태 전송 (dynamicFollowData)
    # ---------------------------
    def _send_cur_state(self):
        if self.pm is None:
            return

        try:
            dat = messaging.new_message('dynamicFollowData')
            tr_value = self._as_float(self.TR, DEFAULT_TR)
            dat.dynamicFollowData.mpcTR = tr_value
            dat.dynamicFollowData.profilePred = int(self.model_profile or 0)
            dat.dynamicFollowData.engineBrake = bool(self.engine_brake_active)
            dat.dynamicFollowData.forceAccelZero = bool(self.force_accel_zero)
            bb = float(getattr(self, "brake_bias", self.driver_style.get("brake_bias", 1.0)))
            ab = float(getattr(self, "accel_bias", self.driver_style.get("accel_bias", 1.0)))
            dat.dynamicFollowData.brakeBias = bb
            dat.dynamicFollowData.accelBias = ab
            dat.dynamicFollowData.stallDemandOpenroad = bool(self.stallDemandOpenroad)   # 최후 콤마 페달 원복(2025-10-31)

            try:
                self.pm.send('dynamicFollowData', dat)
            except Exception as e:
                print(f"[DynamicFollow] PubMaster.send failed (ignored): {e}")

        except Exception as e:
            print(f"[DynamicFollow] _send_cur_state failed: {e}")

    # ---------------------------
    # DF 데이터 저장
    # ---------------------------
    def _store_df_data(self):
        cur_time = sec_since_boot()
        if self.lead_data.status:
            if self.lead_data.new_lead:
                self.df_data.v_rels = []
            else:
                self.df_data.v_rels = self._remove_old_entries(self.df_data.v_rels, cur_time, self.v_rel_retention)
            self.df_data.v_rels.append({'v_ego': self.car_data.v_ego, 'v_lead': self.lead_data.v_lead, 'time': cur_time})

        self.df_data.v_egos = self._remove_old_entries(self.df_data.v_egos, cur_time, self.v_ego_retention)
        self.df_data.v_egos.append({'v_ego': self.car_data.v_ego, 'time': cur_time})

        self.auto_df_model_data.append([self._norm(self.car_data.v_ego, 'v_ego'),
                                        self._norm(self.lead_data.v_lead, 'v_lead'),
                                        self._norm(self.lead_data.a_lead, 'a_lead'),
                                        self._norm(self.lead_data.x_lead, 'x_lead')])
        while len(self.auto_df_model_data) > self.model_input_len:
            del self.auto_df_model_data[0]

    # ---------------------------
    # 예측 (auto_df 모델)
    # ---------------------------
    def _get_pred(self):
        cur_time = sec_since_boot()
        if self.lead_data.status and cur_time - self.last_predict_time > self.predict_rate:
            if len(self.auto_df_model_data) == self.model_input_len:
                model_input_array = np.array(
                    self.auto_df_model_data[::self.skip_every], dtype=np.float32
                ).flatten()
                pred = predict(model_input_array)
                self.last_predict_time = cur_time
                self.model_profile = int(np.argmax(pred))

    @staticmethod
    def _remove_old_entries(lst, cur_time, retention):
        return [sample for sample in lst if cur_time - sample['time'] <= retention]

    # ---------------------------
    # v_rel, a_lead 기반 동적 보정 (기존 유지)
    # ---------------------------
    def _relative_accel_mod(self):
        a_ego = self.car_data.a_ego
        a_lead = self.lead_data.a_lead
        min_consider_time = 0.75
        if len(self.df_data.v_rels) > 0:
            elapsed_time = self.df_data.v_rels[-1]['time'] - self.df_data.v_rels[0]['time']
            if elapsed_time > min_consider_time:
                a_ego = (self.df_data.v_rels[-1]['v_ego'] - self.df_data.v_rels[0]['v_ego']) / elapsed_time
                a_lead = (self.df_data.v_rels[-1]['v_lead'] - self.df_data.v_rels[0]['v_lead']) / elapsed_time

        mods_x = [-1.5, -.75, 0]
        mods_y = [1, 1.25, 1.3]
        if a_lead < 0:
            a_lead *= interp(a_lead, mods_x, mods_y)

        if a_lead - a_ego > 0:
            return 0

        rel_x = [-2.6822, -1.7882, -0.8941, -0.447, -0.2235, 0.0,
                 0.2235, 0.447, 0.8941, 1.7882, 2.6822]
        mod_y = [0.3245 * 1.1, 0.277 * 1.08, 0.11075 * 1.06, 0.08106 * 1.045,
                 0.06325 * 1.035, 0.0, -0.09, -0.09375, -0.125, -0.3, -0.35]
        return interp(a_lead - a_ego, rel_x, mod_y)

    # ---------------------------
    # TR 테이블 계산 (분리된 함수)
    # ---------------------------
    def _calc_TR_table(self, is_auto):
        if is_auto:
            brake_bias = clip(float(self.driver_style.get("brake_bias", 1.0)), 0.8, 2.0)
            accel_bias = clip(float(self.driver_style.get("accel_bias", 1.0)), 0.7, 1.2)

            y_short = Y_DIST_TABLE["short"]
            y_long = Y_DIST_TABLE["long"]
            w_brake = clip((brake_bias - 0.8) / (2.0 - 0.8), 0.0, 1.0)
            y_brake = [s + (l - s) * w_brake for s, l in zip(y_short, y_long)]

            y_medium = Y_DIST_TABLE["medium"]
            y_sport = [m * 0.6 + s * 0.4 for m, s in zip(y_medium, y_short)]
            y_eco = [m * 0.6 + l * 0.4 for m, l in zip(y_medium, y_long)]
            w_accel = clip((accel_bias - 0.7) / (1.2 - 0.7), 0.0, 1.0)
            y_accel = [sp + (ec - sp) * w_accel for sp, ec in zip(y_sport, y_eco)]

            is_highway = bool(self.sm['roadLimitSpeed'].isHighway)
            brake_w, accel_w = (0.8, 0.2) if is_highway else (0.5, 0.5)
            y_dist = [b * brake_w + a * accel_w for b, a in zip(y_brake, y_accel)]
        else:
            y_dist = Y_DIST_TABLE["medium"]
        return y_dist

    # ---------------------------
    # _get_TR 재작성 (SNG 즉시 출발 허용 포함)
    # ---------------------------
    """def _get_TR(self):
        v_ego = self.car_data.v_ego
        lead = self.lead_data
        now = sec_since_boot()

        prev_x_lead = getattr(self, "_prev_x_lead", lead.x_lead or 0)
        self._prev_x_lead = lead.x_lead or 0

        lead_exists = getattr(lead, "status", False)
        is_auto = self.is_auto_profile

        # SNG 판단 (정지-출발)
        sng = lead_exists and (v_ego < 15 / 3.6)
        lead_moving = lead_exists and (
                (lead.v_lead or 0) > 0.05 or
                ((lead.x_lead or 0) - prev_x_lead) > 0.05
        )

        # 앞차가 움직이면 즉시 가속 허용 (TR 낮춤)
        if sng and lead_moving:
            # 부스트 플래그 및 즉시 해제
            self.sng_boost_active = True
            self.sng_boost_until = now + 1.5
            self.force_accel_zero = False
            self.engine_brake_active = False
            # sng_start_TR은 기존 의도대로 짧은 TR 반환
            return self.sng_start_TR

        # TR 테이블에서 목표TR 계산
        y_dist = self._calc_TR_table(is_auto)
        TR_target = interp(v_ego, X_VEL, y_dist)

        # --- 앞차 없음일 때 추가 안전보수 (변경점) ---
        # 목표: no-lead 상황에서 지나친 가속을 막기 위해 TR을 키움.
        # tuning 파라미터:
        #   no_lead_max_extra : (최대 추가 TR)
        #   speed_scale_for_extra : 속도(kph) 기준으로 extra 증가시키는 스케일
        #   accel_bias_influence : 운전자 가속성향이 높으면 extra를 줄임 (0~1)
        no_lead_max_extra = 0.6  # 최대 추가 TR (예: 0.6초 추가)
        speed_scale_for_extra = 120.0  # kph 당 보정 스케일 (분모)
        accel_bias = float(self.driver_style.get("accel_bias", 1.0))
        # 현재 속도(kph)
        v_ego_kph = v_ego * CV.MS_TO_KPH

        if not lead_exists:
            # 속도 비례 보정 (0 ~ no_lead_max_extra)
            speed_factor = clip(v_ego_kph / speed_scale_for_extra, 0.0, 1.0)
            # 운전자 가속 성향이 클수록 추가 TR을 줄임 (보수성 감소)
            accel_influence = clip((1.2 - accel_bias) / 0.6, 0.0, 1.0)
            extra_no_lead_tr = no_lead_max_extra * speed_factor * accel_influence

            # 최종 TR 목표에 추가
            TR_new_target = TR_target + extra_no_lead_tr

            # 스무딩 (EMA) — no-lead 상황에선 더 천천히 바뀌도록 더 높은 alpha 사용
            # alpha 가까울수록 이전값을 많이 유지 (보수적)
            alpha_no_lead = 0.75
            prev_TR = getattr(self, "TR", TR_target)
            TR_smoothed = alpha_no_lead * prev_TR + (1.0 - alpha_no_lead) * TR_new_target

            # 적용: min_TR 및 safety scale은 이후에 적용
            TR_out = TR_smoothed

            # no-lead일 때는 엔진브레이크/강제제로는 사용하지 않음(안정적 가속 제어만)
            self.engine_brake_active = False
            self.force_accel_zero = False

            return max(self.min_TR, TR_out) * self.tr_safety_scale

        # --- 앞차 있음: 기존 흐름 유지 (engine_brake 처리 후 결정) ---
        TR_out = self.engine_brake_mod(TR_target, TR_target, None, y_table_override=y_dist)

        # 앞차가 살짝이라도 움직이면 EB 즉시 해제 (안전상 공차 허용값 작게)
        if lead_exists and (lead.v_lead or 0) > 0.05:
            self.engine_brake_active = False
            self.force_accel_zero = False

        return max(self.min_TR, TR_out) * self.tr_safety_scale"""

    """
     * 평소엔 globalDfMod(사용자/티맵 설정) 이벤트 스케일과 곱해서 즉시 반영
     * 출발 직후 1초 동안만 바닥을 [globalDfMod * 0.95까지 살짝 풀어 더 민첩한 출발]
     * [급감속/근접/신호/내리막] 등은 이벤트 스케일(예: 1.12~1.18)만큼만 중간 정도의 여유를 자동 가산
    """
    def _get_TR(self):
        v_ego = self.car_data.v_ego
        lead = self.lead_data
        now = sec_since_boot()

        prev_x_lead = getattr(self, "_prev_x_lead", lead.x_lead or 0)
        self._prev_x_lead = lead.x_lead or 0

        lead_exists = getattr(lead, "status", False)
        is_auto = self.is_auto_profile

        # SNG 판단 (정지-출발)
        sng = lead_exists and (v_ego < 15 / 3.6)
        lead_moving = lead_exists and (
                (lead.v_lead or 0) > 0.05 or
                ((lead.x_lead or 0) - prev_x_lead) > 0.05
        )

        # 앞차가 움직이면 즉시 가속 허용 (TR 낮춤)
        if sng and lead_moving:
            # 부스트 플래그 및 즉시 해제
            self.sng_boost_active = True
            self.sng_boost_until = now + 1.5
            self.force_accel_zero = False
            self.engine_brake_active = False

            # ★ 출발 직후 2초 동안 가속 +10% 부스트 윈도우
            #   (외부 모듈/콤마페달에서 accel *= self.go_launch_gain 적용)
            self.go_launch_gain = 1.10
            self._go_launch_gain_until = now + 2.0

            # ★ 출발 직후 1초 동안 globalDfMod 하한 5% 완화 허용 플래그
            try:
                self._df_allow_below_base_until = max(
                    float(getattr(self, "_df_allow_below_base_until", 0.0)),
                    now + 1.0
                )
            except Exception:
                self._df_allow_below_base_until = now + 1.0

            # sng_start_TR은 기존 의도대로 짧은 TR 반환
            return self.sng_start_TR

        # TR 테이블에서 목표TR 계산
        y_dist = self._calc_TR_table(is_auto)
        TR_target = interp(v_ego, X_VEL, y_dist)

        # === 이벤트 기반 globalDfMod 스케일 계산 (없으면 1.0) ===
        #   - 출발/급감속/근접/신호/내리막 등 상황을 반영해 0.90~1.22 범위로 조정
        ctx = {}
        try:
            ctx = self._collect_optional_ctx() or {}
        except Exception:
            ctx = {}

        try:
            v_rel = (lead.v_lead or 0.0) - v_ego if lead_exists else 0.0
            event_df = float(self._update_df_event_scale(
                ctx,
                v_ego, float(getattr(self.car_data, "a_ego", 0.0)),
                float(getattr(lead, "x_lead", 9e9)),
                float(getattr(lead, "v_lead", v_ego)),
                float(getattr(lead, "a_lead", 0.0)),
                float(v_rel)
            ))
        except Exception:
            event_df = 1.0  # 안전 가드

        # --- 앞차 없음일 때 추가 안전보수 ---
        no_lead_max_extra = 0.6
        speed_scale_for_extra = 120.0  # kph
        accel_bias = float(self.driver_style.get("accel_bias", 1.0))
        v_ego_kph = v_ego * CV.MS_TO_KPH

        # 최종 결합에 쓸 기본 바닥(globalDfMod)
        base_df = float(self.tr_safety_scale)

        # 출발 직후 1초는 바닥을 5%만 완화 가능 (더 민첩)
        relax_until = float(getattr(self, "_df_allow_below_base_until", 0.0))
        if now < relax_until:
            relaxed_floor = max(1.0, base_df * 0.95)  # 사용자 설정의 95%까지
        else:
            relaxed_floor = base_df

        # 이벤트 스케일 적용한 최종 스케일(상한 2.5)
        event_applied = base_df * event_df
        eff_dfscale = max(relaxed_floor, min(2.5, event_applied))

        if not lead_exists:
            # 속도 비례 보정 (0 ~ no_lead_max_extra)
            speed_factor = clip(v_ego_kph / speed_scale_for_extra, 0.0, 1.0)
            accel_influence = clip((1.2 - accel_bias) / 0.6, 0.0, 1.0)
            extra_no_lead_tr = no_lead_max_extra * speed_factor * accel_influence

            TR_new_target = TR_target + extra_no_lead_tr

            # no-lead 상황에선 더 천천히 바뀌도록 스무딩
            alpha_no_lead = 0.75
            prev_TR = getattr(self, "TR", TR_target)
            TR_smoothed = alpha_no_lead * prev_TR + (1.0 - alpha_no_lead) * TR_new_target

            # EB/FZ는 사용 안함
            self.engine_brake_active = False
            self.force_accel_zero = False

            # 부스트 윈도우 만료 처리(2초 지난 뒤엔 자동 복귀)
            try:
                if now >= float(getattr(self, "_go_launch_gain_until", 0.0)):
                    self.go_launch_gain = 1.0
            except Exception:
                self.go_launch_gain = 1.0
            return max(self.min_TR, TR_smoothed) * eff_dfscale

        # --- 앞차 있음: EB 파라미터(EngineBrakeLevel) 확인 후 처리 ---
        if self._eb_disabled():
            # EB 완전 비활성: 래치/쿨다운/펄스 모두 클리어하고 EB 우회
            self._clear_eb_state()
            TR_out = TR_target
        else:
            # EB 활성: 엔진브레이크 모듈 활성(예외 보호)
            TR_out = self._safe_call_with_recovery(
                lambda: self.engine_brake_mod(TR_target, TR_target, None, y_table_override=y_dist, eb_level=None),
                default_TR=TR_target,
                ctx_label="engine_brake_mod"
            )
            TR_out = TR_out

        # (중복된 SECONDARY STALL CATCH 블록 제거됨)

        # ★ 최종: min_TR 바닥 → (TR_out) → globalDfMod * event_df 결합
        TR_final = max(self.min_TR, TR_out) * eff_dfscale

        # --- [NEW] 멍때림 워치독 샘플링 (주행 영향 無) ---
        try:
            self._stall_watchdog_sample(
                now=now,
                v_kph=(v_ego * 3.6),
                accel_des=float(getattr(self, "accel_cmd_desired", getattr(self, "accel_cmd_plan", 0.0))),
                accel_cmd=float(getattr(self, "accel_cmd", 0.0)),
                brake=bool(getattr(self.car_data, "brake_pressed", False)),
                lead_exists=bool(getattr(self.lead_data, "status", False)),
            )
        except:
            pass

        # 부스트 윈도우 만료 처리(2초 지난 뒤엔 자동 복귀)
        try:
            if now >= float(getattr(self, "_go_launch_gain_until", 0.0)):
                self.go_launch_gain = 1.0
        except Exception:
            self.go_launch_gain = 1.0
        return TR_final

    # ===========================
    # [NEW] 멍때림 워치독 본체
    # ===========================
    def _stall_watchdog_sample(self, now: float, v_kph: float, accel_des: float, accel_cmd: float,
                               brake: bool, lead_exists: bool):
        """
        '가속 의지(accel_des|cmd 양수) 있지만 EB/accel=0으로 묶여 있는' 상태가
        속도대별 허용시간 이상 지속되면 강제로 EB 해제 및 쿨다운+펄스.
        """
        # 쿨다운 동안은 감시 off
        if now < float(getattr(self, "_stall_wd_cool_until", -1.0)):
            self._stall_wd_active = False
            self._stall_wd_t0 = -1.0
            return

        # 현재 EB/강제제로인지 확인
        eb_latched = bool(getattr(self, "_fz_latch_frames", 0) > 0) or bool(getattr(self, "engine_brake_active", False))
        if brake:
            # 운전자 브레이크면 워치독 리셋 (의도된 감속)
            self._stall_wd_active = False
            self._stall_wd_t0 = -1.0
            return

        # 가속 의지 판단
        accel_intent = (accel_des > self._STALL_WD_POS_TH) or (accel_cmd > self._STALL_WD_CMD_TH)

        if eb_latched and accel_intent:
            # 후보 시작/유지
            if not self._stall_wd_active:
                self._stall_wd_active = True
                self._stall_wd_t0 = now
            age = now - float(self._stall_wd_t0)
            age_need = self._STALL_WD_AGE_S_CITY if v_kph < 35.0 else self._STALL_WD_AGE_S_HWY

            if age >= age_need:
                # === 복구 실행 ===
                loop_hz = max(20.0, min(100.0, float(getattr(self, "loop_hz", 50.0))))
                cd_frames = int(self._STALL_WD_COOLDOWN_S * loop_hz)

                # EB 해제 + 쿨다운 적치
                try:
                    self._fz_latch_frames = 0
                    self._fz_cooldown_frames = max(getattr(self, "_fz_cooldown_frames", 0), cd_frames)
                    self.engine_brake_active = False
                    self.force_accel_zero = False
                    self._eb_last_release_t = now
                except:
                    pass

                # openroad 펄스(에피소드당 1회)
                try:
                    if (now - float(getattr(self, "_stall_wd_last_pulse", -10.0))) >= 0.25:
                        self._stall_openroad_pulse_t0 = now
                        self.stallDemandOpenroad = True
                        self._stall_wd_last_pulse = now
                except:
                    pass

                # KST 로그
                try:
                    os.makedirs(EB_LOG_DIR, exist_ok=True)
                    try:
                        _KST = KST  # 상단에서 이미 정의되어 있으면 그대로 사용
                    except NameError:
                        _KST = timezone(timedelta(hours=9))
                    path = os.path.join(EB_LOG_DIR, f"eb_events_{datetime.now(_KST).strftime('%Y-%m-%d')}.log")
                    rec = {
                        "ts": datetime.now(KST).isoformat(),
                        "event": "EB_RECOVER_STALL_WATCHDOG",
                        "age_s": round(age, 2),
                        "v_kph": round(v_kph, 1),
                        "accel_des": round(accel_des, 3),
                        "accel_cmd": round(accel_cmd, 3),
                        "lead_exists": bool(lead_exists),
                        "cooldown_s": self._STALL_WD_COOLDOWN_S
                    }
                    with open(path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                except:
                    pass

                # 다음 감시까지 쿨다운
                self._stall_wd_count += 1
                self._stall_wd_active = False
                self._stall_wd_t0 = -1.0
                self._stall_wd_cool_until = now + self._STALL_WD_COOLDOWN_S
        else:
            # 조건 해제 → 워치독 리셋
            self._stall_wd_active = False
            self._stall_wd_t0 = -1.0

    # ---------------------------
    # engine_brake_mod (간단하고 안전하게)
    # ---------------------------
    @staticmethod
    def _sm_get(sm, key):
        """
        SubMaster 또는 dict 양쪽을 모두 안전하게 접근.
        없는 경우 None 반환.
        """
        if sm is None:
            return None
        # SubMaster: 인덱싱 지원
        try:
            return sm[key]
        except Exception:
            pass
        # dict일 수도 있음
        try:
            return sm.get(key, None)
        except Exception:
            return None

    @staticmethod
    def _dig(root, path, default=None):
        """
        dict/객체 혼합 구조에서 안전하게 중첩 접근.
        path는 ('a','b','c') 형태의 튜플/리스트.
        """
        o = root
        for i, k in enumerate(path):
            if o is None:
                return default
            if isinstance(o, dict):
                o = o.get(k, None if i < len(path) - 1 else default)
            else:
                o = getattr(o, k, None if i < len(path) - 1 else default)
        return default if o is None else o

    def _collect_optional_ctx(self):
        """옵션 컨텍스트(있으면 사용, 없으면 None) 모으기"""
        sm = getattr(self, "sm", None)

        rls = self._sm_get(sm, "roadLimitSpeed")
        model = self._sm_get(sm, "modelV2")
        tl = self._sm_get(sm, "trafficState") or self._sm_get(sm, "trafficEvents")

        return {
            "is_highway": bool(getattr(rls, "isHighway", False)),

            "speed_limit": self._dig(rls, ("speedLimit",), None) \
                           or self._dig(rls, ("limitSpeed",), None),

            "speed_limit_ahead": self._dig(rls, ("speedLimitAhead",), None) \
                                 or self._dig(rls, ("nextSpeedLimit",), None),

            "dist_to_speed_limit": self._dig(rls, ("distToSpeedLimit",), None) \
                                   or self._dig(rls, ("distToNextSpeedLimit",), None),

            "grade": self._dig(self._sm_get(sm, "liveLocationKalman"), ("pitch",), None) \
                     or self._dig(self._sm_get(sm, "liveParameters"), ("roadGrade",), None) \
                     or getattr(getattr(self, "car_data", None), "road_grade", None),

            "curvature": self._dig(model, ("roadCurvature",), None) \
                         or self._dig(self._sm_get(sm, "lateralPlan"), ("curvature",), None),

            "red_dist": self._dig(tl, ("redLightDistance",), None) \
                        or self._dig(tl, ("stopLineDistance",), None),

            "jam_factor": self._dig(self._sm_get(sm, "trafficModel"), ("jamFactor",), None) \
                          or self._dig(self._sm_get(sm, "tmapTraffic"), ("jamFactor",), None),
        }

    # ===[DROP-IN 교체] EB(coast) 트리거 고도화 버전 ===============================

    def _ctx_with_gps_fallback(self, ctx: dict):
        """ctx에 lat/lon이 없으면 가능한 소스에서 보충 (없으면 None 유지)."""
        out = dict(ctx or {})
        if out.get("lat") is None or out.get("lon") is None:
            # 1) self.gps(lat,lon) 호출 가능 시
            try:
                g = getattr(self, "gps", None)
                if callable(g):
                    gl = g() or {}
                    out.setdefault("lat", gl.get("lat"))
                    out.setdefault("lon", gl.get("lon"))
            except:
                pass
            # 2) self.gps_provider() → {'lat','lon'}
            try:
                gp = getattr(self, "gps_provider", None)
                if callable(gp):
                    gl = gp() or {}
                    out.setdefault("lat", gl.get("lat"))
                    out.setdefault("lon", gl.get("lon"))
            except:
                pass
        return out

    # =================================== [EB 시작] ==================================== #
    def engine_brake_mod(self, TR_base, TR_target, df_profile, y_table_override=None, eb_level=None):
        """
        EB(=force_accel_zero) Distance-Commit 튜닝
        - decide_params_from_traffic()의 '민첩 +20%' 정책과 궁합 맞춤
        - df 연동: ARM 가속임계/엑셀-오프 dwell/조기해제 임계 자동 보정
        - '먼거리 EB 과민 진입' 억제를 위해 df-연동 커밋 거리 축소(agile일수록 closer)
        - eb_city_dist_scale 미사용(=1.0 고정)
        - EB_START / EB_END JSON 라인 로깅
        """
        import os, time, json, math
        from datetime import datetime
        try:
            from common.realtime import sec_since_boot
        except Exception:
            sec_since_boot = None

        # ========================= 로깅 유틸 =========================
        EB_LOG_DIR = getattr(self, "eb_log_dir", "/data/openpilot/eb_logs")

        def _safe_round(x, n=3):
            try:
                return round(float(x), n)
            except:
                return None

        def _ctx_with_gps_fallback(ctx0: dict):
            out = dict(ctx0 or {})
            if out.get("lat") is None or out.get("lon") is None:
                for getter_name in ("gps", "gps_provider"):
                    try:
                        g = getattr(self, getter_name, None)
                        if callable(g):
                            gl = g() or {}
                            out.setdefault("lat", gl.get("lat"))
                            out.setdefault("lon", gl.get("lon"))
                    except:
                        pass
            return out

        def _ensure_eb_logpath():
            try:
                os.makedirs(EB_LOG_DIR, exist_ok=True)
            except Exception:
                pass
            # KST(UTC+9) 보장: 상단에 KST 있으면 사용, 없으면 여기서 생성
            try:
                _KST = KST  # already defined somewhere above
            except NameError:
                _KST = timezone(timedelta(hours=9))
            today = datetime.now(_KST).strftime("%Y-%m-%d")
            path = os.path.join(EB_LOG_DIR, f"eb_events_{today}.log")
            if getattr(self, "_eb_log_path", None) != path:
                setattr(self, "_eb_log_path", path)
            return path

        def _eb_log(event: str, now_boot: float, ctx: dict, payload: dict):
            try:
                path = _ensure_eb_logpath()
                # KST 타임존 획득(없으면 fallback 생성)
                try:
                    _KST = getattr(self, "_eb_log_kst_tz")
                except Exception:
                    _KST = timezone(timedelta(hours=9))
                rec = {
                    "ts": datetime.fromtimestamp(time.time()).isoformat(),
                    "boot_ts": float(now_boot),
                    "event": str(event),
                    "is_highway": bool(ctx.get("is_highway", False)),
                    "lat": ctx.get("lat"),
                    "lon": ctx.get("lon"),
                }
                rec.update(payload or {})
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except:
                pass

        # ============================================================

        # ========================= 레벨 스케일 (튜닝판) ======================
        # L1=보수(도심/수동브레이크 친화), L2=밸런스, L3=액티브(안전 우선·과민 완화)
        # 의미:
        # - dist: EB 트리거 기준거리 스케일(↓ = 더 가까워야 EB)
        # - ttc: TTC 임계 스케일(↓ = 더 촉박해야 EB)
        # - rel_close: 닫힘 임계(↑ = 더 많이 닫혀야 EB)
        # - a_lead_off: 앞차 감가속 오프셋(+ = 민감)
        # - lead_dist: 롱커밋 허용거리(↓ = 롱커밋 보수화)
        # - dwell: 엑셀-오프 코스팅 의지 dwell(↑ = 코스팅 인정 느리게 → ARM 보수)
        # - hold: EB 유지시간(↓ = 멍때림 억제)
        # - cooldown: 해제 후 재ARM 쿨다운(↑ = 재ARM 늦춤)
        # - arm: ARM 프레임 스케일(↑ = ARM 되기까지 더 오래 필요 → ARM 보수)
        SCALE = {

            # L1: 도심/수동브레이크 친화 — ‘쉽게 안 붙고, 붙어도 짧게, 재ARM 늦게’
            1: dict(dist=0.88, ttc=0.92, rel_close=1.05, a_lead_off=+0.00,
                    lead_dist=0.90, dwell=1.20, hold=1.05, cooldown=1.20, arm=1.15),

            # L2: 균형 — 기본보다 소폭 보수화해 과민·멍때림 동시 완화
            2: dict(dist=1.05, ttc=1.02, rel_close=0.95, a_lead_off=+0.02,
                    lead_dist=1.02, dwell=1.05, hold=1.30, cooldown=1.10, arm=1.05),

            # L3: 액티브 — 안전 우선이되 ‘먼거리 과민’과 ‘재ARM 급발진’은 억제
            3: dict(dist=1.15, ttc=1.10, rel_close=0.90, a_lead_off=+0.04,
                    lead_dist=1.12, dwell=0.95, hold=1.45, cooldown=1.00, arm=0.95),
        }

        if eb_level is None:
            eb_level = getattr(self, "eb_level", 1)
        try:
            eb_level = int(eb_level)
        except:
            eb_level = 1
        eb_level = max(1, min(3, eb_level))
        S = SCALE[eb_level]

        # ==================== 레벨별 프리셋 (fz/lead/dwell) 튜닝판 ====================
        # 의미:
        # - fz: FZ_DIST_SCALE (↑ = 더 먼 곳에서 EB 고려 / ↓ = 더 가까워야 EB)
        # - lead: EB_LEAD_CONF 스케일(↑ = 롱커밋 허용거리 증가 / ↓ = 보수화)
        # - dwell(ms): 엑셀-오프 코스팅 의지 인정 시간 (↑ = ARM 되기까지 더 오래 필요)
        LEVEL_PRESET = {

            # L1: 도심/수동브레이크 친화 — 쉽게 안 붙고, 붙어도 짧게, 재ARM 늦게
            #  - SCALE에서 dist=0.88, dwell/arm/cooldown 보수화에 맞춰 fz(최저치)·lead(최저치)·dwell(+)
            1: {"fz": 1.15, "lead": 1.00, "dwell": 210},

            # L2: 밸런스 — 기본보다 약간 보수화해 과민/멍때림 동시 완화
            #  - fz 소폭↓, lead 소폭↓, dwell 보수적으로 200ms
            2: {"fz": 1.17, "lead": 1.01, "dwell": 200},

            # L3: 액티브 — 안전 우선이되 ‘먼거리 과민’은 완화
            #  - fz↑로 진입기준 약간 앞당기되, lead는 1.04로 과도 롱커밋 억제, dwell은 짧게
            3: {"fz": 1.20, "lead": 1.04, "dwell": 180},
        }

        base = LEVEL_PRESET.get(eb_level, LEVEL_PRESET[2])

        def _pick(name, default, lo, hi):
            val = getattr(self, name, default)
            try:
                val = float(val)
            except:
                val = default
            return max(lo, min(hi, val))

        EB_ENV_DIST = 1.0  # 환경 스케일 제거
        FZ_DIST_SCALE = _pick("eb_forcezero_dist_scale", base["fz"], 1.15, 1.20)
        EB_LEAD_CONF = _pick("eb_lead_conf_scale", base["lead"], 1.00, 1.05)
        COAST_RELEASE_MS = int(_pick("eb_coast_release_ms", base["dwell"], 170, 220))

        # =============== df 연동(ARM/해제/거리 게이트 보정) ===============
        def _get_df_mod(df_profile):
            cand = None
            try:
                if isinstance(df_profile, dict):
                    cand = df_profile.get("globalDfMod")
                elif hasattr(df_profile, "globalDfMod"):
                    cand = getattr(df_profile, "globalDfMod")
            except:
                pass
            if cand is None:
                cand = getattr(self, "globalDfMod", 1.0)
            try:
                cand = float(cand)
            except:
                cand = 1.0
            # decide_params_from_traffic()에서 이미 '민첩 +20%' 스케일링 적용됨을 가정
            return max(1.00, min(2.20, cand))  # 실무 안전 범위 (하한 1.00)

        df_mod = _get_df_mod(df_profile)

        def _clip(x, lo, hi):
            return hi if x > hi else (lo if x < lo else x)

        # df↑(보수) → ARM 완화/유지 강화, df↓(민첩) → ARM 보수/해제 민감
        ACCEL_SCALE = _clip(1.0 + 0.25 * (df_mod - 1.0), 0.80, 1.35)  # ARM 가속임계
        DWELL_SCALE = _clip(1.0 - 0.22 * (df_mod - 1.0), 0.75, 1.25)  # 엑셀-오프 dwell
        RELEASE_SCALE = _clip(1.0 + 0.38 * (df_mod - 1.0), 0.85, 1.55)  # 조기해제 임계

        # 먼거리 EB 과민 진입 억제: df가 낮을수록 커밋 거리 축소(closer)
        # pivot=1.40 기준 선형 스케일(클립: 0.85~1.15)
        COMMIT_DIST_SCALE = _clip(1.0 + 0.25 * (df_mod - 1.40), 0.85, 1.15)
        # near 판정의 거리 배수도 df에 연동(민첩일수록 더 가까워야 near로 인정)
        NEAR_MULT_SCALE = _clip(1.0 + 0.15 * (df_mod - 1.40), 0.88, 1.12)
        # ================================================================

        # ======================== 입력/상태 =========================
        v_ego = float(getattr(self.car_data, "v_ego", 0.0))  # m/s
        a_ego = float(getattr(self.car_data, "a_ego", 0.0))  # m/s^2
        x_lead_raw = float(getattr(self.lead_data, "x_lead", 9e9))
        v_lead_raw = float(getattr(self.lead_data, "v_lead", v_ego))
        a_lead_raw = float(getattr(self.lead_data, "a_lead", 0.0))
        lead_valid = bool(getattr(self.lead_data, "status", False))
        v_kph = v_ego * 3.6

        gas_pressed = bool(getattr(self.car_data, "gas_pressed", False))
        brake_pressed = bool(getattr(self.car_data, "brake_pressed", False))

        accel_cmd_raw = float(getattr(self, "accel_cmd", 0.0))
        accel_des = float(getattr(self, "accel_cmd_desired", getattr(self, "accel_cmd_plan", accel_cmd_raw)))

        loop_hz_cfg = float(getattr(self, "loop_hz", 50.0))
        loop_hz = max(20.0, min(100.0, loop_hz_cfg))

        now = sec_since_boot() if sec_since_boot else time.monotonic()

        # === STALL OPENROAD 펄스 설정(전역 초기화: 항상 정의되도록) ===
        try:
            STALL_OPENROAD_PULSE_S = float(getattr(self, "stall_openroad_pulse_s", 0.30))
        except Exception:
            STALL_OPENROAD_PULSE_S = 0.30
        if not hasattr(self, "_stall_openroad_pulse_t0"):
            self._stall_openroad_pulse_t0 = -1.0
        if not hasattr(self, "_stall_openroad_pulsed_epoch"):
            # EB 래치 "에피소드(붙은 순간~해제까지)"에 1회만 펄스하기 위한 플래그
            self._stall_openroad_pulsed_epoch = False

        # 운전자 coast 의지(dwell) — df 연동
        accel_cmd_th_base = 0.02 if v_kph < 30.0 else 0.04
        accel_cmd_th = accel_cmd_th_base * ACCEL_SCALE

        accel_gate_arm_th_base = (0.14 if v_kph < 60.0 else 0.10)
        accel_gate_arm = (not gas_pressed) and (accel_des <= accel_gate_arm_th_base * ACCEL_SCALE)

        need_frames = max(1, int((COAST_RELEASE_MS / 1000.0) * loop_hz))
        need_frames = max(need_frames, int(0.10 * loop_hz))
        need_frames = max(1, int(need_frames * S['dwell'] * DWELL_SCALE))
        if not hasattr(self, "_coast_release_frames"): self._coast_release_frames = 0
        if gas_pressed:
            self._coast_release_frames = 0
        else:
            self._coast_release_frames = min(need_frames, self._coast_release_frames + 1)
        driver_wants_coast = (self._coast_release_frames >= need_frames) and (accel_des <= accel_cmd_th)

        # 초저속 차단
        if v_kph < 2.0:
            self.engine_brake_active = False
            self.force_accel_zero = False
            # 초저속 조기 리턴 시도 펄스/플래그 정리
            try:
                self._stall_openroad_pulse_t0 = -1.0
                self._stall_openroad_pulsed_epoch = False
                self.stallDemandOpenroad = False
            except:
                pass
            return TR_target

        # 컨텍스트
        try:
            ctx_raw = self._collect_optional_ctx() or {}
        except:
            ctx_raw = {}
        ctx = _ctx_with_gps_fallback(ctx_raw)
        is_hw = bool(ctx.get("is_highway", False))
        is_city = (not is_hw)

        # 리드 EMA
        alpha = 0.50 if (is_city and v_kph < 60.0) else 0.35
        if not hasattr(self, "_ema_x_lead"):
            self._ema_x_lead = x_lead_raw
            self._ema_v_lead = v_lead_raw
            self._ema_a_lead = a_lead_raw
            self._lead_prev_valid = lead_valid
        if lead_valid and (not getattr(self, "_lead_prev_valid", False)):
            self._ema_x_lead, self._ema_v_lead, self._ema_a_lead = x_lead_raw, v_lead_raw, a_lead_raw
        else:
            if lead_valid and (x_lead_raw < 1e6):
                self._ema_x_lead = (1 - alpha) * self._ema_x_lead + alpha * x_lead_raw
                self._ema_v_lead = (1 - alpha) * self._ema_v_lead + alpha * v_lead_raw
                self._ema_a_lead = (1 - alpha) * self._ema_a_lead + alpha * a_lead_raw
        self._lead_prev_valid = lead_valid

        x_lead = float(self._ema_x_lead)
        v_lead = float(self._ema_v_lead)
        a_lead = float(self._ema_a_lead)
        v_rel = v_lead - v_ego

        # 최근 리드 속도 변화(0.6s)
        if not hasattr(self, "_v_lead_hist"): self._v_lead_hist = []
        self._v_lead_hist.append((now, v_lead))
        self._v_lead_hist = [(t, v) for (t, v) in self._v_lead_hist if now - t <= 0.6]
        vlead_drop = (self._v_lead_hist[0][1] - self._v_lead_hist[-1][1]) if len(self._v_lead_hist) >= 2 else 0.0
        vlead_rise = -vlead_drop

        # 보간 유틸
        v_pts = (0.0, 40.0, 80.0, 130.0)

        def lin(x, xp, fp):
            if x <= xp[0]:  return fp[0]
            if x >= xp[-1]: return fp[-1]
            for i in range(1, len(xp)):
                if x < xp[i]:
                    x0, x1 = xp[i - 1], xp[i]
                    y0, y1 = fp[i - 1], fp[i]
                    t = (x - x0) / (x1 - x0 + 1e-9)
                    return y0 + t * (y1 - y0)
            return fp[-1]

        # TR 보정
        TR_gain = lin(v_kph, v_pts, (0.98, 1.03, 1.08, 1.12))
        TR_min = lin(v_kph, v_pts, (0.60, 0.70, 0.80, 1.00))

        # 거리 임계(EB 조기 ARM 확대/축소) — 환경스케일 제거판
        EB_LEAD_MAX_DIST = lin(v_kph, v_pts, (100.0, 140.0, 190.0, 240.0)) \
                           * EB_LEAD_CONF * S['lead_dist'] * COMMIT_DIST_SCALE

        if is_hw:
            FZ_base_m, FZ_gain_s = lin(v_kph, v_pts, (22.0, 32.0, 46.0, 58.0)), lin(v_kph, v_pts, (1.2, 1.6, 1.9, 2.2))
            REL_CLOSE_E, TTC_TH_E, A_LEAD_TH_E = 1.0, 7.0, -0.25
            NEAR_MULT = 1.24
        else:
            FZ_base_m, FZ_gain_s = lin(v_kph, v_pts, (14.0, 19.0, 25.0, 31.0)), lin(v_kph, v_pts, (0.8, 1.1, 1.4, 1.6))
            REL_CLOSE_E, TTC_TH_E, A_LEAD_TH_E = 0.6, 5.0, -0.22
            NEAR_MULT = 1.35

        # 트리거 거리(EB_ENV_DIST=1.0), df-연동 near 보정
        fz_trigger_dist = (FZ_base_m + v_ego * FZ_gain_s) * FZ_DIST_SCALE * EB_ENV_DIST * S['dist']
        REL_CLOSE = REL_CLOSE_E * S['rel_close']
        TTC_TH = TTC_TH_E * S['ttc']
        A_LEAD_TH = A_LEAD_TH_E + S['a_lead_off']

        # df 영향: near 판단의 배수 강화/완화
        NEAR_MULT = NEAR_MULT * NEAR_MULT_SCALE

        # TTC
        ttc = (x_lead / (-v_rel)) if (v_rel < -1e-3) else math.inf

        # 예측 모델
        def est_coast_decel_mag(v_kph, a_ego):
            base = lin(v_kph, v_pts, (0.12, 0.22, 0.30, 0.38))
            extra = max(0.0, -a_ego) * 0.4
            return max(base, min(base + extra, 0.55))

        a_eb_mag = est_coast_decel_mag(v_kph, a_ego)
        a_eb = -a_eb_mag
        a_lead_c = max(-2.5, min(+1.5, a_lead))

        def predict_gap(T: float):
            return x_lead + v_rel * T + 0.5 * (a_lead_c - a_eb) * (T * T)

        def headway_m(tr: float):
            return (v_ego * tr) + 1.5

        # 진입/유지/지속 창
        T_ENG = lin(v_kph, v_pts, (1.2, 1.6, 1.9, 2.1))
        T_HOLD = lin(v_kph, v_pts, (1.0, 1.4, 1.7, 1.9))
        T_SUST = lin(v_kph, v_pts, (1.8, 2.4, 3.1, 3.6))
        if x_lead > 60.0:
            T_SUST += min(0.6, 0.006 * (x_lead - 60.0))

        TR_eng = max(TR_target * TR_gain * 1.00, TR_min)
        TR_rel = max(TR_target * TR_gain * 0.94, TR_min)

        gap_eng_ok = lead_valid and (v_rel < -0.02) and (predict_gap(T_ENG) >= headway_m(TR_eng))
        gap_hold_ok = lead_valid and (v_rel < +0.05) and (predict_gap(T_HOLD) >= headway_m(TR_rel))
        gap_sustain_ok = lead_valid and (predict_gap(T_SUST) >= headway_m(TR_rel))

        # ARM 경로
        vlead_drop_th = 0.28
        flags_any = int(v_rel < -REL_CLOSE) + int(a_lead <= A_LEAD_TH) + int((vlead_drop) >= vlead_drop_th)

        near_stop = (abs(v_lead) < 1.0) and math.isfinite(ttc) and (ttc < max(4.0, 0.16 * v_kph))
        strong_closing = (v_rel < -(REL_CLOSE * 1.05)) or (math.isfinite(ttc) and ttc < TTC_TH * 0.88)

        far_ttc_gate = math.isfinite(ttc) and (ttc < max(5.2, 0.22 * v_kph))
        far_close = (v_rel < -(REL_CLOSE * 1.25)) and (x_lead < fz_trigger_dist * 1.80)

        accel_gate = driver_wants_coast or accel_gate_arm
        # ★ near 게이트 강화: 열림(v_rel ≥ 0.10) 추세면 near 인정 금지
        near_enough = (x_lead < fz_trigger_dist * NEAR_MULT) and (v_rel < 0.10)
        closing_low = (v_kph < 55.0) and (flags_any >= 1)
        closing_nom = (v_rel < -REL_CLOSE) or (math.isfinite(ttc) and ttc < TTC_TH)
        closing_gate = closing_low or closing_nom or strong_closing or far_close
        brake_path = brake_pressed and lead_valid and (x_lead < fz_trigger_dist * 1.30)
        speed_gate = (v_kph >= 2.0)

        # EB 진입(롱-호라이즌 허용) + df-연동 '가까이에서 커밋' 편향
        commit_arm_short = gap_eng_ok and (x_lead < EB_LEAD_MAX_DIST)
        commit_arm_long = lead_valid and (predict_gap(T_SUST) >= headway_m(TR_eng)) \
                          and (x_lead < EB_LEAD_MAX_DIST * 1.20)

        # ★ 롱커밋 보수화: '닫힘'이 없으면 롱커밋 금지
        commit_near_gate = (near_enough or strong_closing or far_ttc_gate)
        closing_gate_hard = (v_rel < -REL_CLOSE) or (math.isfinite(ttc) and ttc < TTC_TH)
        # 저속(도심)에서는 롱커밋 봉인(선택): <35 km/h 전면 금지
        if v_kph < 35.0:
            commit_arm_long = False
        if df_mod <= 1.35:
            commit_arm = (commit_arm_short and commit_near_gate) or (commit_arm_long and closing_gate_hard)
        else:
            commit_arm = (commit_arm_short and commit_near_gate) or (commit_arm_long and closing_gate_hard)

        should_coast_raw = (
                brake_path or
                (commit_arm and speed_gate) or
                (near_stop and near_enough and speed_gate) or
                (accel_gate and near_enough and (closing_gate or far_ttc_gate) and speed_gate)
        )

        # 래치/쿨다운
        arm_frames_need = max(1, int(0.06 * S['arm'] * loop_hz))
        # [TUNE] 저속 hold 단축 → 도심 멍때림 억제
        base_hold_s = (0.45 if v_kph < 30.0 else 0.60) * S['hold']
        hold_xgain = 0.0
        if x_lead > 20.0:
            hold_xgain = min(0.90, 0.008 * (x_lead - 20.0))
        base_hold_s += hold_xgain

        cooldown_s = (0.18 if v_kph < 40.0 else 0.28) * S['cooldown']
        min_hold_guard_s = 0.12

        hold_frames = max(1, int(base_hold_s * loop_hz))
        cooldown_frames = max(1, int(cooldown_s * loop_hz))
        min_hold_guard = max(1, int(min_hold_guard_s * loop_hz))

        if not hasattr(self, "_fz_latch_frames"):    self._fz_latch_frames = 0
        if not hasattr(self, "_fz_cooldown_frames"): self._fz_cooldown_frames = 0
        if not hasattr(self, "_fz_arm_frames"):      self._fz_arm_frames = 0
        if not hasattr(self, "_lead_lost_frames"):   self._lead_lost_frames = 0
        if not hasattr(self, "_go_open_frames"):     self._go_open_frames = 0

        self._lead_lost_frames = (self._lead_lost_frames + 1) if (not lead_valid) else 0

        # 해제 함수
        def do_release(reason: str, cd_frames: int):
            try:
                now_boot = now
                dur_s = None
                try:
                    dur_s = now - getattr(self, "_eb_latch_start_t", now)
                except:
                    pass
                _eb_log("EB_END", now_boot, ctx, payload={
                    "reason": str(reason),
                    "duration_s": _safe_round(dur_s, 3),
                    "cooldown_s": _safe_round(cd_frames / loop_hz, 2),
                    "eb_level": int(eb_level),
                    "v_kph": _safe_round(v_kph, 1),
                    "x_lead_m": _safe_round(x_lead, 2),
                    "v_rel_mps": _safe_round(v_rel, 2),
                    "a_ego": _safe_round(a_ego, 3),
                    "a_lead": _safe_round(a_lead, 3),
                    "ttc_s": (float(ttc) if math.isfinite(ttc) else None),
                    "fz_trigger_dist_m": _safe_round(fz_trigger_dist, 2),
                    "gap_hold_ok": bool(gap_hold_ok),
                    "gap_sustain_ok": bool(gap_sustain_ok),
                    "T_SUST": _safe_round(T_SUST, 2),
                    "TR_target": _safe_round(TR_target, 2),
                    "accel_des": _safe_round(accel_des, 3),
                    "accel_cmd_raw": _safe_round(accel_cmd_raw, 3),
                    "globalDfMod": _safe_round(df_mod, 2),
                    "scales": {
                        "ACCEL": _safe_round(ACCEL_SCALE, 2),
                        "DWELL": _safe_round(DWELL_SCALE, 2),
                        "RELEASE": _safe_round(RELEASE_SCALE, 2),
                        "COMMIT_DIST": _safe_round(COMMIT_DIST_SCALE, 2),
                        "NEAR_MULT": _safe_round(NEAR_MULT, 2),
                    },
                    "go_open_frames": int(getattr(self, "_go_open_frames", 0)),
                })
            except:
                pass

            self._fz_latch_frames = 0
            self._fz_cooldown_frames = max(self._fz_cooldown_frames, cd_frames)
            self._coast_release_frames = 0
            self._go_open_frames = 0
            # 해제되면 새 래치 에피소드에서 다시 1회 펄스 가능하도록 리셋
            try:
                self._stall_openroad_pulsed_epoch = False
                self._stall_openroad_pulse_t0 = -1.0
                # 해제 프레임에서는 강제로 False
                self.stallDemandOpenroad = False
            except:
                pass
            try:
                self._eb_last_release_t = now
                if getattr(self, "debug", None) is not None:
                    self.debug.eb_last_release_reason = reason
            except:
                pass

        # 쿨다운이면 금지
        if self._fz_cooldown_frames > 0:
            self._fz_cooldown_frames = max(0, self._fz_cooldown_frames - 1)
            should_coast_raw = False

        # ARM 적치
        if should_coast_raw:
            self._fz_arm_frames = min(arm_frames_need, self._fz_arm_frames + 1)
        else:
            self._fz_arm_frames = max(0, self._fz_arm_frames - 1)

        latched = (self._fz_latch_frames > 0)
        if (not latched) and (self._fz_arm_frames >= arm_frames_need):
            first_hold = int(0.28 * loop_hz) if brake_pressed else hold_frames
            self._fz_latch_frames = max(1, first_hold)
            latched = True
            self._eb_latch_start_t = now
            self._eb_min_release_t = now + min_hold_guard_s
            try:
                if getattr(self, "debug", None) is not None:
                    self.debug.eb_commit_T = T_HOLD
                    self.debug.eb_commit_gap_m = predict_gap(T_HOLD)
                    self.debug.eb_commit_tr_m = headway_m(TR_rel)
            except:
                pass
            _eb_log("EB_START", now, ctx, payload={
                "eb_level": int(eb_level),
                "v_kph": _safe_round(v_kph, 1),
                "x_lead_m": _safe_round(x_lead, 2),
                "v_rel_mps": _safe_round(v_rel, 2),
                "a_ego": _safe_round(a_ego, 3),
                "a_lead": _safe_round(a_lead, 3),
                "ttc_s": (float(ttc) if math.isfinite(ttc) else None),
                "fz_trigger_dist_m": _safe_round(fz_trigger_dist, 2),
                "commit_gap_m": _safe_round(predict_gap(T_HOLD), 2),
                "commit_headway_m": _safe_round(headway_m(TR_rel), 2),
                "REL_CLOSE": _safe_round(REL_CLOSE, 2),
                "TTC_TH": _safe_round(TTC_TH, 2),
                "TR_target": _safe_round(TR_target, 2),
                "T_SUST": _safe_round(T_SUST, 2),
                "sustain_gap_m": _safe_round(predict_gap(T_SUST), 2),
                "sustain_headway_m": _safe_round(headway_m(TR_rel), 2),
                "accel_des": _safe_round(accel_des, 3),
                "accel_cmd_raw": _safe_round(accel_cmd_raw, 3),
                "globalDfMod": _safe_round(df_mod, 2),
                "scales": {
                    "ACCEL": _safe_round(ACCEL_SCALE, 2),
                    "DWELL": _safe_round(DWELL_SCALE, 2),
                    "RELEASE": _safe_round(RELEASE_SCALE, 2),
                    "COMMIT_DIST": _safe_round(COMMIT_DIST_SCALE, 2),
                    "NEAR_MULT": _safe_round(NEAR_MULT, 2),
                },
                "arm_flags": {
                    "commit_arm_short": bool(commit_arm_short),
                    "commit_arm_long": bool(commit_arm_long),
                    "near_gate": bool(commit_near_gate),
                    "near_stop": bool(near_stop),
                    "accel_gate": bool(accel_gate),
                    "closing_gate": bool(closing_gate),
                    "far_ttc_gate": bool(far_ttc_gate),
                }
            })

        if latched:
            self._fz_latch_frames = max(0, self._fz_latch_frames - 1)

            # 가능거리 유지면 래치 연장
            if gap_hold_ok or gap_sustain_ok:
                refill = int(0.25 * loop_hz) + int(min(0.35, max(0.0, (x_lead - 30.0) * 0.006)) * loop_hz)
                self._fz_latch_frames = max(self._fz_latch_frames, refill)

            # 리드 오프닝(지속 필요)
            go_vrel_th = lin(v_kph, v_pts, (0.20, 0.30, 0.40, 0.45))
            go_vlead_rise_th = lin(v_kph, v_pts, (0.45, 0.60, 0.75, 0.90))
            go_alead_th = lin(v_kph, v_pts, (0.25, 0.35, 0.40, 0.45))
            go_vlead_abs_th = lin(v_kph, v_pts, (1.2, 1.5, 1.8, 2.0))

            go_cond_now = (v_rel >= go_vrel_th) and (
                    (vlead_rise >= go_vlead_rise_th) or (a_lead >= go_alead_th) or (v_lead >= go_vlead_abs_th)
            )

            # ★ 즉시 해제 모드: 프레임 카운트 없이 바로 해제 (2025-11-12)
            if (now >= getattr(self, "_eb_min_release_t", 0.0)) and go_cond_now and (not gap_sustain_ok):
                do_release("lead_go_now", int(0.50 * loop_hz))
            # 프레임 카운터는 항상 리셋
            self._go_open_frames = 0

            #go_frames_need = max(1, int(lin(v_kph, v_pts, (0.20, 0.22, 0.24, 0.25)) * loop_hz))
            #if (now >= getattr(self, "_eb_min_release_t", 0.0)) and go_cond_now and (not gap_sustain_ok):
            #    self._go_open_frames = min(go_frames_need, self._go_open_frames + 1)
            #else:
            #    self._go_open_frames = 0

            #if self._go_open_frames >= go_frames_need:
                # ★ 재래치 깜빡임 방지: 해제 후 쿨다운 확대
            #    do_release("lead_go_now", int(0.50 * loop_hz))

            # ★ 플래너 미세 가속도 의지로 인식되도록 임계 완화(저속 가중)
            # [TUNE] 플래너 약한 의지도 해제 신호로 인정(저속 가중)
            rel_th_des = (0.020 if v_kph < 30.0 else 0.040) * RELEASE_SCALE
            rel_th_cmd = 0.06 * RELEASE_SCALE
            planner_wants_accel = (
                    (accel_des >= rel_th_des) or
                    (accel_cmd_raw >= rel_th_cmd) or
                    (a_ego > 0.10)
            )

            if (not gap_sustain_ok) and (now >= getattr(self, "_eb_min_release_t", 0.0)):
                lead_opening = (
                        (v_rel >= +0.10) or
                        (x_lead > fz_trigger_dist * 1.025) or
                        (math.isfinite(ttc) and ttc > TTC_TH * 1.05)
                )
                if self._fz_latch_frames > 0 and (planner_wants_accel or lead_opening):
                    # ★ 의지 감지 시 즉시 해제 + 쿨다운을 넉넉히
                    do_release("early_release_fast",
                               int((0.45 if v_kph < 30.0 else 0.60) * loop_hz))

            # =====================================================================
            # === 방어 로직 (anti-stall / accel override unlock + 페달 즉시 해제) ===
            # =====================================================================

            # 0. 운전자 실제 가속 페달 신호 기반 "즉시 강제 해제"
            #    - gas_pressed == True 라면 EB는 무조건 풀어준다.
            #    - 이건 지연(프레임 누적) 없이 바로 풀어야 하므로 최우선시한다.
            if gas_pressed and (now >= getattr(self, "_eb_min_release_t", 0.0)):
                if self._fz_latch_frames > 0:
                    do_release("driver_gas_override", int(0.18 * loop_hz))
                # driver_gas_override는 즉시 풀어주는 경로라서
                # 아래 추가 로직은 굳이 더 체크 안 해도 됨.
            else:
                # 1. 플래너/롱컨이 가속 의지를 냈는데 EB가 그걸 눌러서 accel_des가 못 커지는
                #    '자기잠금' 상황을 풀어주기 위한 조건들

                accel_intent_override = (
                        (accel_des > 0.02) or  # 플래너가 양의 가속을 요구하는 중
                        (accel_cmd_raw > 0.02) or  # 저수준 가속 명령도 양수
                        (a_ego > 0.15)  # 실제 차가 이미 가속 쪽으로 기울고 있음
                )

                # 2. 유령 리드 방어:
                #    status는 True라 EB 로직이 돌고 있지만 사실상 위협이 사라진 상황.
                ghost_lead_clear = (
                        (x_lead > max(80.0, fz_trigger_dist * 1.5)) and  # 앞차로 인식한 대상이 충분히 멀다
                        (v_rel >= -0.2) and  # 우리가 들이받는 중도 아니다
                        (now >= getattr(self, "_eb_min_release_t", 0.0))  # 최소 EB 유지시간은 지났다
                )

                # 누적 카운터 준비
                #if not hasattr(self, "_fz_driver_override_frames"):
                #    self._fz_driver_override_frames = 0

                #if accel_intent_override or ghost_lead_clear:
                #    self._fz_driver_override_frames += 1
                #else:
                #    self._fz_driver_override_frames = 0

                # 약 0.1초 정도(필요하면 조정 가능) 연속으로 "해제해!"라는 의지가 있으면 해제
                #need_override_frames = max(1, int(0.10 * loop_hz))

                #if (self._fz_latch_frames > 0) and (self._fz_driver_override_frames >= need_override_frames):
                #    do_release("driver_override_unlock", int(0.18 * loop_hz))
                #    self._fz_driver_override_frames = 0  # 해제 후 카운터 리셋

                # ★ 즉시 해제 모드: 누적 프레임 없이 바로 해제 (2025-11-12)
                if (self._fz_latch_frames > 0) and (accel_intent_override or ghost_lead_clear):
                    do_release("driver_override_unlock", int(0.18 * loop_hz))

            # =====================================================================
            # === 방어 로직 끝 =====================================================
            # =====================================================================
            # =====================================================
            # [반드시 들어가야 하는 버그 방어 가드]
            # 상황:
            #   - EB 래치 때문에 force_accel_zero=True → accel=0 상태 유지 중
            #   - 근데 실제로는 앞차 위협이 사실상 없어졌음
            #   - 이 상태로 accel=0을 계속 강제하는 건 "멍때림 버그"
            #
            # 조건:
            #   1) 리드가 유효하지 않거나 (lead_valid == False)
            #      -> 즉 앞차 없는데 EB가 남아있으면 말이 안됨
            #
            #   2) 또는 리드가 있다고 잡혀도 사실상 위협이 완전히 끝난 상태:
            #      - 충분히 멀다: x_lead > 40m (또는 트리거 거리 대비 아주 여유)
            #      - closing도 아님: v_rel >= -0.5 m/s
            #      - TTC 널널: ttc > 4.0초 (또는 ∞)
            #   이건 "앞차는 있지만 우리가 들이받을 일 없다" = EB 유지 명분 없음
            #
            #   그리고 최소 홀드 시간(self._eb_min_release_t)은 이미 지났어야 해
            #   → 급브레이크 직후 바로 풀리는 걸 막기 위한 안전장치.
            # =====================================================

            if now >= getattr(self, "_eb_min_release_t", 0.0):
                no_lead_anymore = (not lead_valid)

                # 리드가 있다고는 하지만 사실상 threat 아님
                lead_far_and_safe = (
                    (x_lead > 40.0) and                          # 앞차 멀리 감
                    (v_rel >= -0.5) and                          # 우리가 빠르게 들이받는 중 아님
                    ((math.isfinite(ttc) and ttc > 4.0) or       # TTC 여유 충분
                     (not math.isfinite(ttc)))                   # 혹은 상대 속도차상 추돌 불가능
                )

                if self._fz_latch_frames > 0 and (no_lead_anymore or lead_far_and_safe):
                    # 여기서 바로 EB를 풀어버린다
                    do_release("no_lead_force_release", int(0.25 * loop_hz))
                    # 쿨다운을 넣어주니까 바로 다시 EB 재래치하려고 덤비지 않음
                    # 이게 '앞차도 없는데 accel=0으로 멍때림'을 영구 차단한다.

            # 워치독: 위협 소멸 시 해제 (원래 코드)
            closing_now = (
                    (v_rel < -REL_CLOSE) or
                    (math.isfinite(ttc) and ttc < TTC_TH * 0.92) or
                    (vlead_drop >= 0.55)
            )
            # ★ safe_gap 완화: 과대 fz_trigger_dist 의존 완화 + 절대상한
            _safe_ref = min(fz_trigger_dist * 0.62, 35.0)
            safe_gap = (
                    (x_lead > max(7.0, _safe_ref)) or
                    (math.isfinite(ttc) and ttc > 2.3)
            )
            # [FIX] sustain_ok이더라도 '충분히 안전'하면 해제 허용
            sustain_soft_safe = (
                    (x_lead > max(50.0, fz_trigger_dist * 1.20)) or
                    (math.isfinite(ttc) and ttc > 6.0) or
                    (v_rel >= 0.0)
            )
            if (self._fz_latch_frames > 0) and (now >= getattr(self, "_eb_min_release_t", 0.0)) \
                    and safe_gap and (not closing_now) and (sustain_soft_safe or (not gap_sustain_ok)):
                do_release("watchdog_no_threat_soft", int(0.55 * loop_hz))

            # 리드 상실 → 해제
            if self._fz_latch_frames > 0 and getattr(self, "_lead_lost_frames", 0) >= 3 \
                    and (now >= getattr(self, "_eb_min_release_t", 0.0)):
                do_release("lead_lost", int(0.22 * loop_hz))

            # 하드캡(안전)
            latch_age = (now - getattr(self, "_eb_latch_start_t", now))
            # ★ 하드 타임캡: 고속에서 0.2s 단축(2.0→1.8)
            # [TUNE] 타임캡을 속도대별로 더 보수화
            cap_s = (0.9 if v_kph < 30.0 else (1.3 if v_kph < 60.0 else 1.8))
            if self._fz_latch_frames > 0 and latch_age >= cap_s and \
                    ((not lead_valid) or (math.isfinite(ttc) and ttc > 2.8) or
                     (x_lead > 10.0) or (v_rel >= -0.4)):
                # [FIX] 장시간 래치 후엔 더 긴 쿨다운으로 재ARM 깜빡임 방지
                extra_cd = 0.80 if latch_age > 3.0 else 0.38
                do_release("failsafe_time_cap", int(extra_cd * loop_hz))

            # -----------------------------------------------------
            # ★ 강제 워치독: 위협이 사실상 없거나 가속 의지가 보이면 0.6s 내 무조건 해제
            if self._fz_latch_frames > 0 and (now >= getattr(self, "_eb_min_release_t", 0.0)):
                lead_far_and_safe = (
                        (x_lead > 40.0) and
                        ((not math.isfinite(ttc)) or (ttc > 4.0)) and
                        (v_rel >= -0.5)
                )
                mild_intent = (accel_des > 0.015) or (accel_cmd_raw > 0.02) or (a_ego > 0.10)
                if latch_age >= 0.6 and (lead_far_and_safe or mild_intent) and (not gap_sustain_ok):
                    do_release("anti_stall_watchdog", int(0.45 * loop_hz))

            # -----------------------------------------------------
            # ★ 최종 멍때림 가드(Last resort):
            #    - 모든 방어를 지나도 accel=0로 버티면 강제 해제
            # 조건:
            #   1) 래치 최소 유지시간 지남(now >= _eb_min_release_t)
            #   2) 래치가 충분히 길다(저속 0.70s / 그 외 0.90s 이상)
            #   3) 플래너/차량의 가속 의지가 매우 미약(accel_des/accel_cmd_raw/a_ego 모두 소량 이하)
            #   4) 위협이 약하거나 없음(v_rel ≥ guard 또는 ttc > guard 또는 ∞)
            #   5) gap_sustain_ok == False (유지 명분 없음)
            if self._fz_latch_frames > 0 and (now >= getattr(self, "_eb_min_release_t", 0.0)) and (not gap_sustain_ok):
                # 속도대별 임계
                if v_kph < 35.0:
                    stall_age_need = 0.70  # 도심/저속에서 더 빠르게 끊기
                    vrel_guard = -0.25
                    ttc_guard  = 4.5
                    cooldown_s = 0.55
                else:
                    stall_age_need = 0.90
                    vrel_guard = -0.30
                    ttc_guard  = 5.0
                    cooldown_s = 0.60

                final_intent_weak = (accel_des <= 0.010) and (accel_cmd_raw <= 0.015) and (a_ego <= 0.08)
                final_threat_weak = (v_rel >= vrel_guard) or (not math.isfinite(ttc)) or (ttc > ttc_guard)

                if (latch_age >= stall_age_need) and final_intent_weak and final_threat_weak:
                    # 원인 카운트(있을 때만)
                    try:
                        if hasattr(self, "_cause_counts"):
                            self._cause_counts["stall_final"] = int(self._cause_counts.get("stall_final", 0)) + 1
                        if getattr(self, "debug", None) is not None:
                            self.debug.stall_final = True
                    except Exception:
                        pass
                    do_release("anti_stall_final", int(cooldown_s * loop_hz))

            # === STALL OPENROAD 펄스 트리거(에피소드당 1회) ===
            # 위의 해제 로직들을 모두 시도했음에도 래치가 남아있는 프레임에서 1회 펄스
            if (getattr(self, "_fz_latch_frames", 0) > 0) and (not self._stall_openroad_pulsed_epoch):
                self._stall_openroad_pulse_t0 = now
                self._stall_openroad_pulsed_epoch = True

        # 최종 EB 상태
        self.force_accel_zero = (getattr(self, "_fz_latch_frames", 0) > 0)
        self.engine_brake_active = self.force_accel_zero

        # TR 보정
        tr_active_bias = 0.95 if self.engine_brake_active else 1.00
        try:
            release_age = now - getattr(self, "_eb_last_release_t", -1.0)
        except:
            release_age = None
        tr_punch = 0.84 if (
                    release_age is not None and 0.0 <= release_age < 0.80 and not self.engine_brake_active) else 1.00

        TR_cmd_base = TR_target * TR_gain * tr_active_bias * tr_punch
        TR_floor = TR_min
        TR_cmd = max(TR_cmd_base, TR_floor)
        TR_new = 0.25 * TR_cmd + 0.75 * TR_target

        # === stallDemandOpenroad 펄스 출력 ===
        # t0로부터 STALL_OPENROAD_PULSE_S 동안만 True, 이후 자동 False
        pulse_active = False
        try:
            t0 = float(getattr(self, "_stall_openroad_pulse_t0", -1.0))
            if t0 >= 0.0:
                age = now - t0
                if age <= STALL_OPENROAD_PULSE_S:
                    pulse_active = True
                else:
                    # 기간이 지났으면 자동 종료 및 리셋
                    self._stall_openroad_pulse_t0 = -1.0
        except Exception:
            pass
        try:
            self.stallDemandOpenroad = bool(pulse_active)
        except Exception:
            pass

        # 디버그 노출(선택)
        try:
            if getattr(self, "debug", None) is not None:
                self.debug.globalDfMod = df_mod
                self.debug.df_scales = dict(accel=ACCEL_SCALE, dwell=DWELL_SCALE,
                                            release=RELEASE_SCALE, commit_dist=COMMIT_DIST_SCALE)
                self.debug.fz_trigger_dist = fz_trigger_dist
                self.debug.near_mult = NEAR_MULT
        except:
            pass

        return TR_new

    # ==================================== [EB 종료] ==================================== #

    # ---------------------------
    # Lead 업데이트 (외부에서 호출)
    # ---------------------------
    def update_lead(self, v_lead=None, a_lead=None, x_lead=None, status=False, new_lead=False):
        self.lead_data.v_lead = v_lead
        self.lead_data.a_lead = a_lead
        self.lead_data.x_lead = x_lead
        self.lead_data.status = status
        self.lead_data.new_lead = new_lead

    # ---------------------------
    # 차량 상태 업데이트 (CS -> 내부 CarData)
    # ---------------------------
    def _update_car(self, CS):
        self.car_data.v_ego = CS.vEgo
        self.car_data.a_ego = CS.aEgo
        self.car_data.left_blinker = CS.leftBlinker
        self.car_data.right_blinker = CS.rightBlinker
        self.car_data.cruise_enabled = CS.cruiseState.enabled
        # ★ 추가: 엑셀 오프 감지에 필요
        self.car_data.gas_pressed = bool(getattr(CS, "gasPressed", False))
        # ★ 추가: 엑셀/브레이크 입력(EB ARM/해제 로직에서 직접 사용)
        self.car_data.brake_pressed = bool(getattr(CS, "brakePressed", False))

    # ---------------------------
    # 모델 입력 반환
    # ---------------------------
    def get_model_input(self):
        return np.array([self._norm(self.car_data.v_ego, 'v_ego'),
                         self._norm(self.lead_data.v_lead, 'v_lead'),
                         self._norm(self.lead_data.a_lead, 'a_lead'),
                         self._norm(self.lead_data.x_lead, 'x_lead')])

    # ---------------------------
    # 라이브 파라미터 로드
    # ---------------------------
    def _get_live_params(self):
        s = Params().get("globalDfMod", encoding="utf8")
        try:
            self.tr_safety_scale = float(s) if s is not None else DEFAULT_TR_SAFETY_SCALE
        except (ValueError, TypeError):
            self.tr_safety_scale = DEFAULT_TR_SAFETY_SCALE
        self.tr_safety_scale = clip(self.tr_safety_scale, 1.0, 2.5)

        m = Params().get("minTR", encoding="utf8")
        try:
            self.min_TR = float(m) if m is not None else DEFAULT_TR
        except (ValueError, TypeError):
            self.min_TR = DEFAULT_TR
        self.min_TR = clip(self.min_TR, 0.8, 1.5)

        # === EB 튜닝 파라미터(없으면 기본) ===
        def _pfloat(key, default):
            try:
                s = Params().get(key, encoding="utf8")
                return float(s) if s is not None else float(default)
            except Exception:
                return float(default)

        # EB 레벨: default 0, clamp [0, 3]
        try:
            _raw = Params().get("EngineBrakeLevel", encoding="utf8")
            _raw = _raw.strip() if isinstance(_raw, str) else _raw
            lvl = int(_raw) if _raw not in (None, "") else 0
        except Exception:
            lvl = 0

        self.eb_level = max(0, min(3, lvl))

        # 거리 스케일: 더 일찍 코스트로 진입(기본 1.30) -  PSK
        self.eb_forcezero_dist_scale = clip(_pfloat("ebForceZeroDistScale", 1.30), 1.0, 1.6)
        # 리드 신뢰 거리 스케일(기본 1.10)
        self.eb_lead_conf_scale = clip(_pfloat("ebLeadConfScale", 1.10), 1.0, 1.3)
        # 엑셀 오프 dwell 시간(ms) — 운전자 의도 확정(기본 150ms)
        self.eb_coast_release_ms = int(max(80, min(400, _pfloat("ebCoastReleaseMs", 150))))

    # ---------------------------
    # 파일/성향 저장/로드 등 (기존 로직 유지)
    # ---------------------------
    def _ensure_style_dir(self):
        try:
            d = os.path.dirname(STYLE_FILE)
            if d and not os.path.exists(d):
                os.makedirs(d, exist_ok=True)
        except Exception as e:
            print(f"[DriverStyle] ensure dir failed: {e}")

    def _save_driver_style(self):
        try:
            with open(STYLE_FILE, "w") as f:
                json.dump(self.driver_style, f, indent=2)
            print(f"[DriverStyle] Saved to {STYLE_FILE}")
        except Exception as e:
            print(f"[DriverStyle] Save failed: {e}")

        try:
            with open(WEB_STYLE_FILE, "w") as f:
                json.dump(self.driver_style, f, indent=2)
            print(f"[DriverStyle] Saved to {WEB_STYLE_FILE}")
        except Exception as e:
            print(f"[DriverStyle] Save failed: {e}")

    def _load_driver_style(self):
        if os.path.exists(STYLE_FILE):
            try:
                with open(STYLE_FILE, "r") as f:
                    data = json.load(f)
                    bb = float(data.get("brake_bias", 1.0))
                    ab = float(data.get("accel_bias", 1.0))
                    self.driver_style["brake_bias"] = clip(bb, 0.8, 2.0)
                    self.driver_style["accel_bias"] = clip(ab, 0.7, 1.2)
            except Exception as e:
                print(f"[DriverStyle] Load failed: {e}")

    # ---------------------------
    # 운전자 스타일 업데이트 (EMA + 장기 안정화)
    # ---------------------------
    def _update_driver_style(self, CS, lead_distance=None, road_curve_factor=0.0):
        now = sec_since_boot()
        accel = float(getattr(CS, "aEgo", 0.0))
        brake_pressed = bool(getattr(CS, "brakePressed", False))

        # 브레이크 이벤트 기반 점수
        brake_event = 1.0 if brake_pressed else 0.0
        self.brake_intensity = 0.9 * getattr(self, 'brake_intensity', 0.0) + 0.1 * brake_event

        lead_factor = 0.0
        if lead_distance is not None:
            lead_factor = max(0.0, min(1.0, (50 - lead_distance) / 50))

        sudden_brake = 0.5 if accel < -2.0 else 0.0
        brake_score = self.brake_intensity * 0.5 + lead_factor * 0.3 + sudden_brake * 0.2
        brake_bias = clip(0.8 + brake_score * 1.2, 0.8, 2.0)

        # 가속 점수 계산(기존 로직 유지)
        norm_accel = max(0.0, min(1.0, accel / 0.8))
        if not hasattr(self, "_last_accel"):
            self._last_accel = accel
        jerk = accel - self._last_accel
        self._last_accel = accel
        norm_jerk = max(0.0, min(1.0, jerk / 1.0))
        norm_curve = max(0.0, min(1.0, abs(road_curve_factor) / 0.02))

        accel_score = (0.5 * norm_accel) + (0.3 * norm_curve) + (0.2 * norm_jerk)
        mapped = accel_score ** 1.5

        if accel < 0.0:
            bias_raw = 1.2
        elif accel >= 0.5:
            bias_raw = 0.6 + 0.2 * (1.0 - min(1.0, (accel - 0.5) / 0.3))
        else:
            bias_raw = 1.2 * (1.0 - mapped) + 0.75 * mapped
            if bias_raw < 0.75:
                bias_raw = 0.75

        if not hasattr(self, "_accel_bias_smoothed"):
            self._accel_bias_smoothed = 1.2
        alpha = 0.2
        self._accel_bias_smoothed = alpha * bias_raw + (1.0 - alpha) * self._accel_bias_smoothed
        accel_bias = self._accel_bias_smoothed

        # 도로 타입 반영
        road_type = bool(self.sm['roadLimitSpeed'].isHighway)
        if road_type:  # highway
            brake_bias *= 1.1
            accel_bias *= 0.9
        else:
            brake_bias *= 0.9
            accel_bias *= 1.1

        # 최종 저장(EMA)
        self.driver_style["brake_bias"] = 0.9 * self.driver_style.get("brake_bias", 1.0) + 0.1 * brake_bias
        self.driver_style["accel_bias"] = 0.9 * self.driver_style.get("accel_bias", 1.0) + 0.1 * accel_bias

        self._apply_long_term_style()

        if now - getattr(self, 'last_style_update', 0) > getattr(self, 'style_update_interval', 300):
            self._save_driver_style()
            self.last_style_update = now
            print(f"[DriverStyle] Updated → {self.driver_style}, road_type={road_type}")

    def _apply_long_term_style(self):
        if os.path.exists(STYLE_FILE):
            try:
                with open(STYLE_FILE, "r") as f:
                    past_style = json.load(f)
                self.driver_style["brake_bias"] = (self.driver_style["brake_bias"] + past_style.get("brake_bias", 1.0)) / 2
                self.driver_style["accel_bias"] = (self.driver_style["accel_bias"] + past_style.get("accel_bias", 1.0)) / 2
            except Exception as e:
                print(f"[DriverStyle] Long-term style apply failed: {e}")
