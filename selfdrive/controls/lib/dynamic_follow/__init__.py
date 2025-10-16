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
from common.numpy_fast import interp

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
# =========================

"""

"""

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
        self.sm = messaging.SubMaster((['roadLimitSpeed']))

        # --- DF 이벤트 스케일러 상태 (기본값 튜닝) --- (20250922)
        self._df_event_scale = 1.0
        self._df_event_target = 1.0
        self._df_event_hold_until = 0.0
        self._lead_hist = []

        # 빠른 반응(EMA 강화), 더 민첩한 출발(하한 ↓), 과보수 억제(상한 ↓)
        self._event_alpha = 0.38  # (기존 0.25 권장 → 빠르게 반응)
        self._event_min = 0.90  # (기존 0.93) 출발 시 더 민첩
        self._event_max = 1.22  # (기존 1.30) 급감속/근접시 '중간 정도' 여유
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
        self.sng_start_TR = 1.0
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
        self.is_auto_profile = False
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
        # live params, car 상태, 프로파일 갱신
        self._get_live_params()
        self._update_car(CS)
        self._get_profiles()

        # 운전자 성향 갱신
        self._update_driver_style(CS)

        if self.log_auto_df:
            self._gather_data()

        if not self.lead_data.status:
            self.TR = DEFAULT_TR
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

            return max(self.min_TR, TR_smoothed) * eff_dfscale

        # --- 앞차 있음: EB 처리 후 TR 산출 ---
        TR_out = self.engine_brake_mod(TR_target, TR_target, None, y_table_override=y_dist, eb_level=None)

        # 앞차가 살짝이라도 움직이면 EB 즉시 해제
        #if lead_exists and (lead.v_lead or 0) > 0.05:
        #    self.engine_brake_active = False
        #    self.force_accel_zero = False

        # ★ 최종: min_TR 바닥 → (TR_out) → globalDfMod * event_df 결합
        return max(self.min_TR, TR_out) * eff_dfscale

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

    def _safe_round(x, n=3):
        try:
            return round(float(x), n)
        except:
            return None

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

    def _ensure_eb_logpath(self):
        """날짜별 파일 경로 생성/롤오버."""
        try:
            os.makedirs(EB_LOG_DIR, exist_ok=True)
        except:
            pass
        today = time.strftime("%Y-%m-%d")
        path = os.path.join(EB_LOG_DIR, f"eb_events_{today}.log")
        # 날짜 바뀌면 경로 갱신
        if getattr(self, "_eb_log_path", None) != path:
            setattr(self, "_eb_log_path", path)
        return path

    def _eb_log_event(self, event: str, now_ts: float, ctx: dict, payload: dict):
        """EB 시작/종료 한 줄 JSON 기록 (전환 시에만 호출)."""
        try:
            path = self._ensure_eb_logpath(self)
            rec = {
                "ts": datetime.fromtimestamp(now_ts, KST).isoformat(),
                "event": event,  # "EB_START" | "EB_END"
                "boot_ts": now_ts,  # sec_since_boot() 기준이면 그대로
                "is_highway": bool(ctx.get("is_highway", False)),
                "lat": ctx.get("lat"),  # 없으면 None
                "lon": ctx.get("lon"),  # 없으면 None
                **payload,
            }
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            # 로그 실패는 주행에 영향 없도록 무시
            pass

    # =================================== [EB 시작] ==================================== #
    # 개선사항(오프닝 차단, 해제 가드 완화, 래치 연장 보수화, 저속/도심 Time-cap 보강, 도심 RECO 저속 구간 속도의존 복원, 채터링 적응형 억제)
    # 도심에서 불필요한 EB 진입이 줄고, 리드가 움직이거나 내가 가속 의도를 보이면 더 빨리 풀며, 해제 후에는 답답함을 줄이는 펀치가 들어갑니다.
    # 로그도 그 방향으로 나와요(조기 해제 비중↑, 짧은 래치).
    def engine_brake_mod(self, TR_base, TR_target, df_profile, y_table_override=None, eb_level=None):
        """
       짧게 핵심만 정리 하면:

        * 전제/범위: [콤마 페달만 사용, 브레이크는 운전자 + 디젤 차량 가정] 기존 인터페이스 유지(드롭인 교체 가능).
        * 레벨 튠(L0~L3): EB 감도·거리·TTC·유지시간 등 스케일링. 페달 전제 시 유지시간↓, 쿨다운↑, ARM 프레임↑로 과민 억제.
        * DF 연동 보정: `df_profile.globalDfMod`로 ARM 임계(ACCEL), dwell, 조기해제(RELEASE), 커밋거리/NEAR 게이트 동적 스케일.
        * 신뢰도 높은 리드 처리: 리드 거리/속도/가속을 EMA로 평활 + 0.6s 속도변화 추적(닫힘/열림 감지 강화).
        * 거리 기준 재설계: 속도·환경(시내/고속)·레벨별 권장거리 테이블(RECO)을 EB 트리거거리/NEAR 배수에 직접 반영 → 시내 과민 진입 억제.
        * 커밋 게이트 강화: 근접/닫힘/TTC/브레이크 경로/속도 게이트 종합, [열림·비위협 상황에선 커밋 차단] (closing_hard 없으면 금지).
        * 래치/해제 로직:
          * 유지·리필: 안전/닫힘일 때만 리필, 시내 저속은 자동 조기해제 및 하드 타임캡 단축.
          * 조기 해제: 리드 열림, 가속 의도(플래너/페달), 워치독(위협 없음), 리드 상실 등에서 즉시 해제.
          * 적응형 채터링 억제: 최근 빠른 해제 빈도에 따라 ARM 프레임·쿨다운·트리거거리 자동 가중.
        * EB 상태/출력: `force_accel_zero`를 EB 플래그로 사용, [EB 중 TR 약간↑, 해제 직후 재가속 ‘펀치’] (디젤·시내·페달 Only에서 더 강함) 적용해 빠른 복귀.
        * 초저속 가드: 2kph 미만은 EB 비활성.
        * 풍부한 로깅: EB_START/END 시 속성(속도·TTC·스케일·리코·해제사유 등) 기록, GPS/KST 지원.

        """
        import os, time, json, math
        from datetime import datetime
        try:
            from common.realtime import sec_since_boot
        except Exception:
            sec_since_boot = None
        try:
            # KST가 있으면 로그 타임스탬프에 사용
            from selfdrive.webui.openpilot_control_web import KST as _KST
        except Exception:
            _KST = None

        # ========================= 사용자/차량 전제 =========================
        PEDAL_ONLY = bool(getattr(self, "pedal_only_mode", True))  # 콤마 페달만 사용
        IS_DIESEL = bool(getattr(self, "is_diesel", True))  # 디젤 차량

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
            except:
                pass
            today = time.strftime("%Y-%m-%d")
            path = os.path.join(EB_LOG_DIR, f"eb_events_{today}.log")
            if getattr(self, "_eb_log_path", None) != path:
                setattr(self, "_eb_log_path", path)
            return path

        def _eb_log(event: str, now_boot: float, ctx: dict, payload: dict):
            try:
                path = _ensure_eb_logpath()
                ts = datetime.fromtimestamp(time.time(), _KST).isoformat() if _KST else datetime.fromtimestamp(
                    time.time()).isoformat()
                rec = {
                    "ts": ts,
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

        # ========================= 레벨 스케일 ======================
        # L0=off, L1=보수, L2=밸런스, L3=액티브
        SCALE = {
            0: dict(dist=1.00, ttc=1.00, rel_close=1.00, a_lead_off=0.00,
                    lead_dist=1.00, dwell=1.00, hold=1.00, cooldown=1.00, arm=1.00),
            1: dict(dist=0.92, ttc=0.95, rel_close=1.00, a_lead_off=0.00,
                    lead_dist=0.92, dwell=1.00, hold=0.90, cooldown=1.00, arm=1.00),
            2: dict(dist=1.12, ttc=1.10, rel_close=0.90, a_lead_off=+0.03,
                    lead_dist=1.10, dwell=0.90, hold=1.05, cooldown=0.90, arm=0.90),
            3: dict(dist=1.25, ttc=1.20, rel_close=0.80, a_lead_off=+0.06,
                    lead_dist=1.25, dwell=0.80, hold=1.10, cooldown=0.85, arm=0.85),
        }

        if eb_level is None:
            eb_level = getattr(self, "eb_level", 1)
        try:
            eb_level = int(eb_level)
        except:
            eb_level = 1
        eb_level = max(0, min(3, eb_level))

        # 복사본으로 수정(원본 SCALE 보존)
        S = dict(SCALE[eb_level])

        # 콤마 페달 전제: 유지시간↓, 재커밋 쿨다운↑, ARM 프레임↑ (과민 억제)
        if PEDAL_ONLY:
            S['hold'] *= 0.85
            S['cooldown'] *= 1.10
            S['arm'] *= 1.05

        # ==================== 레벨별 프리셋 + 오버라이드 ==============
        LEVEL_PRESET = {
            0: {"fz": 1.18, "lead": 1.02, "dwell": 190},  # 의미상 유지(EB 비활성)
            1: {"fz": 1.16, "lead": 1.00, "dwell": 200},  # 보수(가까워야 EB)
            2: {"fz": 1.18, "lead": 1.02, "dwell": 190},  # 밸런스
            3: {"fz": 1.20, "lead": 1.05, "dwell": 170},  # 액티브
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
            return max(1.00, min(2.20, cand))  # 실무 안전 범위

        df_mod = _get_df_mod(df_profile)

        def _clip(x, lo, hi):
            return hi if x > hi else (lo if x < lo else x)

        ACCEL_SCALE = _clip(1.0 + 0.25 * (df_mod - 1.0), 0.80, 1.35)  # ARM 가속임계
        DWELL_SCALE = _clip(1.0 - 0.22 * (df_mod - 1.0), 0.75, 1.25)  # 엑셀-오프 dwell
        RELEASE_SCALE = _clip(1.0 + 0.38 * (df_mod - 1.0), 0.85, 1.55)  # 조기해제 임계
        if PEDAL_ONLY:
            # 가속 의도 감지 시 더 빨리 풀어주도록 완화
            RELEASE_SCALE *= 0.90

        # df: 민첩할수록(↓) 커밋거리 축소, near 더 타이트
        COMMIT_DIST_SCALE = _clip(1.0 + 0.25 * (df_mod - 1.40), 0.85, 1.15)
        NEAR_MULT_SCALE = _clip(1.0 + 0.15 * (df_mod - 1.40), 0.88, 1.12)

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

        # L0: 완전 비활성
        if eb_level == 0:
            for _n in (
            "_fz_latch_frames", "_fz_cooldown_frames", "_fz_arm_frames", "_lead_lost_frames", "_go_open_frames"):
                try:
                    setattr(self, _n, 0)
                except:
                    pass
            self.force_accel_zero = False
            self.engine_brake_active = False
            return TR_target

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

        # 유틸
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

        # ===== 환경별 베이스 =====
        if is_hw:
            FZ_base_m, FZ_gain_s = lin(v_kph, v_pts, (22.0, 32.0, 46.0, 58.0)), lin(v_kph, v_pts, (1.2, 1.6, 1.9, 2.2))
            REL_CLOSE_E, TTC_TH_E, A_LEAD_TH_E = 1.0, 7.0, -0.25
            NEAR_MULT = 1.24
        else:
            FZ_base_m, FZ_gain_s = lin(v_kph, v_pts, (14.0, 19.0, 25.0, 31.0)), lin(v_kph, v_pts, (0.8, 1.1, 1.4, 1.6))
            REL_CLOSE_E, TTC_TH_E, A_LEAD_TH_E = 0.6, 5.0, -0.22
            NEAR_MULT = 1.35

        # 1차 임계
        fz_trigger_dist = (FZ_base_m + v_ego * FZ_gain_s) * FZ_DIST_SCALE * EB_ENV_DIST * S['dist']
        REL_CLOSE = REL_CLOSE_E * S['rel_close']
        TTC_TH = TTC_TH_E * S['ttc']
        A_LEAD_TH = A_LEAD_TH_E + S['a_lead_off']

        # =========================
        # ===[ RECO DIST TABLE ]===
        # =========================
        RECO = {
            "CITY": {
                1: {"pre": (13.8, 27.5, 45.8), "eb": (11.9, 23.8, 39.7)},
                2: {"pre": (12.5, 25.0, 41.7), "eb": (10.8, 21.7, 36.1)},
                3: {"pre": (11.3, 22.5, 37.5), "eb": (9.8, 19.5, 32.5)},
            },
            "HW": {
                1: {"pre": (17.4, 34.9, 58.7), "eb": (14.7, 29.3, 49.4)},
                2: {"pre": (15.8, 31.7, 53.3), "eb": (13.3, 26.7, 44.4)},
                3: {"pre": (14.3, 28.6, 48.0), "eb": (12.0, 24.0, 40.0)},
            }
        }

        # 저속(≤30)·중저속(30~60)·중고속(≥60) 선형 보간으로 속도의존 복원
        def _interp_three(v_kph, a30, a60, a100):
            if v_kph <= 30.0:
                return a30
            elif v_kph <= 60.0:
                t = (v_kph - 30.0) / 30.0
                return a30 + t * (a60 - a30)
            else:
                t = min(1.0, (v_kph - 60.0) / 40.0)
                return a60 + t * (a100 - a60)

        def _pick_reco(is_highway: bool, level: int, v_kph: float):
            env = "HW" if is_highway else "CITY"
            lvl = max(1, min(3, int(level)))
            pre30, pre60, pre100 = RECO[env][lvl]["pre"]
            eb30, eb60, eb100 = RECO[env][lvl]["eb"]
            pre = _interp_three(v_kph, pre30, pre60, pre100)
            eb = _interp_three(v_kph, eb30, eb60, eb100)
            return max(0.0, pre), max(0.0, eb)

        # 권장거리 → 트리거/near 반영
        pre_rec_base, eb_rec_base = _pick_reco(is_hw, max(1, min(3, eb_level)), v_kph)
        eb_rec = eb_rec_base * COMMIT_DIST_SCALE
        pre_rec = pre_rec_base * NEAR_MULT_SCALE
        eb_rec = max(6.0, eb_rec)
        pre_rec = max(eb_rec * 1.05, pre_rec)

        fz_trigger_dist = eb_rec
        NEAR_MULT = max(1.02, pre_rec / max(1e-3, eb_rec))

        # 콤마 페달 전제: 시내 과민 더 줄이기 / 고속은 캐릭터 유지
        if PEDAL_ONLY:
            if is_city:
                fz_trigger_dist *= 0.96  # EB 시작 살짝 늦춤
                NEAR_MULT = max(1.02, NEAR_MULT * 0.94)
            else:
                NEAR_MULT = max(1.02, NEAR_MULT * 0.98)

        # 거리 임계(리드 신뢰 상한) - 컨텍스트 반영 후 보정
        EB_LEAD_MAX_DIST = lin(v_kph, v_pts, (100.0, 140.0, 190.0, 240.0)) \
                           * EB_LEAD_CONF * S['lead_dist'] * COMMIT_DIST_SCALE
        if PEDAL_ONLY and is_city:
            EB_LEAD_MAX_DIST *= 0.90

        # ========================= 나머지 로직 =========================
        # TTC
        ttc = (x_lead / (-v_rel)) if (v_rel < -1e-3) else math.inf

        # 예측 모델 (coast 감속 추정)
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
        near_enough = (x_lead < fz_trigger_dist * NEAR_MULT)
        closing_low = (v_kph < 55.0) and (flags_any >= 1)
        closing_nom = (v_rel < -REL_CLOSE) or (math.isfinite(ttc) and ttc < TTC_TH)
        closing_gate = closing_low or closing_nom or strong_closing or far_close
        brake_path = brake_pressed and lead_valid and (x_lead < fz_trigger_dist * 1.30)
        speed_gate = (v_kph >= 2.0)

        # EB 진입 허용 (원본 + 오프닝 차단 게이트)
        commit_arm_short = gap_eng_ok and (x_lead < EB_LEAD_MAX_DIST)
        commit_arm_long = lead_valid and (predict_gap(T_SUST) >= headway_m(TR_eng)) and (
                    x_lead < EB_LEAD_MAX_DIST * 1.20)

        # 민첩(df 낮음)일수록 near/closing 없으면 롱커밋 제한
        commit_near_gate = (near_enough or strong_closing or far_ttc_gate)
        if PEDAL_ONLY and is_city:
            # 시내: '근접' + (닫힘 or TTC) 필요 → 불필요 EB 감소
            commit_near_gate = near_enough and (closing_gate or far_ttc_gate)

        if df_mod <= 1.35:
            commit_arm = (commit_arm_short and commit_near_gate) or (commit_arm_long and commit_near_gate)
        else:
            commit_arm = commit_arm_short or commit_arm_long

        # ★ 오프닝/비위협 상황 차단: 충분히 닫히지 않으면 커밋 금지
        closing_hard = (v_rel < -max(REL_CLOSE, 0.2)) or (math.isfinite(ttc) and ttc < TTC_TH) or (a_lead <= -0.2)
        if not closing_hard:
            commit_arm_short = False
            commit_arm_long = False
            commit_arm = False

        should_coast_raw = (
                brake_path or
                (commit_arm and speed_gate) or
                (near_stop and near_enough and speed_gate) or
                (accel_gate and near_enough and (closing_gate or far_ttc_gate) and speed_gate)
        )

        # ---------------- 래치/해제/보호 ----------------
        arm_frames_need = max(1, int(0.06 * S['arm'] * loop_hz))
        base_hold_s = (0.55 if v_kph < 30.0 else 0.70) * S['hold']
        hold_xgain = 0.0
        if x_lead > 20.0:
            hold_xgain = min(0.90, 0.008 * (x_lead - 20.0))
        base_hold_s += hold_xgain

        cooldown_s = (0.18 if v_kph < 40.0 else 0.28) * S['cooldown']
        min_hold_guard_s = 0.12

        hold_frames = max(1, int(base_hold_s * loop_hz))
        cooldown_frames = max(1, int(cooldown_s * loop_hz))
        min_hold_guard = max(1, int(min_hold_guard_s * loop_hz))

        # ==== 적응형 채터링 억제: 최근 2s 내 빠른 해제 누적 시 임계 가중 ====
        if not hasattr(self, "_eb_fast_end_hist"):
            self._eb_fast_end_hist = []
        # 2초 윈도우 유지
        self._eb_fast_end_hist = [t for t in self._eb_fast_end_hist if now - t <= 2.0]
        chatter_n = len(self._eb_fast_end_hist)  # 0,1,2...
        # 채터링이 2회 이상이면 가중
        adapt_arm = 1.0 + 0.25 * max(0, chatter_n - 1)
        adapt_arm = min(adapt_arm, 1.5)
        arm_frames_need = max(1, int(arm_frames_need * adapt_arm))
        # 트리거 거리는 미세 상향(최대 +10%)
        fz_trigger_dist *= (1.0 + min(0.05 * max(0, chatter_n - 1), 0.10))
        # 쿨다운 프레임도 가중
        cooldown_frames = max(1, int(cooldown_frames * adapt_arm))

        if not hasattr(self, "_fz_latch_frames"):    self._fz_latch_frames = 0
        if not hasattr(self, "_fz_cooldown_frames"): self._fz_cooldown_frames = 0
        if not hasattr(self, "_fz_arm_frames"):      self._fz_arm_frames = 0
        if not hasattr(self, "_lead_lost_frames"):   self._lead_lost_frames = 0
        if not hasattr(self, "_go_open_frames"):     self._go_open_frames = 0

        self._lead_lost_frames = (self._lead_lost_frames + 1) if (not lead_valid) else 0

        # refill/해제에 공통으로 쓰일 '안전' 판정(중복 계산 방지)
        safe_gap = (x_lead > max(7.0, fz_trigger_dist * 0.82)) or (math.isfinite(ttc) and ttc > 2.3)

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
                    "reco": {
                        "pre_rec_base": _safe_round(pre_rec_base, 2),
                        "eb_rec_base": _safe_round(eb_rec_base, 2),
                        "pre_rec": _safe_round(pre_rec, 2),
                        "eb_rec": _safe_round(eb_rec, 2),
                    }
                })
            except:
                pass

            # 채터링 카운트(빠른 해제 종류만 적재)
            try:
                if reason in ("early_release_fast", "lead_go_now", "watchdog_no_threat_fast"):
                    self._eb_fast_end_hist.append(now)
            except:
                pass

            self._fz_latch_frames = 0
            self._fz_cooldown_frames = max(self._fz_cooldown_frames, cd_frames)
            self._coast_release_frames = 0
            self._go_open_frames = 0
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
                "reco": {
                    "pre_rec_base": _safe_round(pre_rec_base, 2),
                    "eb_rec_base": _safe_round(eb_rec_base, 2),
                    "pre_rec": _safe_round(pre_rec, 2),
                    "eb_rec": _safe_round(eb_rec, 2),
                }
            })

        if latched:
            self._fz_latch_frames = max(0, self._fz_latch_frames - 1)

            # 가능거리 유지면 래치 연장 (닫히는 중일 때만, 그리고 충분히 안전하지 않을 때만)
            can_refill = (gap_hold_ok or gap_sustain_ok) and (v_rel < -0.05) and (not safe_gap)
            if can_refill:
                refill = int(0.25 * loop_hz) + int(min(0.35, max(0.0, (x_lead - 30.0) * 0.006)) * loop_hz)
                self._fz_latch_frames = max(self._fz_latch_frames, refill)

            # 리드 오프닝(지속 필요) 임계
            go_vrel_th = lin(v_kph, v_pts, (0.20, 0.30, 0.40, 0.45))
            go_vlead_rise_th = lin(v_kph, v_pts, (0.45, 0.60, 0.75, 0.90))
            go_alead_th = lin(v_kph, v_pts, (0.25, 0.35, 0.40, 0.45))
            go_vlead_abs_th = lin(v_kph, v_pts, (1.2, 1.5, 1.8, 2.0))

            go_frames_need = max(1, int(lin(v_kph, v_pts, (0.20, 0.22, 0.24, 0.25)) * loop_hz))
            if is_city:
                # sustain 가드 제거에 대한 보상: 도시에서 약간 상향
                go_frames_need = max(1, int(go_frames_need * 1.10))

            if PEDAL_ONLY:
                # '리드가 간다' 해제 감지를 10% 완화 + 유지 프레임 15% 단축
                go_vrel_th *= 0.90
                go_vlead_rise_th *= 0.90
                go_alead_th *= 0.90
                go_vlead_abs_th *= 0.90
                go_frames_need = max(1, int(go_frames_need * 0.85))

            go_cond_now = (v_rel >= go_vrel_th) and (
                    (vlead_rise >= go_vlead_rise_th) or (a_lead >= go_alead_th) or (v_lead >= go_vlead_abs_th)
            )

            # ★ sustain_ok 가드 제거 → 오프닝이면 해제 가능
            if (now >= getattr(self, "_eb_min_release_t", 0.0)) and go_cond_now:
                self._go_open_frames = min(go_frames_need, self._go_open_frames + 1)
            else:
                self._go_open_frames = 0

            if self._go_open_frames >= go_frames_need:
                do_release("lead_go_now", int(0.18 * loop_hz))

            # 운전자 가속 페달 개입 → 즉시 해제(페달 only 환경)
            if PEDAL_ONLY and gas_pressed and (now >= getattr(self, "_eb_min_release_t", 0.0)):
                do_release("driver_gas", int(0.26 * loop_hz))

            # 운전자/플래너 가속 의도 시 조기 해제 (df 연동 임계)
            rel_th_des = (0.03 if v_kph < 30.0 else 0.05) * RELEASE_SCALE
            rel_th_cmd = 0.06 * RELEASE_SCALE
            planner_wants_accel = (accel_des >= rel_th_des) or (accel_cmd_raw >= rel_th_cmd) or (a_ego > 0.10)

            # ★ sustain_ok 가드 제거 → 안전+가속 의도/오프닝이면 조기 해제
            if (now >= getattr(self, "_eb_min_release_t", 0.0)):
                open_fac = 1.015 if (PEDAL_ONLY and is_city) else 1.025
                lead_opening = (v_rel >= +0.10) or (x_lead > fz_trigger_dist * open_fac) or \
                               (math.isfinite(ttc) and ttc > TTC_TH * 1.05)
                if self._fz_latch_frames > 0 and (planner_wants_accel or lead_opening):
                    do_release("early_release_fast", int((0.22 if v_kph < 30.0 else 0.32) * loop_hz))

            # 워치독 (sustain_ok 가드 제거)
            closing_now = (v_rel < -REL_CLOSE) or (math.isfinite(ttc) and ttc < TTC_TH * 0.92) or (vlead_drop >= 0.55)
            if (self._fz_latch_frames > 0) and (not closing_now) and safe_gap and (
                    now >= getattr(self, "_eb_min_release_t", 0.0)):
                do_release("watchdog_no_threat_fast", int(0.26 * loop_hz))

            # 리드 상실
            if self._fz_latch_frames > 0 and getattr(self, "_lead_lost_frames", 0) >= 3 and (
                    now >= getattr(self, "_eb_min_release_t", 0.0)):
                do_release("lead_lost", int(0.22 * loop_hz))

            # ★ 도심 저속 자동 조기 해제(장기 래치 방지)
            if self._fz_latch_frames > 0 and is_city and v_kph < 25.0 and (
                    now >= getattr(self, "_eb_min_release_t", 0.0)):
                if (math.isfinite(ttc) and ttc > max(6.0, 0.25 * v_kph)) and (v_rel > -0.10):
                    do_release("city_lo_speed_safe", int(0.30 * loop_hz))

            # 하드캡 (도심은 더 짧게)
            latch_age = (now - getattr(self, "_eb_latch_start_t", now))
            time_cap = (1.4 if v_kph < 40.0 else 2.2)
            if is_city:
                time_cap *= 0.65  # 도심에서 하드캡 약 35% 단축
            if self._fz_latch_frames > 0 and latch_age >= time_cap and \
                    ((not lead_valid) or (math.isfinite(ttc) and ttc > 2.8) or (x_lead > 10.0) or (v_rel >= -0.4)):
                do_release("failsafe_time_cap", int(0.38 * loop_hz))

            if self._fz_latch_frames == 0:
                self._fz_cooldown_frames = max(self._fz_cooldown_frames, cooldown_frames)

        # 최종 EB 상태
        self.force_accel_zero = (getattr(self, "_fz_latch_frames", 0) > 0)
        self.engine_brake_active = self.force_accel_zero

        # TR 보정 (EB 중 살짝↑, 해제 직후 '펀치')
        tr_active_bias = 0.95 if self.engine_brake_active else 1.00
        try:
            release_age = now - getattr(self, "_eb_last_release_t", -1.0)
        except:
            release_age = None

        if release_age is not None and 0.0 <= release_age < 0.80 and not self.engine_brake_active:
            # 디젤·시내·페달only에서 재가속 펀치 더 강하게(0.82), 그 외 0.84
            tr_punch = 0.82 if (PEDAL_ONLY and IS_DIESEL and is_city) else 0.84
        else:
            tr_punch = 1.00

        TR_cmd_base = TR_target * TR_gain * tr_active_bias * tr_punch
        TR_floor = TR_min
        TR_cmd = max(TR_cmd_base, TR_floor)
        TR_new = 0.25 * TR_cmd + 0.75 * TR_target

        # 디버그 노출(선택)
        try:
            if getattr(self, "debug", None) is not None:
                self.debug.globalDfMod = df_mod
                self.debug.df_scales = dict(accel=ACCEL_SCALE, dwell=DWELL_SCALE,
                                            release=RELEASE_SCALE, commit=COMMIT_DIST_SCALE)
                self.debug.fz_trigger_dist = fz_trigger_dist
                self.debug.near_mult = NEAR_MULT
                self.debug.pre_rec_base = pre_rec_base
                self.debug.eb_rec_base = eb_rec_base
                self.debug.pre_rec = pre_rec
                self.debug.eb_rec = eb_rec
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
