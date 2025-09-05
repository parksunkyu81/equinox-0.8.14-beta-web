# 기존 import 및 클래스들은 그대로 유지
import os
import json
import time
import math
import numpy as np
import cereal.messaging as messaging

from common.realtime import sec_since_boot, DT_MDL
from common.numpy_fast import interp, clip, mean
from common.conversions import Conversions as CV
from cereal.messaging import SubMaster
from common.params import Params

from selfdrive.controls.lib.dynamic_follow.auto_df import predict
from selfdrive.controls.lib.dynamic_follow.df_manager import dfManager
from selfdrive.controls.lib.dynamic_follow.support import LeadData, CarData, dfData, dfProfiles
from common.data_collector import DataCollector
from bisect import bisect

travis = False
DEFAULT_TR = float(Params().get("minTR", encoding="utf8"))  # 기본 TR
STYLE_FILE = "/data/df_driver_style.json"  # 운전자 성향 저장 파일
WEB_STYLE_FILE = "/data/openpilot/selfdrive/webui/static/df_driver_style.json"  # 운전자 성향 저장 파일

DEFAULT_TR_SAFETY_SCALE = float(Params().get("globalDfMod", encoding="utf8"))  # 안전 버퍼 보간 (“최종 TR”에 항상 ×1.5)

"""
요약 적용 포인트

-Auto 모드에서만 연속 보간 + 2D 맵핑 사용 (외부 dfProfiles에 auto 상수 없어도 is_auto 플래그로 동작)

-브레이크 70% : 엑셀 30% 블렌딩으로 TR 곡선 생성 → 안전 쪽 가중

-엔진브레이크 보정도 Auto용 연속 테이블을 그대로 사용하도록 확장

-5분마다 /data/df_driver_style.json 저장 (디렉터리 자동 생성)

-필요하면 블렌딩 비율(70:30), 편향 범위(brake 0.8~2.0, accel 0.7~1.2)만 조정하면 돼.
"""
# ==========================
# 속도-TR 매핑 테이블
# ==========================

X_VEL = [0,
         10/3.6, 20/3.6, 30/3.6, 40/3.6, 50/3.6, 60/3.6,
         70/3.6, 80/3.6,
         90/3.6, 100/3.6,
         110/3.6, 120/3.6, 130/3.6]

Y_DIST_TABLE = {
    "medium": [1.0,   # 0 km/h
               1.0, 1.0, 1.0,      # ~30 km/h
               1.3, 1.35, 1.4,     # 40~60 km/h → 조금 더 여유
               1.6, 1.8,           # 70~80 km/h → 여유 확대
               2.2, 2.5,           # 90~100 km/h
               2.7, 2.8, 2.8],     # 110 km/h 이상 → 안정성 최우선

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

"""
| 장점                  | 설명                                              |
| ------------------- | ----------------------------------------------- |
| **Auto 모드 최적화**     | 예측/학습 + 연속 보간 기반 TR 곡선으로 불필요한 튐 제거            |
| **주행 안정성 강화**       | v_rel, a_lead 기반 TR 미세 조정 + 엔진브레이크 반영         |
| **유연한 프로파일 관리**     | traffic, stock, auto, roadtrip 등 다양한 상황별 TR 설정  |
| **데이터 수집 가능**       | 학습, 분석, 디버깅용 데이터 기록                             |
| **SNG/Stop&Go 대응**  | 정지/출발 반복 구간에서도 안전거리 확보                          |
| **글로벌 TR 보정**       | 속도에 따른 TR 자동 보정 → 도심, 고속도로 모두 대응                |
| **확장성**             | DistanceModController/I-D 제어 기반으로 향후 알고리즘 개선 용이 |
"""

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
class DynamicFollow:
    def __init__(self):
        self.force_accel_zero = False
        self.engine_brake_active = False  # 엔진브레이크 상태 bool 추가
        self.df_profiles = dfProfiles()
        self.df_manager = dfManager()
        self.dmc_v_rel = DistanceModController(k_i=0.042, k_d=0.08, x_clip=[-1, 0, 0.66], mods=[1.15, 1., 0.95])
        self.dmc_a_rel = DistanceModController(k_i=0.042 * 1.05, k_d=0.08, x_clip=[-1, 0, 0.33], mods=[1.15, 1., 0.98])

        self.engine_brake_speed = 0.0
        self._eb_hold_until = 0.0

        if not travis:
            self.pm = messaging.PubMaster(['dynamicFollowData'])
        else:
            self.pm = None

        self.model_scales = {'v_ego': [-0.06112159043550491, 37.96522521972656],
                             'a_lead': [-3.109330892562866, 3.3612186908721924],
                             'v_lead': [0.0, 35.27671432495117],
                             'x_lead': [2.4600000381469727, 141.44000244140625]}
        self.predict_rate = 1 / 4.
        self.skip_every = round(0.25 / DT_MDL)
        self.model_input_len = round(45 / DT_MDL)

        self.TR = DEFAULT_TR
        self.v_ego_retention = 2.5
        self.v_rel_retention = 1.75

        # --- SNG 설정(정지/출발) ---
        self.sng_TR = 0.9  # 완전 정지 시 TR
        self.sng_start_TR = 1.0  # 바퀴만 굴러도(출발 직후) TR
        self.sng_speed = getattr(self, "sng_speed", 20 / CV.MS_TO_KPH)  # SNG 해제 속도(≈20km/h)
        self.sng_noise_v_threshold = 0.12  # m/s (≈0.4 km/h)

        # ==== 운전자 성향(연속 보간용) ====
        # brake_bias: 0.8(매우 타이트) ~ 2.0(매우 보수적)
        # accel_bias: 0.7(매우 공격적/sport) ~ 1.2(매우 여유/eco)
        self.driver_style = {"brake_bias": 1.0, "accel_bias": 1.0}
        self.last_style_update = sec_since_boot()
        self.style_update_interval = 300.0  # 5분마다 저장
        self.brake_intensity = 0.0
        self._ensure_style_dir()
        self._load_driver_style()

        self._setup_collector()
        self._setup_changing_variables()

    # ---------------------------
    # 파일 시스템 준비 및 성향 저장/로드
    # ---------------------------
    """def _ensure_style_dir(self):
        try:
            d = os.path.dirname(STYLE_FILE)
            if d and not os.path.exists(d):
                os.makedirs(d, exist_ok=True)
        except Exception as e:
            print(f"[DriverStyle] ensure dir failed: {e}")

    def _save_driver_style(self):
        try:
            with open(STYLE_FILE, "w") as f:
                json.dump(self.driver_style, f)
        except Exception as e:
            print(f"[DriverStyle] Save failed: {e}")

    def _load_driver_style(self):
        if os.path.exists(STYLE_FILE):
            try:
                with open(STYLE_FILE, "r") as f:
                    data = json.load(f)
                    # 방어적 로드
                    bb = float(data.get("brake_bias", 1.0))
                    ab = float(data.get("accel_bias", 1.0))
                    self.driver_style["brake_bias"] = clip(bb, 0.8, 2.0)
                    self.driver_style["accel_bias"] = clip(ab, 0.7, 1.2)
            except Exception as e:
                print(f"[DriverStyle] Load failed: {e}")"""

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
        self.is_auto_profile = False  # ← dfManager로부터 받은 auto 여부 저장
        self._get_live_params()

    # ---------------------------
    # Update 메인
    # ---------------------------
    def update(self, CS):
        self._get_live_params()
        self._update_car(CS)
        self._get_profiles()

        # 운전자 성향 학습/적용 (브레이크 중요)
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
    # Profile 처리
    # ---------------------------
    def _get_profiles(self):
        df_out = self.df_manager.update()
        self.user_profile = df_out.user_profile
        self.is_auto_profile = bool(getattr(df_out, "is_auto", False))
        if self.is_auto_profile:
            self._get_pred()

    # 클래스 내부에 추가
    def _as_float(self, val, default):
        try:
            f = float(val)
            if not math.isfinite(f):
                return float(default)
            return f
        except Exception:
            return float(default)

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
    # 정규화
    # ---------------------------
    def _norm(self, x, name):
        return interp(x, self.model_scales[name], [0, 1])

    # ---------------------------
    # 상태 전송
    # ---------------------------
    def _send_cur_state(self):
        if self.pm is not None:
            dat = messaging.new_message('dynamicFollowData')
            tr_value = self._as_float(self.TR, DEFAULT_TR)
            dat.dynamicFollowData.mpcTR = tr_value  # float
            dat.dynamicFollowData.profilePred = int(self.model_profile or 0)  # int
            dat.dynamicFollowData.engineBrake = bool(self.engine_brake_active)  # bool
            bb = float(getattr(self, "brake_bias", self.driver_style.get("brake_bias", 1.0)))
            ab = float(getattr(self, "accel_bias", self.driver_style.get("accel_bias", 1.0)))
            dat.dynamicFollowData.brakeBias = bb
            dat.dynamicFollowData.accelBias = ab
            self.pm.send('dynamicFollowData', dat)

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
    # 예측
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
    # v_rel, a_lead 기반 동적 보정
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
    # 연속 보간 + 2D 스타일 맵핑 + 70:30 블렌딩 포함 TR 계산
    # + SNG/출발 보정
    # ---------------------------
    def _get_TR(self):
        """
        DynamicFollow TR 계산
          - Auto 모드: brake_bias(0.8~2.0)로 short↔long 연속 보간,
                       accel_bias(0.7~1.2)로 sport↔eco 연속 보간,
                       두 곡선을 70%(brake):30%(accel)로 블렌딩하여 최종 y_dist 구성
          - 일반 모드: 기존 테이블 사용
          - 엔진브레이크 보정은 최종 TR에 적용
          - Stop&Go: 정지 시 최소 TR 고정, 출발 직후 빠른 반응 보장
          - 앞차 없음: Auto 모드 유지, 일반 모드면 medium 고정
        """
        v_ego = self.car_data.v_ego

        # 🚦 ===== 앞차 없는 경우 =====
        if not self.lead_data.status:
            if self.is_auto_profile:
                # Auto 모드 유지 (driver_style 기반 보간)
                brake_bias = clip(float(self.driver_style.get("brake_bias", 1.0)), 0.8, 2.0)
                y_short = Y_DIST_TABLE["short"]
                y_long = Y_DIST_TABLE["long"]
                w_brake = clip((brake_bias - 0.8) / (2.0 - 0.8), 0.0, 1.0)
                y_brake = [s + (l - s) * w_brake for s, l in zip(y_short, y_long)]

                accel_bias = clip(float(self.driver_style.get("accel_bias", 1.0)), 0.7, 1.2)
                y_medium = Y_DIST_TABLE["medium"]
                y_sport = [m * 0.6 + s * 0.4 for m, s in zip(y_medium, y_short)]
                y_eco = [m * 0.6 + l * 0.4 for m, l in zip(y_medium, y_long)]
                w_accel = clip((accel_bias - 0.7) / (1.2 - 0.7), 0.0, 1.0)
                y_accel = [sp + (ec - sp) * w_accel for sp, ec in zip(y_sport, y_eco)]

                y_dist = [b * 0.7 + a * 0.3 for b, a in zip(y_brake, y_accel)]
                TR_target = interp(v_ego, X_VEL, y_dist)
            else:
                # 일반 모드 → medium 테이블 유지
                y_dist = Y_DIST_TABLE["medium"]
                TR_target = interp(v_ego, X_VEL, y_dist)

            return max(self.min_TR, TR_target) * self.tr_safety_scale

        # 🚦 ===== Stop&Go 전용 로직 =====
        if v_ego < 0.1:
            if self.lead_data.v_lead is not None and self.lead_data.v_lead > self.sng_noise_v_threshold:
                # 앞차 출발 감지 → 바로 출발 TR 적용
                if not getattr(self, "sng_boost_active", False):
                    self.sng_boost_active = True
                    self.sng_boost_until = sec_since_boot() + 2.0
                return self.sng_start_TR
            else:
                return self.sng_TR

        if 0.1 <= v_ego <= self.sng_speed:
            return self.sng_start_TR

        # 🚦 ===== Auto 모드 (앞차 있음) =====
        if self.is_auto_profile:
            brake_bias = clip(float(self.driver_style.get("brake_bias", 1.0)), 0.8, 2.0)
            y_short = Y_DIST_TABLE["short"]
            y_long = Y_DIST_TABLE["long"]
            w_brake = clip((brake_bias - 0.8) / (2.0 - 0.8), 0.0, 1.0)
            y_brake = [s + (l - s) * w_brake for s, l in zip(y_short, y_long)]

            accel_bias = clip(float(self.driver_style.get("accel_bias", 1.0)), 0.7, 1.2)
            y_medium = Y_DIST_TABLE["medium"]
            y_sport = [m * 0.6 + s * 0.4 for m, s in zip(y_medium, y_short)]
            y_eco = [m * 0.6 + l * 0.4 for m, l in zip(y_medium, y_long)]
            w_accel = clip((accel_bias - 0.7) / (1.2 - 0.7), 0.0, 1.0)
            y_accel = [sp + (ec - sp) * w_accel for sp, ec in zip(y_sport, y_eco)]

            y_dist = [b * 0.7 + a * 0.3 for b, a in zip(y_brake, y_accel)]
            TR_target = interp(v_ego, X_VEL, y_dist)
            TR_out = TR_target

            if v_ego > 20 / 3.6:
                TR_out = self.engine_brake_mod(TR_out, TR_target, None, y_table_override=y_dist)

            return max(self.min_TR, TR_out) * self.tr_safety_scale

        # 🚦 ===== 일반 모드 (앞차 있음) =====
        df_profile = self.user_profile
        if df_profile == self.df_profiles.long:
            y_dist = Y_DIST_TABLE["long"]
        elif df_profile == self.df_profiles.medium:
            y_dist = Y_DIST_TABLE["medium"]
        elif df_profile == self.df_profiles.short:
            y_dist = Y_DIST_TABLE["short"]
        else:
            y_dist = Y_DIST_TABLE["medium"]

        TR_target = interp(v_ego, X_VEL, y_dist)
        TR_out = TR_target

        if v_ego > 20 / 3.6:
            TR_out = self.engine_brake_mod(TR_out, TR_target, df_profile)

        return max(self.min_TR, TR_out) * self.tr_safety_scale

    # ---------------------------
    # 단순 보간 (bisect 기반)
    # ---------------------------
    def interp(x, xp, fp):
        """단순 보간 함수"""
        if x <= xp[0]:
            return fp[0]
        elif x >= xp[-1]:
            return fp[-1]
        else:
            i = bisect(xp, x) - 1
            x0, x1 = xp[i], xp[i + 1]
            y0, y1 = fp[i], fp[i + 1]
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    # ---------------------------
    # 엔진브레이크 보정 (Auto용 테이블 오버라이드 지원)
    # ---------------------------
    """def engine_brake_mod(self, TR_base, TR_target, df_profile, y_table_override=None):

        now = sec_since_boot()

        # 입력
        v_ego = float(self.car_data.v_ego)
        x_lead = float(self.lead_data.x_lead) if self.lead_data.x_lead is not None else 9e9
        v_rel = (self.lead_data.v_lead - v_ego) if self.lead_data.v_lead is not None else 9e9
        lead_confident = bool(self.lead_data.status)

        # 현재 TR
        TR_current = (x_lead / v_ego) if v_ego > 0.5 else 99.0

        # ---- 속도 기반 목표 TR 보정 ----
        if y_table_override is not None:
            table = y_table_override
        else:
            if df_profile == getattr(self.df_profiles, "long", None):
                table = Y_DIST_TABLE["long"]
            elif df_profile == getattr(self.df_profiles, "medium", None):
                table = Y_DIST_TABLE["medium"]
            else:
                table = Y_DIST_TABLE["short"]

        TR_adj = interp(v_ego, X_VEL, table)
        TR_target_dyn = max(TR_target, TR_adj)

        # ---- EB 히스테리시스 ----
        TR_low = max(0.6, TR_target_dyn - 0.2)
        TR_high = TR_target_dyn + 0.3

        # +1.0초 빨리 EB 발동 (저속/근거리에서 더 안전하게)
        TR_trigger = TR_high + 1.0

        # ---- 홀드 관리 ----
        base_hold_s = 0.6
        dynamic_hold = min(2.0, max(0.0, (x_lead / max(v_ego, 0.1)) - 0.5))
        hold_s = base_hold_s + dynamic_hold

        self._eb_hold_until = getattr(self, "_eb_hold_until", 0.0)
        eb_active = (now < self._eb_hold_until)

        # 트리거
        trigger = bool(lead_confident and (TR_current < TR_trigger))
        if trigger:
            self._eb_hold_until = now + hold_s
            eb_active = True
        else:
            if (TR_current > TR_high * 1.2) and (now >= self._eb_hold_until):
                eb_active = False

        # ---- 리덕션 팩터 ----
        reduction_factor = 1.0
        if eb_active:
            # 프로파일별 강도 (약간 완화)
            reduction_factor = max(reduction_factor, 1.20 if y_table_override is not None else 1.15)

            if lead_confident and v_rel < 0:
                if x_lead < 15.0:
                    reduction_factor = max(reduction_factor, 1.50)
                elif x_lead < 25.0:
                    reduction_factor = max(reduction_factor, 1.25)
                elif x_lead < 40.0:
                    reduction_factor = max(reduction_factor, 1.10)

            if v_ego > 70.0 / 3.6:
                reduction_factor = max(reduction_factor, 1.15)

            if v_ego < 10.0 / 3.6:
                reduction_factor = min(reduction_factor, 1.0)

        # ---- 최종 TR 계산 ----
        TR_new = TR_base / reduction_factor
        TR_new = max(TR_new, TR_target_dyn * 0.5)
        TR_new = max(TR_new, 0.6)
        if v_ego < 10.0 / 3.6:
            TR_new = max(TR_new, 1.3)

        # 상태 저장 (디버그)
        self.engine_brake_active = eb_active
        self.engine_brake_speed = (x_lead / TR_high) if TR_high > 0.1 else 0.0



        #print(f"[EB] v={v_ego:.1f} m/s, x_lead={x_lead:.1f} m, v_rel={v_rel:.1f} m/s, "
        #      f"TRcur={TR_current:.2f}s, TRdyn={TR_target_dyn:.2f}s, rf={reduction_factor:.2f}, "
        #      f"hold_s={hold_s:.2f}, active={self.engine_brake_active}")

        return TR_new """

    # ---------------------------
    # 엔진브레이크 보정
    # ---------------------------
    """def engine_brake_mod(self, TR_base, TR_target, df_profile, y_table_override=None):
        now = sec_since_boot()

        # 입력
        v_ego = float(self.car_data.v_ego)
        x_lead = float(self.lead_data.x_lead) if self.lead_data.x_lead is not None else 9e9
        v_rel = (self.lead_data.v_lead - v_ego) if self.lead_data.v_lead is not None else 9e9
        lead_confident = bool(self.lead_data.status)

        # 현재 TR
        TR_current = (x_lead / v_ego) if v_ego > 0.5 else 99.0

        # ---- 속도 기반 목표 TR 보정 ----
        if y_table_override is not None:
            table = y_table_override
        else:
            if df_profile == getattr(self.df_profiles, "long", None):
                table = Y_DIST_TABLE["long"]
            elif df_profile == getattr(self.df_profiles, "medium", None):
                table = Y_DIST_TABLE["medium"]
            else:
                table = Y_DIST_TABLE["short"]

        TR_adj = interp(v_ego, X_VEL, table)
        TR_target_dyn = max(TR_target, TR_adj)

        # EB 히스테리시스
        TR_high = TR_target_dyn + 0.3
        TR_trigger = TR_high + 1.0

        base_hold_s = 0.6
        dynamic_hold = min(2.0, max(0.0, (x_lead / max(v_ego, 0.1)) - 0.5))
        hold_s = base_hold_s + dynamic_hold

        eb_active = (now < self._eb_hold_until)
        trigger = bool(lead_confident and (TR_current < TR_trigger))
        if trigger:
            self._eb_hold_until = now + hold_s
            eb_active = True
        else:
            if (TR_current > TR_high * 1.2) and (now >= self._eb_hold_until):
                eb_active = False

        # 리덕션 팩터
        reduction_factor = 1.0
        if eb_active:
            reduction_factor = max(reduction_factor, 1.15)

            if lead_confident and v_rel < 0:
                if x_lead < 15.0:
                    reduction_factor = max(reduction_factor, 1.50)
                elif x_lead < 25.0:
                    reduction_factor = max(reduction_factor, 1.25)
                elif x_lead < 40.0:
                    reduction_factor = max(reduction_factor, 1.10)

            if v_ego > 70.0 / 3.6:
                reduction_factor = max(reduction_factor, 1.15)

        # 최종 TR
        TR_new = TR_base / reduction_factor
        TR_new = max(TR_new, TR_target_dyn * 0.5)
        TR_new = max(TR_new, 0.6)
        if v_ego < 10.0 / 3.6:
            TR_new = max(TR_new, 1.3)

        # 상태 저장
        self.engine_brake_active = eb_active
        self.engine_brake_speed = (x_lead / TR_high) if TR_high > 0.1 else 0.0

        # ---- EB 보정: 안전거리 이내 accel=0.0 강제 ----
        self.force_accel_zero = False
        if eb_active and lead_confident:
            safe_dist = v_ego * TR_target_dyn
            if x_lead < safe_dist:
                self.force_accel_zero = True
                cloudlog.info(f"[EB-AccelCut] EB active & x_lead={x_lead:.1f}m < safe={safe_dist:.1f}m "
                              f"(TRdyn={TR_target_dyn:.2f}s) → accel=0.0 강제")

        return TR_new"""

    import math

    # ---------------------------
    # 엔진브레이크 보정 + 출발 부스트 플래그 전달
    # ---------------------------
    """def engine_brake_mod(self, TR_base, TR_target, df_profile, y_table_override=None):
        now = sec_since_boot()

        # 입력
        v_ego = float(self.car_data.v_ego)
        x_lead = float(self.lead_data.x_lead) if self.lead_data.x_lead is not None else 9e9
        v_lead = float(self.lead_data.v_lead) if self.lead_data.v_lead is not None else 9e9
        v_rel = v_lead - v_ego if self.lead_data.v_lead is not None else 9e9
        lead_confident = bool(self.lead_data.status)

        # 내부 상태 초기화
        if not hasattr(self, "_eb_hold_until"):
            self._eb_hold_until = 0.0
        if not hasattr(self, "_prev_x_lead"):
            self._prev_x_lead = x_lead
        if not hasattr(self, "_sng_boost_until"):
            self._sng_boost_until = 0.0

        # 현재 TR
        TR_current = (x_lead / v_ego) if v_ego > 0.5 else 99.0

        # ---- 속도 기반 목표 TR 보정 ----
        if y_table_override is not None:
            table = y_table_override
        else:
            if df_profile == getattr(self.df_profiles, "long", None):
                table = Y_DIST_TABLE["long"]
            elif df_profile == getattr(self.df_profiles, "medium", None):
                table = Y_DIST_TABLE["medium"]
            else:
                table = Y_DIST_TABLE["short"]

        TR_adj = interp(v_ego, X_VEL, table)
        TR_target_dyn = max(TR_target, TR_adj)

        # EB 히스테리시스
        TR_high = TR_target_dyn + 0.3
        TR_trigger = TR_high + 1.0

        base_hold_s = 0.6
        dynamic_hold = min(2.0, max(0.0, (x_lead / max(v_ego, 0.1)) - 0.5))
        hold_s = base_hold_s + dynamic_hold

        eb_active = (now < self._eb_hold_until)
        trigger = bool(lead_confident and (TR_current < TR_trigger))
        if trigger:
            self._eb_hold_until = now + hold_s
            eb_active = True
        else:
            if (TR_current > TR_high * 1.2) and (now >= self._eb_hold_until):
                eb_active = False

        # ---- SNG(정지 출발) 판정 ----
        sng = v_ego < (1.0 / 3.6)  # 1km/h 미만
        lead_moving = lead_confident and (
                (v_rel > 0.3) or (v_lead > 0.3) or
                ((x_lead - getattr(self, "_prev_x_lead", x_lead)) > 0.25)
        )

        if sng and lead_moving:
            eb_active = False
            self._eb_hold_until = now  # 즉시 해제
            self._sng_boost_until = now + 0.8  # 출발 부스트 타이머

        # 리덕션 팩터
        reduction_factor = 1.0
        if eb_active:
            reduction_factor = max(reduction_factor, 1.15)
            if lead_confident and v_rel < 0:
                if x_lead < 15.0:
                    reduction_factor = max(reduction_factor, 1.50)
                elif x_lead < 25.0:
                    reduction_factor = max(reduction_factor, 1.25)
                elif x_lead < 40.0:
                    reduction_factor = max(reduction_factor, 1.10)
            if v_ego > 70.0 / 3.6:
                reduction_factor = max(reduction_factor, 1.15)

        # 최종 TR
        TR_new = TR_base / reduction_factor
        TR_new = max(TR_new, TR_target_dyn * 0.5)
        TR_new = max(TR_new, 0.6)
        if v_ego < 10.0 / 3.6:
            TR_new = max(TR_new, 1.1)  # 기존 1.3s → 완화

        # 상태 저장
        self.engine_brake_active = eb_active
        self.engine_brake_speed = (x_lead / TR_high) if TR_high > 0.1 else 0.0

        # EB 보정: 안전거리 이내 accel=0.0 강제
        self.force_accel_zero = False
        if eb_active and lead_confident and not (sng and lead_moving):
            safe_dist = v_ego * TR_target_dyn
            if x_lead < safe_dist:
                self.force_accel_zero = True

        # ---- 출발 부스트 보너스 (롱컨트롤에서 사용) ----
        self.sng_boost_accel = 0.0
        if now < getattr(self, "_sng_boost_until", 0.0):
            t_remain = self._sng_boost_until - now
            t_total = 0.8
            t_elapsed = t_total - t_remain
            boost_factor = 0.5 * (1 - math.cos(math.pi * min(1.0, t_elapsed / t_total)))
            self.sng_boost_accel = boost_factor * 0.25  # 최대 +0.25 m/s²

        self._prev_x_lead = x_lead

        return TR_new """

    """
    멀리 있는 차량(x_lead > 70m)에서는 EB 트리거와 force_accel_zero 적용 안 함

    - TR_current 계산 시 v_ego 0.1m/s 이상 안정화

    - force_accel_zero 적용 거리 제한(min(safe_dist, 50.0))

    - 기존 기능(히스테리시스, SNG 부스트, 리덕션 factor) 통합 유지

    - 이제 멀리 있는 차량 감지 시 차량 속도가 목표 속도로 정상 상승합니다.
    """
    def engine_brake_mod(self, TR_base, TR_target, df_profile, y_table_override=None):
        now = sec_since_boot()

        # 입력
        v_ego = float(self.car_data.v_ego)
        x_lead = float(self.lead_data.x_lead) if self.lead_data.x_lead is not None else 9e9
        v_lead = float(self.lead_data.v_lead) if self.lead_data.v_lead is not None else 9e9
        v_rel = v_lead - v_ego if self.lead_data.v_lead is not None else 9e9

        # ---- 리드 차량 신뢰성 보정 ----
        LEAD_MAX_DIST = 70.0  # 멀리 있는 차량 무시
        lead_confident = bool(self.lead_data.status and x_lead < LEAD_MAX_DIST)

        # 내부 상태 초기화
        if not hasattr(self, "_eb_hold_until"): self._eb_hold_until = 0.0
        if not hasattr(self, "_prev_x_lead"): self._prev_x_lead = x_lead
        if not hasattr(self, "_sng_boost_until"): self._sng_boost_until = 0.0

        # 현재 TR 계산
        TR_current = (x_lead / max(v_ego, 0.5)) if v_ego > 0.1 else 99.0

        # ---- 속도 기반 목표 TR 보정 ----
        if y_table_override is not None:
            table = y_table_override
        else:
            if df_profile == getattr(self.df_profiles, "long", None):
                table = Y_DIST_TABLE["long"]
            elif df_profile == getattr(self.df_profiles, "medium", None):
                table = Y_DIST_TABLE["medium"]
            else:
                table = Y_DIST_TABLE["short"]

        TR_adj = interp(v_ego, X_VEL, table)
        TR_target_dyn = max(TR_target, TR_adj)

        # EB 히스테리시스
        TR_high = TR_target_dyn + 0.3
        TR_trigger = TR_high + 1.0

        base_hold_s = 0.6
        dynamic_hold = min(2.0, max(0.0, (x_lead / max(v_ego, 0.1)) - 0.5))
        hold_s = base_hold_s + dynamic_hold

        eb_active = (now < self._eb_hold_until)
        trigger = bool(lead_confident and (TR_current < TR_trigger))
        if trigger:
            self._eb_hold_until = now + hold_s
            eb_active = True
        else:
            if (TR_current > TR_high * 1.2) and (now >= self._eb_hold_until):
                eb_active = False

        # ---- SNG(정지 출발) 판정 ----
        sng = v_ego < (1.0 / 3.6)  # 1km/h 미만
        lead_moving = lead_confident and (
                (v_rel > 0.3) or (v_lead > 0.3) or ((x_lead - getattr(self, "_prev_x_lead", x_lead)) > 0.25)
        )

        if sng and lead_moving:
            eb_active = False
            self._eb_hold_until = now
            self._sng_boost_until = now + 0.8

        # 리덕션 팩터
        reduction_factor = 1.0
        if eb_active:
            reduction_factor = max(reduction_factor, 1.15)
            if lead_confident and v_rel < 0:
                if x_lead < 15.0:
                    reduction_factor = max(reduction_factor, 1.50)
                elif x_lead < 25.0:
                    reduction_factor = max(reduction_factor, 1.25)
                elif x_lead < 40.0:
                    reduction_factor = max(reduction_factor, 1.10)
            if v_ego > 70.0 / 3.6: reduction_factor = max(reduction_factor, 1.15)

        # 최종 TR
        TR_new = TR_base / reduction_factor
        TR_new = max(TR_new, TR_target_dyn * 0.5)
        TR_new = max(TR_new, 0.6)
        if v_ego < 10.0 / 3.6: TR_new = max(TR_new, 1.1)

        # 상태 저장
        self.engine_brake_active = eb_active
        self.engine_brake_speed = (x_lead / TR_high) if TR_high > 0.1 else 0.0

        # EB 보정: 안전거리 내 accel=0 강제, 단 멀리 차량 제외
        self.force_accel_zero = False
        if eb_active and lead_confident and not (sng and lead_moving):
            safe_dist = v_ego * TR_target_dyn
            if x_lead < min(safe_dist, 50.0):
                self.force_accel_zero = True

        # 출발 부스트
        self.sng_boost_accel = 0.0
        if now < getattr(self, "_sng_boost_until", 0.0):
            t_remain = self._sng_boost_until - now
            t_total = 0.8
            t_elapsed = t_total - t_remain
            boost_factor = 0.5 * (1 - math.cos(math.pi * min(1.0, t_elapsed / t_total)))
            self.sng_boost_accel = boost_factor * 0.25

        self._prev_x_lead = x_lead

        return TR_new

    # ---------------------------
    # Lead 업데이트
    # ---------------------------
    def update_lead(self, v_lead=None, a_lead=None, x_lead=None, status=False, new_lead=False):
        self.lead_data.v_lead = v_lead
        self.lead_data.a_lead = a_lead
        self.lead_data.x_lead = x_lead
        self.lead_data.status = status
        self.lead_data.new_lead = new_lead

    # ---------------------------
    # 차량 정보 업데이트
    # ---------------------------
    def _update_car(self, CS):
        self.car_data.v_ego = CS.vEgo
        self.car_data.a_ego = CS.aEgo
        self.car_data.left_blinker = CS.leftBlinker
        self.car_data.right_blinker = CS.rightBlinker
        self.car_data.cruise_enabled = CS.cruiseState.enabled

    # ---------------------------
    # 모델 입력 반환
    # ---------------------------
    def get_model_input(self):
        return np.array([self._norm(self.car_data.v_ego, 'v_ego'),
                         self._norm(self.lead_data.v_lead, 'v_lead'),
                         self._norm(self.lead_data.a_lead, 'a_lead'),
                         self._norm(self.lead_data.x_lead, 'x_lead')])

    # ---------------------------
    # 라이브 파라미터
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
        self.min_TR = clip(self.min_TR, 0.85, 1.5)

    # ---------------------------
    # 운전자 성향 업데이트 (브레이크 가중 강화)
    # ---------------------------
    """def _update_driver_style(self, CS):
        now = sec_since_boot()
        accel = float(getattr(CS, "aEgo", 0.0))

        # Brake pressed 플래그만 제공되는 환경
        if bool(getattr(CS, "brakePressed", False)):
            # 자주/연속 입력이면 intensity가 빠르게 쌓임
            self.brake_intensity = min(1.0, self.brake_intensity + 0.05)
        else:
            # 비활성 시 서서히 감소
            self.brake_intensity = max(0.0, self.brake_intensity - 0.01)

        # ---- brake_bias: 보수적 성향 (TR 크게)
        brake_bias = float(self.driver_style["brake_bias"])
        if self.brake_intensity > 0.2:
            brake_bias += 0.01        # 자주/오래 밟으면 빨리 증가
        else:
            brake_bias -= 0.002       # 거의 안 밟으면 천천히 감소
        brake_bias = clip(brake_bias, 0.8, 2.0)

        # ---- accel_bias: 가속 성향 (sport↔eco 연속)
        accel_bias = float(self.driver_style["accel_bias"])
        if accel > 0.5:               # 급가속 → 공격적(sport) 방향
            accel_bias -= 0.01
        elif accel < 0.1:             # 부드러움 → eco 방향
            accel_bias += 0.002
        accel_bias = clip(accel_bias, 0.7, 1.2)

        self.driver_style["brake_bias"] = brake_bias
        self.driver_style["accel_bias"] = accel_bias

        # 5분마다 파일 저장
        if now - self.last_style_update > self.style_update_interval:
            self._save_driver_style()
            self.last_style_update = now
            print(f"[DriverStyle] Updated → {self.driver_style}")"""

    # ---------------------------
    # 파일 시스템 준비 및 성향 저장/로드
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
    # 운전자 스타일 업데이트 (EMA + 장기 최적화)
    # ---------------------------
    def _update_driver_style(self, CS, lead_distance=None, road_curve_factor=0.0):
        now = sec_since_boot()
        accel = float(getattr(CS, "aEgo", 0.0))
        brake_pressed = bool(getattr(CS, "brakePressed", False))

        """
        [점수 기반 운전 성향 계산]

        브레이크 점수: 브레이크 빈도(brake_intensity), 앞차 거리(lead_factor), 급정거(sudden_brake) 반영.

        가속 점수: 가속 강도(accel_factor), 급가속(sudden_accel), 곡률(curve_factor) 반영.

        점수를 바탕으로 brake_bias와 accel_bias 계산.
        """
        # ---- 브레이크 점수 ----
        brake_event = 1.0 if brake_pressed else 0.0
        self.brake_intensity = 0.9 * getattr(self, 'brake_intensity', 0.0) + 0.1 * brake_event

        lead_factor = 0.0
        if lead_distance is not None:
            lead_factor = max(0.0, min(1.0, (50 - lead_distance) / 50))

        sudden_brake = 0.5 if accel < -2.0 else 0.0
        brake_score = self.brake_intensity * 0.5 + lead_factor * 0.3 + sudden_brake * 0.2
        brake_bias = clip(0.8 + brake_score * 1.2, 0.8, 2.0)

        # ---- 가속 점수 ----
        accel_factor = max(0.0, min(1.0, accel / 3.0))
        sudden_accel = 0.5 if accel > 2.5 else 0.0
        curve_factor = road_curve_factor * 0.5
        accel_score = accel_factor * 0.4 + curve_factor * 0.4 + sudden_accel * 0.2
        accel_bias = clip(1.2 - accel_score * 0.5, 0.7, 1.2)

        # ---- EMA smoothing ----
        self.driver_style["brake_bias"] = 0.9 * self.driver_style.get("brake_bias", 1.0) + 0.1 * brake_bias
        self.driver_style["accel_bias"] = 0.9 * self.driver_style.get("accel_bias", 1.0) + 0.1 * accel_bias

        # ---- 장기 학습 기반 최적화 ----
        self._apply_long_term_style()

        # ---- 5분마다 저장 ----
        if now - getattr(self, 'last_style_update', 0) > getattr(self, 'style_update_interval', 300):
            self._save_driver_style()
            self.last_style_update = now
            print(f"[DriverStyle] Updated → {self.driver_style}")

    def _apply_long_term_style(self):
        """
        기존 저장된 스타일과 EMA 결과를 평균하여 장기적 안정화
        """
        if os.path.exists(STYLE_FILE):
            try:
                with open(STYLE_FILE, "r") as f:
                    past_style = json.load(f)
                self.driver_style["brake_bias"] = (self.driver_style["brake_bias"] + past_style.get("brake_bias",
                                                                                                    1.0)) / 2
                self.driver_style["accel_bias"] = (self.driver_style["accel_bias"] + past_style.get("accel_bias",
                                                                                                    1.0)) / 2
            except Exception as e:
                print(f"[DriverStyle] Long-term style apply failed: {e}")

