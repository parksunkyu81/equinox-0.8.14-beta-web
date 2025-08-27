# 기존 import 및 클래스들은 그대로 유지
import math
import numpy as np
import cereal.messaging as messaging
import math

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
DEFAULT_TR = 1.45   # 기본 TR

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
| **Auto 모드 최적화**     | 예측 모델 기반 TR 선택으로 불필요한 TR 변동 최소화                 |
| **주행 안정성 강화**       | v\_rel, a\_lead 기반 TR 미세 조정 + 엔진브레이크 반영         |
| **유연한 프로파일 관리**     | traffic, stock, auto, roadtrip 등 다양한 상황별 TR 설정  |
| **데이터 수집 가능**       | 학습, 분석, 디버깅용 데이터 기록                             |
| **SNG/Stop\&Go 대응** | 정지/출발 반복 구간에서도 안전거리 확보                          |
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
        self.engine_brake_active = False  # 엔진브레이크 상태 bool 추가
        self.df_profiles = dfProfiles()
        self.df_manager = dfManager()
        self.dmc_v_rel = DistanceModController(k_i=0.042, k_d=0.08, x_clip=[-1, 0, 0.66], mods=[1.15, 1., 0.95])
        self.dmc_a_rel = DistanceModController(k_i=0.042 * 1.05, k_d=0.08, x_clip=[-1, 0, 0.33], mods=[1.15, 1., 0.98])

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
        # 이미 있다면 유지, 없으면 기본값 세팅
        self.sng_speed = getattr(self, "sng_speed", 20 / CV.MS_TO_KPH)  # SNG 해제 속도(≈20km/h)
        # 센서 노이즈 때문에 0 근처 튐 방지용(선택)
        self.sng_noise_v_threshold = 0.12  # m/s (≈0.4 km/h)

        self._setup_collector()
        self._setup_changing_variables()

    def safe_capnp_value(self, val, dtype):
        """
        capnp 필드 타입에 맞춰 안전 변환
        """
        if dtype == "float":
            return float(val) if val is not None else 0.0
        elif dtype == "int":
            return int(val) if val is not None else 0
        elif dtype == "bool":
            return bool(val)
        else:
            return val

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
        self._get_live_params()

    # ---------------------------
    # Update 메인
    # ---------------------------
    def update(self, CS):
        self._get_live_params()
        self._update_car(CS)
        self._get_profiles()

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
        if df_out.is_auto:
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
    """def _send_cur_state(self):
        if self.pm is not None:
            dat = messaging.new_message('dynamicFollowData')
            dat.dynamicFollowData.mpcTR = self.TR
            dat.dynamicFollowData.profilePred = self.model_profile
            # engine brake 사용 여부
            dat.dynamicFollowData.engineBrake = self.engine_brake_active
            self.pm.send('dynamicFollowData', dat)"""

    def _send_cur_state(self):
        if self.pm is not None:
            dat = messaging.new_message('dynamicFollowData')
            tr_value = self._as_float(self.TR, DEFAULT_TR)
            dat.dynamicFollowData.mpcTR = tr_value  # float
            dat.dynamicFollowData.profilePred = int(self.model_profile or 0)  # int
            dat.dynamicFollowData.engineBrake = bool(self.engine_brake_active)  # bool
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
    """def _get_pred(self):
        cur_time = sec_since_boot()
        if self.lead_data.status and cur_time - self.last_predict_time > self.predict_rate:
            if len(self.auto_df_model_data) == self.model_input_len:
                pred = predict(np.array(self.auto_df_model_data[::self.skip_every], dtype=np.float32).flatten())
                self.last_predict_time = cur_time
                self.model_profile = int(np.argmax(pred))"""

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
    # 글로벌 거리 보정
    # ---------------------------
    def global_profile_mod(self, x_vel, y_tr):
        # y_tr는 'TR(초)' 값 목록이다. 단위 섞지 말고 비율만 조정한다.
        if self.global_df_mod == 1.:
            return y_tr

        global_df_mod = 1 - self.global_df_mod
        speeds = [0.0, 10 / CV.MS_TO_KPH, 30 / CV.MS_TO_KPH, 80 / CV.MS_TO_KPH, max(x_vel[-1], 80 / CV.MS_TO_KPH)]
        mods = [0.0, 0.1, 0.3, 0.6, 1.0]

        adjusted = []
        for v, tr in zip(x_vel, y_tr):
            v_pos = max(0.0, v)
            reduce_ratio = global_df_mod * interp(v_pos, speeds, mods)
            # 저속에서 과도 축소 방지
            if v_pos < 15 / CV.MS_TO_KPH and reduce_ratio > 0.2:
                reduce_ratio = 0.1
            new_tr = tr * (1.0 - reduce_ratio)
            adjusted.append(new_tr)

        return adjusted

    # ---------------------------
    # TR 계산 (_get_TR) - DistanceModController, SNG, 글로벌 TR, 최소1.8 적용
    # ---------------------------
    def _get_TR(self):
        """
        DynamicFollow TR 계산
          - 프로파일(short/medium/long)별 TR 설정
          - 출발 직후 최소 보장
          - 엔진브레이크 보정까지 포함
        """
        df_profile = self.user_profile

        # ===== 프로파일 선택 =====
        if df_profile == self.df_profiles.long:
            y_dist = Y_DIST_TABLE["long"]
        elif df_profile == self.df_profiles.medium:
            y_dist = Y_DIST_TABLE["medium"]
        elif df_profile == self.df_profiles.short:
            y_dist = Y_DIST_TABLE["short"]
        else:
            raise Exception(f'Unknown profile type: {df_profile}')

        # ===== 속도 기반 TR 산출 =====
        TR_target = interp(self.car_data.v_ego, X_VEL, y_dist)

        # ===== 출발 타이트 TR 적용 (0 ~ 20 km/h 보간 복귀) =====
        if self.lead_data.status and self.lead_data.v_lead > 0 and self.car_data.v_ego < 20 / 3.6:
            if df_profile == self.df_profiles.long:
                TR_min = 1.1
            elif df_profile == self.df_profiles.medium:
                TR_min = 1.0
            elif df_profile == self.df_profiles.short:
                TR_min = 0.9
            else:
                TR_min = 1.0

            x = max(0.0, min(self.car_data.v_ego / (20 / 3.6), 1.0))
            easing = math.sqrt(x)
            TR_out = TR_min * (1 - easing) + TR_target * easing
        else:
            TR_out = TR_target

        # ===== 출발 직후 최소 보장 =====
        if self.car_data.v_ego < 10 / 3.6:
            TR_out = max(TR_out, 1.0)

        # ===== 엔진브레이크 보정 적용 =====
        TR_out = self.engine_brake_mod(TR_out, TR_target, df_profile)

        return TR_out

    """def engine_brake_mod(self, TR_base, TR_target, df_profile):

        now = sec_since_boot()

        # 입력
        v_ego = float(self.car_data.v_ego)
        x_lead = float(self.lead_data.x_lead) if self.lead_data.x_lead is not None else 9e9
        v_rel = (self.lead_data.v_lead - v_ego) if self.lead_data.v_lead is not None else 9e9
        lead_confident = bool(self.lead_data.status)

        # 현재 TR
        TR_current = (x_lead / v_ego) if v_ego > 0.5 else 99.0

        # ---- 속도 기반 목표 TR 보정 ----
        if v_ego < 30 / 3.6:  # 저속
            TR_adj = 1.0
        elif v_ego < 60 / 3.6:  # 중저속
            TR_adj = 1.2 + 0.01 * (v_ego * 3.6 - 30)  # 1.2 ~ 1.5
        elif v_ego < 90 / 3.6:  # 중속
            TR_adj = 1.5 + 0.02 * (v_ego * 3.6 - 60)  # 1.5 ~ 2.1
        else:  # 고속
            TR_adj = min(2.6, 2.1 + 0.01 * (v_ego * 3.6 - 90))

        # 프로파일 보정 (short/medium/long)
        if df_profile == self.df_profiles.long:
            TR_adj *= 1.1
        elif df_profile == self.df_profiles.short:
            TR_adj *= 0.9

        TR_target_dyn = max(TR_target, TR_adj)

        # ---- EB 히스테리시스 ----
        TR_low = max(0.6, TR_target_dyn - 0.2)
        TR_high = TR_target_dyn + 0.3  # 살짝 여유 (기존보다 부드럽게 EB 발생)

        # ---- 홀드 관리 ----
        base_hold_s = 0.6
        dynamic_hold = min(2.0, max(0.0, (x_lead / max(v_ego, 0.1)) - 0.5))
        hold_s = base_hold_s + dynamic_hold

        self._eb_hold_until = getattr(self, "_eb_hold_until", 0.0)
        eb_active = (now < self._eb_hold_until)

        # 트리거
        trigger = bool(lead_confident and (TR_current < TR_high))
        if trigger:
            self._eb_hold_until = now + hold_s
            eb_active = True
        else:
            if (TR_current > TR_high * 1.2) and (now >= self._eb_hold_until):
                eb_active = False

        # ---- 리덕션 팩터 ----
        reduction_factor = 1.0
        if eb_active:
            if df_profile == self.df_profiles.long:
                reduction_factor = max(reduction_factor, 1.10)
            elif df_profile == self.df_profiles.medium:
                reduction_factor = max(reduction_factor, 1.25)
            else:  # short
                reduction_factor = max(reduction_factor, 1.40)

            # 근접 + closing 시 추가 강화
            if lead_confident and v_rel < 0:
                if x_lead < 15.0:
                    reduction_factor = max(reduction_factor, 1.60)
                elif x_lead < 25.0:
                    reduction_factor = max(reduction_factor, 1.30)
                elif x_lead < 40.0:
                    reduction_factor = max(reduction_factor, 1.15)

            # 고속 안정화
            if v_ego > 70.0 / 3.6:
                reduction_factor = max(reduction_factor, 1.20)

            # 저속 억제
            if v_ego < 10.0 / 3.6:
                reduction_factor = min(reduction_factor, 1.0)

        # ---- 최종 TR 계산 ----
        TR_new = TR_base / reduction_factor
        TR_new = max(TR_new, TR_target_dyn * 0.5)
        TR_new = max(TR_new, 0.5)
        if v_ego < 10.0 / 3.6:
            TR_new = max(TR_new, 1.3)

        # 상태 저장
        self.engine_brake_active = eb_active
        self.engine_brake_speed = (x_lead / TR_high) if TR_high > 0.1 else 0.0

        # 로그
        print(f"[EB] v={v_ego:.1f} m/s, x_lead={x_lead:.1f} m, v_rel={v_rel:.1f} m/s, "
              f"TRcur={TR_current:.2f}s, TRdyn={TR_target_dyn:.2f}s, rf={reduction_factor:.2f}, "
              f"hold_s={hold_s:.2f}, active={self.engine_brake_active}")

        return TR_new"""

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

    def engine_brake_mod(self, TR_base, TR_target, df_profile):
        """
        엔진브레이크 보정 (속도 기반 TR 보정 반영)
          - Y_DIST_TABLE 기반으로 TR_target을 동적으로 확장
          - EB 트리거 및 유지 조건은 기존과 동일
        """
        now = sec_since_boot()

        # 입력
        v_ego = float(self.car_data.v_ego)
        x_lead = float(self.lead_data.x_lead) if self.lead_data.x_lead is not None else 9e9
        v_rel = (self.lead_data.v_lead - v_ego) if self.lead_data.v_lead is not None else 9e9
        lead_confident = bool(self.lead_data.status)

        # 현재 TR
        TR_current = (x_lead / v_ego) if v_ego > 0.5 else 99.0

        # ---- 속도 기반 목표 TR 보정 (테이블 기반) ----
        if df_profile == self.df_profiles.long:
            table = Y_DIST_TABLE["long"]
        elif df_profile == self.df_profiles.medium:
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
            if df_profile == self.df_profiles.long:
                reduction_factor = max(reduction_factor, 1.10)
            elif df_profile == self.df_profiles.medium:
                reduction_factor = max(reduction_factor, 1.20)  # 완화
            else:  # short
                reduction_factor = max(reduction_factor, 1.30)  # 완화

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

        # 상태 저장
        self.engine_brake_active = eb_active
        self.engine_brake_speed = (x_lead / TR_high) if TR_high > 0.1 else 0.0

        print(f"[EB] v={v_ego:.1f} m/s, x_lead={x_lead:.1f} m, v_rel={v_rel:.1f} m/s, "
              f"TRcur={TR_current:.2f}s, TRdyn={TR_target_dyn:.2f}s, rf={reduction_factor:.2f}, "
              f"hold_s={hold_s:.2f}, active={self.engine_brake_active}")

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


    def _get_live_params(self):
        g = Params().get("globalDfMod", encoding="utf8")
        self.global_df_mod = float(g) if g is not None else 1.0
        self.global_df_mod = clip(self.global_df_mod, 0.85, 2.5)

        m = Params().get("minTR", encoding="utf8")
        self.min_TR = float(m) if m is not None else DEFAULT_TR
        self.min_TR = clip(self.min_TR, 0.85, 2.7)

    def _get_live_params(self):
        g = Params().get("globalDfMod", encoding="utf8")
        try:
            self.global_df_mod = float(g) if g is not None else 1.0
        except (ValueError, TypeError):
            self.global_df_mod = 1.0
        self.global_df_mod = clip(self.global_df_mod, 0.85, 2.5)

        m = Params().get("minTR", encoding="utf8")
        try:
            self.min_TR = float(m) if m is not None else DEFAULT_TR
        except (ValueError, TypeError):
            self.min_TR = DEFAULT_TR
        self.min_TR = clip(self.min_TR, 0.85, 2.7)

