# 기존 import 및 클래스들은 그대로 유지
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

travis = False
DEFAULT_TR = 1.45   # 기본 TR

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

        self.sng_TR = DEFAULT_TR
        self.sng_speed = 20 / CV.MS_TO_KPH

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
        if self.df_manager.is_auto:
            df_profile = self.model_profile
        else:
            df_profile = self.user_profile

        if df_profile != self.last_effective_profile:
            self.profile_change_time = sec_since_boot()
        self.last_effective_profile = df_profile

        # 프로파일별 기본 처리
        if df_profile == self.df_profiles.traffic:
            x_vel = [-30 / CV.MS_TO_KPH, -20 / CV.MS_TO_KPH, -10 / CV.MS_TO_KPH, 0.0,
                     5 / CV.MS_TO_KPH, 10 / CV.MS_TO_KPH, 20 / CV.MS_TO_KPH, 30 / CV.MS_TO_KPH, 40 / CV.MS_TO_KPH]
            y_dist = [1.45, 1.45, 1.45, 1.45, 1.4, 1.35, 1.3, 1.25, 1.2]
            y_dist = self.global_profile_mod(x_vel, y_dist)

            # v_rel, a_lead 기반 TR 보정
            v_rel_dist_factor = self.dmc_v_rel.update(self.lead_data.v_lead - self.car_data.v_ego)
            a_lead_dist_factor = self.dmc_a_rel.update(self.lead_data.a_lead - self.car_data.a_ego)

            # SNG 처리
            v_rel = self.lead_data.v_lead - self.car_data.v_ego
            x_lead = self.lead_data.x_lead if self.lead_data.x_lead is not None else 100.0

            if self.car_data.v_ego > self.sng_speed:
                self.sng = False

            if self.sng:
                if x_lead > 2 or v_rel > 0.05:
                    TR_base = 1.0
                    self.sng = False
                else:
                    TR_base = self.sng_TR
            else:
                if (self.car_data.v_ego >= self.sng_speed or v_rel > 0.2) and not self.sng:
                    TR_base = interp(self.car_data.v_ego, x_vel, y_dist)
                else:
                    self.sng = True
                    x = [self.sng_speed * 0.7, self.sng_speed]
                    y = [self.sng_TR, interp(self.sng_speed, x_vel, y_dist)]
                    TR_base = interp(self.car_data.v_ego, x, y)
                    if v_rel > 0.2:
                        reduction_ratio = interp(min(v_rel, 1.5), [0.2, 1.5], [1.0, 0.7])
                        TR_base *= reduction_ratio
                        self.sng = False

            # 최종 보정
            TR_base *= v_rel_dist_factor
            TR_base *= a_lead_dist_factor

            # 엔진브레이크 보정 반영
            TR_base = self.engine_brake_mod(TR_base)

            # 안전한 반환값(최소 TR 적용, 기본 타입 보장)
            TR_out = self._as_float(TR_base, DEFAULT_TR)
            TR_out = max(TR_out, float(self.min_TR))
            # 필요 시 상한도 두고 싶으면 주석 해제
            # TR_out = min(TR_out, 3.0)
            return TR_out

        elif df_profile == self.df_profiles.stock:
            TR_const = 1.45
            return max(self._as_float(TR_const, DEFAULT_TR), float(self.min_TR))

        elif df_profile == self.df_profiles.auto:
            TR_const = DEFAULT_TR
            return max(self._as_float(TR_const, DEFAULT_TR), float(self.min_TR))

        elif df_profile == self.df_profiles.roadtrip:
            TR_const = 1.8
            return max(self._as_float(TR_const, DEFAULT_TR), float(self.min_TR))

        else:
            raise Exception('Unknown profile type: {}'.format(df_profile))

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

    """def engine_brake_mod(self, TR_base):
        # 기본적으로 엔진브레이크 비활성화
        self.engine_brake_active = False

        # 앞차가 존재하고 차량이 움직일 때만 고려
        if self.car_data.v_ego > 0 and self.lead_data.status:
            # 안전하게 x_lead 확보 (미존재 시 큰 값)
            x_lead = self.lead_data.x_lead if self.lead_data.x_lead is not None else 100.0
            v_rel = self.lead_data.v_lead - self.car_data.v_ego  # 앞차속도 - 내속도

            # 엔진브레이크 적용 범위: 앞차가 느리고(즉 v_rel < 0) 거리가 15m 이상 80m 이하일 때
            if v_rel < 0 and 15.0 <= x_lead <= 80.0:
                self.engine_brake_active = True

                # 상대속도 기반 축소 비율 (절대값 사용)
                reduction_ratio = interp(abs(v_rel), [0.0, 5.0, 15.0], [0.0, 0.25, 0.5])

                # 가까울수록(15m) 엔진브레이크를 더 강하게 -> 거리 보정계수
                distance_factor = interp(x_lead, [15.0, 80.0], [1.3, 1.0])

                final_ratio = min(reduction_ratio * distance_factor, 1.0)

                # TR_base 보정: (기존 코드 의도에 맞춰) 비율만큼 곱해 감소시킴
                TR_base *= (1.0 - final_ratio)
            else:
                self.engine_brake_active = False

        return TR_base"""

    """def engine_brake_mod(self, TR_base):
        # 기본값: 이전 상태 유지 (바로 꺼지지 않게)
        active = False

        if self.car_data.v_ego > 0 and (self.lead_data.status or self.lead_data.x_lead is not None):
            x_lead = self.lead_data.x_lead if self.lead_data.x_lead is not None else 200.0
            v_rel = self.lead_data.v_lead - self.car_data.v_ego

            # 엔진브레이크 적용 범위 (거리 10~120m, 내 차가 더 빠를 때)
            if v_rel < 0 and 12.0 <= x_lead <= 120.0:
                active = True

                reduction_ratio = interp(abs(v_rel), [0.0, 5.0, 15.0],
                                         [0.0, 0.25, 0.5])
                distance_factor = interp(x_lead, [10.0, 120.0], [1.3, 1.0])
                final_ratio = min(reduction_ratio * distance_factor, 1.0)

                TR_base *= (1.0 - final_ratio)

        self.engine_brake_active = active
        return TR_base"""

    def engine_brake_mod(self, TR_base):
        active = False
        v_kph = self.car_data.v_ego * 3.6

        # 최소 안전거리 (속도 기반)
        min_safe_dist = interp(v_kph, [0., 20., 60., 100.],
                               [8.0, 12.0, 30.0, 60.0])

        # 앞차 감지 신뢰도 개선
        self.lead_stable_counter = getattr(self, "lead_stable_counter", 0)
        if self.lead_data.status:
            self.lead_stable_counter = min(self.lead_stable_counter + 1, 5)
        else:
            self.lead_stable_counter = max(self.lead_stable_counter - 1, -5)
        lead_confident = self.lead_stable_counter > -3

        # 거리값 필터링
        self.filtered_x_lead = getattr(self, "filtered_x_lead", self.lead_data.x_lead or 200.0)
        if self.lead_data.x_lead is not None:
            alpha = 0.3
            self.filtered_x_lead = alpha * self.lead_data.x_lead + (1 - alpha) * self.filtered_x_lead

        x_lead = self.filtered_x_lead
        v_rel = self.lead_data.v_lead - self.car_data.v_ego if self.lead_data.v_lead is not None else -1.0

        # 조건: 앞차 신뢰도 확보 + 내가 더 빠를 때 + 거리 조건 충족
        #if self.car_data.v_ego > 0 and lead_confident and v_rel < 0 and min_safe_dist <= x_lead <= 120.0:
        if self.car_data.v_ego > 0 and lead_confident and min_safe_dist <= x_lead <= 120.0:
            active = True

            # 🚨 엔진브레이크 강도 강화 (최대 100%)
            reduction_ratio = interp(abs(v_rel), [0.0, 5.0, 15.0],
                                     [0.0, 0.5, 1.0])
            # 가까울수록 강하게 (최대 1.5배)
            distance_factor = interp(x_lead, [min_safe_dist, 120.0], [1.5, 1.0])

            final_ratio = min(reduction_ratio * distance_factor, 1.0)
            TR_base *= (1.0 - final_ratio)
        else:
            active = False

        self.engine_brake_active = active
        return TR_base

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

