#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dynamic Follow (최종 교체용)
- 정지→출발(SNG) 반응 가속 최적화(Fast-Go)
- 엔진브레이크 강화(상대속도/거리 기반)
- 원본 인터페이스/임포트/클래스명 유지

주의: 본 파일은 사용자가 제공한 기존 파일을 대체하도록 작성되었습니다.
      messaging 스키마는 원본 필드만 사용합니다.
"""

import math
import numpy as np
import cereal.messaging as messaging
from common.realtime import sec_since_boot, DT_MDL
from common.numpy_fast import interp, clip, mean  # noqa: F401 (mean 미사용일 수 있음)
from common.conversions import Conversions as CV
from cereal.messaging import SubMaster
from common.params import Params

from selfdrive.controls.lib.dynamic_follow.auto_df import predict
from selfdrive.controls.lib.dynamic_follow.df_manager import dfManager
from selfdrive.controls.lib.dynamic_follow.support import LeadData, CarData, dfData, dfProfiles
from common.data_collector import DataCollector

travis = False
DEFAULT_TR = 1.45   # 기본 TR : 1.45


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
# DynamicFollow 전체
# ---------------------------
class DynamicFollow:
    def __init__(self):
        self.engine_brake_active = False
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

        # --- Fast-Go 출발 최적화 튜너블 ---
        self.sng_vrel_exit = 0.05       # m/s, 앞차-내차 속도차가 이 값만 넘어도 GO
        self.sng_xlead_exit = 1.0       # m, 앞차가 1m만 벌어져도 GO
        self.sng_alead_exit = 0.12      # m/s^2, 앞차 가속도 미세 상승 감지시 GO
        self.sng_vlead_exit = 0.30      # m/s, 앞차 속도 상승 감지시 GO
        self.sng_go_TR_min = max(0.9, float(DEFAULT_TR) * 0.75)  # 출발 직후 TR 하한
        self.sng_go_relax_time = 1.5    # s, 출발 후 TR 하한 유지 시간
        self._sng_go_until = 0.0        # sec_since_boot() 기준 타임스탬프

        # 출발 가속 부드러운 램프(울컥 방지)
        self._launch_soft_ramp_time = 0.3  # s, 필요 시 외부에서 참조하여 가속 램프 구성 가능

        self._setup_collector()
        self._setup_changing_variables()

    # ---------------------------
    # 유틸
    # ---------------------------
    def safe_capnp_value(self, val, dtype):
        if dtype == "float":
            return float(val) if val is not None else 0.0
        elif dtype == "int":
            return int(val) if val is not None else 0
        elif dtype == "bool":
            return bool(val)
        else:
            return val

    def _as_float(self, val, default):
        try:
            f = float(val)
            if not math.isfinite(f):
                return float(default)
            return f
        except Exception:
            return float(default)

    @staticmethod
    def _remove_old_entries(lst, cur_time, retention):
        return [sample for sample in lst if cur_time - sample['time'] <= retention]

    def _norm(self, x, name):
        return interp(x, self.model_scales[name], [0, 1])

    # ---------------------------
    # Collector 설정
    # ---------------------------
    def _setup_collector(self):
        self.sm_collector = SubMaster(['liveTracks'])
        self.log_auto_df = False if not isinstance(False, bool) else False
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
    # 상태 전송 (원본 필드만 사용)
    # ---------------------------
    def _norm(self, x, name):
        return interp(x, self.model_scales[name], [0, 1])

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
    # TR 계산 (SNG Fast-Go + DistanceModController + 글로벌 TR)
    # ---------------------------
    """def _get_TR(self):
        if self.df_manager.is_auto:
            df_profile = self.model_profile
        else:
            df_profile = self.user_profile

        if df_profile != self.last_effective_profile:
            self.profile_change_time = sec_since_boot()
        self.last_effective_profile = df_profile

        if df_profile == self.df_profiles.traffic:
            x_vel = [-30 / CV.MS_TO_KPH, -20 / CV.MS_TO_KPH, -10 / CV.MS_TO_KPH, 0.0,
                     5 / CV.MS_TO_KPH, 10 / CV.MS_TO_KPH, 20 / CV.MS_TO_KPH, 30 / CV.MS_TO_KPH, 40 / CV.MS_TO_KPH]
            y_dist = [1.45, 1.45, 1.45, 1.45, 1.4, 1.35, 1.3, 1.25, 1.2]
            y_dist = self.global_profile_mod(x_vel, y_dist)

            # v_rel, a_lead 기반 TR 보정 계수
            v_rel_dist_factor = self.dmc_v_rel.update(self.lead_data.v_lead - self.car_data.v_ego)
            a_lead_dist_factor = self.dmc_a_rel.update(self.lead_data.a_lead - self.car_data.a_ego)

            # SNG 처리
            v_rel = self.lead_data.v_lead - self.car_data.v_ego
            x_lead = self.lead_data.x_lead if self.lead_data.x_lead is not None else 100.0

            if self.car_data.v_ego > self.sng_speed:
                self.sng = False

            if self.sng:
                # 앞차가 충분히 멀리 있을 때만 Fast-Go
                lead_go = (
                        (x_lead is not None and x_lead > 2.0) or  # 거리 최소 2m
                        (v_rel is not None and v_rel > 0.05) or  # 속도차 최소 0.05 m/s (거의 즉시 반응)
                        (self.lead_data.a_lead is not None and self.lead_data.a_lead > 0.1) or
                        (self.lead_data.v_lead is not None and self.lead_data.v_lead > 0.2)
                )

                if lead_go:
                    # 출발 즉시 TR 낮춤 (빠릿한 반응)
                    TR_base = max(self.min_TR, self.sng_go_TR_min * 1.05)
                    self.sng = False
                    # 출발 후 TR 하한 유지시간: 0.5초 (즉시 가속 반영)
                    self._sng_go_until = sec_since_boot() + 0.5
                else:
                    TR_base = self.sng_TR
            else:
                # SNG 진입 조건 완화: v_rel 임계값 낮춤
                if (self.car_data.v_ego >= self.sng_speed or (v_rel is not None and v_rel > self.sng_vrel_exit)) and not self.sng:
                    TR_base = interp(self.car_data.v_ego, x_vel, y_dist)
                else:
                    self.sng = True
                    x = [self.sng_speed * 0.7, self.sng_speed]
                    y = [self.sng_TR, interp(self.sng_speed, x_vel, y_dist)]
                    TR_base = interp(self.car_data.v_ego, x, y)
                    # 진입 직후 미세 출발 신호가 있으면 즉시 감속 제거 방향으로 TR 낮춤
                    if v_rel is not None and v_rel > self.sng_vrel_exit:
                        reduction_ratio = interp(min(v_rel, 1.5), [self.sng_vrel_exit, 1.5], [1.0, 0.7])
                        TR_base *= reduction_ratio
                        self.sng = False
                        self._sng_go_until = sec_since_boot() + self.sng_go_relax_time

            # 최종 보정
            TR_base *= v_rel_dist_factor
            TR_base *= a_lead_dist_factor

            # SNG 출발 직후 짧게 TR 하한 유지(과도한 늘어짐 방지), 이후 자동 해제
            now = sec_since_boot()
            if self._sng_go_until > 0.0:
                if now <= self._sng_go_until:
                    TR_base = max(TR_base, self.sng_go_TR_min)
                else:
                    self._sng_go_until = 0.0

            # 엔진브레이크 보정 반영
            TR_base = self.engine_brake_mod(TR_base)

            # 안전한 반환값(최소 TR 적용)
            TR_out = self._as_float(TR_base, DEFAULT_TR)
            TR_out = max(TR_out, float(self.min_TR))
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
            raise Exception('Unknown profile type: {}'.format(df_profile))"""

    def _get_TR(self):
        """
        DynamicFollow TR 계산
            v_rel_dist_factor + a_lead_dist_factor 연동 → 거리/속도 기반 TR 보정
            Fast-Go(SNG) 조건 강화 → 출발 직후 TR 즉시 하향 + 하한 유지
            _sng_go_until 기반 출발 후 TR 회복 시간 조절
            engine_brake_mod() 완벽 연동 → 엔진브레이크 조건 만족 시 추가 TR 보정
            Stock/Auto/Roadtrip 프로파일도 기존 그대로 유지
        """
        # 현재 프로파일 선택
        if self.df_manager.is_auto:
            df_profile = self.model_profile
        else:
            df_profile = self.user_profile

        if df_profile != self.last_effective_profile:
            self.profile_change_time = sec_since_boot()
        self.last_effective_profile = df_profile

        # ---------------------------
        # Traffic profile (시내/정체) 처리
        # ---------------------------
        if df_profile == self.df_profiles.traffic:
            # 기본 x_vel, y_dist 설정
            x_vel = [-30 / CV.MS_TO_KPH, -20 / CV.MS_TO_KPH, -10 / CV.MS_TO_KPH, 0.0,
                     5 / CV.MS_TO_KPH, 10 / CV.MS_TO_KPH, 20 / CV.MS_TO_KPH, 30 / CV.MS_TO_KPH, 40 / CV.MS_TO_KPH]
            y_dist = [1.45, 1.45, 1.45, 1.45, 1.4, 1.35, 1.3, 1.25, 1.2]
            y_dist = self.global_profile_mod(x_vel, y_dist)

            # v_rel, a_lead 기반 TR 보정 계수
            v_rel_dist_factor = self.dmc_v_rel.update(self.lead_data.v_lead - self.car_data.v_ego)
            a_lead_dist_factor = self.dmc_a_rel.update(self.lead_data.a_lead - self.car_data.a_ego)

            # ---------------------------
            # SNG(Fast-Go) 처리
            # ---------------------------
            """v_rel = self.lead_data.v_lead - self.car_data.v_ego
            x_lead = self.lead_data.x_lead if self.lead_data.x_lead is not None else 100.0

            if self.car_data.v_ego > self.sng_speed:
                self.sng = False

            if self.sng:
                lead_go = (
                        (x_lead is not None and x_lead > 2.0) or
                        (v_rel is not None and v_rel > 0.05) or
                        (self.lead_data.a_lead is not None and self.lead_data.a_lead > 0.1) or
                        (self.lead_data.v_lead is not None and self.lead_data.v_lead > 0.2)
                )
                if lead_go:
                    TR_base = max(self.min_TR, self.sng_go_TR_min * 1.05)
                    self.sng = False
                    self._sng_go_until = sec_since_boot() + 0.5
                else:
                    TR_base = self.sng_TR
            else:
                if (self.car_data.v_ego >= self.sng_speed or (
                        v_rel is not None and v_rel > self.sng_vrel_exit)) and not self.sng:
                    TR_base = interp(self.car_data.v_ego, x_vel, y_dist)
                else:
                    self.sng = True
                    x = [self.sng_speed * 0.7, self.sng_speed]
                    y = [self.sng_TR, interp(self.sng_speed, x_vel, y_dist)]
                    TR_base = interp(self.car_data.v_ego, x, y)
                    if v_rel is not None and v_rel > self.sng_vrel_exit:
                        reduction_ratio = interp(min(v_rel, 1.5), [self.sng_vrel_exit, 1.5], [1.0, 0.7])
                        TR_base *= reduction_ratio
                        self.sng = False
                        self._sng_go_until = sec_since_boot() + self.sng_go_relax_time

            # TR 하한 유지 (Fast-Go 후 부드러운 TR 회복)
            now = sec_since_boot()
            if self._sng_go_until > 0.0:
                if now <= self._sng_go_until:
                    TR_base = max(TR_base, self.sng_go_TR_min)
                else:
                    self._sng_go_until = 0.0

            # 최종 거리/속도 기반 보정
            TR_base *= v_rel_dist_factor
            TR_base *= a_lead_dist_factor"""

            # ---------------------------
            # SNG(Fast-Go) 처리
            # ---------------------------
            v_rel = self.lead_data.v_lead - self.car_data.v_ego
            x_lead = self.lead_data.x_lead if self.lead_data.x_lead is not None else 100.0

            # SNG 종료 조건
            if self.car_data.v_ego > self.sng_speed:
                self.sng = False

            if self.sng:
                lead_go = (
                        (x_lead is not None and x_lead > 2.0) or
                        (v_rel is not None and v_rel > 0.05) or
                        (self.lead_data.a_lead is not None and self.lead_data.a_lead > 0.1) or
                        (self.lead_data.v_lead is not None and self.lead_data.v_lead > 0.2)
                )
                if lead_go:
                    TR_base = max(self.min_TR, self.sng_go_TR_min * 1.05)
                    self.sng = False
                    self._sng_go_until = sec_since_boot() + 0.5
                else:
                    # 🔹 속도 구간별 TR 커브
                    # 0 km/h → 1.05, 20 km/h → 1.03, 40 km/h → 1.0, 60 km/h → 0.95, sng_speed → self.sng_TR
                    speed_points = [0.0, 20.0, 40.0, 60.0, self.sng_speed]
                    TR_points = [1.05, 1.03, 1.0, 0.95, self.sng_TR]
                    TR_base = interp(self.car_data.v_ego, speed_points, TR_points)

            else:
                if (self.car_data.v_ego >= self.sng_speed or (
                        v_rel is not None and v_rel > self.sng_vrel_exit)) and not self.sng:
                    TR_base = interp(self.car_data.v_ego, x_vel, y_dist)
                else:
                    self.sng = True
                    x = [self.sng_speed * 0.7, self.sng_speed]
                    y = [self.sng_TR, interp(self.sng_speed, x_vel, y_dist)]
                    TR_base = interp(self.car_data.v_ego, x, y)
                    if v_rel is not None and v_rel > self.sng_vrel_exit:
                        reduction_ratio = interp(min(v_rel, 1.5), [self.sng_vrel_exit, 1.5], [1.0, 0.7])
                        TR_base *= reduction_ratio
                        self.sng = False
                        self._sng_go_until = sec_since_boot() + self.sng_go_relax_time

            # TR 하한 유지 (Fast-Go 후 부드러운 TR 회복)
            now = sec_since_boot()
            if self._sng_go_until > 0.0:
                if now <= self._sng_go_until:
                    TR_base = max(TR_base, self.sng_go_TR_min)
                else:
                    self._sng_go_until = 0.0

            # 최종 거리/속도 기반 보정
            TR_base *= v_rel_dist_factor
            TR_base *= a_lead_dist_factor

            # ---------------------------
            # 엔진브레이크 보정 연동
            # ---------------------------
            TR_base = self.engine_brake_mod(TR_base)

            # 안전한 반환값
            TR_out = max(self._as_float(TR_base, DEFAULT_TR), float(self.min_TR))
            return TR_out

        # ---------------------------
        # Stock / Auto / Roadtrip profile
        # ---------------------------
        elif df_profile == self.df_profiles.stock:
            TR_const = 1.45
        elif df_profile == self.df_profiles.auto:
            TR_const = DEFAULT_TR
        elif df_profile == self.df_profiles.roadtrip:
            TR_const = 1.8
        else:
            raise Exception('Unknown profile type: {}'.format(df_profile))

        return max(self._as_float(TR_const, DEFAULT_TR), float(self.min_TR))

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
    # 엔진브레이크 강화 (TR 보정)
    # ---------------------------
    """def engine_brake_mod(self, TR_base):

        앞차 거리와 속도차 기반 엔진 브레이크 적용.
        - 0~40 km/h: 저속 부드러운 엔진 브레이크
        - 40 km/h 이상: 기존 속도/거리 기반 엔진 브레이크
        - 앞차 신호 끊겨도 일정 시간 유지(hold)
        참고: 본 함수는 TR을 감소시키는 방향으로 보정하여, 페달 사용 시 감속 체감을 강화합니다.

        active = False
        v_kph = self.car_data.v_ego * 3.6
        dt = 0.05  # 호출 주기(초), 실제 주기에 맞게 조정

        # 최소/최대 안전거리
        min_safe_dist = interp(v_kph, [0., 20., 60., 100.], [8.0, 12.0, 30.0, 60.0])
        max_dist = interp(v_kph, [0., 40., 100.], [50.0, 80.0, 120.0])

        # 앞차 신뢰도
        self.lead_stable_counter = getattr(self, "lead_stable_counter", 0)
        if self.lead_data.status:
            self.lead_stable_counter = min(self.lead_stable_counter + 1, 10)
        else:
            self.lead_stable_counter = max(self.lead_stable_counter - 1, -10)

        # 앞차 Hold Timer
        self.lead_hold_timer = getattr(self, "lead_hold_timer", 0.0)
        hold_time = 1.0  # 초 단위 유지 시간
        if self.lead_data.status:
            self.lead_hold_timer = hold_time
        elif self.lead_hold_timer > 0:
            self.lead_hold_timer -= dt

        # 최종 앞차 신뢰 판단
        lead_confident = (self.lead_stable_counter > -5) or (self.lead_hold_timer > 0)

        # 거리 필터
        self.filtered_x_lead = getattr(self, "filtered_x_lead", self.lead_data.x_lead or 200.0)
        if self.lead_data.x_lead is not None:
            alpha = 0.3
            self.filtered_x_lead = alpha * self.lead_data.x_lead + (1 - alpha) * self.filtered_x_lead
        x_lead = self.filtered_x_lead

        # 상대 속도
        v_rel = self.lead_data.v_lead - self.car_data.v_ego if self.lead_data.v_lead is not None else -1.0

        # 엔진 브레이크 조건
        if self.car_data.v_ego > 0 and lead_confident and v_rel < -0.5 and min_safe_dist <= x_lead <= max_dist:
            active = True
            v_rel_abs = abs(v_rel)

            # 속도 구간별 최대 감속 적용 비율
            if v_kph <= 40:
                max_ratio = 0.2  # 저속 부드러운 감속
            elif v_kph <= 80:
                max_ratio = interp(v_kph, [40., 80.], [0.2, 0.5])
            else:
                max_ratio = 0.6  # 고속 제한

            # 감속 비율 계산 (상대속도 기반)
            reduction_ratio = interp(v_rel_abs, [0.0, 5.0, 15.0], [0.0, max_ratio * 0.6, max_ratio])

            # 거리 보정 (가까우면 조금 더 강하게)
            distance_factor = interp(x_lead, [min_safe_dist, max_dist], [1.2, 1.0])

            final_ratio = min(reduction_ratio * distance_factor, max_ratio)
            TR_base *= (1.0 - final_ratio)
        else:
            active = False

        self.engine_brake_active = active
        return TR_base"""

    def engine_brake_mod(self, TR_base):
        """
        앞차 거리와 속도차 기반 엔진 브레이크 적용.
        - 0~40 km/h: 저속 부드러운 엔진 브레이크 (단, 40m 이내 접근 시 강하게)
        - 40 km/h 이상: 기존 속도/거리 기반 엔진 브레이크
        - 앞차 신호 끊겨도 일정 시간 유지(hold)
        참고: 본 함수는 TR을 감소시키는 방향으로 보정하여, 페달 사용 시 감속 체감을 강화합니다.
        """

        active = False
        v_kph = self.car_data.v_ego * 3.6
        dt = 0.05  # 호출 주기(초)

        # 최소/최대 안전거리 (저속에서는 짧게, 고속에서는 길게)
        min_safe_dist = interp(v_kph, [0., 20., 60., 100.], [8.0, 12.0, 30.0, 60.0])
        max_dist = interp(v_kph, [0., 40., 100.], [60.0, 100.0, 150.0])

        # 앞차 신뢰도
        self.lead_stable_counter = getattr(self, "lead_stable_counter", 0)
        if self.lead_data.status:
            self.lead_stable_counter = min(self.lead_stable_counter + 1, 10)
        else:
            self.lead_stable_counter = max(self.lead_stable_counter - 1, -10)

        # 앞차 Hold Timer
        self.lead_hold_timer = getattr(self, "lead_hold_timer", 0.0)
        hold_time = 1.5  # 초 단위 유지 시간
        if self.lead_data.status:
            self.lead_hold_timer = hold_time
        elif self.lead_hold_timer > 0:
            self.lead_hold_timer -= dt

        # 최종 앞차 신뢰 판단
        lead_confident = (self.lead_stable_counter > -5) or (self.lead_hold_timer > 0)

        # 거리 필터링 (노이즈 방지)
        self.filtered_x_lead = getattr(self, "filtered_x_lead", self.lead_data.x_lead or 200.0)
        if self.lead_data.x_lead is not None:
            alpha = 0.3
            self.filtered_x_lead = alpha * self.lead_data.x_lead + (1 - alpha) * self.filtered_x_lead
        x_lead = self.filtered_x_lead

        # 상대 속도
        v_rel = self.lead_data.v_lead - self.car_data.v_ego if self.lead_data.v_lead is not None else -1.0

        # --------------------------
        # 엔진 브레이크 적용 조건
        # --------------------------
        #if self.car_data.v_ego > 0 and lead_confident and v_rel < -0.5 and min_safe_dist <= x_lead <= max_dist:
        if self.car_data.v_ego > 0 and lead_confident and min_safe_dist <= x_lead <= max_dist:
            active = True
            v_rel_abs = abs(v_rel)

            # 속도 구간별 최대 감속 비율
            if v_kph <= 40:
                max_ratio = 0.35  # 시내에서 조금 더 강하게
            elif v_kph <= 80:
                max_ratio = interp(v_kph, [40., 80.], [0.35, 0.5])
            else:
                max_ratio = 0.6  # 고속 제한

            # --------------------------
            # 거리 기반 보정 (시내 핵심 부분)
            #   - 40m 이하: 가장 강한 감속
            #   - 80m: 중간 감속
            #   - 120m 이상: 감속 거의 없음
            # --------------------------
            distance_factor = interp(x_lead,
                                     [40.0, 80.0, 120.0],  # 거리 구간
                                     [1.2, 0.6, 0.4])  # 보정값 (강 → 중간 → 약)

            # 속도차 기반 감속
            reduction_ratio = interp(v_rel_abs,
                                     [0.0, 5.0, 15.0],
                                     [0.0, max_ratio * 0.6, max_ratio])

            # 최종 비율
            final_ratio = min(reduction_ratio * distance_factor, max_ratio)
            TR_base *= (1.0 - final_ratio)

        else:
            active = False

        self.engine_brake_active = active
        return TR_base

    # ---------------------------
    # Live 파라미터
    # ---------------------------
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
