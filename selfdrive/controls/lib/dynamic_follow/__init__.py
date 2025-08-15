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
DEFAULT_TR = 1.2  # 기본 TR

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

class DynamicFollow:
    def __init__(self):
        self.df_profiles = dfProfiles()
        self.df_manager = dfManager()
        self.dmc_v_rel = DistanceModController(k_i=0.03, k_d=0.06, x_clip=[-1, 0, 0.66], mods=[1.15, 1., 0.95])
        self.dmc_a_rel = DistanceModController(k_i=0.03 * 1.05, k_d=0.06, x_clip=[-1, 0, 0.33], mods=[1.15, 1., 0.98])

        self.pm = messaging.PubMaster(['dynamicFollowData']) if not travis else None

        self.model_scales = {
            'v_ego': [-0.0611, 37.9652],
            'a_lead': [-3.1093, 3.3612],
            'v_lead': [0.0, 35.2767],
            'x_lead': [2.46, 141.44]
        }
        self.predict_rate = 0.25
        self.skip_every = round(0.25 / DT_MDL)
        self.model_input_len = round(45 / DT_MDL)

        self.TR = DEFAULT_TR
        self.v_ego_retention = 2.5
        self.v_rel_retention = 1.75
        self.sng_TR = DEFAULT_TR
        self.sng_speed = 20 / CV.MS_TO_KPH

        self._setup_collector()
        self._setup_changing_variables()

    def _setup_collector(self):
        self.sm_collector = SubMaster(['liveTracks'])
        self.log_auto_df = False
        self.data_collector = DataCollector(file_path='/data/df_data',
                                            keys=['v_ego', 'a_ego', 'a_lead', 'v_lead', 'x_lead',
                                                  'profile', 'time'],
                                            log_data=self.log_auto_df)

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

    def _norm(self, x, name):
        return interp(x, self.model_scales[name], [0, 1])

    def _send_cur_state(self):
        if self.pm is not None:
            dat = messaging.new_message('dynamicFollowData')
            dat.dynamicFollowData.mpcTR = self.TR
            dat.dynamicFollowData.profilePred = self.model_profile
            self.pm.send('dynamicFollowData', dat)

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

    def _get_pred(self):
        cur_time = sec_since_boot()
        if self.lead_data.status and cur_time - self.last_predict_time > self.predict_rate:
            if len(self.auto_df_model_data) == self.model_input_len:
                pred = predict(np.array(self.auto_df_model_data[::self.skip_every], dtype=np.float32).flatten())
                self.last_predict_time = cur_time
                self.model_profile = int(np.argmax(pred))

    @staticmethod
    def _remove_old_entries(lst, cur_time, retention):
        return [sample for sample in lst if cur_time - sample['time'] <= retention]

    def global_profile_mod(self, x_vel, y_dist):
        if self.global_df_mod == 1.:
            return y_dist

        global_df_mod = 1 - self.global_df_mod
        speeds = [0, 10 / CV.MS_TO_KPH, 30 / CV.MS_TO_KPH, 80 / CV.MS_TO_KPH, x_vel[-1]]
        mods = [0, 0.1, 0.3, 0.6, 1]
        adjusted_dist = []

        for v, dist in zip(x_vel, y_dist):
            reduce_ratio = global_df_mod * interp(v, speeds, mods)
            if v < 15 / CV.MS_TO_KPH and reduce_ratio > 0.2:
                reduce_ratio = 0.1
            new_dist = dist - (dist * reduce_ratio)
            min_safe_dist = max(3, v * 0.5)
            adjusted_dist.append(max(new_dist, min_safe_dist))

        return adjusted_dist

    def _get_TR(self):
        if self.df_manager.is_auto:
            df_profile = self.model_profile
        else:
            df_profile = self.user_profile

        if df_profile != self.last_effective_profile:
            self.profile_change_time = sec_since_boot()
        self.last_effective_profile = df_profile

        # 속도별 기본 TR 정의
        if df_profile == self.df_profiles.traffic:
            x_vel = [-30 / CV.MS_TO_KPH, -20 / CV.MS_TO_KPH, -10 / CV.MS_TO_KPH, 0.0,
                     5 / CV.MS_TO_KPH, 10 / CV.MS_TO_KPH, 20 / CV.MS_TO_KPH, 30 / CV.MS_TO_KPH, 40 / CV.MS_TO_KPH]
            y_dist = [1.45, 1.45, 1.45, 1.45, 1.4, 1.35, 1.3, 1.25, 1.2]
        elif df_profile == self.df_profiles.stock:
            return 1.45
        elif df_profile == self.df_profiles.auto:
            x_vel = [0.0, 10 / CV.MS_TO_KPH, 20 / CV.MS_TO_KPH, 40 / CV.MS_TO_KPH, 60 / CV.MS_TO_KPH, 80 / CV.MS_TO_KPH]
            y_dist = [1.2, 1.25, 1.3, 1.35, 1.4, 1.45]
        elif df_profile == self.df_profiles.roadtrip:
            return 1.8
        else:
            raise Exception(f'Unknown profile type: {df_profile}')

        # Global df mod 적용
        y_dist = self.global_profile_mod(x_vel, y_dist)

        # 상대속도, 가속도 보정
        v_rel_dist_factor = self.dmc_v_rel.update(self.lead_data.v_lead - self.car_data.v_ego)
        a_lead_dist_factor = self.dmc_a_rel.update(self.lead_data.a_lead - self.car_data.a_ego)

        # SNG 처리
        if self.car_data.v_ego > self.sng_speed:
            self.sng = False

        if (self.car_data.v_ego >= self.sng_speed or self.df_data.v_egos[0]['v_ego'] >= self.car_data.v_ego) and not self.sng:
            TR = interp(self.car_data.v_ego, x_vel, y_dist)
        else:
            self.sng = True
            x = [self.sng_speed * 0.7, self.sng_speed]
            y = [self.sng_TR, interp(self.sng_speed, x_vel, y_dist)]
            TR = interp(self.car_data.v_ego, x, y)

        TR *= v_rel_dist_factor
        TR *= a_lead_dist_factor

        return float(clip(TR, self.min_TR, 2.7))

    def update_lead(self, v_lead=None, a_lead=None, x_lead=None, status=False, new_lead=False):
        self.lead_data.v_lead = v_lead
        self.lead_data.a_lead = a_lead
        self.lead_data.x_lead = x_lead
        self.lead_data.status = status
        self.lead_data.new_lead = new_lead

    def _update_car(self, CS):
        self.car_data.v_ego = CS.vEgo
        self.car_data.a_ego = CS.aEgo
        self.car_data.left_blinker = CS.leftBlinker
        self.car_data.right_blinker = CS.rightBlinker
        self.car_data.cruise_enabled = CS.cruiseState.enabled

    def _get_live_params(self):
        self.global_df_mod = float(Params().get("globalDfMod", encoding="utf8"))
        self.global_df_mod = clip(self.global_df_mod, 0.85, 2.5)
        self.min_TR = float(Params().get("minTR", encoding="utf8"))
        self.min_TR = clip(self.min_TR, 0.85, 2.7)
