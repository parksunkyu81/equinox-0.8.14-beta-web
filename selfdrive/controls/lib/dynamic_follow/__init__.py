import math
from openpilot.common.realtime import sec_since_boot
from openpilot.common.numpy_fast import interp

DEFAULT_TR = 1.8  # 기본 TR (필요에 맞게)

class DynamicFollow:
    def __init__(self):
        # 차량 데이터/선행차 데이터 (외부에서 주입됨)
        self.car_data = None
        self.lead_data = None

        # 파라미터
        self.sng_speed = 15.0 / 3.6   # SNG 임계 속도 약 15km/h
        self.sng_TR = 1.0             # 정차 시 TR
        self.min_TR = 1.0             # 최소 TR
        self.max_TR = 3.0             # 최대 TR

        # 상태 변수
        self.sng = False
        self.engine_brake_active = False
        self.launch_boost_active = False
        self.launch_boost_end = 0.0

        # 안정화용
        self.lead_stable_counter = 0
        self.filtered_x_lead = 200.0

        # 동적 보정용 필터 (외부 정의)
        self.dmc_v_rel = None
        self.dmc_a_rel = None

    # ------------------------------------------------------
    # 🚨 최종 엔진브레이크 보정 로직
    # ------------------------------------------------------
    def engine_brake_mod(self, TR_base):
        active = False
        v_kph = self.car_data.v_ego * 3.6

        # 🚗 속도 기반 최소 안전거리
        min_safe_dist = interp(v_kph, [0., 20., 60., 100.],
                               [8.0, 12.0, 30.0, 60.0])

        # 📌 앞차 감지 신뢰도 (히스테리시스 적용)
        if self.lead_data.status:
            self.lead_stable_counter = min(self.lead_stable_counter + 1, 5)
        else:
            self.lead_stable_counter = max(self.lead_stable_counter - 1, -5)
        lead_confident = self.lead_stable_counter > -3

        # 📌 거리값 필터링 (EMA 적용)
        if self.lead_data.x_lead is not None:
            alpha = 0.3
            self.filtered_x_lead = (
                alpha * self.lead_data.x_lead + (1 - alpha) * self.filtered_x_lead
            )
        x_lead = self.filtered_x_lead
        v_rel = (
            self.lead_data.v_lead - self.car_data.v_ego
            if self.lead_data.v_lead is not None
            else -1.0
        )

        # 🚨 조건: 앞차 신뢰도 확보 + 내가 더 빠를 때 + 거리 조건 충족
        if self.car_data.v_ego > 0 and lead_confident and v_rel < 0 and min_safe_dist <= x_lead <= 120.0:
            active = True

            # 🚨 엔진브레이크 강도 강화 (최대 100%)
            reduction_ratio = interp(abs(v_rel), [0.0, 5.0, 15.0],
                                     [0.0, 0.5, 1.0])
            # 가까울수록 강하게 (최대 1.5배)
            distance_factor = interp(x_lead, [min_safe_dist, 120.0], [1.5, 1.0])

            final_ratio = min(reduction_ratio * distance_factor, 1.0)
            TR_base *= (1.0 - final_ratio)

        self.engine_brake_active = active
        return TR_base

    # ------------------------------------------------------
    # 메인 TR 계산부
    # ------------------------------------------------------
    def _get_TR(self, x_vel, y_dist):
        v_rel_err = self.lead_data.v_lead - self.car_data.v_ego
        a_rel_err = self.lead_data.a_lead - self.car_data.a_ego
        v_rel_dist_factor = self.dmc_v_rel.update(v_rel_err)
        a_lead_dist_factor = self.dmc_a_rel.update(a_rel_err)

        now_s = sec_since_boot()
        v_rel = v_rel_err
        x_lead = self.lead_data.x_lead if self.lead_data.x_lead is not None else 100.0

        # ---------------- SNG 처리 ----------------
        TR_base = None
        if self.sng:
            if (x_lead > 1.5) or (v_rel > 0.03):
                # 런치 부스트 2.0초간 활성화: TR 30% 감소
                self.launch_boost_active = True
                self.launch_boost_end = now_s + 2.0
                TR_base = 0.7 * max(self.sng_TR, 1.0)
                self.sng = False
            else:
                TR_base = self.sng_TR
        else:
            if (self.car_data.v_ego >= self.sng_speed or v_rel > 0.2):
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
                    # 출발 신호 확실 → 런치 부스트 시작
                    self.launch_boost_active = True
                    self.launch_boost_end = now_s + 2.0

        # ---------------- 런치 부스트 적용 ----------------
        if self.launch_boost_active:
            if now_s <= self.launch_boost_end:
                TR_base *= 0.7  # 30% 더 작게
                v_rel_dist_factor = min(v_rel_dist_factor, 1.0)
                a_lead_dist_factor = min(a_lead_dist_factor, 1.0)
            else:
                self.launch_boost_active = False

        # ---------------- 최종 보정 ----------------
        TR_base *= v_rel_dist_factor
        TR_base *= a_lead_dist_factor
        TR_base = self.engine_brake_mod(TR_base)

        # 안전한 반환값
        TR_out = self._as_float(TR_base, DEFAULT_TR)
        min_floor = float(self.min_TR)
        if self.launch_boost_active and now_s <= self.launch_boost_end:
            min_floor = 0.7 * float(self.min_TR)

        TR_out = max(TR_out, min_floor)
        return TR_out

    # ------------------------------------------------------
    # 안전한 float 변환
    # ------------------------------------------------------
    def _as_float(self, val, default):
        try:
            return float(val)
        except Exception:
            return default
