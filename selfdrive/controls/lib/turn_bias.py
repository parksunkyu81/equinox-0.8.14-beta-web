# -*- coding: utf-8 -*-
import numpy as np
from common.filter_simple import FirstOrderFilter

def _clamp(v, lo, hi): return float(max(lo, min(hi, v)))

class TurnBias:
  """
  코너 바깥쪽(코너 반대 방향)으로 경로를 동적 오프셋하는 모듈.
  - 입력: v_ego[m/s], curvature[1/m], lane_width[m], lane_conf(0~1), x_path[m]
  - 출력: x_path 길이와 동일한 y 오프셋 배열(미터)
  """
  # ---- 튜닝 파라미터 (이쿼녹스 2020 디젤 권장치) ----
  OUTER_MAX = 0.25          # 최대 바이어스 0.25 m (25cm)
  CLEARANCE_MIN = 0.30      # 차선선/가드레일과 최소 여유거리
  DEADZONE_KAPPA = 5e-4     # 곡률 데드존
  V_MIN = 7.0               # 동작 속도 하한(≈25 km/h)
  TAU = 0.6                 # 출력 저역통과(EMA) 시정수[s] — 램프/복원 부드럽게

  # 강도(속도·곡률 가중): offset ≈ (K_CURV*|κ| + K_V*|κ|*v^2)
  K_CURV = 0.80
  K_V    = 0.006

  # 램프-인/아웃 거리
  RAMP_START = 5.0          # 5 m 이후부터 오프셋 시작
  RAMP_FULL  = 25.0         # 25 m 지점에서 풀 오프셋

  def __init__(self, dt=0.05):
    self.dt = dt
    self._filt = FirstOrderFilter(0.0, max(self.TAU, 0.2)/dt, dt)  # 스칼라 강도 필터

  def compute(self, v, kappa, lane_width, lane_conf, x_path):
    """
    반환: y_offset_profile (len(x_path))
    """
    v = float(max(0.0, v))
    kappa = float(kappa)
    lane_width = float(max(2.5, lane_width or 3.2))
    lane_conf = float(_clamp(lane_conf if lane_conf is not None else 0.5, 0.0, 1.0))

    # 기본 비활성 조건
    if v < self.V_MIN or abs(kappa) < self.DEADZONE_KAPPA or lane_conf < 0.3:
      self._filt.update_alpha(max(self.TAU, 0.2)/self.dt)
      self._filt.update(0.0)
      return np.zeros_like(x_path, dtype=float)

    # 바이어스 원시 강도(스칼라, +값은 magnitude만 의미)
    raw = self.K_CURV*abs(kappa) + self.K_V*abs(kappa)*(v*v)

    # 차선/여유 기반 상한: 차선 중앙에서 바깥쪽 가장자리까지 남은 폭 - 여유
    half = lane_width*0.5 - self.CLEARANCE_MIN
    half = max(0.10, half)  # 최소 10cm는 허용
    raw = min(raw, self.OUTER_MAX, half)

    # 신뢰도에 따른 축소
    raw *= (0.6 + 0.4*lane_conf)  # conf 0.3→0.72배, 1.0→1.0배

    # 부호: 코너 바깥쪽 = -sign(kappa)
    signed = -np.sign(kappa) * raw

    # 저역통과로 급변 억제
    self._filt.update_alpha(max(self.TAU, 0.2)/self.dt)
    self._filt.update(signed)
    bias_now = float(self._filt.x)

    # x축 램프-인/아웃 프로파일
    x = np.asarray(x_path, dtype=float)
    if x.size == 0:
      return np.zeros(0, dtype=float)

    ramp = np.clip((x - self.RAMP_START)/(self.RAMP_FULL - self.RAMP_START), 0.0, 1.0)
    y_off = bias_now * ramp  # 0→1로 매끈하게 증가

    return y_off
