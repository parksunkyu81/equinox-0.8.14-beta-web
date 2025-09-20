import numpy as np
from common.realtime import sec_since_boot, DT_MDL
from common.numpy_fast import interp
from selfdrive.controls.lib.lane_planner import LanePlanner
from selfdrive.ntune import ntune_common_get
from selfdrive.swaglog import cloudlog
from selfdrive.controls.lib.lateral_mpc_lib.lat_mpc import LateralMpc
from selfdrive.controls.lib.drive_helpers import CONTROL_N, MPC_COST_LAT, LAT_MPC_N
from selfdrive.controls.lib.desire_helper import DesireHelper, AUTO_LCA_START_TIME
import cereal.messaging as messaging
from cereal import log
from common.params import Params
from selfdrive.controls.lib.turn_bias import TurnBias  # ★ 코너 바깥쪽 오프셋 모듈

TRAJECTORY_SIZE = 33

# ===== 리센터/가드 파라미터 =====
NEAR_X_RECENTER_M      = 3.0    # 전방 0~3m 구간을 '중앙 고정'에 가깝게 유지
NEAR_Y_MAX_ABS_M       = 0.22   # 근거리 y 허용 최대 절대값
RECENTER_TRIGGER_ABS_M = 0.18   # 근거리 평균 오프셋이 이 값 이상이면 리센터
RECENTER_GAIN          = 0.8    # 과도 오프셋을 얼마나 줄일지(0~1)
LANE_CONF_MIN_FOR_BIAS = 0.55   # 바이어스 적용 최소 차선 신뢰도
LANE_ASYM_MAX          = 0.35   # 좌/우 차선 신뢰도 비대칭이 이보다 크면 바이어스 억제
CURV_ON_THRESH         = 6e-4   # 코너 시작(곡률 절대값) 문턱
CURV_SIGN_STABLE_FRAC  = 0.7    # 코너 구간에서 동일 부호가 차지하는 비율 문턱
CURV_SIGN_SAMPLES      = 12     # 부호 안정성 판단에 사용할 샘플 수(가까운 미래 위주)

class LateralPlanner:
  def __init__(self, CP):
    self.use_lanelines = not Params().get_bool('EndToEndToggle')
    self.LP = LanePlanner()
    self.DH = DesireHelper()

    # ★ 코너 불안감 완화용 바이어스
    self.turn_bias = TurnBias(dt=DT_MDL)

    # Vehicle model parameters used to calculate lateral movement of car
    self.factor1 = CP.wheelbase - CP.centerToFront
    self.factor2 = (CP.centerToFront * CP.mass) / (CP.wheelbase * CP.tireStiffnessRear)
    self.last_cloudlog_t = 0
    self.solution_invalid_cnt = 0

    self.path_xyz = np.zeros((TRAJECTORY_SIZE, 3))
    self.path_xyz_stds = np.ones((TRAJECTORY_SIZE, 3))
    self.plan_yaw = np.zeros((TRAJECTORY_SIZE,))
    self.t_idxs = np.arange(TRAJECTORY_SIZE)
    self.y_pts = np.zeros(TRAJECTORY_SIZE)

    self.lat_mpc = LateralMpc()
    self.reset_mpc(np.zeros(4))

  # ===== 내부 유틸 =====
  def _sign_stability(self, curv_arr: np.ndarray) -> float:
    """가까운 미래 곡률의 부호 안정성을 0~1로 산출"""
    if curv_arr.size == 0:
      return 0.0
    k = curv_arr[:CURV_SIGN_SAMPLES]
    k = k[np.isfinite(k)]
    if k.size == 0:
      return 0.0
    # 매우 작은 곡률은 0으로 취급(부호 영향 배제)
    k[np.abs(k) < CURV_ON_THRESH] = 0.0
    # 기준 부호: 0을 제외한 첫 부호
    base = 0.0
    for v in k:
      if v > 0: base = 1.0; break
      if v < 0: base = -1.0; break
    if base == 0.0:
      return 0.0
    same = np.sum(np.sign(k) == base)
    total = np.sum(np.sign(k) != 0)  # 0(직선)은 제외
    return 0.0 if total == 0 else float(same) / float(total)

  def _apply_turn_bias_with_guards(self, v_ego, measured_curvature, d_path_xyz):
    """
    TurnBias를 적용하되, 아래 조건에서 강하게 제한/차단:
      - 차선 신뢰도 낮음 또는 좌/우 비대칭 큼
      - 코너 부호 안정성 낮음(앞 구간에서 좌/우가 뒤섞임)
      - 레인체인지 중
    또, 근거리(0~NEAR_X_RECENTER_M)는 중앙에 가깝게 유지해 '옆에서 시작' 느낌 방지.
    """
    # 레인체인지 중에는 바이어스 금지
    if self.DH.desire in (log.LateralPlan.Desire.laneChangeLeft, log.LateralPlan.Desire.laneChangeRight):
      return  # no-op

    # 곡률 입력: 모델 계획 곡률 첫 샘플(없으면 측정 곡률 사용)
    if hasattr(self, 'plan_curv') and self.plan_curv.size > 0 and np.isfinite(self.plan_curv[0]):
      curvature_desired = float(self.plan_curv[0])
    else:
      curvature_desired = float(measured_curvature)

    # 차선 신뢰도 및 비대칭
    l_conf = float(np.clip(float(self.LP.lll_prob), 0.0, 1.0))
    r_conf = float(np.clip(float(self.LP.rll_prob), 0.0, 1.0))
    lane_conf = max(l_conf, r_conf)
    asym = abs(l_conf - r_conf)

    # 부호 안정성 평가(가까운 미래 N포인트)
    sign_stable = self._sign_stability(getattr(self, 'plan_curv', np.array([])))

    # 바이어스 스케일 결정
    bias_scale = 1.0
    if lane_conf < LANE_CONF_MIN_FOR_BIAS:
      bias_scale *= 0.0          # 신뢰도 낮으면 아예 금지
    if asym > LANE_ASYM_MAX:
      bias_scale *= max(0.0, 1.0 - 1.8 * (asym - LANE_ASYM_MAX))  # 비대칭 커질수록 급감
    if sign_stable < CURV_SIGN_STABLE_FRAC:
      bias_scale *= 0.0          # 방향이 불안정하면 금지
    if abs(curvature_desired) < CURV_ON_THRESH:
      bias_scale *= 0.0          # 직선/미세 곡률에서는 금지

    if bias_scale <= 0.0:
      return

    # 차선 폭(기본 3.2m), x축은 전방거리(모델 x)
    lane_width = float(self.LP.lane_width) if np.isfinite(self.LP.lane_width) else 3.2
    x_path = d_path_xyz[:, 0]

    try:
      y_bias = self.turn_bias.compute(v_ego, curvature_desired, lane_width, lane_conf, x_path)
      if y_bias.shape[0] == d_path_xyz.shape[0]:
        # 근거리 구간은 바이어스 약화(중앙 고정감)
        near_mask = x_path < NEAR_X_RECENTER_M
        far_mask = ~near_mask
        y_out = d_path_xyz[:, 1].copy()
        y_out[near_mask] += (y_bias[near_mask] * 0.25 * bias_scale)  # 근거리 25%만
        y_out[far_mask]  += (y_bias[far_mask]  * 1.00 * bias_scale)  # 원거리 100%
        d_path_xyz[:, 1] = y_out
    except Exception as e:
      cloudlog.exception(f"TurnBias guarded apply failed: {e}")

  def _recentering_guard(self, d_path_xyz):
    """
    전방 0~NEAR_X_RECENTER_M 구간의 평균 y가 과도하면,
    전체 경로에서 DC 성분을 일부 제거해 중앙으로 복귀.
    """
    x = d_path_xyz[:, 0]
    y = d_path_xyz[:, 1]
    near_idx = np.where(x <= NEAR_X_RECENTER_M)[0]
    if near_idx.size == 0:
      return
    y_near = y[near_idx]
    if not np.all(np.isfinite(y_near)):
      return

    y_mean = float(np.mean(y_near))
    # 근거리 허용 범위를 초과하면 리센터
    if abs(y_mean) > RECENTER_TRIGGER_ABS_M:
      shift = np.clip(y_mean * RECENTER_GAIN, -0.5, 0.5)
      d_path_xyz[:, 1] = y - shift

    # 근거리 절대 한계 클램프
    y = d_path_xyz[:, 1]
    y[near_idx] = np.clip(y[near_idx], -NEAR_Y_MAX_ABS_M, NEAR_Y_MAX_ABS_M)
    d_path_xyz[:, 1] = y

  def reset_mpc(self, x0=np.zeros(4)):
    self.x0 = x0
    self.lat_mpc.reset(x0=self.x0)

  def update(self, sm):
    v_ego = sm['carState'].vEgo
    measured_curvature = sm['controlsState'].curvature

    # Parse model predictions
    md = sm['modelV2']
    self.LP.parse_model(md)
    if len(md.position.x) == TRAJECTORY_SIZE and len(md.orientation.x) == TRAJECTORY_SIZE:
      self.path_xyz = np.column_stack([md.position.x, md.position.y, md.position.z])
      self.speed_forward = np.linalg.norm(np.column_stack([md.velocity.x, md.velocity.y, md.velocity.z]), axis=1)
      self.t_idxs = np.array(md.position.t)
      self.plan_yaw = np.array(md.orientation.z)
      self.plan_yaw_rate = np.array(md.orientationRate.z)
      # 계획 곡률/곡률변화율
      self.plan_curv = self.plan_yaw_rate / np.maximum(self.speed_forward, np.ones_like(self.speed_forward))
      self.plan_curv_rate = np.gradient(self.plan_curv, self.t_idxs)
    if len(md.position.xStd) == TRAJECTORY_SIZE:
      self.path_xyz_stds = np.column_stack([md.position.xStd, md.position.yStd, md.position.zStd])

    # Lane change logic
    lane_change_prob = self.LP.l_lane_change_prob + self.LP.r_lane_change_prob
    self.DH.update(sm['carState'], sm['controlsState'].active, lane_change_prob)

    # Turn off lanes during lane change
    if self.DH.desire == log.LateralPlan.Desire.laneChangeRight or self.DH.desire == log.LateralPlan.Desire.laneChangeLeft:
      self.LP.lll_prob *= self.DH.lane_change_ll_prob
      self.LP.rll_prob *= self.DH.lane_change_ll_prob

    # Calculate final driving path and set MPC costs
    if self.use_lanelines:
      d_path_xyz = self.LP.get_d_path(v_ego, self.t_idxs, self.path_xyz)
      d_path_xyz[:, 1] += ntune_common_get('pathOffset')
      self.lat_mpc.set_weights(MPC_COST_LAT.PATH, MPC_COST_LAT.HEADING, MPC_COST_LAT.STEER_RATE)
    else:
      d_path_xyz = self.path_xyz.copy()
      d_path_xyz[:, 1] += ntune_common_get('pathOffset')
      # Heading cost is useful at low speed, otherwise end of plan can be off-heading
      heading_cost = interp(v_ego, [5.0, 10.0], [MPC_COST_LAT.HEADING, 0.15])
      self.lat_mpc.set_weights(MPC_COST_LAT.PATH, heading_cost, MPC_COST_LAT.STEER_RATE)

    # >>> TurnBias 적용(가드 포함)
    self._apply_turn_bias_with_guards(v_ego, measured_curvature, d_path_xyz)
    # <<<

    # >>> 리센터링 가드(근거리 중앙 유지 + 과도 오프셋 교정)
    self._recentering_guard(d_path_xyz)
    # <<<

    # MPC 입력용 포인트 생성
    # 거리축: 원 코드대로 경로 벡터의 L2 노름을 사용
    path_s = np.linalg.norm(d_path_xyz, axis=1)
    model_s = np.linalg.norm(self.path_xyz, axis=1)

    y_pts = np.interp(v_ego * self.t_idxs[:LAT_MPC_N + 1], path_s, d_path_xyz[:, 1])
    heading_pts = np.interp(v_ego * self.t_idxs[:LAT_MPC_N + 1], model_s, self.plan_yaw)
    curv_rate_pts = np.interp(v_ego * self.t_idxs[:LAT_MPC_N + 1], model_s, self.plan_curv_rate)
    self.y_pts = y_pts

    assert len(y_pts) == LAT_MPC_N + 1
    assert len(heading_pts) == LAT_MPC_N + 1
    assert len(curv_rate_pts) == LAT_MPC_N + 1

    lateral_factor = max(0, self.factor1 - (self.factor2 * v_ego**2))
    p = np.array([v_ego, lateral_factor])
    self.lat_mpc.run(self.x0,
                     p,
                     y_pts,
                     heading_pts,
                     np.zeros_like(curv_rate_pts))

    # init state for next
    # mpc.u_sol is the desired curvature rate given x0 curv state.
    # with x0[3] = measured_curvature, this would be the actual desired rate.
    # instead, interpolate x_sol so that x0[3] is the desired curvature for lat_control.
    self.x0[3] = interp(DT_MDL, self.t_idxs[:LAT_MPC_N + 1], self.lat_mpc.x_sol[:, 3])

    #  Check for infeasible MPC solution
    mpc_nans = np.isnan(self.lat_mpc.x_sol[:, 3]).any()
    t = sec_since_boot()
    if mpc_nans or self.lat_mpc.solution_status != 0:
      self.reset_mpc()
      self.x0[3] = measured_curvature
      if t > self.last_cloudlog_t + 5.0:
        self.last_cloudlog_t = t
        cloudlog.warning("Lateral mpc - nan: True")

    if self.lat_mpc.cost > 20000. or mpc_nans:
      self.solution_invalid_cnt += 1
    else:
      self.solution_invalid_cnt = 0

  def publish(self, sm, pm):
    plan_solution_valid = self.solution_invalid_cnt < 2
    plan_send = messaging.new_message('lateralPlan')
    plan_send.valid = sm.all_checks(service_list=['carState', 'controlsState', 'modelV2'])

    lateralPlan = plan_send.lateralPlan
    lateralPlan.modelMonoTime = sm.logMonoTime['modelV2']
    lateralPlan.laneWidth = float(self.LP.lane_width)
    lateralPlan.dPathPoints = self.y_pts.tolist()
    lateralPlan.psis = self.lat_mpc.x_sol[0:CONTROL_N, 2].tolist()
    lateralPlan.curvatures = self.lat_mpc.x_sol[0:CONTROL_N, 3].tolist()
    lateralPlan.curvatureRates = [float(x) for x in self.lat_mpc.u_sol[0:CONTROL_N - 1]] + [0.0]
    lateralPlan.lProb = float(self.LP.lll_prob)
    lateralPlan.rProb = float(self.LP.rll_prob)
    lateralPlan.dProb = float(self.LP.d_prob)

    lateralPlan.mpcSolutionValid = bool(plan_solution_valid)
    lateralPlan.solverExecutionTime = self.lat_mpc.solve_time

    lateralPlan.desire = self.DH.desire
    lateralPlan.useLaneLines = self.use_lanelines
    lateralPlan.laneChangeState = self.DH.lane_change_state
    lateralPlan.laneChangeDirection = self.DH.lane_change_direction

    lateralPlan.autoLaneChangeEnabled = self.DH.auto_lane_change_enabled
    lateralPlan.autoLaneChangeTimer = int(AUTO_LCA_START_TIME) - int(self.DH.auto_lane_change_timer)

    lateralPlan.totalCameraOffset = float(self.LP.total_camera_offset)

    pm.send('lateralPlan', plan_send)
