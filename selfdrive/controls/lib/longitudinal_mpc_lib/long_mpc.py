#!/usr/bin/env python3
import os
import numpy as np

from common.realtime import sec_since_boot
from common.numpy_fast import clip, interp
from selfdrive.swaglog import cloudlog
from selfdrive.modeld.constants import index_function
from selfdrive.controls.lib.radar_helpers import _LEAD_ACCEL_TAU
from selfdrive.controls.lib.dynamic_follow import DynamicFollow
from common.travis_checker import gh_actions
from common.params import Params  # ★ JerkLimit 읽기

if __name__ == '__main__':  # generating code
  from pyextra.acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
else:
  from selfdrive.controls.lib.longitudinal_mpc_lib.c_generated_code.acados_ocp_solver_pyx import AcadosOcpSolverCython  # pylint: disable=no-name-in-module, import-error

from casadi import SX, vertcat

LONG_MPC_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.join(LONG_MPC_DIR, "c_generated_code")
JSON_FILE = os.path.join(LONG_MPC_DIR, "acados_ocp_long.json")

SOURCES = ['lead0', 'lead1', 'cruise']

X_DIM = 3
U_DIM = 1
PARAM_DIM = 5
COST_E_DIM = 5
COST_DIM = COST_E_DIM + 1
CONSTR_DIM = 4

X_EGO_OBSTACLE_COST = 3.
X_EGO_COST = 0.
V_EGO_COST = 0.
A_EGO_COST = 0.
J_EGO_COST = 5.0
A_CHANGE_COST = 50. # 200. 전방 차량의 반응 속도
DANGER_ZONE_COST = 100.
CRASH_DISTANCE = .5
LIMIT_COST = 1e6

# ★ 저크 한계 기본/허용 범위
DEFAULT_JERK_LIMIT = 3.00  # m/s^3, UI 권장 2.0~4.0
JERK_LIMIT_MIN = 1.00
JERK_LIMIT_MAX = 5.00

# Fewer timestamps don't hurt performance and lead to
# much better convergence of the MPC with low iterations
N = 12
MAX_T = 10.0
T_IDXS_LST = [index_function(idx, max_val=MAX_T, max_idx=N) for idx in range(N+1)]

T_IDXS = np.array(T_IDXS_LST)
T_DIFFS = np.diff(T_IDXS, prepend=[0.])
MIN_ACCEL = -3.5
T_FOLLOW = 1.45
COMFORT_BRAKE = 2.5   # 2.5, 전방차량이 서있거나, 감속하면 좀 더 일찍 속도롤 줄임
STOP_DISTANCE = 5.5   # 6.0

#def get_stopped_equivalence_factor(v_lead):
#  return (v_lead**2) / (2 * COMFORT_BRAKE)

def get_stopped_equivalence_factor(v_lead, v_ego):
  # KRKeegan 이 오프셋은 리드가 당길 때 추종 거리를 급격히 줄입니다.
  # 어웨이, 가속에 대한 조기 요구가 발생합니다.
  v_diff_offset = 0
  if np.all(v_lead - v_ego > 0):
    v_diff_offset = ((v_lead - v_ego) * 1.)
    v_diff_offset = np.clip(v_diff_offset, 0, STOP_DISTANCE / 2)
    v_diff_offset = np.maximum(v_diff_offset * ((10 - v_ego)/10), 0)
  distance = (v_lead**2) / (2 * COMFORT_BRAKE) + v_diff_offset
  return distance

def get_safe_obstacle_distance(v_ego, t_follow=T_FOLLOW):
  return (v_ego**2) / (2 * COMFORT_BRAKE) + t_follow * v_ego + STOP_DISTANCE

def desired_follow_distance(v_ego, v_lead, t_follow=T_FOLLOW):
  return get_safe_obstacle_distance(v_ego, t_follow) - get_stopped_equivalence_factor(v_lead, v_ego)


def gen_long_model():
  model = AcadosModel()
  model.name = 'long'

  # set up states & controls
  x_ego = SX.sym('x_ego')
  v_ego = SX.sym('v_ego')
  a_ego = SX.sym('a_ego')
  model.x = vertcat(x_ego, v_ego, a_ego)

  # controls (저크)
  j_ego = SX.sym('j_ego')
  model.u = vertcat(j_ego)

  # xdot
  x_ego_dot = SX.sym('x_ego_dot')
  v_ego_dot = SX.sym('v_ego_dot')
  a_ego_dot = SX.sym('a_ego_dot')
  model.xdot = vertcat(x_ego_dot, v_ego_dot, a_ego_dot)

  # live parameters
  desired_TR = SX.sym('desired_TR')
  a_min = SX.sym('a_min')
  a_max = SX.sym('a_max')
  x_obstacle = SX.sym('x_obstacle')
  prev_a = SX.sym('prev_a')
  model.p = vertcat(a_min, a_max, x_obstacle, prev_a, desired_TR)

  # dynamics model
  f_expl = vertcat(v_ego, a_ego, j_ego)
  model.f_impl_expr = model.xdot - f_expl
  model.f_expl_expr = f_expl
  return model


def gen_long_ocp():
  ocp = AcadosOcp()
  ocp.model = gen_long_model()

  Tf = T_IDXS[-1]

  # set dimensions
  ocp.dims.N = N

  # set cost module
  ocp.cost.cost_type = 'NONLINEAR_LS'
  ocp.cost.cost_type_e = 'NONLINEAR_LS'

  QR = np.zeros((COST_DIM, COST_DIM))
  Q = np.zeros((COST_E_DIM, COST_E_DIM))

  ocp.cost.W = QR
  ocp.cost.W_e = Q

  x_ego, v_ego, a_ego = ocp.model.x[0], ocp.model.x[1], ocp.model.x[2]
  j_ego = ocp.model.u[0]

  a_min, a_max = ocp.model.p[0], ocp.model.p[1]
  x_obstacle = ocp.model.p[2]
  prev_a = ocp.model.p[3]
  desired_TR = ocp.model.p[4]

  ocp.cost.yref = np.zeros((COST_DIM, ))
  ocp.cost.yref_e = np.zeros((COST_E_DIM, ))

  desired_dist_comfort = get_safe_obstacle_distance(v_ego, desired_TR)

  # The main cost in normal operation is how close you are to the "desired" distance
  # from an obstacle at every timestep. This obstacle can be a lead car
  # or other object. In e2e mode we can use x_position targets as a cost
  # instead.
  costs = [((x_obstacle - x_ego) - (desired_dist_comfort)) / (v_ego + 10.),
           x_ego,
           v_ego,
           a_ego,
           #20*(a_ego - prev_a),   # a_ego - prev_a,
           a_ego - prev_a,
           j_ego]
  ocp.model.cost_y_expr = vertcat(*costs)
  ocp.model.cost_y_expr_e = vertcat(*costs[:-1])

  # Constraints on speed, acceleration and desired distance to
  # the obstacle, which is treated as a slack constraint so it
  # behaves like an asymmetrical cost.
  constraints = vertcat(v_ego,
                        (a_ego - a_min),
                        (a_max - a_ego),
                        ((x_obstacle - x_ego) - (3/4) * (desired_dist_comfort)) / (v_ego + 10.))
  ocp.model.con_h_expr = constraints
  ocp.model.con_h_expr_e = vertcat(np.zeros(CONSTR_DIM))

  x0 = np.zeros(X_DIM)
  ocp.constraints.x0 = x0
  ocp.parameter_values = np.array([-1.2, 1.2, 0.0, 0.0, T_FOLLOW])

  # We put all constraint cost weights to 0 and only set them at runtime
  cost_weights = np.zeros(CONSTR_DIM)
  ocp.cost.zl = cost_weights
  ocp.cost.Zl = cost_weights
  ocp.cost.Zu = cost_weights
  ocp.cost.zu = cost_weights

  ocp.constraints.lh = np.zeros(CONSTR_DIM)
  ocp.constraints.lh_e = np.zeros(CONSTR_DIM)   # add ..
  ocp.constraints.uh = 1e4*np.ones(CONSTR_DIM)
  ocp.constraints.uh_e = 1e4*np.ones(CONSTR_DIM)  # add ..
  ocp.constraints.idxsh = np.arange(CONSTR_DIM)

  # ★ 저크 하드바운드: -J ≤ j_ego ≤ +J
  ocp.constraints.idxbu = np.array([0], dtype=np.int32)  # u[0] = j_ego
  ocp.constraints.lbu = np.array([-DEFAULT_JERK_LIMIT])
  ocp.constraints.ubu = np.array([ DEFAULT_JERK_LIMIT ])

  # The HPIPM solver can give decent solutions even when it is stopped early
  # Which is critical for our purpose where compute time is strictly bounded
  # We use HPIPM in the SPEED_ABS mode, which ensures fastest runtime. This
  # does not cause issues since the problem is well bounded.
  ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
  ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
  ocp.solver_options.integrator_type = 'ERK'
  ocp.solver_options.nlp_solver_type = 'SQP_RTI'
  # ocp.solver_options.qp_solver_cond_N = 1
  ocp.solver_options.qp_solver_cond_N = N//4

  # More iterations take too much time and less lead to inaccurate convergence in
  # some situations. Ideally we would run just 1 iteration to ensure fixed runtime.
  ocp.solver_options.qp_solver_iter_max = 10
  ocp.solver_options.qp_tol = 1e-3

  # set prediction horizon
  ocp.solver_options.tf = Tf
  ocp.solver_options.shooting_nodes = T_IDXS

  ocp.code_export_directory = EXPORT_DIR
  return ocp


def _read_jerk_limit_from_params() -> float:
  """Params("JerkLimit") ∈ [1.0, 5.0] → float, fallback DEFAULT_JERK_LIMIT"""
  try:
    v = float(Params().get("JerkLimit", encoding="utf8"))
    if not np.isfinite(v):
      v = DEFAULT_JERK_LIMIT
  except Exception:
    v = DEFAULT_JERK_LIMIT
  return float(clip(v, JERK_LIMIT_MIN, JERK_LIMIT_MAX))


class LongitudinalMpc:
  def __init__(self, e2e=False, desired_TR=T_FOLLOW):
    self.dynamic_follow = DynamicFollow()
    self.e2e = e2e
    self.solver = AcadosOcpSolverCython('long', 'SQP_RTI', N)
    self.desired_TR = desired_TR
    self.v_ego = 0.
    self.jerk_limit = _read_jerk_limit_from_params()  # ★ 현재 저크 한계
    self.reset()
    self.source = SOURCES[2]

  def _apply_jerk_bounds(self, jlim: float):
    """모든 단계에 저크 바운드 적용"""
    lo = np.array([-jlim])
    hi = np.array([ jlim])
    for i in range(N):
      self.solver.constraints_set(i, "lbu", lo)
      self.solver.constraints_set(i, "ubu", hi)

  def _apply_jerk_bounds(self, jerk_limit):
    """
    Some builds of the generated OCP have no bounds configured on u (jerk),
    which makes lbu/ubu have dimension 0. In that case, gracefully skip.
    """
    # 1) 초기 체크: 한 번이라도 실패하면 이후로는 시도 안 함
    if hasattr(self, "_u_bounds_checked") and not getattr(self, "_u_bounds_supported", False):
      return

    lo = np.array([-abs(jerk_limit)], dtype=np.float64)
    hi = np.array([ abs(jerk_limit)], dtype=np.float64)

    if not hasattr(self, "_u_bounds_checked"):
      self._u_bounds_checked = True
      try:
        # 차원이 0이면 여기서 예외 발생 → 지원 안 함으로 마킹
        self.solver.constraints_set(0, "lbu", lo)
        self.solver.constraints_set(0, "ubu", hi)
        self._u_bounds_supported = True
      except Exception:
        self._u_bounds_supported = False
        cloudlog.warning("long_mpc: u-bounds not present in generated OCP; skipping jerk bounds.")
        return

    # 2) 지원되는 경우에만 전체 스테이지에 적용
    if self._u_bounds_supported:
      for i in range(N):
        self.solver.constraints_set(i, "lbu", lo)
        self.solver.constraints_set(i, "ubu", hi)


  def _maybe_update_jerk_limit(self):
    """Params 변경 시 런타임 반영"""
    new_lim = _read_jerk_limit_from_params()
    if abs(new_lim - self.jerk_limit) > 1e-3:
      self.jerk_limit = new_lim
      self._apply_jerk_bounds(self.jerk_limit)

  def reset(self):
    self.solver.reset()
    self.v_solution = np.zeros(N+1)
    self.a_solution = np.zeros(N+1)
    self.prev_a = np.array(self.a_solution)
    self.j_solution = np.zeros(N)
    self.yref = np.zeros((N+1, COST_DIM))
    for i in range(N):
      self.solver.cost_set(i, "yref", self.yref[i])
    self.solver.cost_set(N, "yref", self.yref[N][:COST_E_DIM])
    self.x_sol = np.zeros((N+1, X_DIM))
    self.u_sol = np.zeros((N,1))
    self.params = np.zeros((N+1, PARAM_DIM))
    for i in range(N+1):
      self.solver.set(i, 'x', np.zeros(X_DIM))
    self.last_cloudlog_t = 0
    self.status = False
    self.crash_cnt = 0.0
    self.solution_status = 0
    self.x0 = np.zeros(X_DIM)
    # ★ 리셋 후에도 바운드 재적용
    self._apply_jerk_bounds(self.jerk_limit)
    self.set_weights()
    # jerk 런타임 경계 적용(지원되는 빌드에서만 실제 적용)
    if hasattr(self, "jerk_limit"):
      self._apply_jerk_bounds(self.jerk_limit)

  """def set_weights(self, prev_accel_constraint=True):
    if self.e2e:
      self.set_weights_for_xva_policy()
      self.params[:,0] = -10.
      self.params[:,1] = 10.
      self.params[:,2] = 1e5
      self.params[:,4] = T_FOLLOW
    else:
      self.set_weights_for_lead_policy(prev_accel_constraint)"""

  def set_cost_weights(self, cost_weights, constraint_cost_weights, cost_multipliers):
    W = np.asfortranarray(np.diag(cost_weights))
    a_change_tf = cost_weights[4] * cost_multipliers[0]

    for i in range(N):
      # TODO don't hardcode A_CHANGE_COST idx
      # reduce the cost on (a-a_prev) later in the horizon.
      W[4,4] = a_change_tf * np.interp(T_IDXS[i], [0.0, 1.0, 2.0], [1.0, 1.0, 0.0])
      self.solver.cost_set(i, 'W', W)
    # Setting the slice without the copy make the array not contiguous,
    # causing issues with the C interface.
    self.solver.cost_set(N, 'W', np.copy(W[:COST_E_DIM, :COST_E_DIM]))

    # Set L2 slack cost on lower bound constraints
    Zl = np.array(constraint_cost_weights)
    for i in range(N):
      self.solver.cost_set(i, 'Zl', Zl)

  def set_weights(self, prev_accel_constraint=True, v_lead0=0, v_lead1=0):
    cost_multipliers = self.get_cost_multipliers(v_lead0, v_lead1)
    a_change_cost = A_CHANGE_COST if prev_accel_constraint else 0
    cost_weights = [X_EGO_OBSTACLE_COST, X_EGO_COST, V_EGO_COST, A_EGO_COST, a_change_cost * cost_multipliers[0], J_EGO_COST * cost_multipliers[1]]
    constraint_cost_weights = [LIMIT_COST, LIMIT_COST, LIMIT_COST, DANGER_ZONE_COST * cost_multipliers[2]]

    self.set_cost_weights(cost_weights, constraint_cost_weights, cost_multipliers)

  def set_weights_for_lead_policy(self, prev_accel_constraint=True):
    a_change_cost = A_CHANGE_COST if prev_accel_constraint else 0
    W = np.asfortranarray(np.diag([X_EGO_OBSTACLE_COST, X_EGO_COST, V_EGO_COST, A_EGO_COST, a_change_cost, J_EGO_COST]))
    for i in range(N):
      # reduce the cost on (a-a_prev) later in the horizon.
      W[4,4] = a_change_cost * np.interp(T_IDXS[i], [0.0, 1.0, 2.0], [1.0, 1.0, 0.0])
      self.solver.cost_set(i, 'W', W)
    # Setting the slice without the copy make the array not contiguous,
    # causing issues with the C interface.
    self.solver.cost_set(N, 'W', np.copy(W[:COST_E_DIM, :COST_E_DIM]))

    # Set L2 slack cost on lower bound constraints
    Zl = np.array([LIMIT_COST, LIMIT_COST, LIMIT_COST, DANGER_ZONE_COST])
    for i in range(N):
      self.solver.cost_set(i, 'Zl', Zl)

  def set_weights_for_xva_policy(self):
    W = np.asfortranarray(np.diag([0., 10., 1., 10., 0.0, 1.]))    # W = np.asfortranarray(np.diag([0., 0.2, 0.25, 1., 0.0, .1]))
    for i in range(N):
      self.solver.cost_set(i, 'W', W)
    # Setting the slice without the copy make the array not contiguous,
    # causing issues with the C interface.
    self.solver.cost_set(N, 'W', np.copy(W[:COST_E_DIM, :COST_E_DIM]))

    # Set L2 slack cost on lower bound constraints
    Zl = np.array([LIMIT_COST, LIMIT_COST, LIMIT_COST, 0.0])
    for i in range(N):
      self.solver.cost_set(i, 'Zl', Zl)

  def set_cur_state(self, v, a):
    v_prev = self.x0[1]
    self.x0[1] = v
    self.x0[2] = a
    if abs(v_prev - v) > 2.:  # probably only helps if v < v_prev
      for i in range(0, N+1):
        self.solver.set(i, 'x', self.x0)

  @staticmethod
  def extrapolate_lead(x_lead, v_lead, a_lead, a_lead_tau):
    a_lead_traj = a_lead * np.exp(-a_lead_tau * (T_IDXS**2)/2.)
    v_lead_traj = np.clip(v_lead + np.cumsum(T_DIFFS * a_lead_traj), 0.0, 1e8)
    x_lead_traj = x_lead + np.cumsum(T_DIFFS * v_lead_traj)
    lead_xv = np.column_stack((x_lead_traj, v_lead_traj))
    return lead_xv

  def process_lead(self, lead, id):
    v_ego = self.x0[1]
    if lead is not None and lead.status:
      x_lead = lead.dRel
      v_lead = lead.vLead
      a_lead = lead.aLeadK
      a_lead_tau = lead.aLeadTau
      if id == 0:
        self.dynamic_follow.update_lead(v_lead, a_lead, x_lead, lead.status, False)
    else:
      # mpc가 동일한 모드에서 계속 실행할 수 있도록 빠른 선두 자동차를 속입니다.
      x_lead = 50.0
      v_lead = v_ego + 10.0
      a_lead = 0.0
      a_lead_tau = _LEAD_ACCEL_TAU
      if id == 0:
        self.dynamic_follow.update_lead(new_lead=False)

    # 즉각적인 충돌이 예상되는 경우 MPC는 수렴하지 않습니다.
    # 제동이 가능한 클립 리드 거리
    min_x_lead = ((v_ego + v_lead)/2) * (v_ego - v_lead) / (-MIN_ACCEL * 2)
    x_lead = clip(x_lead, min_x_lead, 1e8)
    v_lead = clip(v_lead, 0.0, 1e8)
    a_lead = clip(a_lead, -10., 5.)
    lead_xv = self.extrapolate_lead(x_lead, v_lead, a_lead, a_lead_tau)
    return lead_xv

  def set_accel_limits(self, min_a, max_a):
    self.cruise_min_a = min_a
    self.cruise_max_a = max_a

  def set_desired_TR(self, desired_TR):
    self.desired_TR = desired_TR
    self.set_weights()

  def update(self, carstate, radarstate, model, v_cruise, x, v, a, prev_accel_constraint):
    self.v_ego = carstate.vEgo
    v_ego = self.x0[1]
    a_ego = self.x0[2]
    self.status = radarstate.leadOne.status or radarstate.leadTwo.status

    # ★ 저크 한계 최신화
    self._maybe_update_jerk_limit()

    lead_xv_0 = self.process_lead(radarstate.leadOne, 0)
    lead_xv_1 = self.process_lead(radarstate.leadTwo, 1)

    if not gh_actions:
      self.set_desired_TR(self.dynamic_follow.update(carstate))  # update dynamic follow and get desired TR

    self.set_weights(prev_accel_constraint=prev_accel_constraint, v_lead0=lead_xv_0[0, 1], v_lead1=lead_xv_1[0, 1])

    # set accel limits in params
    self.params[:,0] = interp(float(self.status), [0.0, 1.0], [self.cruise_min_a, MIN_ACCEL])
    self.params[:,1] = self.cruise_max_a

    # 움직이는 리드로부터 안전한 거리를 추정하기 위해 우리는 얼마나 많이 멈추는지 계산합니다.
    # 리드가 최소한으로 필요로 하는 거리. 현재 거리에 추가할 수 있습니다.
    # 그런 다음 이 새로운 거리에서 정지된 자동차/장애물로 처리합니다.
    lead_0_obstacle = lead_xv_0[:,0] + get_stopped_equivalence_factor(lead_xv_0[:,1], self.x_sol[:,1])
    lead_1_obstacle = lead_xv_1[:,0] + get_stopped_equivalence_factor(lead_xv_1[:,1], self.x_sol[:,1])

    # Fake an obstacle for cruise, this ensures smooth acceleration to set speed
    # when the leads are no factor.
    v_lower = v_ego + (T_IDXS * self.cruise_min_a * 1.05)
    v_upper = v_ego + (T_IDXS * self.cruise_max_a * 1.05)
    v_cruise_clipped = np.clip(v_cruise * np.ones(N+1),
                               v_lower,
                               v_upper)
    cruise_obstacle = np.cumsum(T_DIFFS * v_cruise_clipped) + get_safe_obstacle_distance(v_cruise_clipped, self.desired_TR)

    x_obstacles = np.column_stack([lead_0_obstacle, lead_1_obstacle, cruise_obstacle])

    self.source = SOURCES[np.argmin(x_obstacles[N])]
    self.params[:,2] = np.min(x_obstacles, axis=1)
    self.params[:,3] = np.copy(self.prev_a)
    self.params[:,4] = self.desired_TR  # shane

    self.run()
    if (np.any(lead_xv_0[:,0] - self.x_sol[:,0] < CRASH_DISTANCE) and
            radarstate.leadOne.modelProb > 0.9):
      self.crash_cnt += 1
    else:
      self.crash_cnt = 0

  def update_with_xva(self, x, v, a):
    # v, and a are in local frame, but x is wrt the x[0] position
    # In >90degree turns, x goes to 0 (and may even be -ve)
    # So, we use integral(v) + x[0] to obtain the forward-distance
    xforward = ((v[1:] + v[:-1]) / 2) * (T_IDXS[1:] - T_IDXS[:-1])
    x = np.cumsum(np.insert(xforward, 0, x[0]))
    self.yref[:,1] = x
    self.yref[:,2] = v
    self.yref[:,3] = a
    for i in range(N):
      self.solver.cost_set(i, "yref", self.yref[i])
    self.solver.cost_set(N, "yref", self.yref[N][:COST_E_DIM])
    self.params[:,3] = np.copy(self.prev_a)
    # ★ 저크 한계 최신화 (xVA 경로 사용 시도 포함)
    self._maybe_update_jerk_limit()
    self.run()

  def run(self):
    for i in range(N+1):
      self.solver.set(i, 'p', self.params[i])
    self.solver.constraints_set(0, "lbx", self.x0)
    self.solver.constraints_set(0, "ubx", self.x0)
    self.solution_status = self.solver.solve()
    for i in range(N+1):
      self.x_sol[i] = self.solver.get(i, 'x')
    for i in range(N):
      self.u_sol[i] = self.solver.get(i, 'u')

    self.v_solution = self.x_sol[:,1]
    self.a_solution = self.x_sol[:,2]
    self.j_solution = self.u_sol[:,0]

    self.prev_a = np.interp(T_IDXS + 0.05, T_IDXS, self.a_solution)

    t = sec_since_boot()
    if self.solution_status != 0:
      if t > self.last_cloudlog_t + 5.0:
        self.last_cloudlog_t = t
        cloudlog.warning(f"Long mpc reset, solution_status: {self.solution_status}")
      self.reset()

  def get_cost_multipliers(self, v_lead0, v_lead1):
    v_ego = self.x0[1]
    v_ego_bps = [0, 10]
    TFs = [1.0, 1.25, T_FOLLOW, 1.8]
    # 다양한 TF의 비용에 대한 KRKeegan 조정
    # these were calculated using the test_longitudial.py deceleration tests
    a_change_tf = interp(self.desired_TR, TFs, [.1, .8, 1., 1.1])
    j_ego_tf = interp(self.desired_TR, TFs, [.6, .8, 1., 1.1])
    d_zone_tf = interp(self.desired_TR, TFs, [1.6, 1.3, 1., 1.])
    # 느린 가속을 개선하기 위한 KRKeegan 조정
    # do not apply to deceleration
    j_ego_v_ego = 1
    a_change_v_ego = 1
    if (v_lead0 - v_ego >= 0) and (v_lead1 - v_ego >= 0):
      j_ego_v_ego = interp(v_ego, v_ego_bps, [.05, 1.])
      a_change_v_ego = interp(v_ego, v_ego_bps, [.05, 1.])
    # 옵션의 적절한 최소/최대를 선택합니다.
    j_ego = min(j_ego_tf, j_ego_v_ego)
    a_change = min(a_change_tf, a_change_v_ego)
    return a_change, j_ego, d_zone_tf

if __name__ == "__main__":
  ocp = gen_long_ocp()
  AcadosOcpSolver.generate(ocp, json_file=JSON_FILE)
  # AcadosOcpSolver.build(ocp.code_export_directory, with_cython=True)
