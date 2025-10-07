#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import signal
import json
import numpy as np
from collections import deque, defaultdict

import cereal.messaging as messaging
from cereal import log
from common.params import Params
from common.realtime import Priority, config_realtime_process, DT_MDL
from common.filter_simple import FirstOrderFilter
from selfdrive.swaglog import cloudlog
from selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY

# ============================================================
#                 CONFIG (현장 튜닝 기본값)
# ============================================================

# 히스토리/포인트
HISTORY_SEC = 5.0                        # 히스토리 길이 (sec)
POINTS_PER_BUCKET = 1500                 # 버킷당 최대 포인트
MIN_POINTS_TOTAL = 2000                  # 유효화 최소 총 포인트
MIN_POINTS_TOTAL_QLOG = 500              # qlog 시 최소 총 포인트
FIT_POINTS_TOTAL = 1600                  # 1회 적합에 사용할 포인트 수
FIT_POINTS_TOTAL_QLOG = 500

# 수집 게이트 (도심 포함)
MIN_VEL = 9.0                            # m/s (≈ 32 km/h)
STEER_MIN_THRESHOLD = 0.02               # |steer| 하한
LAT_ACC_MIN = 0.30                       # m/s^2
LAT_ACC_MAX = 3.00                       # m/s^2
LAT_ACC_THRESHOLD = 1.0                  # 추가 컷(기 구현 호환)

# 게이트 비율 완화 (2초 창에서의 비율 판정)
ACTIVE_MIN_RATIO   = 0.70                # 최근 창 활성 비율 최소
OVERRIDE_MAX_RATIO = 0.20                # 운전자 개입 비율 최대

# 추정/필터
FRICTION_FACTOR = 1.5                    # 분산 → 마찰 추정 계수
FACTOR_SANITY = 0.30                     # latAccelFactor 허용 편차(±30%)
FRICTION_SANITY = 0.50                   # friction 허용 편차(±50%)
MIN_FILTER_DECAY = 50.0                  # EMA alpha 상한 (느리게 시작)
MAX_FILTER_DECAY = 400.0                 # EMA alpha 최댓값 (느림/안정)
MAX_RESETS = 5.0
MAX_INVALID_THRESHOLD = 10
MIN_ENGAGE_BUFFER = 2.0                  # sec (게이트 검사 창 길이)

# 버킷 경계/최소 포인트 (테일은 느슨, 중앙 촘촘)
STEER_BUCKET_BOUNDS = [(-0.5, -0.3), (-0.3, -0.2), (-0.2, -0.1), (-0.1,  0.0),
                       ( 0.0,  0.1), ( 0.1,  0.2), ( 0.2,  0.3), ( 0.3,  0.5)]
MIN_BUCKET_POINTS = np.array([60, 180, 300, 300, 300, 300, 180, 60], dtype=int)

# 파라미터 캐시 버전 (변경 시 이전 캐시 무효화)
VERSION = 2

TORQUED_LOG_PATH = "/data/openpilot/torqued.log"

def _append_zero_event_log(diag: dict):
    """
    ZERO-transition 등 진단 정보를 파일에 JSONL로 기록.
    파일/디렉터리가 없으면 생성하고, 한 줄(UTF-8, \n) 단위로 append.
    """
    try:
        # 디렉터리 보장
        d = os.path.dirname(TORQUED_LOG_PATH)
        if d and not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)

        # 타임스탬프 보강 (없으면 넣기)
        if "ts" not in diag:
            diag["ts"] = int(time.time())

        line = json.dumps(diag, ensure_ascii=False)
        with open(TORQUED_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:
        # 파일 기록 실패는 주행에 영향 없도록 무시하되 로그만 남김
        cloudlog.warning(f"torqued: failed to append zero-event log: {e}")

# ============================================================
#                         유틸
# ============================================================

def slope2rot(slope: float) -> np.ndarray:
  # lat_acc = slope * steer + offset
  sin = np.sqrt(slope**2 / (slope**2 + 1))
  cos = np.sqrt(1 / (slope**2 + 1))
  return np.array([[cos, -sin],
                   [sin,  cos]])

# ============================================================
#                     데이터 구조
# ============================================================

class NPQueue:
  """간단한 고정 길이 큐 (numpy 배열 기반)"""
  def __init__(self, maxlen: int, rowsize: int):
    self.maxlen = maxlen
    self.arr = np.empty((0, rowsize))

  def __len__(self):
    return len(self.arr)

  def append(self, pt):
    if len(self.arr) < self.maxlen:
      self.arr = np.append(self.arr, [pt], axis=0)
    else:
      self.arr[:-1] = self.arr[1:]
      self.arr[-1] = pt


class PointBuckets:
  """버킷 경계에 따라 (x, y) 표본을 버킷별로 누적/관리"""
  def __init__(self, x_bounds, min_points, min_points_total):
    self.x_bounds = x_bounds
    self.min_points_total = int(min_points_total)
    # bounds: (min, max) → NPQueue
    self.buckets = {bounds: NPQueue(maxlen=POINTS_PER_BUCKET, rowsize=3) for bounds in x_bounds}
    # 각 버킷별 최소 포인트
    self.buckets_min_points = {bounds: int(min_point) for bounds, min_point in zip(x_bounds, min_points)}

  def bucket_lengths(self):
    return [len(v) for v in self.buckets.values()]

  def __len__(self):
    return sum(self.bucket_lengths())

  def is_valid(self):
    # 각 버킷의 최소 포인트 + 전체 합 하한
    ok_each = all(len(v) >= self.buckets_min_points[bounds] for bounds, v in self.buckets.items())
    return ok_each and (self.__len__() >= self.min_points_total)

  def add_point(self, x, y):
    for bound_min, bound_max in self.x_bounds:
      if (x >= bound_min) and (x < bound_max):
        self.buckets[(bound_min, bound_max)].append((x, y, time.time()))
        break

# ============================================================
#                     토크 추정/퍼블리시
# ============================================================

class TorqueEstimator:
  def __init__(self, CP, decimated=False):
    self.CP = CP
    self.decimated = decimated

    # 히스토리 버퍼 (최근 창, 실수치 보간에 사용)
    self.hist_len = int(MIN_ENGAGE_BUFFER / DT_MDL) if MIN_ENGAGE_BUFFER > 0 else 0
    self.lag = 0.0

    # raw series
    self.raw_points = defaultdict(lambda: deque(maxlen=self.hist_len))
    # 버킷(필터링된 표본)
    self.filtered_points = PointBuckets(
      x_bounds=STEER_BUCKET_BOUNDS,
      min_points=(MIN_BUCKET_POINTS if isinstance(MIN_BUCKET_POINTS, np.ndarray) else np.array(MIN_BUCKET_POINTS)),
      min_points_total=(MIN_POINTS_TOTAL_QLOG if decimated else MIN_POINTS_TOTAL)
    )

    # 필터/경계
    self.min_lataccel_factor = (1.0 - FACTOR_SANITY)
    self.max_lataccel_factor = (1.0 + FACTOR_SANITY)
    self.min_friction = 0.0
    self.max_friction = (1.0 + FRICTION_SANITY)

    # EMA 필터
    self.decay = MIN_FILTER_DECAY
    self.filtered_params = {
      "latAccelFactor": FirstOrderFilter(1.0,    self.decay, DT_MDL),
      "latAccelOffset": FirstOrderFilter(0.0,    self.decay, DT_MDL),
      "friction":       FirstOrderFilter(0.05,   self.decay, DT_MDL),
    }

    # 상태/카운터
    self.resets = 0.0
    self.invalid_values_tracker = 0.0

    # === 소프트 리셋 설정/진단 ===
    self.soft_reset_enabled = True
    self.last_reset_ts = 0.0
    self.last_reset_reason = ""
    self.prev_total_points = 0
    self.last_zero_event_ts = 0.0

    # 게이트/사니티 카운트
    self.debug_counts = dict(
      active_ratio_fail=0,
      override_ratio_fail=0,
      speed_fail=0,
      steer_fail=0,
      latacc_fail=0,
      sanity_fail=0,
      gate_drop=0,
    )
    self.last_drop_reason = ""
    self._stats_pub_t0 = time.monotonic()

  # -------------------- 내부 유틸 --------------------

  def _hard_reset(self, reason="hard_reset"):
    self.resets += 1.0
    self.invalid_values_tracker = 0.0
    self.decay = MIN_FILTER_DECAY
    self.raw_points = defaultdict(lambda: deque(maxlen=self.hist_len))
    self.filtered_points = PointBuckets(
      x_bounds=STEER_BUCKET_BOUNDS,
      min_points=(MIN_BUCKET_POINTS if isinstance(MIN_BUCKET_POINTS, np.ndarray) else np.array(MIN_BUCKET_POINTS)),
      min_points_total=(MIN_POINTS_TOTAL_QLOG if self.decimated else MIN_POINTS_TOTAL)
    )
    self.last_reset_ts = time.monotonic()
    self.last_reset_reason = reason
    cloudlog.error(f"torqued: HARD reset ({reason}) resets={self.resets:.0f} invalid={self.invalid_values_tracker:.1f} decay={self.decay:.1f}")

  def _soft_reset(self, reason="soft_reset"):
    # raw만 초기화, filtered_points/EMA는 유지
    self.invalid_values_tracker = 0.0
    self.raw_points = defaultdict(lambda: deque(maxlen=self.hist_len))
    self.last_reset_ts = time.monotonic()
    self.last_reset_reason = reason
    cloudlog.error(f"torqued: SOFT reset ({reason}) resets={self.resets:.0f} invalid={self.invalid_values_tracker:.1f} decay={self.decay:.1f}")

  def reset(self, reason="unspecified"):
    if self.soft_reset_enabled:
      # 너무 자주면 하드로 승격
      recently = (time.monotonic() - self.last_reset_ts) < 15.0
      if recently:
        self._hard_reset(reason=reason + ":promoted_to_hard")
      else:
        self._soft_reset(reason=reason)
    else:
      self._hard_reset(reason=reason)

  # -------------------- 추정/필터 --------------------

  def _fit_tls(self, xs, ys):
    # 간단한 TLS(중앙 85% 트리밍) → slope/offset 추정
    if len(xs) < 10:
      return np.nan, np.nan
    x = np.asarray(xs); y = np.asarray(ys)

    # 중심 85% 트리밍
    qlo, qhi = np.quantile(x, [0.075, 0.925])
    mask = (x >= qlo) & (x <= qhi)
    x = x[mask]; y = y[mask]
    if len(x) < 10:
      return np.nan, np.nan

    # 최소자승 (x, y) → slope / offset
    A = np.vstack([x, np.ones_like(x)]).T
    try:
      slope, offset = np.linalg.lstsq(A, y, rcond=None)[0]
    except np.linalg.LinAlgError:
      slope, offset = np.nan, np.nan
    return slope, offset

  def estimate_params(self):
    # 버킷에서 일정량 샘플 추출 → (steer, lat_acc)
    xs, ys = [], []
    per_bucket_take = max(1, int((FIT_POINTS_TOTAL if not self.decimated else FIT_POINTS_TOTAL_QLOG) / max(1, len(self.filtered_points.buckets))))
    for q in self.filtered_points.buckets.values():
      take = min(per_bucket_take, len(q.arr))
      if take > 0:
        xs.append(q.arr[-take:, 0])
        ys.append(q.arr[-take:, 1])
    if not xs:
      return np.nan, np.nan, np.nan
    xs = np.concatenate(xs); ys = np.concatenate(ys)

    slope, offset = self._fit_tls(xs, ys)
    if np.isnan(slope) or np.isnan(offset):
      return np.nan, np.nan, np.nan

    # 마찰 계수(프릭션) 간단 추정: 분산 기반 상수 계수
    # (실차에서는 차종별 회귀식/베이지안 업데이트로 개선 가능)
    resid = ys - (slope * xs + offset)
    var = float(np.var(resid)) if len(resid) > 1 else 0.0
    friction_coeff = float(min(self.max_friction, max(self.min_friction, FRICTION_FACTOR * np.sqrt(max(0.0, var)))))

    return slope, offset, friction_coeff

  def update_params(self, params):
    # EMA 이력 증가 (점점 느리게)
    self.decay = min(self.decay + DT_MDL, MAX_FILTER_DECAY)
    for k, v in params.items():
      self.filtered_params[k].update(v)
      self.filtered_params[k].update_alpha(self.decay)

  def is_sane(self, latAccelFactor, latAccelOffset, friction):
    if any([val is None or np.isnan(val) for val in [latAccelFactor, latAccelOffset, friction]]):
      return False
    return (self.max_friction >= friction >= self.min_friction) and \
           (self.max_lataccel_factor >= latAccelFactor >= self.min_lataccel_factor)

  # -------------------- 수집/게이트 --------------------

  def handle_log(self, t, which, msg):
    if which == "carControl":
      self.raw_points["carControl_t"].append(t + self.lag)
      # openpilot의 오른쪽이 +가 되는 컨벤션과 호환되도록 부호 확인 (필요시 - 부호)
      self.raw_points["steer_torque"].append(-msg.actuatorsOutput.steer)
      self.raw_points["active"].append(msg.latActive)

    elif which == "carState":
      self.raw_points["carState_t"].append(t + self.lag)
      self.raw_points["vego"].append(msg.vEgo)
      self.raw_points["steer_override"].append(msg.steeringPressed)

    elif which == "liveLocationKalman":
      if len(self.raw_points['steer_torque']) == self.hist_len and self.hist_len > 0:
        # 최근 창에서 보간/가드
        yaw_rate = msg.angularVelocityCalibrated.value[2]
        roll = msg.orientationNED.value[0]

        # 최근 2초 창 비율 판정
        t_axis = np.arange(t - MIN_ENGAGE_BUFFER, t, DT_MDL)
        active = np.interp(t_axis, list(self.raw_points['carControl_t']), list(self.raw_points['active'])).astype(bool)
        steer_override = np.interp(t_axis, list(self.raw_points['carState_t']), list(self.raw_points['steer_override'])).astype(bool)

        vego = float(np.interp(t, list(self.raw_points['carState_t']), list(self.raw_points['vego'])))
        steer = float(np.interp(t, list(self.raw_points['carControl_t']), list(self.raw_points['steer_torque'])))
        lateral_acc = float((vego * yaw_rate) - (np.sin(roll) * ACCELERATION_DUE_TO_GRAVITY))

        active_ratio   = float(np.mean(active))
        override_ratio = float(np.mean(steer_override))

        reason = None
        if active_ratio < ACTIVE_MIN_RATIO:
          reason = 'active_ratio_fail'
        elif override_ratio > OVERRIDE_MAX_RATIO:
          reason = 'override_ratio_fail'
        elif not (vego > MIN_VEL):
          reason = 'speed_fail'
        elif not (abs(steer) > STEER_MIN_THRESHOLD):
          reason = 'steer_fail'
        else:
          la = abs(lateral_acc)
          if not (LAT_ACC_MIN <= la <= LAT_ACC_MAX):
            reason = 'latacc_fail'

        if reason is None:
          self.filtered_points.add_point(steer, lateral_acc)
        else:
          self.debug_counts[reason] += 1
          self.debug_counts["gate_drop"] += 1
          self.last_drop_reason = reason
          # 과다 스팸 방지: 200회마다 1회
          if (self.debug_counts[reason] % 200) == 0:
            cloudlog.info(f"torqued gate drop: {reason} v={vego:.2f} |steer|={abs(steer):.3f} |ay|={(la if 'la' in locals() else 0):.3f}")

        # HUD/툴용 간단 통계 주기 저장
        now = time.monotonic()
        if (now - self._stats_pub_t0) >= 2.0:
          try:
            stats = dict(
              drop=self.debug_counts,
              last=self.last_drop_reason,
              pts=int(len(self.filtered_points)),
              decay=float(self.decay),
              resets=float(self.resets),
            )
            Params().put("TorqueDebugStats", json.dumps(stats))
          except Exception:
            pass
          self._stats_pub_t0 = now

  # -------------------- 메시지 생성/퍼블리시 --------------------

  def get_msg(self, valid=True, with_points=False):
    msg = messaging.new_message('liveTorqueParameters')
    msg.valid = valid
    ltp = msg.liveTorqueParameters
    ltp.version = VERSION

    # 유효하면 추정 → 필터 → 반영
    if self.filtered_points.is_valid():
      latAccelFactor, latAccelOffset, friction_coeff = self.estimate_params()
      ltp.latAccelFactorRaw = float(latAccelFactor)
      ltp.latAccelOffsetRaw = float(latAccelOffset)
      ltp.frictionCoefficientRaw = float(friction_coeff)

      if self.is_sane(latAccelFactor, latAccelOffset, friction_coeff):
        self.update_params({
          "latAccelFactor": float(latAccelFactor),
          "latAccelOffset": float(latAccelOffset),
          "friction":       float(friction_coeff),
        })
        ltp.latAccelFactorFiltered = float(self.filtered_params["latAccelFactor"].x)
        ltp.latAccelOffsetFiltered = float(self.filtered_params["latAccelOffset"].x)
        ltp.frictionCoefficientFiltered = float(self.filtered_params["friction"].x)
        ltp.liveValid = True
        self.invalid_values_tracker = max(0.0, self.invalid_values_tracker - 0.25)  # 천천히 복구
      else:
        cloudlog.exception("Live torque parameters outside acceptable bounds.")
        ltp.liveValid = False
        self.invalid_values_tracker += 1.0
        self.debug_counts["sanity_fail"] += 1
        if self.invalid_values_tracker > MAX_INVALID_THRESHOLD:
          self.reset(reason="sanity_invalid_exceeded")
    else:
      # 아직 유효화 전: 시드/초기값만 유지
      ltp.liveValid = False

    # 공통 필드
    # 버킷 포인트/경계 퍼블리시 (컨트롤/HUD에서 활용)
    try:
      ltp.bucketPoints = [int(x) for x in self.filtered_points.bucket_lengths()]
      ltp.bucketBounds = [(float(a), float(b)) for (a, b) in STEER_BUCKET_BOUNDS]
    except Exception:
      pass

    # 합계/감쇠/리셋 카운트
    ltp.totalBucketPoints = len(self.filtered_points)
    ltp.decay = self.decay
    ltp.maxResets = self.resets

    # ===== “오르다 0” 전이 진단 =====
    try:
      cur_total = int(ltp.totalBucketPoints)
      prev_total = int(self.prev_total_points)
      if prev_total > 50 and cur_total == 0:
        self.last_zero_event_ts = time.time()
        bucket_lens = []
        try:
          bucket_lens = [int(x) for x in self.filtered_points.bucket_lengths()]
        except Exception:
          pass

        diag = {
          "ts": int(self.last_zero_event_ts),
          "event": "bucket_total_zero_transition",
          "prev_total": prev_total,
          "cur_total": cur_total,
          "resets": float(self.resets),
          "last_reset_reason": self.last_reset_reason,
          "invalid_values_tracker": float(self.invalid_values_tracker),
          "decay": float(self.decay),
          "gate_drop_count": int(self.debug_counts.get("gate_drop", 0)),
          "sanity_fail_count": int(self.debug_counts.get("sanity_fail", 0)),
          "bucket_lengths": bucket_lens,
          "min_bucket_points": [int(x) for x in (MIN_BUCKET_POINTS.tolist() if hasattr(MIN_BUCKET_POINTS, "tolist") else list(MIN_BUCKET_POINTS))],
          "min_points_total": int(self.filtered_points.min_points_total),
          "config": {
            "MIN_VEL": float(MIN_VEL),
            "STEER_MIN_THRESHOLD": float(STEER_MIN_THRESHOLD),
            "LAT_ACC_MIN": float(LAT_ACC_MIN),
            "LAT_ACC_MAX": float(LAT_ACC_MAX),
            "HISTORY_SEC": float(HISTORY_SEC),
            "POINTS_PER_BUCKET": int(POINTS_PER_BUCKET),
            "VERSION": int(VERSION),
          },
        }
        cloudlog.error(f"torqued: ZERO transition detected -> {diag}")
        _append_zero_event_log(diag)  # ★ 파일에 JSONL로 기록 ( /data/openpilot/torqued.log )
        try:
          Params().put("TorqueZeroEvent", json.dumps(diag))
        except Exception:
          pass
      self.prev_total_points = cur_total
    except Exception:
      pass

    return msg


# ============================================================
#                         MAIN LOOP
# ============================================================

def main():
  # RT 우선순위
  config_realtime_process(3, Priority.CTRL_LOW)

  # SubMaster/ PubMaster
  sm = messaging.SubMaster(['carControl', 'carState', 'liveLocationKalman'])
  pm = messaging.PubMaster(['liveTorqueParameters'])

  # 차량 파라미터는 이 프로세스에서 직접 필요하지 않지만, 인터페이스상 보존
  CP = None
  estimator = TorqueEstimator(CP, decimated=False)

  # 종료 신호 핸들러
  running = True
  def handle_sig(sig, frame):
    nonlocal running
    running = False
  signal.signal(signal.SIGINT, handle_sig)
  signal.signal(signal.SIGTERM, handle_sig)

  # 루프
  while running:
    sm.update(0)

    t = messaging.sec_since_boot()
    # 수집
    if sm.updated['carControl']:
      estimator.handle_log(t, "carControl", sm['carControl'])
    if sm.updated['carState']:
      estimator.handle_log(t, "carState", sm['carState'])
    if sm.updated['liveLocationKalman']:
      estimator.handle_log(t, "liveLocationKalman", sm['liveLocationKalman'])

    # 퍼블리시 (모든 주기)
    msg = estimator.get_msg(valid=True, with_points=True)
    pm.send('liveTorqueParameters', msg)

    time.sleep(DT_MDL)

  cloudlog.info("torqued: exiting main loop")


if __name__ == "__main__":
  try:
    main()
  except Exception as e:
    cloudlog.exception(f"torqued main crashed: {e}")
    raise
