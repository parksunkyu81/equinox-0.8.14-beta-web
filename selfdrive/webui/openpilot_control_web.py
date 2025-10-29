import json
import threading
import time
import socket
from flask import Flask, jsonify, request, render_template, stream_with_context, Response
from common.params import Params
import os
import math
import requests, queue
import cereal.messaging as messaging
import datetime
from datetime import datetime, timezone, timedelta
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from functools import lru_cache  # ★ 추가
from collections import deque     # ★ 추가
# ★ 추가: 누수 방지/하우스키핑 유틸
import gc
import logging
import subprocess

"""
- MANUAL_BRAKE_MODE=True로 시작하되, 필요시 False로 토글하며 A/B 체감 비교해보세요.

- 로그에서 traffic_decision 응답의 globalDfMod, GlideAggressiveness, JerkLimit, dyntr.trGuard 가 바뀌는지 확인.

- 혼잡 도심 (≤30km/h, 지체/정체) 시 [가속 완화·코스팅 증가, df 상한 1.58] 근처로 눌리는지 체크.

- 고속 원활 구간에서 jerk 상한이 2.10으로 캡되는지 확인.

- /update_params의 accelBoost 저장 정상 동작(들여쓰기 버그 수정) 확인.
"""


# ====== KST를 최상단에서 정의(부팅 직후 엔드포인트 호출 대비) ======
KST = timezone(timedelta(hours=9))

# Flask/Werkzeug access log 끄기(200 OK 줄들 제거)
logging.getLogger("werkzeug").setLevel(logging.ERROR)   # 또는 CRITICAL
logging.getLogger("werkzeug").propagate = False

# 혹시 외부 HTTP 클라이언트 로그까지 잠그고 싶으면(대부분 기본은 안 찍힘)
for noisy in ("urllib3", "urllib3.connectionpool", "requests"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger(noisy).propagate = False

# ===================================================================== #
# --- Healthcheck (once-per-boot) runner ---------------------------------

MONITOR_SCRIPT   = "/data/openpilot/selfdrive/webui/webui_root_monitor.sh"
HEALTH_MARKER    = "/data/openpilot/selfdrive/webui/.healthcheck.boot"
SHELL_BIN        = "/system/bin/sh" if os.path.exists("/system/bin/sh") else "/bin/sh"

# === Safety guardrails ===
APPLY_RATE_LIMIT_S = 45         # 연속 적용 차단(과적용 방지)
STALL_GUARD_WINDOW_S = 12       # 적용 후 n초 안에 차가 못 나가면 롤백
STALL_GUARD_SPEED_KMH = 3.0     # "나가기"로 인정하는 속도
ROLLBACK_FILE = "/data/openpilot/selfdrive/webui/last_apply.json"

_last_apply_ts = 0.0            # 최근 적용 시각
_last_apply_thread = None       # 스톨가드 쓰레드 핸들

# 캐시/하우스키핑 정책
DONG_CACHE_SOFT_MAX = 2048          # _dong_cache 소프트 상한
NAME_CACHE_SOFT_MAX = 2048          # _name_cache 소프트 상한 (현재 미사용이어도 정리)
MEM_HOUSEKEEPING_INTERVAL_S = 60    # 주기적 소프트 클리어
LRU_FORCE_CLEAR_INTERVAL_S = 1800   # 강제 lru_cache 비우기 주기(30분)

_last_housekeep_ts = 0.0
_last_lru_clear_ts = 0.0

# =========================[ 튜닝 파라미터 - 반드시 상단에 ]=========================
CANDIDATE_TOPK          = 120      # 후보 축소 K (3741 → 120)
CANDIDATE_RADIUS_M      = 1800     # 후보 반경(대표점 기준)
STRIDE_NEAR_M           = 8
STRIDE_MID_M            = 18
STRIDE_FAR_M            = 35
MAX_POINTS_PER_SEG      = 64
MIN_MOVE_M              = 40
REUSE_WINDOW_S          = 8
CPU_BUDGET_MS           = 45
NAME_BUDGET_MS          = 25
ADAPT_MIN_INTERVAL_S    = 1.5
ADAPT_MAX_INTERVAL_S    = 4.0
SPEED_FAST_THRESHOLD    = 18.0   # m/s ~= 65km/h
SPEED_SLOW_THRESHOLD    = 5.0    # m/s ~= 18km/h

# ==== Reverse Geocoding accuracy knobs (★ 신규) ====
RG_ROUND_DIGITS_URBAN = 6   # 도심은 정밀도↑ (≈ 0.11 m)
RG_ROUND_DIGITS_HW    = 5   # 고속은 캐시 효율 우선
RG_AHEAD_M            = 20  # 진행방향 앞쪽 샘플 거리(m)
RG_MAJ_DIST           = (40, 100, 200)  # 다수결 샘플 지점들(±m)

# === Distance Advance (TR/DF 전역 보정) ===
# NOTE: 실제 적용은 Params의 DistanceAdvanceRatio(-40~+40, %)로 제어합니다.
DISTANCE_ADVANCE_RATIO = 1.00  # (구버전 상수; 현재는 사용하지 않음)
# ===============================================================================#

R_EARTH = 6378137.0  # meters

# === Manual Brake mode(콤마페달=가속만) ===
MANUAL_BRAKE_MODE = True

def _geo_to_local_xy_m(lat, lon, lat0, lon0):
    """
    기준점(lat0, lon0) 주변에서 위경도를 '미터' 평면좌표(x:동서, y:남북)로 근사 변환.
    """
    latr  = math.radians(lat)
    lonr  = math.radians(lon)
    lat0r = math.radians(lat0)
    lon0r = math.radians(lon0)
    x = (lonr - lon0r) * math.cos((latr + lat0r) * 0.5) * R_EARTH
    y = (latr - lat0r) * R_EARTH
    return x, y

def _point_segment_dist_m(px, py, x1, y1, x2, y2):
    """
    점 P와 선분 AB 사이의 최소거리(미터)와, 투영계수 t(0~1)를 반환.
    """
    vx, vy = (x2 - x1), (y2 - y1)
    wx, wy = (px - x1), (py - y1)
    vv = vx*vx + vy*vy
    if vv <= 1e-9:
        # A==B
        dx, dy = (px - x1), (py - y1)
        return math.hypot(dx, dy), 0.0
    t = max(0.0, min(1.0, (wx*vx + wy*vy) / vv))
    projx, projy = (x1 + t*vx), (y1 + t*vy)
    return math.hypot(px - projx, py - projy), t

def polyline_min_dist_m(cur_lat, cur_lon, coords_lonlat, ref_lat=None, ref_lon=None):
    """
    coords_lonlat: [[lon,lat], [lon,lat], ...]  # ★ TMAP 좌표는 보통 [lon, lat] 순서
    반환: (min_dist_m, best_seg_index, best_t)
    """
    if not coords_lonlat or len(coords_lonlat) < 2:
        return float('inf'), -1, 0.0

    # 기준점은 현재 위치로 잡는게 수치적으로 가장 안정적
    lat0 = cur_lat if ref_lat is None else ref_lat
    lon0 = cur_lon if ref_lon is None else ref_lon
    px, py = _geo_to_local_xy_m(cur_lat, cur_lon, lat0, lon0)

    # 폴리라인 모든 선분에 대해 최소 수직거리
    min_d = float('inf')
    best_i, best_t = -1, 0.0

    # 선분 좌표를 로컬미터로 변환
    XY = [_geo_to_local_xy_m(lat=lat, lon=lon, lat0=lat0, lon0=lon0)
          for lon, lat in coords_lonlat]  # ★ [lon,lat] → (x,y)

    for i in range(len(XY) - 1):
        d, t = _point_segment_dist_m(px, py, XY[i][0], XY[i][1], XY[i+1][0], XY[i+1][1])
        if d < min_d:
            min_d, best_i, best_t = d, i, t
    return min_d, best_i, best_t

def _read_meminfo_kb():
    """현재 프로세스 메모리 사용량(kB) 요약."""
    rss = vms = None
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):  # Resident Set Size
                    rss = int(line.split()[1])
                elif line.startswith("VmSize:"):  # Address space
                    vms = int(line.split()[1])
    except Exception:
        pass
    return {"VmRSS_kb": rss, "VmSize_kb": vms}

def _trim_dict_cache(d: dict, keep: int):
    """삽입 순서 보존(dict는 3.7+에서 보존). 앞쪽(오래된 것) 제거."""
    if not isinstance(d, dict):
        return
    n = len(d)
    if n <= keep:
        return
    drop = n - keep
    for k in list(d.keys())[:drop]:
        d.pop(k, None)

def _soft_housekeeping(force=False):
    """전역/캐시/GC 주기적 정리."""
    global _last_housekeep_ts, _last_lru_clear_ts, _dong_cache, _name_cache
    now = time.time()
    if not force and (now - _last_housekeep_ts) < MEM_HOUSEKEEPING_INTERVAL_S:
        return

    # 소프트 트림: dict 기반 캐시
    try:
        _trim_dict_cache(_dong_cache, keep=min(DONG_CACHE_SOFT_MAX, 1024))
    except Exception:
        pass
    try:
        _trim_dict_cache(_name_cache, keep=min(NAME_CACHE_SOFT_MAX, 1024))
    except Exception:
        pass

    # 주기적으로 LRU 캐시 완전 비우기
    if force or (now - _last_lru_clear_ts) >= LRU_FORCE_CLEAR_INTERVAL_S:
        try: _reverse_geocode_cached.cache_clear()
        except Exception: pass
        try: _reverse_geocode_info_cached.cache_clear()
        except Exception: pass
        _last_lru_clear_ts = now

    # 가비지 컬렉션
    try: gc.collect()
    except Exception: pass

    _last_housekeep_ts = now

# ✅ currentProfile 읽기 & 티맵 트래픽 사용 여부
def _get_current_profile() -> str:
    try:
        v = params.get("currentProfile", encoding="utf8")
        if v is not None:
            return str(v).strip()
    except Exception:
        pass
    try:
        return str(load_params().get("currentProfile", "")).strip()
    except Exception:
        return ""

def is_tmap_traffic_profile() -> bool:
    s = _get_current_profile().lower()
    # 'tmap', 't-map', '티맵' 포함시 티맵 트래픽 사용
    return ("tmap" in s) or ("t-map" in s) or ("티맵" in s)


def _prefilter_features_for_queue(features, lat, lon,
                                  topk=CANDIDATE_TOPK*2,
                                  radius_m=int(CANDIDATE_RADIUS_M*1.5)):
    """
    fetcher 단계에서 아주 가벼운 '대표점 거리'로 1차 필터링.
    processor가 다룰 feature 수/메모리를 줄여 CPU/메모리 부담을 완화.
    """
    if not features:
        return []
    cand = []
    for f in features:
        props = f.get("properties", {}) or {}
        geom  = f.get("geometry", {}) or {}
        coords_list = segments_from_coords(geom.get("coordinates", []))
        if not coords_list:
            continue
        rep = _segment_representative(coords_list[0])
        if not rep:
            continue
        d = _approx_dist_m(lat, lon, rep[0], rep[1])
        if d <= radius_m:
            cand.append((d, f))
    if not cand:
        return []
    cand.sort(key=lambda x: x[0])
    # 메모리 줄이기: 꼭 필요한 키만 유지(불필요한 메타 제거)
    trimmed = []
    for _, f in cand[:topk]:
        props = f.get("properties", {}) or {}
        geom  = f.get("geometry", {}) or {}
        trimmed.append({
            "properties": {
                # processor에서 사용하는 키들만 보존
                "speed": props.get("speed"),
                "congestion": props.get("congestion"),
                "roadType": props.get("roadType"),
                "startNodeName": props.get("startNodeName") or props.get("fromNodeName"),
                "endNodeName":   props.get("endNodeName")   or props.get("toNodeName"),
                # ▼ 변경: 구간거리 키를 distance → segmentDistance 로 정규화
                "segmentDistance": (
                        props.get("segmentDistance")
                        or props.get("distance")
                        or props.get("length")
                        or props.get("dist")
                ),
            },
            "geometry": {
                "type": geom.get("type"),
                "coordinates": geom.get("coordinates", []),
            }
        })
    return trimmed

def _read_boot_id() -> str:
    # 리눅스/안드로이드 공통: 부팅마다 바뀌는 식별자
    p = "/proc/sys/kernel/random/boot_id"
    try:
        with open(p, "r") as f:
            return f.read().strip()
    except Exception:
        # fallback: /proc/uptime 기반 (충분히 부팅마다 달라짐)
        try:
            with open("/proc/uptime", "r") as f:
                up = float((f.read().split() or ["0"])[0])
            # 현재시각 - 업타임을 정수로 → 부팅시각계 근사치
            return f"upt_{int(time.time() - up)}"
        except Exception:
            return f"now_{int(time.time())}"

def _ensure_dir(p):
    d = os.path.dirname(p)
    try: os.makedirs(d, exist_ok=True)
    except Exception: pass

def _already_ran_this_boot() -> bool:
    cur = _read_boot_id()
    try:
        with open(HEALTH_MARKER, "r") as f:
            saved = f.read().strip().splitlines()[0]
        return saved == cur
    except Exception:
        return False

def _scale_01(x, lo, hi):
    """[lo, hi] 구간을 0~1로 정규화"""
    try:
        v = float(x)
    except Exception:
        return 0.0
    if hi == lo:
        return 0.0
    t = (v - lo) / (hi - lo)
    return max(0.0, min(1.0, t))

def _pct01(x):
    return int(round(100 * max(0.0, min(1.0, float(x)))))

def _compute_driver_feel():
    """
    현재 Params + DRIVER_PROFILE + 최근 브레이크 빈도를 종합해
    운전자 체감을 간단 라벨/점수로 요약.
    반환:
      {
        "label": "스포티|균형형|차분/안전형",
        "tagline": "...짧은 한 줄 설명...",
        "scores": { "accel":0-100, "brake":0-100, "smoothness":0-100, "distance":0-100 },
        "basis": {...원천 값들...}
      }
    """
    p = load_params()

    # ---- Params(문자열 섞여 있으니 안전 파싱) ----
    accel_mode = str(p.get("AccelControl", "NORMAL")).upper()
    try: accel_boost = int(str(p.get("accelBoost", 0)))
    except Exception: accel_boost = 0
    try:
        accel_boost_pct = _get_user_boost_pct()
    except:
        accel_boost_pct = 0
    try: glide = float(p.get("GlideAggressiveness", 0.5))
    except Exception: glide = 0.5
    try: agility = float(p.get("AgilityBump", 0.02))
    except Exception: agility = 0.02
    try: jerk = float(p.get("JerkLimit", 2.5))
    except Exception: jerk = 2.5
    try: mintr = float(p.get("minTR", 1.3))
    except Exception: mintr = 1.3
    try: gdf = float(p.get("globalDfMod", 1.0))
    except Exception: gdf = 1.0
    dyn_gap = str(p.get("DynamicTRGap", "AUTO")).upper()

    # ---- 운전자 프로필 & 실제 브레이크 빈도 ----
    aS = _clamp01(DRIVER_PROFILE.get("accel_sens", 0.5))
    bS = _clamp01(DRIVER_PROFILE.get("brake_sens", 0.5))
    brake_score = _clamp01(BRAKE_METRICS.get("score", 0.0))

    # ---- 지표 구성 (0~1) ----
    accel_from_mode  = {"ECO":0.25, "NORMAL":0.50, "SPORT":0.80, "TRAFFIC":0.40}.get(accel_mode, 0.50)
    accel_from_boost = _scale_01(accel_boost_pct, -15, +15)
    accel_index = (0.40 * aS + 0.40 * accel_from_mode + 0.20 * accel_from_boost)

    brake_from_gdf   = _scale_01(gdf, 1.00, ABS_GDF_MAX)        # 강한 제동 성향
    brake_from_mintr = _scale_01(mintr, 1.00, ABS_MINTR_MAX)    # 넉넉한 차간 성향
    brake_index = (0.35*bS + 0.35*brake_from_gdf + 0.20*brake_from_mintr + 0.10*brake_score)

    smooth_from_glide = max(0.0, min(1.0, glide))                # 클수록 더 부드러움
    smooth_from_jerk  = 1.0 - _scale_01(jerk, 1.20, 4.00)        # 작을수록 부드러움
    smooth_index = 0.60*smooth_from_glide + 0.40*smooth_from_jerk

    dist_from_profile = {"SHORT":0.20, "MEDIUM":0.50, "LONG":0.80, "AUTO":0.60}.get(dyn_gap, 0.60)
    dist_from_mintr   = brake_from_mintr
    distance_index    = 0.60*dist_from_mintr + 0.40*dist_from_profile

    # ---- 라벨/태그라인 ----
    if accel_index >= 0.70 and brake_index <= 0.40:
        label = "스포티"
        tagline = "가속은 빠르고 제동/차간은 덜 보수적인 성향"
    elif accel_index <= 0.35 and brake_index >= 0.60:
        label = "차분/안전형"
        tagline = "가속은 부드럽고 제동·차간은 보수적으로 유지"
    else:
        label = "균형형"
        tagline = "가속·제동·차간 유지가 균형적인 설정"

    # 실제 브레이크 개입이 잦으면 코멘트 보강
    if brake_score >= 0.70 and "보수" not in tagline:
        tagline += " (실주행에서 제동 개입이 잦아 보수적 튜닝 권장)"

    return {
        "label": label,
        "tagline": tagline,
        "scores": {
            "accel":      _pct01(accel_index),
            "brake":      _pct01(brake_index),
            "smoothness": _pct01(smooth_index),
            "distance":   _pct01(distance_index),
        },
        "basis": {
            "accel_mode": accel_mode,
            "accel_boost": accel_boost,
            "glide": glide,
            "agility": agility,
            "jerk": jerk,
            "minTR": mintr,
            "globalDfMod": gdf,
            "dyn_gap": dyn_gap,
            "profile": dict(DRIVER_PROFILE),
            "brake_freq_score": brake_score,
        }
    }

def _atomic_write_json(path, obj):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(obj, f)
        os.replace(tmp, path)
    except Exception as e:
        print("[SAFE] atomic write fail:", e)

def _snapshot_params_for(keys):
    cur = load_params()
    snap = {k: cur.get(k) for k in keys}
    snap["_ts"] = time.time()
    return snap

def _restore_params(snap):
    if not isinstance(snap, dict):
        return False
    data = load_params()
    for k, v in snap.items():
        if k.startswith("_"):
            continue
        # 파일+Params 동시 반영(가능한 키만)
        data[k] = v
        try:
            put_param_safe(k, v)  # ★ 변경: bytes/미지원키 안전 put
        except Exception:
            pass
    save_params(data)
    return True

def _get_speed_kmh():
    try:
        return float(get_last_gps_copy().get("speed") or 0.0)
    except Exception:
        return 0.0

def _boost_when_stopped(ped: dict) -> dict:
    out = dict(ped or {})
    # 단계 강제 삭제. 출발성은 저크/민첩으로만 보장
    try:
        j = float(out.get("JerkLimit", 2.5))
    except Exception:
        j = 2.5
    if j < 1.80:
        out["JerkLimit"] = "1.80"
    return out

def _stall_guard_after_apply(start_ts, snapshot_keys):
    """적용 후 일정 시간 내 속도가 안 오르면 자동 롤백."""
    deadline = start_ts + STALL_GUARD_WINDOW_S
    ever_moved = False
    while time.time() < deadline:
        v = _get_speed_kmh()
        if v >= STALL_GUARD_SPEED_KMH:
            ever_moved = True
            break
        time.sleep(0.5)

    if ever_moved:
        print("[SAFE] stall-guard: ok (vehicle moved)")
        return

    # 스톨로 간주 → 롤백
    try:
        with open(ROLLBACK_FILE, "r") as f:
            snap = json.load(f)
    except Exception:
        snap = None

    if snap:
        print("[SAFE] stall-guard: rolling back to previous params")
        _restore_params(snap)
        try:
            # 루프 방지: 프로파일을 custom으로 돌려놓기
            put_param_safe("currentProfile", "custom")
        except Exception:
            pass
    else:
        print("[SAFE] stall-guard: snapshot not found; nothing to rollback")

def _write_marker():
    _ensure_dir(HEALTH_MARKER)
    try:
        with open(HEALTH_MARKER, "w") as f:
            f.write(_read_boot_id() + "\n")
            # ↓ 여기만 교체(현지 시간대 ISO)
            f.write(datetime.now(KST).isoformat() + "\n")
    except Exception as e:
        print("[HC] marker write error:", e)

# ========================== 부팅 레포트 =========================== #
BOOT_REPORT_DIR = "/data/openpilot/boot_reports"   # ← 추가

# ( _read_boot_id(), _atomic_write_json() 가 정의된 *뒤쪽*에 이 함수 전체를 붙여 넣기)
def collect_boot_report():
    os.makedirs(BOOT_REPORT_DIR, exist_ok=True)
    boot_id = _read_boot_id()
    now = datetime.now(KST).strftime("%Y%m%d-%H%M%S")
    rep = {
        "ts": datetime.now(KST).isoformat(),
        "boot_id": boot_id,
        "bootreason": None,
        "uptime_s": None,
        "heartbeat_age_s": None,
        "battery": {},
        "thermal": [],
        "pstore_head": {},
    }
    def _read(path):
        try:
            with open(path) as f: return f.read().strip()
        except Exception:
            return None

    # bootreason (있을 때만)
    try:
        import subprocess, shlex
        def _sh(cmd):
            return subprocess.check_output(shlex.split(cmd), timeout=2).decode("utf-8","ignore").strip()
        rep["bootreason_all"] = {}
        for k in ("ro.boot.bootreason","sys.boot.reason","sys.boot.reason.last"):
            try: rep["bootreason_all"][k] = _sh(f"getprop {k}")
            except Exception: pass
        rep["bootreason"] = rep.get("bootreason_all", {}).get("ro.boot.bootreason")
    except Exception:
        pass

    # uptime
    try:
        with open("/proc/uptime") as f:
            rep["uptime_s"] = float((f.read().split() or ["0"])[0])
    except Exception:
        pass

    # 마지막 하트비트 파일 시각과의 간격
    try:
        st = os.stat(HEARTBEAT_FILE)
        rep["heartbeat_age_s"] = max(0, time.time() - st.st_mtime)
    except Exception:
        rep["heartbeat_age_s"] = None

    # 배터리/전원
    rep["battery"] = {
        "voltage_now": _read("/sys/class/power_supply/battery/voltage_now"),
        "current_now": _read("/sys/class/power_supply/battery/current_now"),
        "temp":        _read("/sys/class/power_supply/battery/temp"),
        "status":      _read("/sys/class/power_supply/battery/status"),
    }

    # thermal zones
    try:
        tz_root = "/sys/class/thermal"
        for z in sorted([p for p in os.listdir(tz_root) if p.startswith("thermal_zone")]):
            rep["thermal"].append({
                "zone": z,
                "type": _read(f"{tz_root}/{z}/type"),
                "temp": _read(f"{tz_root}/{z}/temp"),
            })
    except Exception:
        pass

    # pstore 헤드
    try:
        pstore = "/sys/fs/pstore"
        if os.path.isdir(pstore):
            for f in os.listdir(pstore):
                full = os.path.join(pstore, f)
                try:
                    with open(full, "rb") as fd:
                        rep.setdefault("pstore_head", {})[f] = fd.read(4096).decode("utf-8","ignore")
                except Exception:
                    pass
    except Exception:
        pass

    # 저장
    path = os.path.join(BOOT_REPORT_DIR, f"{now}_{boot_id}.json")
    _atomic_write_json(path, rep)
    return path
# ================================================================ #
def _start_monitor_bg() -> int:
    if not os.path.isfile(MONITOR_SCRIPT):
        raise FileNotFoundError(MONITOR_SCRIPT)
    try:
        st = os.stat(MONITOR_SCRIPT)
        if (st.st_mode & 0o111) == 0:
            os.chmod(MONITOR_SCRIPT, 0.755)
    except Exception as e:
        print("[HC] chmod warn:", e)

    # 백그라운드 분리 실행 (표준입출력 닫기)
    proc = subprocess.Popen(
        [SHELL_BIN, MONITOR_SCRIPT],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        close_fds=True,
        cwd="/" if os.path.isdir("/") else None,
        preexec_fn=os.setsid,
        env=dict(os.environ, LANG="C", LC_ALL="C"),
    )
    return proc.pid

# ------------------ 전역 변수 ------------------
sm = messaging.SubMaster(['controlsState'])
_latest_is_highway = False  # 항상 boolean
_latest_is_engineBrake = False # 엔진 브레이크 ON/OFF
_latest_commaPedalStatus = ""  # 콤마 페달 상태

latest_traffic = {"features": []}
# --- GPS 공유 상태 + 락 ---
GPS_LOCK = threading.RLock()
last_gps_status = {"lat": None, "lon": None, "speed": 0.0, "ts": 0.0, "heading": None}  # ★ heading 추가

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
TMAP_RG_URL  = "https://apis.openapi.sk.com/tmap/geo/reversegeocoding"  # ★ 추가: 역지오코딩
TRAFFIC_UPDATE_INTERVAL_MS = 60_000    # 2분주기 교통 정보 가져온다.
ZOOM_LEVEL = 14
GPS_PORT = 11123
PARAM_FILE = "/data/params.json"

# ★★★ GPS 수신 타임아웃(초) — 이 시간 동안 새 NMEA가 없으면 모든 GPS 값을 null 로 리셋
GPS_NO_SIGNAL_TIMEOUT_S = 3

save_lock = threading.Lock()
app = Flask(__name__)
params = Params()

# ---- Params.put 호환 래퍼 (bytes 인코딩 + 키 화이트리스트) ----
PARAMS_WHITELIST = {
    "AccelControl","DynamicTRGap","minTR","globalDfMod","accelBoost",
    "AgilityBump","GlideAggressiveness","JerkLimit","currentProfile",
    "DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban",
    "EngineBrakeLevel","DistanceAdvanceRatio", "AccelBoost", "RoadStatus",
}

def put_param_safe(key: str, value) -> bool:
    # 빌드에 따라 미지원 키일 수 있음 → 파일 저장만 하고 조용히 리턴
    if key not in PARAMS_WHITELIST:
        return False
    try:
        # 많은 빌드에서 bytes 요구
        params.put(key, str(value).encode("utf-8"))
        return True
    except Exception as e:
        try:
            if isinstance(e, (bytes, bytearray)) and e.decode("utf-8", "ignore") == key:
                return False
        except Exception:
            pass
        print("[Params.put warn]", key, e)
        return False

# ------------------ 기본값 & 유틸 ------------------
DEFAULTS = {
    "AccelControl":  "AUTO",
    "DynamicTRGap":  "AUTO",
    "minTR":         "1.0",
    "globalDfMod":   "1.0",
    "accelBoost":    0,       # 0 / 5 / 10 / 15 / 20
    "AgilityBump":         "0.00",  # 0.00 ~ 0.10
    "GlideAggressiveness": "0.50",  # 0.00 ~ 1.00
    "JerkLimit":           "2.50",  # m/s^3, >= 0
    "currentProfile":      "custom",

    # ★ DynTR/게이트/게인/ΔTR 캡 (다른 모듈이 소비할 수 있도록 Params에 저장)
    "DynTR_TTCGateS":      "3.50",
    "DynTR_THWGain":       "1.00",
    "DynTR_TTCGain":       "1.00",
    "DynTR_MaxDeltaHW":    "1.20",
    "DynTR_MaxDeltaUrban": "0.80",

    "EngineBrakeLevel": 0,  # 0~3, 기본 0
    "DistanceAdvanceRatio": 0, # ▼ -40 ~ +40 (기본 0 = 변화 없음) [단위: %포인트]
}

# === Driver Personality (0.0 ~ 1.0) ===
DRIVER_PROFILE = {
    "brake_sens": 0.50,  # 0=둔감, 1=예민 (이르면 좋음/부드럽게)
    "accel_sens": 0.50,  # 0=차분, 1=스포티
}

# === 브레이크 빈도 추정 (최근 5분/감속 이벤트 수) ===
BRAKE_METRICS = {
    "events_5m": deque(),   # timestamps
    "freq_per_min": 0.0,    # 5분 창기준 환산
    "score": 0.0,           # 0~1 정규화 (≈ 분당 1회 이상이면 1.0에 수렴)
}

# 파일 최상단 부근에 추가
HEARTBEAT_FILE = "/data/openpilot/webui_heartbeat"

def _heartbeat_writer():
    os.makedirs(os.path.dirname(HEARTBEAT_FILE), exist_ok=True)
    while True:
        try:
            with open(HEARTBEAT_FILE, "w") as f:
                f.write(str(time.time()))
            os.utime(HEARTBEAT_FILE, None)
        except Exception as e:
            print("[HB] write error:", e)
        time.sleep(3)

# ✅ 추가: 현재 GPS 신호가 살아있는지 확인(최근값/타임스탬프 기준)
def has_gps_signal(max_age_s=GPS_NO_SIGNAL_TIMEOUT_S):
    with GPS_LOCK:
        lat = last_gps_status.get("lat")
        lon = last_gps_status.get("lon")
        ts  = last_gps_status.get("ts") or 0.0
    if lat is None or lon is None:
        return False
    # ts가 있고, 너무 오래됐다면 신호 없음으로 간주
    return (time.time() - ts) <= float(max_age_s)

def _clamp_float(val, lo, hi, digits=2):
    try:
        v = float(val)
    except Exception:
        v = float(lo)
    v = max(lo, min(hi, v))
    fmt = "{:." + str(digits) + "f}"
    return fmt.format(v)

def _clamp01(x):
    try:
        x = float(x)
    except Exception:
        return 0.0
    if x < 0.0: return 0.0
    if x > 1.0: return 1.0
    return x

def _lerp(a, b, t): return a + (b - a) * _clamp01(t)

def _get_user_boost_pct():
    """항상 퍼센트(–20~+20)로 반환. 이제 accelBoost를 부호 허용으로 직독."""
    p = load_params()
    try:
        v = int(float(p.get("accelBoost", 0)))
    except Exception:
        v = 0
    return max(-20, min(20, v))


def set_last_gps(lat, lon, speed, heading=None):  # ★ heading 인자 추가
    """딕셔너리 '재할당' 대신 '키 갱신'만 수행(스레드 안전)."""
    with GPS_LOCK:
        last_gps_status["lat"] = lat
        last_gps_status["lon"] = lon
        last_gps_status["speed"] = speed
        last_gps_status["ts"] = time.time()
        if heading is not None:  # ★ 전달됐을 때만 갱신
            try:
                last_gps_status["heading"] = float(heading) % 360.0
            except Exception:
                last_gps_status["heading"] = None

def get_last_gps_copy():
    with GPS_LOCK:
        return dict(last_gps_status)

# ★ 추가: 세그먼트의 idx에서 국부 진행방위(0~360°, 북=0)
def _seg_bearing_for_idx(seg, idx):
    if not seg or idx is None or len(seg) < 2:
        return None
    if idx < len(seg) - 1:
        a, b = seg[idx], seg[idx+1]
    else:
        a, b = seg[idx-1], seg[idx]
    # seg의 좌표는 [lon, lat]
    return bearing_between(a[1], a[0], b[1], b[0])

# --- Dong label tuning ---
LOCAL_NAMING_RANGE_M = 120  # 앞/뒤로 이 거리만큼 따라가 이름 산출 (경계 흔들림 완화)

DONG_OVERRIDE_FILE = "/data/openpilot/selfdrive/webui/dong_overrides.json"
_DONG_OVERRIDES = None

def _load_dong_overrides():
    global _DONG_OVERRIDES
    if _DONG_OVERRIDES is not None:
        return _DONG_OVERRIDES
    try:
        with open(DONG_OVERRIDE_FILE, "r") as f:
            _DONG_OVERRIDES = json.load(f) or []
    except Exception:
        _DONG_OVERRIDES = []
    return _DONG_OVERRIDES

def _override_name(lon, lat):
    """bbox 매칭시 name 강제 반환. 없으면 None"""
    try:
        for o in _load_dong_overrides():
            bbox = o.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            minlon, minlat, maxlon, maxlat = map(float, bbox)
            if minlon <= lon <= maxlon and minlat <= lat <= maxlat:
                nm = (o.get("name") or "").strip()
                if nm:
                    return nm
    except Exception:
        pass
    return None

# ★ 추가: 폴리라인을 따라 앞/뒤로 limit_m까지 "걷기"
def _walk_along_polyline(seg, start_idx, step, limit_m=250):
    """
    seg: [[lon,lat], ...]
    start_idx: 시작 정점 인덱스
    step: +1(정방향), -1(역방향)
    limit_m: 목표 거리 (m)
    return: (마지막 인덱스, [lon,lat])
    """
    if not seg or start_idx is None:
        return start_idx, None
    i = max(0, min(len(seg)-1, int(start_idx)))
    cur = seg[i]
    acc = 0.0
    while True:
        j = i + step
        if j < 0 or j >= len(seg):
            return i, cur
        nxt = seg[j]
        d = haversine(cur[1], cur[0], nxt[1], nxt[0])  # haversine(lat1,lon1,lat2,lon2)
        acc += d
        i = j
        cur = nxt
        if acc >= float(limit_m):
            return i, cur

# ★ 신규: 세그먼트 위의 점(앞쪽 ahead_m)으로 스냅

def _snap_on_segment(seg, idx, forward_step, ahead_m=0):
    """
    세그먼트의 idx 지점(또는 그 앞 ahead_m 지점)으로 스냅한 (lon, lat)을 반환.
    """
    if not seg or idx is None:
        return None, None
    i = max(0, min(len(seg)-1, int(idx)))
    lon, lat = seg[i][0], seg[i][1]
    if ahead_m and ahead_m > 0:
        _, f = _walk_along_polyline(seg, i, forward_step, ahead_m)
        if f:
            lon, lat = f[0], f[1]
    return lon, lat


def meters_between(lat1, lon1, lat2, lon2):
    """짧은 구간 근사. 위경도 없으면 0m 반환(불필요한 전송 방지)."""
    if None in (lat1, lon1, lat2, lon2):
        return 0.0
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians((lat1 + lat2) / 2.0))
    dx = (lon2 - lon1) * m_per_deg_lon
    dy = (lat2 - lat1) * m_per_deg_lat
    return math.hypot(dx, dy)

def _nonneg_float(val, default="0.00", digits=2, hi=None):
    try:
        v = float(val)
    except Exception:
        v = float(default)
    if v < 0:
        v = 0.0
    if hi is not None:
        v = min(v, float(hi))
    fmt = "{:." + str(digits) + "f}"
    return fmt.format(v)

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlambda = math.radians(lat2-lat1), math.radians(lon2-lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1-a))

def bearing_between(lat1, lon1, lat2, lon2):  # ★ 추가: 방위 계산(0~360)
    if None in (lat1, lon1, lat2, lon2): return None
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    λ1, λ2 = math.radians(lon1), math.radians(lon2)
    y = math.sin(λ2-λ1) * math.cos(φ2)
    x = math.cos(φ1)*math.sin(φ2) - math.sin(φ1)*math.cos(φ2)*math.cos(λ2-λ1)
    θ = math.degrees(math.atan2(y, x))
    return (θ + 360.0) % 360.0

def nmea_to_decimal(coord, direction):
    if not coord or coord == "0": return None
    if "." not in coord: return None
    parts = coord.split(".")
    degrees_len = 2 if len(parts[0]) <= 4 else 3
    degrees = float(coord[:degrees_len])
    minutes = float(coord[degrees_len:])
    decimal = degrees + minutes / 60.0
    if direction in ["S", "W"]: decimal = -decimal
    return decimal

def segments_from_coords(coords):
    if not coords: return []
    if isinstance(coords[0], (int, float)): return [[coords]]
    if isinstance(coords[0], (list, tuple)) and isinstance(coords[0][0], (int, float)):
        return [list(coords)]
    segs = []
    for item in coords:
        segs.extend(segments_from_coords(item))
    return segs

def get_current_gps():
    lat, lon = last_gps_status.get("lat"), last_gps_status.get("lon")
    if lat is not None and lon is not None:
        return lat, lon
    # ★ 부팅 직후/예외 상황 폴백: 마지막 성공 결과의 좌표 사용
    if _last_result.get("lat") is not None and _last_result.get("lon") is not None:
        return _last_result["lat"], _last_result["lon"]
    return (None, None)

# ------------------ SubMaster ------------------
def sm_updater():
    global _latest_is_highway
    global _latest_is_engineBrake
    global _latest_commaPedalStatus
    while True:
        try:
            sm.update(0)  # 논블록킹
            if sm.updated.get('controlsState'):
                try:
                    _latest_is_highway = bool(getattr(sm['controlsState'], 'isHighway', False))
                    _latest_is_engineBrake = bool(getattr(sm['controlsState'], 'engineBrake', False))
                    _latest_commaPedalStatus = getattr(sm['controlsState'], 'commaPedalStatus', "")
                except Exception:
                    _latest_is_highway = False
                    _latest_is_engineBrake = False
                    _latest_commaPedalStatus = ""
        except Exception as e:
            print("[SM Error]", e)
        time.sleep(0.05)  # 20Hz 정도

def get_is_highway():
    # ★ 캐시 우선(업데이트 플래그에 묶여 잘못 False 되는 문제 방지)
    try:
        return bool(_latest_is_highway)
    except Exception:
        return False

def get_is_engineBrake():
    # 최신 업데이트 여부와 무관하게 캐시된 값을 우선 돌려주자
    try:
        return bool(_latest_is_engineBrake)
    except Exception:
        return False

def get_commaPedalStatus():
    # 최신 업데이트 여부와 무관하게 캐시된 값을 우선 돌려주자
    try:
        return _latest_commaPedalStatus
    except Exception:
        return False

# ------------------ GPS Listener ------------------
def gps_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", GPS_PORT))
    sock.setblocking(False)
    last_received_time = 0
    print(f"[GPS] Listening on UDP port {GPS_PORT}...")

    prev_lat, prev_lon = None, None  # ★ 이전 좌표(heading 추정용)
    prev_speed = None

    while True:
        try:
            data, _ = sock.recvfrom(1024)
            line = data.decode("utf-8", errors="ignore").strip()
            if line.startswith("$GPRMC"):
                parts = line.split(",")
                if len(parts) >= 12 and parts[2] == "A":
                    lat = nmea_to_decimal(parts[3], parts[4])
                    lon = nmea_to_decimal(parts[5], parts[6])
                    speed_knots = float(parts[7]) if parts[7] else 0.0
                    speed_kmh = round(speed_knots * 1.852, 2)

                    # ★ heading: NMEA 코스(부분 8) 우선, 없으면 이동벡터로 추정
                    heading = None
                    try:
                        if parts[8]:
                            heading = float(parts[8]) % 360.0
                    except Exception:
                        heading = None
                    if heading is None and prev_lat is not None and prev_lon is not None and lat and lon:
                        if meters_between(prev_lat, prev_lon, lat, lon) >= 2.0:
                            heading = bearing_between(prev_lat, prev_lon, lat, lon)

                    set_last_gps(
                        round(lat, 6) if lat is not None else None,
                        round(lon, 6) if lon is not None else None,
                        speed_kmh,
                        heading  # ★
                    )
                    prev_lat, prev_lon = lat, lon
                    last_received_time = time.time()
                    prev_speed = speed_kmh
        except BlockingIOError:
            pass
        except Exception as e:
            # ★ 수신 실패: 모든 GPS 필드를 null 로 초기화
            set_last_gps(None, None, None, None)
            print(f"[GPS] Error: {e}")

        # ★ 타임아웃: NMEA가 일정 시간 없으면 모두 null 로 리셋
        if time.time() - last_received_time > GPS_NO_SIGNAL_TIMEOUT_S:
            set_last_gps(None, None, None, None)

        time.sleep(0.05)  # 20Hz

# ------------------ 주행 메트릭(브레이크 빈도) ------------------
def driving_metrics_updater():
    """
    GPS 속도 기반으로 급감속 이벤트(≈ 운전자 브레이크 개입 추정)를 탐지.
    - a_thresh = -1.8 m/s^2 이하를 급감속으로 간주
    - 쿨다운 1.5 s
    - 5분 윈도우에서 분당 빈도 환산
    """
    last_v = None
    last_t = None
    cooldown_until = 0.0
    A_THRESH = -1.8  # m/s^2
    COOLDOWN = 1.5   # s
    WINDOW_S = 300.0 # 5 min

    while True:
        cur = get_last_gps_copy()
        v_ms = float(cur.get("speed") or 0.0) / 3.6
        now  = time.time()

        if last_v is not None and last_t is not None:
            dt = max(0.05, now - last_t)
            a  = (v_ms - last_v) / dt
            if (a <= A_THRESH) and (now >= cooldown_until) and v_ms > 0.5:
                BRAKE_METRICS["events_5m"].append(now)
                cooldown_until = now + COOLDOWN

        # purge old
        while BRAKE_METRICS["events_5m"] and (now - BRAKE_METRICS["events_5m"][0] > WINDOW_S):
            BRAKE_METRICS["events_5m"].popleft()

        # 빈도(분당)
        freq_per_min = (len(BRAKE_METRICS["events_5m"]) / (WINDOW_S / 60.0))
        BRAKE_METRICS["freq_per_min"] = round(freq_per_min, 3)
        # 스코어 정규화: 분당 1회 이상이면 1.0에 수렴
        BRAKE_METRICS["score"] = max(0.0, min(1.0, freq_per_min / 1.0))

        last_v = v_ms
        last_t = now
        time.sleep(0.10)  # 10Hz

# ------------------ TMap Traffic ------------------
# 전역 세션 하나 생성, 스레드세이프 보장
_thread_local = threading.local()

def http_session():
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429,500,502,503,504])
        adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
        s.mount("http://", adapter); s.mount("https://", adapter)
        _thread_local.session = s
    return s

def fetch_traffic(lat, lon):
    url = (f"https://apis.openapi.sk.com/tmap/traffic"
           f"?version=1&centerLat={lat}&centerLon={lon}"
           f"&trafficType=AUTO&radius=4&zoomLevel={ZOOM_LEVEL}")
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    # (연결 3초, 응답 8초)로 분리 타임아웃
    r = http_session().get(url, headers=headers, timeout=(3, 8))
    r.raise_for_status()
    return r.json()

# ★ 추가: 응답 properties에서 노드명 뽑기 (폭넓은 키 지원)
def _pick_node_names_from_props(props):
    def first_non_empty(*vals):
        for v in vals:
            if v is None:
                continue
            s = str(v).strip()
            if s:
                return s
        return None
    startNodeName = first_non_empty(
        props.get("startNodeName"), props.get("start_node_name"), props.get("start_name"), props.get("startNm"),
        props.get("fromNodeName"),  props.get("from_node_name"),  props.get("from_name"), props.get("fromName"),
        (props.get("startNode") or {}).get("name"), (props.get("fromNode") or {}).get("name"),
        props.get("s_name"), props.get("sName")
    )
    endNodeName = first_non_empty(
        props.get("endNodeName"), props.get("end_node_name"), props.get("end_name"), props.get("endNm"),
        props.get("toNodeName"),  props.get("to_node_name"),  props.get("to_name"), props.get("toName"),
        (props.get("endNode") or {}).get("name"), (props.get("toNode") or {}).get("name"),
        props.get("e_name"), props.get("eName")
    )
    return startNodeName, endNodeName

# 기존: 간단 이름 캐시
@lru_cache(maxsize=512)
def _reverse_geocode_cached(lon_r, lat_r):
    # ✅ 추가: GPS 신호 없으면 T맵 호출 금지
    if not has_gps_signal():
        return None

    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    params = {
        "coordType": "WGS84GEO",
        "addressType": "A10",
        "lon": lon_r,
        "lat": lat_r,
    }
    for _ in range(2):  # 가벼운 재시도 2회
        try:
            r = http_session().get(TMAP_RG_URL, headers=headers, params=params, timeout=(3, 3))
            r.raise_for_status()
            j = r.json() or {}
            info = j.get("addressInfo") or {}
            # 선호 순서 + 추가 폴백
            name = (
                info.get("adminDong") or
                info.get("legalDong") or
                info.get("dong") or
                info.get("roadName") or
                info.get("fullAddress")
            )
            if name and str(name).strip():
                return str(name).strip()
        except Exception:
            pass
    return None


# === 변경: 라운딩 정밀도 동적 적용 ===
def reverse_geocode_name(lon, lat, round_digits=None):
    if lon is None or lat is None:
        return None
    if round_digits is None:
        round_digits = RG_ROUND_DIGITS_HW if get_is_highway() else RG_ROUND_DIGITS_URBAN
    return _reverse_geocode_cached(round(float(lon), round_digits), round(float(lat), round_digits))

# ★ 통합: 역지오코딩 '풀정보' 캐시 + 동 추출/다수결 유틸
@lru_cache(maxsize=4096)
def _reverse_geocode_info_cached(lon_r, lat_r):
    # ✅ 추가: GPS 신호 없으면 T맵 호출 금지
    if not has_gps_signal():
        return {}

    try:
        headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
        params = {
            "coordType": "WGS84GEO",
            "addressType": "A10",
            "lon": lon_r,
            "lat": lat_r,
        }
        r = http_session().get(TMAP_RG_URL, headers=headers, params=params, timeout=(3, 3))
        r.raise_for_status()
        j = r.json() or {}
        info = j.get("addressInfo") or {}
        return {
            "legalDong": info.get("legalDong"),
            "adminDong": info.get("adminDong") or info.get("dong"),
            "roadName":  info.get("roadName"),
            "fullAddress": info.get("fullAddress"),
        }
    except Exception:
        return {}

def reverse_geocode_info(lon, lat, round_digits=None):
    if lon is None or lat is None:
        return {}
    if round_digits is None:
        round_digits = RG_ROUND_DIGITS_HW if get_is_highway() else RG_ROUND_DIGITS_URBAN
    return _reverse_geocode_info_cached(round(float(lon), round_digits),
                                        round(float(lat), round_digits))

def _pick_best_dong(info_dict):
    # ★ 행정동 우선(그다음 법정동)
    a = (info_dict or {}).get("adminDong")
    l = (info_dict or {}).get("legalDong")
    for v in (a, l):
        if v and isinstance(v, str) and v.strip():
            return v.strip()
    return None

def _dong_at(lon, lat):
    """오버라이드 우선 적용 뒤 역지오코딩."""
    if lon is None or lat is None:
        return None
    ov = _override_name(float(lon), float(lat))
    if ov:
        return ov
    info = reverse_geocode_info(lon, lat)
    return _pick_best_dong(info)

def _dong_majority_along(seg, base_idx, forward_step, base_lon, base_lat):
    """
    폴리라인을 따라 ±지점들의 '동'을 수집해 다수결.
    (변경) 샘플 거리: ±40/100/200m
    """
    # 0m는 현위치
    coords = [(base_lon, base_lat)]

    # ±40/100/200 m (경계 튐 완화)
    for d in RG_MAJ_DIST:
        # 앞쪽
        _, f = _walk_along_polyline(seg, base_idx,  forward_step,  d)
        # 뒤쪽
        _, b = _walk_along_polyline(seg, base_idx, -forward_step,  d)
        if b: coords.append((b[0], b[1]))
        if f: coords.append((f[0], f[1]))

    votes = []
    for lo, la in coords:
        nm = _dong_at(lo, la)
        if nm: votes.append(nm)

    if not votes:
        return None

    # 다수결
    best, cnt = None, 0
    for v in set(votes):
        c = votes.count(v)
        if c > cnt:
            best, cnt = v, c

    # 동률이면 현위치 동 우선
    here = _dong_at(base_lon, base_lat)
    if here and votes.count(here) == cnt:
        return here
    return best

def _dominant_dong(*dongs):
    cand = [d for d in dongs if d]
    if not cand:
        return None
    best, cnt = None, 0
    for d in set(cand):
        c = cand.count(d)
        if c > cnt:
            best, cnt = d, c
    return best or cand[0]

# --- CPU usage helpers (lightweight) -----------------------------------
def _read_proc_stat():
    """Returns (idle_all, total) from /proc/stat or None if not available."""
    try:
        with open("/proc/stat", "r") as f:
            line = f.readline()
        parts = line.split()
        if not parts or parts[0] != "cpu":
            return None
        nums = list(map(int, parts[1:]))
        # user nice system idle iowait irq softirq steal guest guest_nice ...
        user=nums[0] if len(nums)>0 else 0
        nice=nums[1] if len(nums)>1 else 0
        system=nums[2] if len(nums)>2 else 0
        idle=nums[3] if len(nums)>3 else 0
        iowait=nums[4] if len(nums)>4 else 0
        irq=nums[5] if len(nums)>5 else 0
        softirq=nums[6] if len(nums)>6 else 0
        steal=nums[7] if len(nums)>7 else 0
        idle_all = idle + iowait
        non_idle = user + nice + system + irq + softirq + steal
        total = idle_all + non_idle
        return (idle_all, total)
    except Exception:
        return None

def _cpu_metrics(proc_t0, wall_t0, sys0):
    """
    Returns (proc_core_pct, proc_total_pct, sys_pct).
    - proc_core_pct: 한 코어=100% 기준 프로세스 사용률
    - proc_total_pct: 모든 코어 합산=100% 기준 프로세스 사용률
    - sys_pct: 시스템 전체 CPU 사용률
    """
    wall_dt = max(1e-6, time.perf_counter() - wall_t0)
    proc_dt = max(0.0, time.process_time() - proc_t0)
    ncpu = os.cpu_count() or 1

    # 한 코어 100% 기준(리눅스 top의 per-process %CPU와 유사; 멀티스레드면 100%↑ 가능)
    proc_core_pct = (proc_dt / wall_dt) * 100.0
    # 모든 코어 총합 100% 기준(멀티코어에서도 최대 100)
    proc_total_pct = (proc_dt / wall_dt) * 100.0 / ncpu
    if proc_total_pct > 100.0: proc_total_pct = 100.0

    # 시스템 전체 CPU: /proc/stat 델타
    sys_pct = None
    try:
        sys1 = _read_proc_stat()
        if sys0 and sys1:
            idle0, tot0 = sys0; idle1, tot1 = sys1
            d_idle = max(0, idle1 - idle0); d_tot = max(1, tot1 - tot0)
            sys_pct = (1.0 - (d_idle / d_tot)) * 100.0
    except Exception:
        sys_pct = None

    return round(proc_core_pct, 1), round(proc_total_pct, 1), (round(sys_pct, 1) if sys_pct is not None else None)

# ----- 내부 상태 캐시 -----
_last_result = {"ts": 0.0, "lat": None, "lon": None, "payload": None}
_dong_cache = {}          # (lon,lat)->dong 문자열 캐시(라운딩 키)
_name_cache = {}          # (poly_id, idx, fwd)->(start,end,dominant) 캐시(선택)

# ----- 도우미: 근사 거리(소구면 equirectangular) -----
def _approx_dist_m(lat1, lon1, lat2, lon2):
    # 위경도 (deg) → 근사 m; 소구간에서 하버사인보다 빠름
    DEG2RAD = math.pi/180.0
    x = (lon2 - lon1) * DEG2RAD * math.cos((lat1 + lat2) * 0.5 * DEG2RAD)
    y = (lat2 - lat1) * DEG2RAD
    return 6371000.0 * math.sqrt(x*x + y*y)

def _round_key(x, nd=4):  # 캐시 키 간단 라운딩
    return None if x is None else round(float(x), nd)

def _segment_representative(seg):
    # 대표점: 빠르게 first/last 평균(centroid보다 저렴)
    if not seg: return None
    a = seg[0]; b = seg[-1]
    # seg의 point는 [lon,lat] 또는 [x,y] 가정
    lon = (a[0]+b[0]) * 0.5
    lat = (a[1]+b[1]) * 0.5
    return (lat, lon)

def _decide_stride(dist_m):
    if dist_m <= 300: return STRIDE_NEAR_M
    if dist_m <= 900: return STRIDE_MID_M
    return STRIDE_FAR_M

def _segment_min_dist_strided(seg, lat, lon, stride_m, max_pts=MAX_POINTS_PER_SEG):
    # 폴리라인 점들 간격을 stride_m 근사로 샘플링하여 최소 거리 계산
    # seg: [[lon,lat], ...]
    if not seg: return float('inf'), None, None
    n = len(seg)
    if n == 1:
        p = seg[0]
        return _approx_dist_m(lat, lon, p[1], p[0]), 0, p

    # 누적거리 기반 샘플링
    sampled = []
    last = seg[0]
    sampled.append((0, last))
    walked = 0.0
    for i in range(1, n):
        cur = seg[i]
        d = _approx_dist_m(last[1], last[0], cur[1], cur[0])
        walked += d
        if walked >= stride_m:
            sampled.append((i, cur))
            walked = 0.0
            if len(sampled) >= max_pts: break
        last = cur
    if sampled[-1][0] != n-1:
        sampled.append((n-1, seg[-1]))

    best = float('inf'); best_idx = None; best_pt = None
    for idx, p in sampled:
        d = _approx_dist_m(lat, lon, p[1], p[0])
        if d < best:
            best = d; best_idx = idx; best_pt = p
        # 조기 중단: 매우 근접하면 더 볼 필요 없음
        if best <= 6.0: break
    return best, best_idx, best_pt

def _select_candidates(
    features,
    lat, lon,
    topk=CANDIDATE_TOPK,
    radius_m=CANDIDATE_RADIUS_M,
    heading_rad=None,      # 옵션: 차량 진행방향(라디안)
    speed_mps=None         # 옵션: 차량 속도(m/s)
):
    """
    반환: [(distance, feature, coords_list), ...]
      - distance는 '차량 ↔ 폴리라인 최소 수직거리(m)'의 정밀값
      - 방향 가중(차량 헤딩 vs 세그먼트 진행 방향) 적용
      - 속도 기반 동적 반경(너무 넓거나 좁지 않게 캡핑) 적용
    """
    import heapq
    if not features:
        return []

    # ----- 동적 반경(기본 반경 상한 안에서 유연 조절) -----
    # 0 m/s → 200 m, 30 m/s(≈108km/h) → 500 m (상한은 기존 radius_m)
    if speed_mps is not None:
        dyn_r = 200.0 + 10.0 * abs(float(speed_mps))   # 200 ~ 500+
        dyn_r = min(float(radius_m), max(150.0, min(dyn_r, 600.0)))
    else:
        dyn_r = float(radius_m)
    pad_m = max(30.0, 0.20 * dyn_r)  # coarse 여유 패드

    def _longest_seg_mid_latlon(coords_list):
        """여러 세그 중 가장 긴 세그먼트의 '중간점(lat,lon)'을 대표점으로."""
        best_len, best_seg = -1.0, None
        for seg in coords_list:
            if not seg or len(seg) < 2:
                continue
            length, prev = 0.0, None
            for lon_i, lat_i in seg:
                if prev is not None:
                    length += _approx_dist_m(prev[1], prev[0], lat_i, lon_i)
                prev = (lon_i, lat_i)
            if length > best_len:
                best_len, best_seg = length, seg
        if not best_seg:
            return None
        mid = best_seg[len(best_seg) // 2]
        return (mid[1], mid[0])  # (lat, lon)

    cand_heap = []  # (score, dist_m, feature, coords_list)

    for f in features:
        geom = f.get("geometry", {}) or {}
        coords_list = segments_from_coords(geom.get("coordinates", []))
        if not coords_list:
            continue

        # 1) Coarse: 대표점 거리로 반경 컷 (가장 긴 세그먼트의 중간점 사용, 실패 시 기존 대표점 폴백)
        rep = _longest_seg_mid_latlon(coords_list) or _segment_representative(coords_list[0])
        if not rep:
            continue
        d_coarse = _approx_dist_m(lat, lon, rep[0], rep[1])
        if d_coarse > (dyn_r + pad_m):
            continue

        # 2) Fine: 폴리라인 '정확한' 최소 수직거리(모든 세그먼트 중 최솟값)
        best_d = float('inf')
        best_seg = None
        best_idx = -1
        best_t = 0.0

        for seg in coords_list:
            d, idx, t = polyline_min_dist_m(lat, lon, seg)
            if d < best_d:
                best_d, best_seg, best_idx, best_t = d, seg, idx, t

        if not math.isfinite(best_d):
            continue

        # 3) 진행방향 가중: 차량 헤딩과 세그먼트 진행방향이 유사할수록 점수 ↓
        fac_dir = 1.0
        if heading_rad is not None and best_seg is not None and best_idx >= 0:
            seg_brg_deg = _seg_bearing_for_idx(best_seg, best_idx)  # 0~360°
            if seg_brg_deg is not None:
                seg_rad = math.radians(seg_brg_deg)
                dtheta = abs(((heading_rad - seg_rad + math.pi) % (2 * math.pi)) - math.pi)  # 0~π
                fac_dir = 0.3 + 0.7 * (max(0.0, math.cos(dtheta)) ** 2)  # 0.3~1.0

        score = best_d / (1e-6 + fac_dir)

        # 후속 단계에서 사용할 수 있도록 properties에 저장
        props = f.get("properties", {}) or {}
        props["distance_m_calc"] = float(best_d)
        props["cand_score"] = float(score)
        props["best_seg_idx"] = int(best_idx)
        props["best_t"] = float(best_t)
        f["properties"] = props

        heapq.heappush(cand_heap, (score, best_d, f, coords_list))
        if len(cand_heap) > (topk * 4):  # 메모리/속도 절충(여유 버퍼)
            cand_heap = heapq.nsmallest(topk, cand_heap)

    if not cand_heap:
        return []
    top = heapq.nsmallest(topk, cand_heap, key=lambda x: x[0])

    # 기존 호환: (distance, feature, coords_list)
    return [(d, f, cl) for (_, d, f, cl) in top]


def _maybe_reuse_result(lat, lon):
    now = time.time()
    lr  = _last_result
    if lr["payload"] is None: return None
    if (now - lr["ts"]) > REUSE_WINDOW_S: return None
    if lr["lat"] is None or lr["lon"] is None: return None
    if _approx_dist_m(lat, lon, lr["lat"], lr["lon"]) > MIN_MOVE_M: return None
    return lr["payload"]

def _store_last(lat, lon, payload):
    _last_result["ts"]  = time.time()
    _last_result["lat"] = lat
    _last_result["lon"] = lon
    _last_result["payload"] = payload

def _adaptive_interval(veh_speed_mps):
    if veh_speed_mps is None: return ADAPT_MAX_INTERVAL_S
    if veh_speed_mps >= SPEED_FAST_THRESHOLD: return ADAPT_MIN_INTERVAL_S
    if veh_speed_mps <= SPEED_SLOW_THRESHOLD: return ADAPT_MAX_INTERVAL_S
    # 선형 보간
    r = (veh_speed_mps - SPEED_SLOW_THRESHOLD) / (SPEED_FAST_THRESHOLD - SPEED_SLOW_THRESHOLD)
    return ADAPT_MAX_INTERVAL_S + (ADAPT_MIN_INTERVAL_S - ADAPT_MAX_INTERVAL_S) * max(0.0, min(1.0, r))

# ----------------------- Producer / Consumer ------------------------
_fetch_q   = queue.Queue(maxsize=1)   # 최신만 유지 (덮어쓰기)
_result_q  = queue.Queue(maxsize=1)

def traffic_fetcher(stop_evt):
    """HTTP fetch 전담(저우선). 간격은 '밀리초'로만 해석한다."""
    try:
        os.nice(10)
    except Exception:
        pass

    # === 설정: 밀리초 단위 (기본 120000ms = 2분) ===
    STRICT_MS = True  # True면 값은 반드시 ms로만 해석(120000=120초). 실수로 120 같은 초 입력을 막음.
    _interval_cfg = globals().get("TRAFFIC_UPDATE_INTERVAL_MS", 120_000)
    try:
        interval_ms = int(float(_interval_cfg))
    except Exception:
        interval_ms = 120_000
    if not STRICT_MS and interval_ms < 1_000:
        interval_ms *= 1_000  # (옵션) 초→ms 보정. STRICT_MS=True면 미사용.

    # 이동 트리거를 쓰고 싶으면 True로(기본은 '정확히 간격'만)
    USE_MOVE_TRIGGER = False
    MOVE_THRESH_M = 20.0

    # 시간을 ms로 다룬다
    tmono_ms = lambda: time.monotonic_ns() // 1_000_000

    last_latlon = (None, None)
    last_fetch_ms = tmono_ms() - interval_ms  # 시작 직후 1회 바로 수행되도록
    prev_fetch_ms = None

    while not stop_evt.is_set():

        # ✅ 추가: 신호 없으면 대기/스킵 (get_current_gps() 폴백 좌표도 쓰지 않음)
        if not has_gps_signal():
            if stop_evt.wait(1.0):
                break
            continue

        # ✅ 추가: 프로파일이 티맵이 아니면 통신 금지
        if not is_tmap_traffic_profile():
            if stop_evt.wait(1.0):
                break
            continue

        lat, lon = get_current_gps()
        if lat is None or lon is None:
            if stop_evt.wait(1.0):
                break
            continue

        now_ms = tmono_ms()

        moved_enough = False
        if USE_MOVE_TRIGGER:
            moved_enough = (
                last_latlon[0] is None
                or _approx_dist_m(lat, lon, last_latlon[0], last_latlon[1]) >= MOVE_THRESH_M
            )

        aged_out = (now_ms - last_fetch_ms) >= interval_ms

        if not (moved_enough or aged_out):
            # 남은 시간(ms)을 계산해 최대 1000ms까지만 쪼개어 대기
            wait_left_ms = (last_fetch_ms + interval_ms) - now_ms
            wait_for_s = max(0.0, min(1.0, wait_left_ms / 1000.0))
            if stop_evt.wait(wait_for_s):
                break
            continue

        # === Fetch ===
        t0 = time.perf_counter()
        try:
            data = fetch_traffic(lat, lon)
            fetch_ms = int((time.perf_counter() - t0) * 1000)
            reason = "interval" if aged_out else "move"
        except Exception as e:
            fetch_ms = int((time.perf_counter() - t0) * 1000)
            data = {"features": [], "error": str(e)}
            reason = "error"

        # feature 슬림화(안전하게)
        try:
            feats = (data or {}).get("features", []) or []
            data = {"features": _prefilter_features_for_queue(feats, lat, lon)} if feats else {"features": []}
        except Exception:
            data = {"features": []}

        # 최신만 유지
        while not _fetch_q.empty():
            try:
                _fetch_q.get_nowait()
            except queue.Empty:
                break

        # 로그/메타용 시간 계산 (모두 ms)
        prev_ms = last_fetch_ms
        last_fetch_ms = now_ms  # 성공/실패 모두 같은 주기로: 정확히 interval_ms 뒤에 재시도
        since_last_ms = 0 if prev_ms is None else max(0, now_ms - prev_ms)
        next_left_ms = max(0, (last_fetch_ms + interval_ms) - tmono_ms())

        feats_len = len(data.get("features", []) or [])

        print(
            "[TrafficFetch] ts={ts} reason={reason} lat={lat:.6f} lon={lon:.6f} "
            "fetchMs={fetch}ms intervalMs={ival}ms (~{ival_s:.2f}s) "
            "sinceLast={since}ms (~{since_s:.2f}s) nextIn={next}ms (~{next_s:.2f}s) "
            "features={feats}".format(
                ts=datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                reason=reason, lat=lat, lon=lon, fetch=fetch_ms,
                ival=interval_ms, ival_s=interval_ms/1000.0,
                since=since_last_ms, since_s=since_last_ms/1000.0,
                next=next_left_ms, next_s=next_left_ms/1000.0,
                feats=feats_len
            )
        )

        _fetch_q.put({
            "lat": lat, "lon": lon, "data": data, "fetchMs": fetch_ms,
            "ts": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
            "reason": reason,
            "intervalMs": interval_ms,
            "sinceLastMs": since_last_ms,
            # ★ 패킷 신선도 계산을 위한 monotonic 타임스탬프 추가
            "mono": time.monotonic(),
        })

        last_latlon = (lat, lon)
        _soft_housekeeping(force=False)

        # 루프 폴링(가벼운 휴식). 중단 신호 시 즉시 탈출
        if stop_evt.wait(0.5):
            break

def traffic_processor(stop_evt):
    """CPU 연산 전담(저우선/예산 가드) + 객체 정리/하우스키핑 통합."""
    import gc

    GC_HEAVY_PROC_MS = 200
    GC_HEAVY_FEATURES = 1500

    try:
        os.nice(10)
    except Exception:
        pass

    global latest_traffic
    while not stop_evt.is_set():
        loop_t0 = time.perf_counter()
        proc_t0 = time.process_time()
        sys0    = _read_proc_stat()
        wall_t0 = time.perf_counter()

        try:
            _soft_housekeeping(force=False)
        except Exception:
            pass

        # 최신 fetch 수신(없으면 잠깐 대기)
        try:
            pkt = _fetch_q.get(timeout=0.5)
        except queue.Empty:
            try:
                _soft_housekeeping(force=False)
            except Exception:
                pass
            time.sleep(0.2)
            continue

        # ==== ★ 여기부터는 반드시 패킷 좌표 사용! ====
        lat = pkt.get("lat")
        lon = pkt.get("lon")
        if lat is None or lon is None:
            # 패킷 이상 → 스킵
            time.sleep(0.2)
            continue

        fetch_mono = pkt.get("mono")
        fetch_reason = pkt.get("reason", "-")
        fetch_ms = int(pkt.get("fetchMs", 0))

        data     = pkt.get("data", {}) or {}
        features = data.get("features", []) or []
        pkt = None  # 참조 해제

        # (옵션) 스테일 패킷/위치 이탈 방지
        try:
            now_mono = time.monotonic()
            pkt_age_ms = None if fetch_mono is None else int((now_mono - fetch_mono) * 1000)
        except Exception:
            pkt_age_ms = None

        # 현재 GPS와 너무 멀어졌으면(100m↑) 패킷 폐기
        try:
            cur_lat, cur_lon = get_current_gps()
            far_away = (cur_lat is not None and cur_lon is not None and
                        _approx_dist_m(lat, lon, cur_lat, cur_lon) > 100.0)
        except Exception:
            far_away = False

        if pkt_age_ms is not None and pkt_age_ms > 3000:
            # 3초 넘게 지난 패킷은 버림(주행 중 좌표 불일치 방지)
            continue
        if far_away:
            # 현재 위치와 100m↑ 벌어지면 버림
            continue

        # 후보 축소(패킷 좌표 기준)
        t_proc0 = time.perf_counter()
        # 후보 축소(패킷 좌표 기준)
        t_proc0 = time.perf_counter()

        # 추가: 차량 헤딩(°→rad), 속도(m/s) 추출
        try:
            _hdg = last_gps_status.get("heading")
            heading_rad = math.radians(float(_hdg)) if _hdg is not None else None
        except Exception:
            heading_rad = None
        try:
            speed_mps = float(last_gps_status.get("speed") or 0.0) / 3.6
        except Exception:
            speed_mps = None

        cand = _select_candidates(
            features, lat, lon,
            topk=CANDIDATE_TOPK,
            radius_m=CANDIDATE_RADIUS_M,
            heading_rad=heading_rad,
            speed_mps=speed_mps
        )

        if not cand:
            proc_ms = int((time.perf_counter() - t_proc0) * 1000)
            total_ms = int((time.perf_counter() - loop_t0) * 1000)
            p_core, p_tot, s_pct = _cpu_metrics(proc_t0, loop_t0, sys0)

            payload = {
                "features": [{
                    "speed": None,
                    "nearestSpeed": None,
                    "congestion": 0,
                    "roadType": None,
                    "updateTime": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                    "distance": None,          # (기존) 차량→도로 오프셋 m
                    "segmentDistance": None,   # (신규) 구간 길이 m
                    "offsetM": None,           # (신규) 오프셋 m (distance와 동일 의미, 명확표기)
                    "startNodeName": "-",
                    "endNodeName": "-",
                    "localDong": "-",
                    "execMs": total_ms,
                    "fetchMs": fetch_ms,
                    "procMs": proc_ms,
                }],
                "meta": {
                    "reason": "no_candidates",
                    "fetchReason": fetch_reason,
                    "pktAgeMs": pkt_age_ms,
                    "startedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                    "fetchMs": fetch_ms, "procMs": proc_ms, "totalMs": total_ms,
                    "featuresCount": len(features),
                    "cpu": {"procCorePct": p_core, "procTotalPct": p_tot, "sysPct": s_pct}
                }
            }
            payload = _ensure_location_fields(payload, lat, lon,
                         prev_payload = latest_traffic if isinstance(latest_traffic, dict) else None)
            latest_traffic = payload
            _store_last(lat, lon, payload)

            try:
                if (total_ms > GC_HEAVY_PROC_MS) or (len(features) > GC_HEAVY_FEATURES):
                    gc.collect()
                features = None
                cand = None
                _soft_housekeeping(force=False)
            except Exception:
                pass

            # 속도 기반 적응형 슬립
            try:
                v_mps = float(last_gps_status.get("speed") or 0.0) / 3.6
            except Exception:
                v_mps = 0.0
            time.sleep(_adaptive_interval(v_mps))
            continue

        # 통계 계산
        weighted_speed_sum = 0.0
        congestion_counts = {0:0.0,1:0.0,2:0.0,3:0.0,4:0.0}
        road_type_counts = {}
        total_weight = 0.0

        global_min_dist = float('inf')
        best_props = None
        best_seg = None
        best_idx = None

        for d_coarse, f, coords_list in cand:
            props = f.get("properties", {}) or {}
            seg = coords_list[0]
            stride = _decide_stride(d_coarse)
            dmin, idx, _pt = _segment_min_dist_strided(seg, lat, lon, stride_m=stride)

            if dmin <= 1000.0:
                w = 1.0 / (dmin + 1.0)
                total_weight += w
                sp = props.get("speed")
                if sp is not None:
                    try: weighted_speed_sum += float(sp)*w
                    except: pass
                cg = props.get("congestion")
                if cg in congestion_counts: congestion_counts[cg] += w
                rt = props.get("roadType")
                if rt: road_type_counts[rt] = road_type_counts.get(rt, 0.0) + w

                if dmin < global_min_dist:
                    global_min_dist = dmin
                    best_props = props; best_seg = seg; best_idx = idx

            if int((time.perf_counter() - t_proc0)*1000) > CPU_BUDGET_MS:
                break

        avg_speed = None; max_congestion = None; most_common_road_type = None
        if total_weight > 0.0:
            avg_speed = round(weighted_speed_sum / total_weight, 2)
            max_congestion = max(congestion_counts.items(), key=lambda x: x[1])[0]
            if road_type_counts:
                most_common_road_type = max(road_type_counts.items(), key=lambda x: x[1])[0]

        # ▼ TMAP가 준 세그먼트 길이(있을 때만 사용) - distance → segmentDistance 로 변경
        seg_len_m = None
        if best_props is not None:
            try:
                seg_len_m = float(
                    best_props.get("segmentDistance")
                    or best_props.get("distance")
                    or best_props.get("length")
                    or best_props.get("dist")
                )
            except Exception:
                seg_len_m = None

        # 지명화(★ 변경: 스냅 + 진행방향 앞쪽 점을 역지오 기준으로 사용)
        start_name = None; end_name = None; local_dong = None
        name_t0 = time.perf_counter()
        if best_seg is not None and best_idx is not None and int((time.perf_counter()-t_proc0)*1000) <= CPU_BUDGET_MS:
            try:
                gps_heading = last_gps_status.get("heading")
            except Exception:
                gps_heading = None
            seg_brg = _seg_bearing_for_idx(best_seg, best_idx)
            forward_step = +1
            if gps_heading is not None and seg_brg is not None:
                diff = abs(seg_brg - float(gps_heading)) % 360.0
                diff = diff if diff <= 180.0 else 360.0 - diff
                forward_step = +1 if diff <= 90.0 else -1

            # 스냅 좌표 (앞쪽 RG_AHEAD_M m)
            snap_lon, snap_lat = _snap_on_segment(best_seg, best_idx, forward_step, ahead_m=RG_AHEAD_M)
            if snap_lon is None or snap_lat is None:
                snap_lon, snap_lat = (lon, lat)

            rk = (_round_key(snap_lon, 4), _round_key(snap_lat, 4))
            if rk in _dong_cache:
                local_dong = _dong_cache[rk]
            else:
                local_dong = _dong_at(snap_lon, snap_lat)
                _dong_cache[rk] = local_dong

            prop_s, prop_e = (None, None)
            if best_props and int((time.perf_counter() - name_t0)*1000) <= NAME_BUDGET_MS:
                prop_s, prop_e = _pick_node_names_from_props(best_props)

            dominant = None
            if int((time.perf_counter() - name_t0)*1000) <= NAME_BUDGET_MS:
                dominant = _dong_majority_along(best_seg, best_idx, forward_step, snap_lon, snap_lat)

            start_name = (local_dong or prop_s or dominant)
            end_name   = (prop_e or dominant or local_dong)

        if local_dong is None:
            if int((time.perf_counter()-t_proc0)*1000) <= (CPU_BUDGET_MS + NAME_BUDGET_MS):
                local_dong = reverse_geocode_name(lon, lat)

        proc_ms  = int((time.perf_counter() - t_proc0)*1000)
        total_ms = int((time.perf_counter() - loop_t0)*1000)
        p_core, p_tot, s_pct = _cpu_metrics(proc_t0, loop_t0, sys0)

        min_dist_log = "-" if global_min_dist == float('inf') else str(round(global_min_dist))
        best_spd_log = best_props.get("speed") if best_props else None

        # ▼ 세그먼트(구간) 길이 로그 값 준비
        seg_len_log = "-"
        try:
            if best_props is not None:
                _seg = (
                        best_props.get("segmentDistance")
                        or best_props.get("distance")
                        or best_props.get("length")
                        or best_props.get("dist")
                )
                if _seg is not None:
                    _seg = float(_seg)
                    if math.isfinite(_seg):
                        seg_len_log = str(round(_seg))
        except Exception:
            pass
        # distance 속성이 없으면, 선택된 best_seg 전체 길이를 근사 계산(폴백)
        if seg_len_log == "-" and best_seg:
            try:
                _total = 0.0
                for i in range(1, len(best_seg)):
                    lo1, la1 = best_seg[i - 1][0], best_seg[i - 1][1]
                    lo2, la2 = best_seg[i][0], best_seg[i][1]
                    _total = _approx_dist_m(la1, lo1, la2, lo2)
                if _total > 0:
                    seg_len_log = str(round(_total))
            except Exception:
                pass

        payload = {
            "features": [{
                "speed": avg_speed,
                "nearestSpeed": best_spd_log,
                "congestion": max_congestion,
                "roadType": most_common_road_type,
                "updateTime": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                "distance": None if global_min_dist == float('inf') else round(global_min_dist),
                "segmentDistance": seg_len_m,  # (신규) 구간 길이 m
                "offsetM": None if global_min_dist == float('inf') else round(global_min_dist),
                # (신규) 오프셋 m
                "startNodeName": start_name or "-",
                "endNodeName": end_name or (local_dong or "-"),
                "localDong": local_dong or "-",
                "execMs": total_ms,
                "fetchMs": fetch_ms,
                "procMs": proc_ms,
            }],
            "meta": {
                "reason": "ok",
                "fetchReason": fetch_reason,
                "pktAgeMs": pkt_age_ms,
                "startedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                "fetchMs": fetch_ms, "procMs": proc_ms, "totalMs": total_ms,
                "featuresCount": len(features),
                "cpu": {"procCorePct": p_core, "procTotalPct": p_tot, "sysPct": s_pct}
            }
        }

        prev_payload = latest_traffic if isinstance(latest_traffic, dict) else None
        # ★ 변경: ensure 시 현 GPS 우선(패킷 지연 보정)
        payload = _ensure_location_fields(payload,
                                          cur_lat if cur_lat is not None else lat,
                                          cur_lon if cur_lon is not None else lon,
                                          prev_payload=prev_payload)

        latest_traffic = payload
        _store_last(lat, lon, payload)

        print(f"[Traffic] {datetime.now(KST).strftime('%H:%M:%S')} OK "
              f"fetchMs={fetch_ms}ms procMs={proc_ms}ms totalMs={total_ms}ms "
              f"cpu(procCore%={p_core} procTot%={p_tot} sys%={s_pct}) "
              f"feats={len(features)} cand={len(cand)} "
              f"avgSpeed={avg_speed} nearestSpeed={best_spd_log} minDist={min_dist_log}m "
              f"segmentDistance={seg_len_log}m "
              f"pktAgeMs={pkt_age_ms} reason={fetch_reason}")

        # 정리
        try:
            feats_cnt = len(features)
        except Exception:
            feats_cnt = 0
        features = None; cand = None; best_seg = None; best_props = None
        road_type_counts = None; congestion_counts = None

        try:
            if (total_ms > GC_HEAVY_PROC_MS) or (feats_cnt > GC_HEAVY_FEATURES):
                gc.collect()
            _soft_housekeeping(force=False)
        except Exception:
            pass

        # 속도 기반 적응형 주기
        try:
            v_mps = float(last_gps_status.get("speed") or 0.0) / 3.6
        except Exception:
            v_mps = 0.0
        time.sleep(_adaptive_interval(v_mps))

# ----------------------- 통합 업데이터(시동/종료용) -----------------------
def start_traffic_pipeline():
    stop_evt = threading.Event()
    t1 = threading.Thread(target=traffic_fetcher,   args=(stop_evt,), daemon=True)
    t2 = threading.Thread(target=traffic_processor, args=(stop_evt,), daemon=True)
    t1.start(); t2.start()
    return stop_evt, (t1, t2)

def stop_traffic_pipeline(stop_evt, threads):
    stop_evt.set()
    for th in threads:
        try: th.join(timeout=1.0)
        except: pass

# ------------------ 교통 기반 권고 (get_is_highway() 고정 사용) ------------------
# === TMAP 표/규칙 적용용 하드 캡(절대상한) ===
ABS_MINTR_MAX = 2.40
ABS_GDF_MAX   = 2.20

# 도로유형 기본값 (신선도 감쇠 시 복귀 기준)
URBAN_MINTR_BASE = 1.40
HW_MINTR_BASE    = 1.65

# =================================== [시작] ================================= #
from datetime import datetime, timezone, timedelta
KST = timezone(timedelta(hours=9))

"""
def decide_params_from_traffic(tr):
   
    # -------------------- 안전 상수 --------------------
    ABS_MINTR_MIN, ABS_MINTR_MAX = 0.50, 3.00
    ABS_GDF_MIN,   ABS_GDF_MAX   = 1.00, 2.50
    URBAN_MINTR_BASE, HW_MINTR_BASE = 1.20, 1.45

    # -------------------- 폴백 유틸/환경 --------------------
    def _safe_call(fn, default=None, *a, **k):
        try: return fn(*a, **k)
        except Exception: return default

    def load_params():
        # 외부 Params가 있으면 교체해서 사용
        lp = _safe_call(globals().get, {}, "load_params")
        if callable(lp):
            try:
                got = lp()
                if isinstance(got, dict): return got
            except Exception:
                pass
        # 기본값 (UserAccelBoostPct 제거)
        # Equinox 1.6D 에 맞춘 살짝 온건한 기본치(너무 공격적이지 않게)
        return dict(
            TmapGdfGain=1.18,            # df 게인 살짝 보수
            TmapMinTRShift=-0.25,        # 기본 minTR 약간 낮춤(디젤 반응 보완)
            TmapAggrBias=1,              # 전체 공격성 바이어스 완화(기본 2 → 1)
            TmapAgileGain=1.12,          # 민첩 프리-스케일 약간 상향(디젤 스풀 보완)
            DistanceAdvanceRatio=0       # -40~+40 (%)  ← 범위 주석 업데이트
        )

    def get_is_highway():
        fn = globals().get("get_is_highway")
        return bool(_safe_call(fn, False))

    def _compute_pedal_overrides():
        fn = globals().get("_compute_pedal_overrides")
        ped = _safe_call(fn, {}) or {}
        # 기본 베이스(이후 상황별로 하한 상향)
        ped.setdefault("GlideAggressiveness", "0.50")
        ped.setdefault("JerkLimit", "3.00")
        ped.setdefault("AgilityBump", "0.02")
        return ped

    def _compute_dyntr_overrides(is_hw):
        fn = globals().get("_compute_dyntr_overrides")
        dyn = _safe_call(fn, {"DynTRCap":"auto" if is_hw else "city_bias"}, bool(is_hw))
        return dyn or {"DynTRCap":"auto" if is_hw else "city_bias"}

    def get_congestion_text(c):
        fn = globals().get("get_congestion_text")
        return _safe_call(fn, {0:"자료없음",1:"원활",2:"서행",3:"지체",4:"정체"}.get(int(c or 0), "자료없음"), c)

    def get_road_type_text(rt):
        fn = globals().get("get_road_type_text")
        if callable(fn):
            return _safe_call(fn, "-", rt)
        # 폴백
        s = (str(rt or "")).lower()
        if any(k in s for k in ("exp","hw","고속","ic","jc")): return "고속도로"
        return "일반도로" if s else "-"

    def _get_user_boost_pct():
        # 사용자 부스트는 제거했지만, 외부 호출 대비 안전용(항상 0 반환)
        return 0

    DRIVER_PROFILE = globals().get("DRIVER_PROFILE", {"brake_sens":None,"accel_sens":None})
    BRAKE_METRICS  = globals().get("BRAKE_METRICS", {"freq_per_min":None,"score":None})
    last_gps_status = globals().get("last_gps_status", {"speed":0.0})

    P = load_params()  # ★ 캐시(1회)

    # -------------------- 보조 함수 --------------------
    def clip(x, lo, hi):
        try: x = float(x)
        except Exception: return float(lo)
        return min(hi, max(lo, x))

    def _to_congestion_code(v):
        mapping = {"자료없음":0, "원활":1, "서행":2, "지체":3, "정체":4}
        if isinstance(v, (int, float)):
            try: return int(v)
            except Exception: return 0
        if isinstance(v, str):
            s = v.strip()
            if s.isdigit(): return int(s)
            return mapping.get(s, 0)
        return 0

    # 외부 타임존 의존(프로젝트 전역) 가정
    from datetime import datetime
    try:
        KST = globals().get("KST")
    except Exception:
        KST = None

    def _secs_since_update(ts_str):
        if not ts_str or not KST: return None
        try:
            dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST)
            return max(0, int((datetime.now(KST) - dt).total_seconds()))
        except Exception:
            return None

    def _speed_congestion(speed_kph, is_hw):
        if speed_kph is None: return 0
        v = max(0.0, float(speed_kph))
        if is_hw:
            return 1 if v>=90 else 2 if v>=60 else 3 if v>=30 else 4
        else:
            return 1 if v>=40 else 2 if v>=25 else 3 if v>=15 else 4

    # "264m", "0.26 km", "1,200 m" → 미터 숫자
    def to_meters(v):
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        s = str(v).strip().lower()
        if not s:
            return None
        s = s.replace(",", "")
        import re
        m = re.match(r'^(-?\d+(?:\.\d+)?)(?:\s*(m|km|미터|킬로미터))?$', s)
        if not m:
            return None
        num = float(m.group(1))
        unit = (m.group(2) or 'm').lower()
        if unit in ('m', '미터'):
            return num
        if unit in ('km', '킬로미터'):
            return num * 1000.0
        return num

    def fmt_m(x):
        try:
            n = int(max(1, round(float(x))))
            return f"{n}m"
        except Exception:
            return "-"

    # 공격성 매핑(리밸런싱용)
    def _aggr_from_mintr(mintr): return clip((2.2 - float(mintr)) / 1.2, 0.0, 1.0)
    def _aggr_from_df(df):       return clip((float(df) - 1.0) / 0.8, 0.0, 1.0)
    def _mintr_from_aggr(a):     return clip(2.2 - 1.2*clip(a,0.0,1.0), ABS_MINTR_MIN, ABS_MINTR_MAX)
    def _df_from_aggr(a):        return clip(1.0 + 0.8*clip(a,0.0,1.0), ABS_GDF_MIN,   ABS_GDF_MAX)

    def _rebalance_mintr_df(minTR, df, w_tr, w_df):
        s = float(w_tr) + float(w_df)
        w_tr, w_df = (w_tr/s, w_df/s) if s>0 else (0.5, 0.5)
        A = 0.5*(_aggr_from_mintr(minTR) + _aggr_from_df(df))
        denom = max(1e-6, (w_tr*w_tr + w_df*w_df) ** 0.5)
        T = clip(A * w_tr / denom, 0.0, 1.0)
        D = clip(A * w_df / denom, 0.0, 1.0)
        return _mintr_from_aggr(T), _df_from_aggr(D)

    def _agile(x, gain):  # df 민첩 프리-스케일
        return 1.0 + gain*(float(x)-1.0)

    # -------------------- 입력 가드 --------------------
    if not tr or not tr.get("features"):
        ped = _compute_pedal_overrides()
        ped.update({"boostSuggestedPct":0,"boostUserPct":0,"boostEffectivePct":0})
        dyn = _compute_dyntr_overrides(bool(get_is_highway()))
        return {
            "minTR":"1.3",
            "globalDfMod":"1.0",
            "accelProfile":"NORMAL","distanceProfile":"MEDIUM",
            "pedal": ped,
            "dyntr": dyn,
            "basis": {"reason":"no_traffic_data"},
            "applyEnabled": False
        }

    f        = tr["features"][0]
    cong_raw = f.get("congestion", 0)
    spd      = f.get("nearestSpeed", None) if f.get("nearestSpeed", None) is not None else f.get("speed", None)
    # 구간 거리(미터). 여러 스키마 키 지원
    seg_raw  = (
        f.get("segmentDistance") or f.get("segment_distance") or
        f.get("sectionDistance") or f.get("section_distance") or
        f.get("linkLength") or f.get("length") or f.get("len") or
        f.get("length_m") or f.get("distance_m")
    )
    seg_m    = to_meters(seg_raw)

    # (신스키마) 종료까지 남은 거리/오프셋도 있으면 보조로
    off_raw  = f.get("offsetM") or f.get("offset") or f.get("distanceToEnd") or f.get("remain") or None
    offset_m = to_meters(off_raw)
    rtyp     = f.get("roadType", None)
    ts       = f.get("updateTime", None)
    sname    = f.get("startNodeName"); ename = f.get("endNodeName")

    # 속도 소스: TMAP 없으면 GPS
    try:
        gps_speed = float((last_gps_status or {}).get("speed", 0.0))
    except Exception:
        gps_speed = 0.0
    has_tmap_speed = isinstance(spd, (int, float))
    speed   = float(spd) if has_tmap_speed else gps_speed
    speed_ok = isinstance(speed, (int, float))

    age_s   = _secs_since_update(ts)
    is_hw   = bool(get_is_highway()) or (get_road_type_text(rtyp) == "고속도로")

    # 구간 거리 기반 근접성 판정/가중
    DIST_NEAR  = 120.0   # m 이하: 전환 임박
    DIST_SHORT = 250.0   # m 미만: 약화
    DIST_LONG  = 1000.0  # m 초과: 약간 강화

    close_ok = True if (seg_m is None) else (seg_m >= DIST_NEAR)
    fresh_ok = (age_s is None) or (age_s <= 300)
    confidence = "high" if (close_ok and fresh_ok and speed_ok) else ("mid" if (int(close_ok)+int(fresh_ok)+int(speed_ok) >= 2) else "low")

    # -------------------- 혼잡 추정 --------------------
    cong_api   = _to_congestion_code(cong_raw)
    cong_speed = _speed_congestion(speed if speed_ok else None, is_hw)
    if (cong_api>=3 and cong_speed<=2) and ((age_s is None) or age_s>60 or not close_ok):
        cong = max(1, cong_speed)   # 과보수 방지
    else:
        cong = max(cong_api, cong_speed)

    # -------------------- 베이스라인 --------------------
    URBAN_TABLE = {
        1: dict(d="MEDIUM", a="SPORT",   min=1.20, min_cap=1.40, df=1.22, df_cap=1.32),
        2: dict(d="MEDIUM", a="NORMAL",  min=1.40, min_cap=1.60, df=1.38, df_cap=1.52),
        3: dict(d="MEDIUM", a="TRAFFIC", min=1.55, min_cap=1.75, df=1.55, df_cap=1.70),
        4: dict(d="LONG",   a="TRAFFIC", min=1.70, min_cap=1.85, df=1.68, df_cap=1.85),
    }
    HW_TABLE = {
        1: dict(d="LONG", a="SPORT",   min=1.45, min_cap=1.65, df=1.38, df_cap=1.50),
        2: dict(d="LONG", a="NORMAL",  min=1.65, min_cap=1.85, df=1.58, df_cap=1.70),
        3: dict(d="LONG", a="TRAFFIC", min=1.85, min_cap=2.00, df=1.78, df_cap=1.95),
        4: dict(d="LONG", a="TRAFFIC", min=2.05, min_cap=2.20, df=1.95, df_cap=2.15),
    }
    table  = HW_TABLE if is_hw else URBAN_TABLE
    choice = table.get(cong, dict(
        d="LONG" if is_hw else "MEDIUM",
        a="NORMAL",
        min=HW_MINTR_BASE if is_hw else URBAN_MINTR_BASE,
        min_cap=1.85 if is_hw else 1.60,
        df=1.45 if is_hw else 1.30,
        df_cap=1.50 if is_hw else 1.40
    ))
    base_min = HW_MINTR_BASE if is_hw else URBAN_MINTR_BASE

    minTR   = float(choice["min"])
    dprof   = choice["d"]
    aprof   = choice["a"]
    df_base = float(choice["df"])
    df_cap_base = float(choice["df_cap"])

    # 혼잡도 소프트캡
    minTR = min(minTR, float(choice["min_cap"]))

    # Equinox 1.6D: 전반 민첩성 소폭 버프(+0.02)
    df_base     += 0.02
    df_cap_base += 0.02

    # (1) 민첩 프리스케일 → (2) 시간 신선도 가중 → (3) 런타임 보정 → (4) 캡
    df_base     = _agile(df_base,     clip(P.get("TmapAgileGain",1.12), 0.8, 1.3))
    df_cap_base = _agile(df_cap_base, clip(P.get("TmapAgileGain",1.12), 0.8, 1.3))
    df = min(df_base, df_cap_base)

    # (2) 시간 가중 × 구간거리 가중
    w_time = 1.0 if (age_s is None or age_s<=60) else max(0.0, min(1.0, (120 - age_s)/120.0))
    if seg_m is None:
        w_seg = 1.0
    elif seg_m < DIST_NEAR:
        w_seg = 0.55
    elif seg_m < DIST_SHORT:
        w_seg = 0.80
    elif seg_m > DIST_LONG:
        w_seg = 1.08
    else:
        w_seg = 1.0
    w_eff = max(0.35, min(1.20, w_time * w_seg))

    minTR = base_min + (minTR - base_min) * w_eff
    df    = 1.00 + (df - 1.00) * w_eff

    # Equinox 1.6D 스풀 보정: 12~35 kph에서 df 하한 살짝 상향(도심/고속 차등)
    try:
        v_kph = float(speed)
    except Exception:
        v_kph = 0.0
    if 12.0 <= v_kph <= 35.0:
        df_spool_floor = _agile(1.32 if not is_hw else 1.36, clip(P.get("TmapAgileGain",1.12), 0.8, 1.3))
        df = max(df, df_spool_floor)

    # 구간 길이 기반 distanceProfile 보정
    if isinstance(seg_m, (int, float)):
        if seg_m < 80:
            dprof = "SHORT" if (speed_ok and speed < 25.0 or cong >= 3) else "MEDIUM"
        elif seg_m < 200 and dprof == "LONG":
            dprof = "MEDIUM"
        elif seg_m > 1200 and dprof == "MEDIUM":
            dprof = "LONG"

    # -------------------- 저속/정체 가속/부스트 --------------------
    ped = _compute_pedal_overrides()
    base_suggest = 0

    if speed_ok and speed < 25.0:
        if speed < 8.0:
            # 정지~크리핑 (수동 제동 전제: 출발 체감 보장)
            minTR = min(minTR, 1.30 if not is_hw else 1.50)
            df    = max(df, _agile(1.27, clip(P.get("TmapAgileGain",1.12), 0.8, 1.3)))
            dprof = "SHORT"
            if aprof in ("ECO","TRAFFIC"): aprof="NORMAL"

            base_suggest = max(base_suggest, 22)
            ped["GlideAggressiveness"]=f"{min(float(ped['GlideAggressiveness']),0.34):.2f}"
            ped["JerkLimit"]=f"{max(float(ped['JerkLimit']),2.90):.2f}"
            ped["AgilityBump"]=f"{max(float(ped['AgilityBump']),0.14):.2f}"

            ped["accelFloor"] = 0.08
            ped["accelFloorHoldS"] = 1.30
            ped["launchBoostFixed"] = True
            ped["launchBoostPct"] = int(base_suggest)
        else:
            # 8~25 kph: 터보 스풀 + 변속 연결감 보완
            minTR = min(minTR, 1.50 if not is_hw else 1.60)
            df    = max(df, _agile(1.36, clip(P.get("TmapAgileGain",1.12), 0.8, 1.3)))
            if dprof=="LONG": dprof="MEDIUM"
            if aprof=="ECO":  aprof="TRAFFIC"

            base_suggest = max(base_suggest, 18)
            ped["GlideAggressiveness"]=f"{min(float(ped['GlideAggressiveness']),0.44):.2f}"
            ped["JerkLimit"]=f"{max(float(ped['JerkLimit']),2.70):.2f}"
            ped["AgilityBump"]=f"{max(float(ped['AgilityBump']),0.11):.2f}"

            ped["accelFloor"] = 0.065
            ped["accelFloorHoldS"] = 1.10
            ped["launchBoostFixed"] = True
            ped["launchBoostPct"] = int(base_suggest)

    # ✅ 사용자 부스트 연동 제거: user=0, effective= suggested
    ped["boostSuggestedPct"]  = int(base_suggest)
    ped["boostUserPct"]       = 0
    ped["boostEffectivePct"]  = int(base_suggest)

    # (3) DistanceAdvanceRatio 배율 보정 (범위 확장 -40~+40)
    adv_pct    = int(clip(P.get("DistanceAdvanceRatio", 0), -40, 40))   # ← clamp 확장
    adv_ratio  = adv_pct / 100.0

    # 감도 상수(1%당 영향 동일 유지)
    # +40% → minTR × (1 - 0.50*0.40) = ×0.80
    # -40% → minTR × (1 + 0.35*0.40) = ×1.14
    # +40% → (df-1) × (1 + 1.20*0.40) = ×1.48
    # -40% → (df-1) × (1 - 0.60*0.40) = ×0.76
    ADV_TR_GAIN_POS = 0.50
    ADV_TR_GAIN_NEG = 0.35
    ADV_DF_GAIN_POS = 1.20
    ADV_DF_GAIN_NEG = 0.60

    tr_scale = 1.0
    df_scale = 1.0
    if   adv_ratio > 0.0:
        tr_scale = 1.0 - ADV_TR_GAIN_POS * adv_ratio
        df_scale = 1.0 + ADV_DF_GAIN_POS * adv_ratio
    elif adv_ratio < 0.0:
        r = -adv_ratio
        tr_scale = 1.0 + ADV_TR_GAIN_NEG * r
        df_scale = 1.0 - ADV_DF_GAIN_NEG * r

    minTR *= tr_scale
    df     = 1.0 + (df - 1.0) * df_scale

    # (4) 전역 시프트/게인 + 성향
    minTR += clip(P.get("TmapMinTRShift",-0.25), -0.40, 0.40)
    df     = 1.0 + (df-1.0)*clip(P.get("TmapGdfGain",1.18), 0.80, 1.30)

    ag = int(clip(P.get("TmapAggrBias",1), -2, 2))
    if ag != 0:
        k = 0.04*ag
        minTR *= (1.0 - k)
        df = 1.0 + (df-1.0)*(1.0 + 0.15*ag)

    # (6) 고속 구간 과도 코스팅 방지
    if is_hw and speed_ok and speed >= 110 and cong <= 1:
        minTR = max(minTR, 1.70)
        dprof = "LONG"; aprof="SPORT"
        df = min(df, _agile(1.65, clip(P.get("TmapAgileGain",1.12), 0.8, 1.3)))

    # (7) 안전 클램프
    minTR = clip(minTR, ABS_MINTR_MIN, ABS_MINTR_MAX)
    df    = clip(df,    ABS_GDF_MIN,   ABS_GDF_MAX)

    # -------------------- dyntr --------------------
    CITY_TR_FACTOR = 0.80 if not is_hw else 1.00
    TR_ON, TR_OFF, TR_MIN = 1.20*CITY_TR_FACTOR, 1.60*CITY_TR_FACTOR, 0.50*CITY_TR_FACTOR

    dyn = {
        "DynTRCap": "auto" if is_hw else "city_bias",
        "priority": "EB_first_TR_adjust",
        "applyOrder": ["lead_gate","engine_brake","tr_guard","slew_caps"],
        "trGuard": {"TR_ON": round(TR_ON,2), "TR_OFF": round(TR_OFF,2), "TR_MIN": round(TR_MIN,2)},
        "leadGate": {
            "noLeadPositiveAccel": True,
            "leadLossHoldS": 1.0,
            "gateAccelFloor": True,
            "ebAutoReleaseOnLeadLoss": True,
            "ebReleaseHoldS": 1.0,
            "releaseByCruiseDemand": True,
            "cruiseErrKphThresh": 2.0
        }
    }

    # -------------------- basis / enable --------------------
    basis = {
        "congestion":        get_congestion_text(cong),
        "congestion_api":    get_congestion_text(cong_api),
        "congestion_speed":  get_congestion_text(cong_speed),
        "speed":             float(speed) if speed_ok else None,
        "speedSource":       "tmap" if has_tmap_speed else "gps",
        "roadType":          get_road_type_text(rtyp),
        "distanceUsed":      bool(seg_m is not None),
        "segmentDistanceM":  (float(seg_m) if isinstance(seg_m,(int,float)) else None),
        "segmentDistanceText": fmt_m(seg_m) if seg_m is not None else "-",
        "segmentWeight":     round(w_seg if 'w_seg' in locals() else 1.0, 2),
        "offsetM":           (float(offset_m) if isinstance(offset_m,(int,float)) else None),
        "ageSeconds":        age_s,
        "isHighway":         is_hw,
        "confidence":        confidence,
        "startNodeName":     sname, "endNodeName": ename,
        "distanceAdvance":   {
            "percent": int(adv_pct),
            "factor": round(1.0 + adv_ratio, 3),
            "trScale": round(tr_scale, 3),
            "dfScale": round(df_scale, 3),
        },
        "personality":       {"brake_sens": DRIVER_PROFILE.get("brake_sens"),
                              "accel_sens": DRIVER_PROFILE.get("accel_sens")},
        "brakeMetrics":      {"freq_per_min": BRAKE_METRICS.get("freq_per_min"),
                              "score": BRAKE_METRICS.get("score")},
        "boost":             {"suggestedPct": ped.get("boostSuggestedPct",0),
                              "userPct": 0,
                              "effectivePct": ped.get("boostSuggestedPct",0)}
    }

    good_cong  = basis["congestion"] in ("원활","서행","지체","정체")
    good_speed = isinstance(basis["speed"], (int,float))
    good_road  = basis["roadType"] and basis["roadType"] != "-"
    apply_enabled = (good_cong or good_speed or good_road) and (confidence in ("mid","high"))

    return {
        "minTR":           f"{minTR:.1f}",
        "globalDfMod":     f"{df:.1f}",
        "accelProfile":    aprof,
        "distanceProfile": dprof,
        "pedal":           ped,
        "dyntr":           dyn,
        "basis":           basis,
        "applyEnabled":    apply_enabled,
        "profile":         "tmap_equinox_d16_manual_brake",
    }
 """

def decide_params_from_traffic(tr):
    """
    [Equinox 1.6D + Comma Pedal + Manual Brake] 통합 튜닝
    - SNG/런치/가속바닥/저속저크 보정은 제거(균일 저속 철학 유지)
    - 단, t맵 혼잡/도로유형/신선도/구간길이/DistanceAdvanceRatio/성향을 종합해
      * minTR / globalDfMod  (거리/민첩)
      * AgilityBump / GlideAggressiveness / JerkLimit (가속 체감)
      을 동적으로 산출
    - 디젤 스풀(12~35 km/h) 구간은 소폭 가중으로 응답성 보정(과민 억제)
    반환:
      - minTR: "0.50" ~ "3.00"
      - globalDfMod: "1.00" ~ "2.50"
      - accelProfile: {"ECO","NORMAL","SPORT","TRAFFIC"}
      - distanceProfile: {"LONG","MEDIUM","SHORT"}
      - pedal: {"GlideAggressiveness","JerkLimit","AgilityBump", ...}
      - dyntr: {...}
      - basis / applyEnabled
    """
    # -------------------- 안전 상수 --------------------
    ABS_MINTR_MIN, ABS_MINTR_MAX = 1.10, 3.00
    ABS_GDF_MIN,   ABS_GDF_MAX   = 1.00, 2.50
    URBAN_MINTR_BASE, HW_MINTR_BASE = 1.20, 1.45

    # -------------------- 폴백 유틸/환경 --------------------
    def _safe_call(fn, default=None, *a, **k):
        try: return fn(*a, **k)
        except Exception: return default

    def load_params():
        lp = _safe_call(globals().get, {}, "load_params")
        if callable(lp):
            try:
                got = lp()
                if isinstance(got, dict): return got
            except Exception:
                pass
        # 기본
        return dict(
            TmapGdfGain=1.18,
            TmapMinTRShift=-0.25,
            TmapAggrBias=1,
            TmapAgileGain=1.12,
            DistanceAdvanceRatio=0
        )

    def get_is_highway():
        fn = globals().get("get_is_highway")
        return bool(_safe_call(fn, False))

    def _compute_dyntr_overrides(is_hw):
        fn = globals().get("_compute_dyntr_overrides")
        dyn = _safe_call(fn, {"DynTRCap":"auto" if is_hw else "city_bias"}, bool(is_hw))
        return dyn or {"DynTRCap":"auto" if is_hw else "city_bias"}

    def get_congestion_text(c):
        fn = globals().get("get_congestion_text")
        return _safe_call(fn, {0:"자료없음",1:"원활",2:"서행",3:"지체",4:"정체"}.get(int(c or 0), "자료없음"), c)

    def get_road_type_text(rt):
        fn = globals().get("get_road_type_text")
        if callable(fn):
            return _safe_call(fn, "-", rt)
        s = (str(rt or "")).lower()
        if any(k in s for k in ("exp","hw","고속","ic","jc")): return "고속도로"
        return "일반도로" if s else "-"

    DRIVER_PROFILE = globals().get("DRIVER_PROFILE", {"brake_sens":None,"accel_sens":None})
    BRAKE_METRICS  = globals().get("BRAKE_METRICS", {"freq_per_min":None,"score":None})
    last_gps_status = globals().get("last_gps_status", {"speed":0.0})

    P = load_params()  # ★ 캐시(1회)

    # -------------------- 보조 함수 --------------------
    def clip(x, lo, hi):
        try: x = float(x)
        except Exception: return float(lo)
        return min(hi, max(lo, x))

    def _to_congestion_code(v):
        mapping = {"자료없음":0, "원활":1, "서행":2, "지체":3, "정체":4}
        if isinstance(v, (int, float)):
            try: return int(v)
            except Exception: return 0
        if isinstance(v, str):
            s = v.strip()
            if s.isdigit(): return int(s)
            return mapping.get(s, 0)
        return 0

    # 외부 타임존 의존(프로젝트 전역) 가정
    from datetime import datetime
    try:
        KST = globals().get("KST")
    except Exception:
        KST = None

    def _secs_since_update(ts_str):
        if not ts_str or not KST: return None
        try:
            dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST)
            return max(0, int((datetime.now(KST) - dt).total_seconds()))
        except Exception:
            return None

    def _speed_congestion(speed_kph, is_hw):
        if speed_kph is None: return 0
        v = max(0.0, float(speed_kph))
        if is_hw:
            return 1 if v>=90 else 2 if v>=60 else 3 if v>=30 else 4
        else:
            return 1 if v>=40 else 2 if v>=25 else 3 if v>=15 else 4

    # "264m", "0.26 km", "1,200 m" → 미터 숫자
    def to_meters(v):
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        s = str(v).strip().lower()
        if not s:
            return None
        s = s.replace(",", "")
        import re
        m = re.match(r'^(-?\d+(?:\.\d+)?)(?:\s*(m|km|미터|킬로미터))?$', s)
        if not m:
            return None
        num = float(m.group(1))
        unit = (m.group(2) or 'm').lower()
        if unit in ('m', '미터'):
            return num
        if unit in ('km', '킬로미터'):
            return num * 1000.0
        return num

    def fmt_m(x):
        try:
            n = int(max(1, round(float(x))))
            return f"{n}m"
        except Exception:
            return "-"

    # 공격성 매핑(리밸런싱/지표화)
    def _aggr_from_mintr(mintr): return clip((2.2 - float(mintr)) / 1.2, 0.0, 1.0)
    def _aggr_from_df(df):       return clip((float(df) - 1.0) / 0.8, 0.0, 1.0)
    def _mintr_from_aggr(a):     return clip(2.2 - 1.2*clip(a,0.0,1.0), ABS_MINTR_MIN, ABS_MINTR_MAX)
    def _df_from_aggr(a):        return clip(1.0 + 0.8*clip(a,0.0,1.0), ABS_GDF_MIN,   ABS_GDF_MAX)

    def _agile(x, gain):  # 민첩 스케일(>1: 공격적)
        return 1.0 + gain*(float(x)-1.0)

    # -------------------- 입력 가드 --------------------
    if not tr or not tr.get("features"):
        dyn = _compute_dyntr_overrides(bool(get_is_highway()))
        # 보수적 기본(수동 브레이크/콤마 페달 전제)
        ped = {"GlideAggressiveness":"0.50","JerkLimit":"2.20","AgilityBump":"0.06",
               "boostSuggestedPct":0,"boostUserPct":0,"boostEffectivePct":0}
        return {
            "minTR":"1.3",
            "globalDfMod":"1.1",
            "accelProfile":"NORMAL","distanceProfile":"MEDIUM",
            "pedal": ped,
            "dyntr": dyn,
            "basis": {"reason":"no_traffic_data"},
            "applyEnabled": False
        }

    f        = tr["features"][0]
    cong_raw = f.get("congestion", 0)
    spd      = f.get("nearestSpeed", None) if f.get("nearestSpeed", None) is not None else f.get("speed", None)
    seg_raw  = (
        f.get("segmentDistance") or f.get("segment_distance") or
        f.get("sectionDistance") or f.get("section_distance") or
        f.get("linkLength") or f.get("length") or f.get("len") or
        f.get("length_m") or f.get("distance_m")
    )
    seg_m    = to_meters(seg_raw)
    off_raw  = f.get("offsetM") or f.get("offset") or f.get("distanceToEnd") or f.get("remain") or None
    offset_m = to_meters(off_raw)
    rtyp     = f.get("roadType", None)
    ts       = f.get("updateTime", None)
    sname    = f.get("startNodeName"); ename = f.get("endNodeName")

    # 속도 소스: TMAP 없으면 GPS
    try:
        gps_speed = float((last_gps_status or {}).get("speed", 0.0))
    except Exception:
        gps_speed = 0.0
    has_tmap_speed = isinstance(spd, (int, float))
    speed   = float(spd) if has_tmap_speed else gps_speed
    speed_ok = isinstance(speed, (int, float))
    v_kph   = float(speed) if speed_ok else 0.0

    age_s   = _secs_since_update(ts)
    is_hw   = bool(get_is_highway()) or (get_road_type_text(rtyp) == "고속도로")

    # 구간 거리 기반 근접성 판정/가중
    DIST_NEAR, DIST_SHORT, DIST_LONG = 120.0, 250.0, 1000.0
    close_ok = True if (seg_m is None) else (seg_m >= DIST_NEAR)
    fresh_ok = (age_s is None) or (age_s <= 300)
    confidence = "high" if (close_ok and fresh_ok and speed_ok) else ("mid" if (int(close_ok)+int(fresh_ok)+int(speed_ok) >= 2) else "low")

    # -------------------- 혼잡 추정 --------------------
    cong_api   = _to_congestion_code(cong_raw)
    cong_speed = _speed_congestion(speed if speed_ok else None, is_hw)
    if (cong_api>=3 and cong_speed<=2) and ((age_s is None) or age_s>60 or not close_ok):
        cong = max(1, cong_speed)
    else:
        cong = max(cong_api, cong_speed)

    # -------------------- 베이스라인 --------------------
    URBAN_TABLE = {
        1: dict(d="MEDIUM", a="SPORT", min=1.20, min_cap=1.40, df=1.10, df_cap=1.19),
        2: dict(d="MEDIUM", a="NORMAL", min=1.40, min_cap=1.60, df=1.24, df_cap=1.37),
        3: dict(d="MEDIUM", a="TRAFFIC", min=1.55, min_cap=1.75, df=1.40, df_cap=1.53),
        4: dict(d="LONG", a="TRAFFIC", min=1.70, min_cap=1.85, df=1.51, df_cap=1.67),
    }
    HW_TABLE = {
        1: dict(d="LONG", a="SPORT", min=1.45, min_cap=1.65, df=1.10, df_cap=1.20),
        2: dict(d="LONG", a="NORMAL", min=1.65, min_cap=1.85, df=1.26, df_cap=1.36),
        3: dict(d="LONG", a="TRAFFIC", min=1.85, min_cap=2.00, df=1.42, df_cap=1.56),
        4: dict(d="LONG", a="TRAFFIC", min=2.05, min_cap=2.20, df=1.56, df_cap=1.72),
    }
    table  = HW_TABLE if is_hw else URBAN_TABLE
    choice = table.get(cong, dict(
        d="LONG" if is_hw else "MEDIUM",
        a="NORMAL",
        min=HW_MINTR_BASE if is_hw else URBAN_MINTR_BASE,
        min_cap=1.85 if is_hw else 1.60,
        df=1.45 if is_hw else 1.30,
        df_cap=1.50 if is_hw else 1.40
    ))
    base_min = HW_MINTR_BASE if is_hw else URBAN_MINTR_BASE

    minTR   = float(choice["min"])
    dprof   = choice["d"]
    aprof   = choice["a"]
    df_base = float(choice["df"])
    df_cap_base = float(choice["df_cap"])

    # 혼잡도 소프트캡
    minTR = min(minTR, float(choice["min_cap"]))

    # 민첩 프리스케일
    df_base     = _agile(df_base + 0.02,     clip(P.get("TmapAgileGain",1.12), 0.8, 1.3))
    df_cap_base = _agile(df_cap_base + 0.02, clip(P.get("TmapAgileGain",1.12), 0.8, 1.3))
    df = min(df_base, df_cap_base)

    # (2) 시간 가중 × 구간거리 가중
    w_time = 1.0 if (age_s is None or age_s<=60) else max(0.0, min(1.0, (120 - age_s)/120.0))
    if seg_m is None:
        w_seg = 1.0
    elif seg_m < DIST_NEAR:
        w_seg = 0.55
    elif seg_m < DIST_SHORT:
        w_seg = 0.80
    elif seg_m > DIST_LONG:
        w_seg = 1.08
    else:
        w_seg = 1.0
    w_eff = max(0.35, min(1.20, w_time * w_seg))

    # 균일 저속: 속도대 특수 하한/부스트 없이 가중만 적용
    minTR = base_min + (minTR - base_min) * w_eff
    df    = 1.00 + (df - 1.00) * w_eff

    # 구간 길이 기반 distanceProfile 보정
    if isinstance(seg_m, (int, float)):
        if seg_m < 80:
            dprof = "SHORT" if (speed_ok and speed < 25.0 or cong >= 3) else "MEDIUM"
        elif seg_m < 200 and dprof == "LONG":
            dprof = "MEDIUM"
        elif seg_m > 1200 and dprof == "MEDIUM":
            dprof = "LONG"

    # (3) DistanceAdvanceRatio 배율 보정
    adv_pct    = int(clip(P.get("DistanceAdvanceRatio", 0), -40, 40))
    adv_ratio  = (adv_pct * 4) / 100.0

    # 기존 로직은 DistanceAdvanceRatio(adv_ratio)를
    #   1) minTR (최소 헤드웨이 바닥)에도 반영하고
    #   2) df(globalDfMod 후보)에도 반영했음.
    #
    # 변경 요구사항:
    #   - minTR 은 건드리지 않는다.
    #   - df(globalDfMod)만 조정한다.

    ADV_TR_GAIN_POS = 0.55   # (참고값, 더 이상 minTR에는 적용하지 않음)
    ADV_TR_GAIN_NEG = 0.35   # (참고값, 더 이상 minTR에는 적용하지 않음)
    ADV_DF_GAIN_POS = 0.8   # df 쪽 민첩/여유 스케일 (DEF : 0.80)
    ADV_DF_GAIN_NEG = 0.6   # DEF : 0.60

    # df 스케일만 계산
    df_scale = 1.0
    if adv_ratio > 0.0:
        # : 운전자가 "선행 더 크게 / 민첩하게" → globalDfMod ↑
        df_scale = 1.0 + ADV_DF_GAIN_POS * adv_ratio
    elif adv_ratio < 0.0:
        # -: "더 여유롭게 / 덜 민첩하게" → globalDfMod ↓
        r = -adv_ratio
        df_scale = 1.0 - ADV_DF_GAIN_NEG * r

    # minTR 은 그대로 둔다.
    # df(globalDfMod 후보)만 재계산.
    df = 1.0 + (df - 1.0) * df_scale

    # (4) 전역 시프트/게인 + 성향
    #
    #  minTR은 먼저 “기본 차간시간(sec)”으로 계산된 다음,
    # (1) TmapMinTRShift로 일정 초 만큼 평행 이동하고,
    # (2) TmapAggrBias로 퍼센트 스케일을 더 줄이거나 늘려서
    # 최종 최소 추종 시간 간격이 결정돼.
    #
    # TmapMinTRShift: ±0.40초 한도 안에서 그냥 더하고 빼는 절대 보정
    # TmapAggrBias: -2~+2 단계, 단계당 약 4%씩 minTR을 곱으로 조정하는 상대 보정 (공격적일수록 짧아짐)
    # “교통 막힘/끼어듦 심함”이면 minTR이 눈에 띄게 깎여서 차가 더 바짝 따라 붙으려고 하고, 한산/여유 상황이면 반대로 살짝 늘어.

    minTR += clip(P.get("TmapMinTRShift", -0.25), -0.40, 0.40)
    df = 1.0 + (df - 1.0) * clip(P.get("TmapGdfGain", 1.18), 0.80, 1.30)
    ag = int(clip(P.get("TmapAggrBias", 1), -2, 2))
    if ag != 0:
        k = 0.04 * ag
        minTR *= (1.0 - k)
        df = 1.0 + (df - 1.0) * (1.0 + 0.15 * ag)

    # (5) 고속 구간 과도 코스팅 방지
    if is_hw and speed_ok and speed >= 110 and cong <= 1:
        minTR = max(minTR, 1.70)
        dprof = "LONG"; aprof="SPORT"
        df = min(df, _agile(1.65, clip(P.get("TmapAgileGain",1.12), 0.8, 1.3)))

    # (6) 안전 클램프
    minTR = clip(minTR, ABS_MINTR_MIN, ABS_MINTR_MAX)
    df    = clip(df,    ABS_GDF_MIN,   ABS_GDF_MAX)

    # -------------------- 페달(Agility/Glide/Jerk) 동적 산출 --------------------
    # 공격성 지표(0..1): df(민첩)가중 0.6 + minTR(거리)역가중 0.4
    aggr_idx_df   = _aggr_from_df(df)        # df↑ → 공격성↑
    aggr_idx_tr   = _aggr_from_mintr(minTR)  # minTR↓ → 공격성↑
    aggr_idx      = clip(0.6*aggr_idx_df + 0.4*aggr_idx_tr, 0.0, 1.0)

    # 1) GlideAggressiveness: 도심 혼잡↑일수록 ↓, 고속 원활일수록 ↑ (수동브레이크 전제)
    if is_hw:
        glide_base = {1:0.60, 2:0.55, 3:0.50, 4:0.48}.get(int(cong), 0.55)
    else:
        glide_base = {1:0.55, 2:0.50, 3:0.45, 4:0.40}.get(int(cong), 0.50)
    # 신선/근접 가중치 w_eff(0.35~1.20)를 ±0.05 범위로 반영
    glide = glide_base + (w_eff-1.0)*0.08
    # DistanceAdvanceRatio(선행 확대=양수) → 더 공격적으로: Glide 살짝 감소
    glide += -0.05*adv_ratio
    glide = clip(glide, 0.35, 0.70)

    # 2) JerkLimit: 도심 혼잡↑일수록 ↑, 고속 원활일수록 ↓ (수동브레이크 승차감 고려)
    if is_hw:
        jerk_base = {1:1.90, 2:2.10, 3:2.20, 4:2.30}.get(int(cong), 2.10)
    else:
        jerk_base = {1:2.20, 2:2.30, 3:2.40, 4:2.50}.get(int(cong), 2.30)
    # w_eff 반영(신뢰 높을수록 약간↑), DistanceAdvanceRatio(양수)도 약간↑
    jerk = jerk_base * (1.0 + 0.08*(w_eff-1.0) + 0.20*adv_ratio)
    # 디젤 스풀(12~35kph) 구간은 소폭 가중(응답성 보정, 과민 방지)
    if 12.0 <= v_kph <= 35.0:
        jerk *= 1.06
    elif v_kph < 12.0 and not is_hw:
        jerk *= 1.03
    # === Manual Brake 보정(혼잡/저속에서 '가속 완화 & 코스팅 미리')
    if MANUAL_BRAKE_MODE:
        if not is_hw and cong >= 3:
            # 도심 지체/정체: 급가속 억제, 코스팅 소폭↑
            jerk *= 0.92
            glide = 0.04
        elif is_hw and cong >= 3:
            # 고속 지체/정체: 가속 더 부드럽게
            jerk *= 0.95
            glide = 0.02
    # 최종 캡 재적용(수동 제동에 맞춘 보수적 상한)
    jerk  = clip(jerk, 1.60, 2.40 if not is_hw else 2.10)
    glide = clip(glide, 0.38, 0.70)

    # 3) AgilityBump: 공격성 지표/선행/신뢰도를 반영
    #    기본 0.02~0.15, aggr_idx(0..1)를 0.10 스팬으로 매핑, adv_ratio/w_eff 보정
    agility = 0.04 + 0.10*aggr_idx + 0.03*max(0.0, adv_ratio) + 0.02*max(0.0, w_eff-1.0)
    # 고속 원활(리드 적고 정속)에서는 과민 억제
    if is_hw and cong <= 1:
        agility -= 0.02
    # 도심 정체에서 글라이드가 낮을 때(코스팅 억제 강함) 과민 방지로 소폭 완화
    if (not is_hw) and cong >= 3 and glide <= 0.45:
        agility -= 0.01
    agility = clip(agility, 0.02, 0.15)

    # 엔진브레이크 활성 시 스로틀-EB 충돌 방지(스로틀 완화 & 코스팅↑)
    try:
        eb_on = bool(get_is_engineBrake())
    except Exception:
        eb_on = False
    if MANUAL_BRAKE_MODE and eb_on:
        df    *= 0.94
        glide = 0.04
        df    = clip(df, ABS_GDF_MIN,   ABS_GDF_MAX)
        glide = clip(glide, 0.38, 0.70)

    # 도심 저속 혼잡에서 df 과도 상승 억제
    if MANUAL_BRAKE_MODE and (not is_hw) and v_kph <= 30.0 and cong >= 3:
        df = min(df, 1.58)


    # 문자열 포맷(일부 UI/저장 호환)
    ped = {
        "GlideAggressiveness": f"{glide:.2f}",
        "JerkLimit":           f"{jerk:.2f}",
        "AgilityBump":         f"{agility:.2f}",
        "boostSuggestedPct":   0,
        "boostUserPct":        0,
        "boostEffectivePct":   0
    }

    # -------------------- dyntr --------------------
    # 수동 제동 모드에서는 도심에서도 TR 가드 완화하지 않음
    CITY_TR_FACTOR = (1.00 if MANUAL_BRAKE_MODE else 0.80) if not is_hw else 1.00
    TR_ON, TR_OFF, TR_MIN = 1.20*CITY_TR_FACTOR, 1.60*CITY_TR_FACTOR, 0.50*CITY_TR_FACTOR
    dyn = {
        "DynTRCap": "auto" if is_hw else "city_bias",
        "priority": "EB_first_TR_adjust",
        "applyOrder": ["lead_gate","engine_brake","tr_guard","slew_caps"],
        "trGuard": {"TR_ON": round(TR_ON,2), "TR_OFF": round(TR_OFF,2), "TR_MIN": round(TR_MIN,2)},
        "leadGate": {
            "noLeadPositiveAccel": True,
            "leadLossHoldS": 1.0,
            "gateAccelFloor": True,
            "ebAutoReleaseOnLeadLoss": True,
            "ebReleaseHoldS": 1.0,
            "releaseByCruiseDemand": True,
            "cruiseErrKphThresh": 2.0
        }
    }

    # -------------------- basis / enable --------------------
    basis = {
        "congestion":        get_congestion_text(cong),
        "congestion_api":    get_congestion_text(cong_api),
        "congestion_speed":  get_congestion_text(cong_speed),
        "speed":             float(speed) if speed_ok else None,
        "speedSource":       "tmap" if has_tmap_speed else "gps",
        "roadType":          get_road_type_text(rtyp),
        "distanceUsed":      bool(seg_m is not None),
        "segmentDistanceM":  (float(seg_m) if isinstance(seg_m,(int,float)) else None),
        "segmentDistanceText": fmt_m(seg_m) if seg_m is not None else "-",
        "segmentWeight":     round(w_seg if 'w_seg' in locals() else 1.0, 2),
        "offsetM":           (float(offset_m) if isinstance(offset_m,(int,float)) else None),
        "ageSeconds":        age_s,
        "isHighway":         is_hw,
        "confidence":        confidence,
        "distanceAdvance":   {
            "percent": int(adv_pct),
            "factor": round(1.0 + adv_ratio, 3),
            "dfScale": round(df_scale, 3),
        },
        "personality":       {"brake_sens": DRIVER_PROFILE.get("brake_sens"),
                              "accel_sens": DRIVER_PROFILE.get("accel_sens")},
        "brakeMetrics":      {"freq_per_min": BRAKE_METRICS.get("freq_per_min"),
                              "score": BRAKE_METRICS.get("score")},
        "pedalCalc":         {
            "aggrIdx_df": round(aggr_idx_df,3),
            "aggrIdx_tr": round(aggr_idx_tr,3),
            "aggrIdx":    round(aggr_idx,3),
            "glideBase":  round(glide_base,2) if 'glide_base' in locals() else None,
            "jerkBase":   round(jerk_base,2)  if 'jerk_base' in locals() else None,
            "spoolAdj":   (12.0 <= v_kph <= 35.0),
        },
        "boost":             {"suggestedPct": 0, "userPct": 0, "effectivePct": 0}
    }

    good_cong  = basis["congestion"] in ("원활","서행","지체","정체")
    good_speed = isinstance(basis["speed"], (int,float))
    good_road  = basis["roadType"] and basis["roadType"] != "-"
    apply_enabled = (good_cong or good_speed or good_road) and (confidence in ("mid","high"))

    return {
        "minTR":           f"{minTR:.1f}",
        "globalDfMod":     f"{df:.1f}",
        "accelProfile":    aprof,
        "distanceProfile": dprof,
        "pedal":           ped,
        "dyntr":           dyn,
        "basis":           basis,
        "applyEnabled":    apply_enabled,
        "profile":         "tmap_uniform_low_speed+pedal_adaptive",
    }



# =================================== [종료] ================================= #


def _rate_limit_seconds():
    v = _get_speed_kmh()
    cong = 0
    try:
        if latest_traffic.get("features"):
            cong = int(latest_traffic["features"][0].get("congestion") or 0)
    except Exception:
        cong = 0

    # 지체/정체 또는 저속이면 짧게, 그 외는 길게
    if v < 10.0 or cong >= 4:   # 정체
        return 15
    if v < 25.0 or cong == 3:   # 지체
        return 20
    if cong == 2:               # 서행
        return 35
    return 45

# 위치 문자열 생성 폴백
def _fmt_coord(lat, lon, nd=5):
    try:
        return f"{round(lat, nd)},{round(lon, nd)}"
    except:
        return "-"

def _ensure_location_fields(payload, lat, lon, prev_payload=None):
    """
    payload["features"][0] 내의 localDong/startNodeName/endNodeName을
    항상 채우도록 보정합니다.
    """
    if not payload or not payload.get("features"):
        return payload

    f0 = payload["features"][0]
    # 1차: 현재 값
    local_dong = f0.get("localDong")
    sname      = f0.get("startNodeName")
    ename      = f0.get("endNodeName")

    # 2차: 이전 결과(재사용 불가 상황에서도 값만 폴백으로 가져옴)
    if (not local_dong or local_dong == "-") and prev_payload and prev_payload.get("features"):
        local_dong = prev_payload["features"][0].get("localDong") or local_dong
    if (not sname or sname == "-") and prev_payload and prev_payload.get("features"):
        sname = prev_payload["features"][0].get("startNodeName") or sname
    if (not ename or ename == "-") and prev_payload and prev_payload.get("features"):
        ename = prev_payload["features"][0].get("endNodeName") or ename

    # 3차: 역지오/동 찾기 시도(가벼운 쪽 먼저)
    if (not local_dong or local_dong == "-") and has_gps_signal():
        try:
            local_dong = _dong_at(lon, lat) or local_dong
        except:
            pass
    if (not local_dong or local_dong == "-") and has_gps_signal() and callable(
            globals().get("reverse_geocode_name", None)):
        try:
            local_dong = reverse_geocode_name(lon, lat) or local_dong
        except:
            pass

    # 4차: 그래도 비면 좌표 문자열로 보장
    if not local_dong or local_dong == "-":
        local_dong = _fmt_coord(lat, lon)

    # start/end도 최소 보장
    if not sname or sname == "-":
        sname = local_dong
    if not ename or ename == "-":
        ename = local_dong

    f0["localDong"]     = local_dong
    f0["startNodeName"] = sname
    f0["endNodeName"]   = ename
    return payload

# --------- 운전자 성향 → 콤마페달/제동 파라미터 매핑 ---------
def _compute_pedal_overrides():
    bs = _clamp01(DRIVER_PROFILE.get("brake_sens", 0.5))
    aS = _clamp01(DRIVER_PROFILE.get("accel_sens", 0.5))

    # 가속 모드
    accel_mode = "SPORT" if aS >= 0.75 else ("ECO" if aS <= 0.25 else "NORMAL")

    # 퍼센트 추천(–20~+20): aS=0→–20, aS=0.5→0, aS=1→+20
    boost_suggest_pct = int(round((aS - 0.5) * 40.0))
    boost_suggest_pct = max(-20, min(20, boost_suggest_pct))

    # 기타 파라미터는 동일
    glide   = round(_lerp(0.30, 0.80, 1.0 - aS), 2)
    agility = round(_lerp(0.02, 0.10, aS), 2)
    jerk    = 1.2 + 2.8 * (0.65 * aS - 0.35 * bs)
    jerk    = float(_clamp_float(jerk, 1.20, 4.00, digits=2))

    df_bias    = round(0.10 * bs, 2)
    mintr_bias = round(0.10 * bs, 2)

    return {
        "AccelControl": accel_mode,
        "GlideAggressiveness": f"{glide:.2f}",
        "AgilityBump": f"{agility:.2f}",
        "JerkLimit": f"{jerk:.2f}",
        "df_bias": df_bias,
        "mintr_bias": mintr_bias,

        # ★ 새 추천 필드(단계 없음)
        "boostSuggestedPct": boost_suggest_pct,
    }

def _accel_scale_from_pct(pct: int) -> float:
    """
    –20..+20 -> 0.75..1.25 (±25%) 선형 매핑.
    이 값을 컨트롤러에서 가속 명령에 곱해 사용.
    """
    try:
        p = int(pct)
    except Exception:
        p = 0
    p = max(-20, min(20, p))
    return 1.0 + (p / 20.0) * 0.25

# ------------------ Flask Endpoints ------------------
def get_congestion_text(congestion):
    return {0:"자료없음",1:"원활",2:"서행",3:"지체",4:"정체"}.get(congestion,"-")

def get_road_type_text(rt):
    return {"001":"고속도로","002":"도시고속도로","004":"주요도로","005":"터널",
            "006":"한강교량","007":"한강주변도로","013":"수도권 주요국도"}.get(rt,"-")

@app.route("/current_road_status")
def current_road_status():
    if not latest_traffic:
        return jsonify({"error":"No traffic data"}), 503

    transformed = []
    for f in latest_traffic.get("features", []):
        transformed.append({
            "speed": f.get("speed"),
            "congestion": get_congestion_text(f.get("congestion")),
            "roadType": get_road_type_text(f.get("roadType")),
            "trafficIndex": f.get("trafficIndex"),
            "distance": f.get("distance"),      # (기존) 차량→도로 오프셋 m
            "segmentDistance": f.get("segmentDistance"),  # (신규) 세그먼트/구간 길이 m
            "offsetM": f.get("offsetM"),                    # (신규) 오프셋 m
            "updateTime": f.get("updateTime"),
            "startNodeName": f.get("startNodeName"),
            "endNodeName": f.get("endNodeName"),
            "localDong": f.get("localDong"),  # ★ 응답에 현위치 동 포함
        })
    return jsonify({"features": transformed})

@app.route("/traffic_decision")
def traffic_decision():
    return jsonify(decide_params_from_traffic(latest_traffic))

# (중복 정의가 파일 하단에도 있으나, 상단 정의 유지 — 원본 구조 존중)

@app.route("/update_json", methods=["POST"])
def update_json():
    new_data = request.json
    if not new_data:
        return jsonify({"error":"No JSON received"}), 400
    data = load_params()
    param_key_map = {
        "accelProfile":"AccelControl",
        "distanceProfile":"DynamicTRGap",
        "minTR":"minTR",
        "globalDfMod":"globalDfMod",
        "accelBoost":"accelBoost",
        "AgilityBump":"AgilityBump",
        "GlideAggressiveness":"GlideAggressiveness",
        "JerkLimit":"JerkLimit",
        "currentProfile":"currentProfile",

        # ★ 신규 키들도 외부에서 직접 세팅 가능하게
        "DynTR_TTCGateS":"DynTR_TTCGateS",
        "DynTR_THWGain":"DynTR_THWGain",
        "DynTR_TTCGain":"DynTR_TTCGain",
        "DynTR_MaxDeltaHW":"DynTR_MaxDeltaHW",
        "DynTR_MaxDeltaUrban":"DynTR_MaxDeltaUrban",

        "EngineBrakeLevel": "EngineBrakeLevel",
        "DistanceAdvanceRatio": "DistanceAdvanceRatio",

        "accelBoostPct": "accelBoost",  # 과거 호환 → 부호 허용값으로 저장
        "BoostUserPct": "accelBoost",  # 과거 호환 → 부호 허용값으로 저장

    }
    for key, value in new_data.items():
        try:
            mapped = param_key_map.get(key, key)

            if mapped in ["AccelControl","DynamicTRGap","currentProfile"]:
                data[mapped] = str(value); put_param_safe(mapped, value)

            elif mapped == "minTR":
                norm = _clamp_float(value, 0.50, ABS_MINTR_MAX, digits=2)
                data[mapped] = norm; put_param_safe(mapped, norm)

            elif mapped == "globalDfMod":
                norm = _clamp_float(value, 1.00, ABS_GDF_MAX, digits=2)
                data[mapped] = norm; put_param_safe(mapped, norm)

            elif mapped == "accelBoost":
                try:
                  iv = int(round(float(value)))
                except Exception:
                  iv = 0
                iv = -20 if iv < -20 else (20 if iv > 20 else iv)
                data["accelBoost"] = iv
                put_param_safe("AccelBoost", iv)

            elif mapped == "AgilityBump":
                norm = _clamp_float(value, 0.00, 0.10, digits=2)
                data[mapped] = norm; put_param_safe(mapped, norm)

            elif mapped == "GlideAggressiveness":
                norm = _clamp_float(value, 0.00, 1.00, digits=2)
                data[mapped] = norm; put_param_safe(mapped, norm)

            elif mapped == "JerkLimit":
                norm = _nonneg_float(value, default=DEFAULTS["JerkLimit"], digits=2, hi=10.0)
                data[mapped] = norm; put_param_safe(mapped, norm)

            elif mapped in ["DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban"]:
                # 간단 범위 방어
                if mapped == "DynTR_TTCGateS":
                    norm = _clamp_float(value, 2.0, 5.0, digits=2)
                elif mapped in ["DynTR_THWGain","DynTR_TTCGain"]:
                    norm = _clamp_float(value, 0.50, 2.50, digits=2)
                elif mapped == "DynTR_MaxDeltaHW":
                    norm = _clamp_float(value, 1.00, 2.00, digits=2)
                elif mapped == "DynTR_MaxDeltaUrban":
                    norm = _clamp_float(value, 0.50, 1.50, digits=2)
                else:
                    norm = str(value)
                data[mapped] = norm; put_param_safe(mapped, norm)

            # ▼ 여기 추가: 0~3 정수로 저장 + Params.put
            elif mapped == "EngineBrakeLevel":
                try:
                    iv = int(value)
                except Exception:
                    iv = 0
                iv = max(0, min(3, iv))
                data[mapped] = str(iv)
                put_param_safe(mapped, iv)  # ★ 반드시 put

            # ▼ 추가: DistanceAdvanceRatio -40~+40
            elif mapped == "DistanceAdvanceRatio":
                try:
                    iv = int(float(value))
                except Exception:
                    iv = 0
                iv = -40 if iv < -40 else (40 if iv > 40 else iv)
                data[mapped] = iv
                put_param_safe(mapped, iv)

            else:
                data[mapped] = str(value)

        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

@app.get('/api/params/EngineBrakeLevel')
def get_engine_brake_level():
    # 1) Params 에 있으면 우선
    try:
        v = params.get("EngineBrakeLevel", encoding="utf8")
        if v is not None:
            return jsonify({"value": str(int(v))})
    except Exception:
        pass

    # 2) 파일(load_params)에서 폴백
    try:
        v = load_params().get("EngineBrakeLevel", 0)
        return jsonify({"value": str(int(v))})
    except Exception:
        return jsonify({"value": "0"})

@app.post('/api/params/EngineBrakeLevel')
def set_engine_brake_level():
    j = request.get_json(silent=True) or {}
    raw = j.get("value", 0)
    try:
        iv = int(raw)
    except Exception:
        iv = 0
    # 1~3으로 클램프
    iv = 0 if iv < 0 else (3 if iv > 3 else iv)

    # 파일 저장
    data = load_params()
    data["EngineBrakeLevel"] = iv
    save_params(data)

    # Params.put (문자열로)
    try:
        put_param_safe("EngineBrakeLevel", iv)
    except Exception as e:
        print("[Params.put error] EngineBrakeLevel:", e)

    return jsonify({"ok": True, "value": str(iv)})

@app.get('/api/params/AccelBoostPct')
def get_accel_boost_pct():
    # 호환용: 이제 accelBoost(–20~+20)를 그대로 반환
    try:
        v = params.get("accelBoost", encoding="utf8")
        if v is None:
            v = load_params().get("accelBoost", 0)
        vv = int(round(float(v)))
        vv = -20 if vv < -20 else (20 if vv > 20 else vv)
        return jsonify({"value": str(vv)})
    except Exception:
        return jsonify({"value": "0"})


@app.route("/gps_stream")
def gps_stream():
    # 튜닝 파라미터
    THRESH_SPEED_KMH = 0.2     # 속도 변화 임계
    THRESH_MOVE_M    = 5.0     # 위치 변화 임계
    FORCE_INTERVAL_S = 0.25    # 강제 전송 주기 상한
    LOOP_SLEEP_S     = 0.10    # 10Hz

    def event_stream():
        prev = None
        last_sent_t = 0.0
        hb_t0 = time.time()

        while True:
            cur = get_last_gps_copy()
            out = {
                "lat": round(cur["lat"], 6) if cur["lat"] is not None else None,
                "lon": round(cur["lon"], 6) if cur["lon"] is not None else None,
                "speed": round(float(cur["speed"] or 0.0), 2),
                "isHighway": bool(get_is_highway()),
                "isEngineBrake": bool(get_is_engineBrake()),
                "commaPedalStatus": get_commaPedalStatus(),
                "ts": cur.get("ts"),
            }

            need_send = False
            now = time.time()

            if prev is None:
                need_send = True
            else:
                d_spd = abs((out["speed"] or 0.0) - (prev["speed"] or 0.0))
                d_m = meters_between(prev["lat"], prev["lon"], out["lat"], out["lon"])

                # ★ 방금 GPS가 끊긴 전이(값 → null)면 즉시 전송
                if (prev.get("lat") is not None or prev.get("lon") is not None) and \
                   (out.get("lat") is None or out.get("lon") is None):
                    need_send = True

                if d_spd >= THRESH_SPEED_KMH or d_m >= THRESH_MOVE_M:
                    need_send = True
                elif (now - last_sent_t) >= FORCE_INTERVAL_S:
                    need_send = True

            if need_send:
                yield f"data: {json.dumps(out, ensure_ascii=False)}\n\n"
                prev = out
                last_sent_t = now

            # 15초마다 하트비트(중간 프록시 타임아웃 방지)
            if now - hb_t0 >= 15:
                yield ": ping\n\n"
                hb_t0 = now

            time.sleep(LOOP_SLEEP_S)

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return Response(stream_with_context(event_stream()),
                    mimetype="text/event-stream", headers=headers)

@app.route("/gps_status")
def gps_status():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        response = last_gps_status.copy()
        response["isHighway"] = get_is_highway()
        response["isEngineBrake"] = get_is_engineBrake()
        response["commaPedalStatus"] = get_commaPedalStatus()
        return jsonify(response)
    return jsonify({"error":"No GPS data"}),503

@app.route("/")
def index(): return render_template("index.html")

@app.route("/get_params",methods=["GET"])
def get_params(): return jsonify(load_params())

@app.route("/healthz")
def healthz():
    return jsonify({"status":"ok","ts": datetime.now(KST).isoformat()})

@app.route("/update_params",methods=["POST"])
def update_params():
    data = load_params()
    new_data = request.json or {}
    keys = ["AccelControl","DynamicTRGap","minTR","globalDfMod","accelBoost",
            "AgilityBump","GlideAggressiveness","JerkLimit","currentProfile",
            # ★ 신규 키
            "DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban",
            "EngineBrakeLevel","DistanceAdvanceRatio","RoadStatus"]
    for key in keys:
        if key not in new_data: continue
        val = new_data[key]
        try:
            if key in ["AccelControl","DynamicTRGap","currentProfile"]:
                data[key] = str(val); put_param_safe(key, val)

            elif key == "minTR":
                norm = _clamp_float(val, 0.50, ABS_MINTR_MAX, digits=2)
                data[key] = norm; put_param_safe(key, norm)

            elif key == "globalDfMod":
                norm = _clamp_float(val, 1.00, ABS_GDF_MAX, digits=2)
                data[key] = norm; put_param_safe(key, norm)

            elif key == "accelBoost":
                try:
                    iv = int(round(float(val)))
                except Exception:
                    iv = 0
                iv = -20 if iv < -20 else (20 if iv > 20 else iv)
                data["accelBoost"] = iv
                put_param_safe("AccelBoost", iv)

            elif key == "AgilityBump":
                norm = _clamp_float(val, 0.00, 0.10, digits=2)
                data[key] = norm; put_param_safe(key, norm)

            elif key == "GlideAggressiveness":
                norm = _clamp_float(val, 0.00, 1.00, digits=2)
                data[key] = norm; put_param_safe(key, norm)

            elif key == "JerkLimit":
                norm = _nonneg_float(val, default=DEFAULTS["JerkLimit"], digits=2, hi=10.0)
                data[key] = norm; put_param_safe(key, norm)

            elif key in ["DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban"]:
                if key == "DynTR_TTCGateS":
                    norm = _clamp_float(val, 2.0, 5.0, digits=2)
                elif key in ["DynTR_THWGain","DynTR_TTCGain"]:
                    norm = _clamp_float(val, 0.50, 2.50, digits=2)
                elif key == "DynTR_MaxDeltaHW":
                    norm = _clamp_float(val, 1.00, 2.00, digits=2)
                elif key == "DynTR_MaxDeltaUrban":
                    norm = _clamp_float(val, 0.50, 1.50, digits=2)
                else:
                    norm = str(val)
                data[key] = norm; put_param_safe(key, norm)

            elif key == "EngineBrakeLevel":
                try:
                    iv = int(val)
                except Exception:
                    iv = 0
                iv = max(0, min(3, iv))  # 0~3으로 클램프
                data[key] = str(iv)
                put_param_safe("EngineBrakeLevel", iv)  # ★ 컨트롤러가 읽는 저장소에 기록

            elif key == "DistanceAdvanceRatio":
                try:
                    iv = int(float(val))
                except Exception:
                    iv = 0
                iv = -40 if iv < -40 else (40 if iv > 40 else iv)  # -40~+40
                data[key] = iv
                put_param_safe("DistanceAdvanceRatio", iv)

            elif key == "RoadStatus":
                # 값은 문자열/숫자/불리언 모두 허용 → 문자열로 저장
                data[key] = str(val)
                put_param_safe("RoadStatus", val)  # ★ Params(바이트 인코딩)에도 기록

        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

@app.route("/healthcheck_status", methods=["GET"])
def healthcheck_status():
    ran = _already_ran_this_boot()
    mtime = None
    try:
        st = os.stat(HEALTH_MARKER); mtime = int(st.st_mtime)
    except Exception:
        pass
    return jsonify({
        "ran_this_boot": ran,
        "boot_id": _read_boot_id(),
        "marker_mtime": mtime,
        "script_exists": os.path.isfile(MONITOR_SCRIPT),
    })

@app.route("/healthcheck_run", methods=["POST"])
def healthcheck_run():
    if _already_ran_this_boot():
        return jsonify({"status":"already_ran_this_boot"}), 409
    try:
        pid = _start_monitor_bg()
        _write_marker()
        return jsonify({"status":"ok", "pid": pid})
    except FileNotFoundError:
        return jsonify({"status":"error", "error":"script_not_found"}), 404
    except PermissionError:
        return jsonify({"status":"error", "error":"permission_denied"}), 403
    except Exception as e:
        return jsonify({"status":"error", "error": str(e)}), 500

# === Driver personality API ===
@app.route("/driver_personality", methods=["GET","POST"])
def driver_personality():
    if request.method == "GET":
        return jsonify({
            "brake_sens": DRIVER_PROFILE["brake_sens"],
            "accel_sens": DRIVER_PROFILE["accel_sens"],
        })
    j = request.json or {}
    if "brake_sens" in j: DRIVER_PROFILE["brake_sens"] = _clamp01(j["brake_sens"])
    if "accel_sens" in j: DRIVER_PROFILE["accel_sens"] = _clamp01(j["accel_sens"])
    return jsonify({"status":"ok", "profile": DRIVER_PROFILE})

# === Driving metrics API (브레이크 빈도 확인용) ===
@app.route("/driving_metrics", methods=["GET"])
def driving_metrics():
    return jsonify({
        "events_last_5m": len(BRAKE_METRICS["events_5m"]),
        "freq_per_min": BRAKE_METRICS["freq_per_min"],
        "score": BRAKE_METRICS["score"],
    })

@app.route("/driver_feel", methods=["GET"])
def driver_feel():
    return jsonify(_compute_driver_feel())

@app.route("/debug/meminfo", methods=["GET"])
def debug_meminfo():
    return jsonify({"mem": _read_meminfo_kb(),
                    "dong_cache": len(_dong_cache),
                    "name_cache": len(_name_cache)})

@app.route("/debug/cleanup", methods=["POST"])
def debug_cleanup():
    before = _read_meminfo_kb()
    _soft_housekeeping(force=True)
    after = _read_meminfo_kb()
    return jsonify({"status": "ok", "before": before, "after": after,
                    "dong_cache": len(_dong_cache),
                    "name_cache": len(_name_cache)})

def load_params():
    data = {}
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE,"r") as f:
                data = json.load(f) or {}
        except Exception:
            data = {}
    for k, v in DEFAULTS.items():
        if k not in data:
            data[k] = v
    return data

def save_params(data):
    with save_lock:
        try:
            with open(PARAM_FILE,"w") as f:
                json.dump(data,f)
        except Exception as e:
            print("Error saving params:",e)

# ------------------ 서버 실행 ------------------
def main():
    collect_boot_report()  # ← 추가: 가장 먼저 호출
    # 앱/서비스 초기화 시점에 한 번만
    stop_evt, threads = start_traffic_pipeline()

    threading.Thread(target=gps_listener, daemon=True).start()
    threading.Thread(target=sm_updater, daemon=True).start()
    threading.Thread(target=_heartbeat_writer, daemon=True).start()   # ★ 추가
    threading.Thread(target=driving_metrics_updater, daemon=True).start()  # ★ 추가

    # Flask 개발서버는 reloader 끄고 쓰세요(중복 프로세스 방지)
    app.run(host="0.0.0.0", port=8080, debug=False, use_reloader=False, threaded=True)

if __name__=="__main__":
    main()
