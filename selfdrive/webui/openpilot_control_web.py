import json
import threading
import time
import socket
from flask import Flask, jsonify, request, render_template, stream_with_context, Response
from common.params import Params
import os
import math
import requests
import cereal.messaging as messaging
import datetime
from datetime import datetime, timezone, timedelta
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from functools import lru_cache  # ★ 추가
from collections import deque     # ★ 추가

import logging

# Flask/Werkzeug access log 끄기(200 OK 줄들 제거)
logging.getLogger("werkzeug").setLevel(logging.ERROR)   # 또는 CRITICAL
logging.getLogger("werkzeug").propagate = False

# 혹시 외부 HTTP 클라이언트 로그까지 잠그고 싶으면(대부분 기본은 안 찍힘)
for noisy in ("urllib3", "urllib3.connectionpool", "requests"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger(noisy).propagate = False

# ===================================================================== #
# --- Healthcheck (once-per-boot) runner ---------------------------------
import subprocess, json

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
    accel_from_boost = _scale_01(accel_boost, 0, 15)
    accel_index = (0.40*aS + 0.40*accel_from_mode + 0.20*accel_from_boost)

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
            params.put(k, str(v))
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
    """정지/저속일 때 너무 보수적이면 최소 가속 여유를 확보."""
    out = dict(ped or {})
    # 최소 가속 부스트 확보
    try:
        if int(out.get("accelBoost", 0)) < 5:
            out["accelBoost"] = 5
    except Exception:
        out["accelBoost"] = 5

    # Jerk 너무 낮으면 올림(초기 출발성 보장)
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
            params.put("currentProfile", "custom")
        except Exception:
            pass
    else:
        print("[SAFE] stall-guard: snapshot not found; nothing to rollback")

def _write_marker():
    _ensure_dir(HEALTH_MARKER)
    try:
        with open(HEALTH_MARKER, "w") as f:
            f.write(_read_boot_id() + "\n")
            # ↓ 여기만 교체
            f.write(datetime.now(KST).isoformat() + "\n")
    except Exception as e:
        print("[HC] marker write error:", e)

def _start_monitor_bg() -> int:
    if not os.path.isfile(MONITOR_SCRIPT):
        raise FileNotFoundError(MONITOR_SCRIPT)
    try:
        st = os.stat(MONITOR_SCRIPT)
        if (st.st_mode & 0o111) == 0:
            os.chmod(MONITOR_SCRIPT, 0o755)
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


# ===================================================================== #

KST = timezone(timedelta(hours=9))

# ------------------ 전역 변수 ------------------
sm = messaging.SubMaster(['controlsState'])
_latest_is_highway = False  # 항상 boolean

latest_traffic = {"features": []}
# --- GPS 공유 상태 + 락 ---
GPS_LOCK = threading.RLock()
last_gps_status = {"lat": None, "lon": None, "speed": 0.0, "ts": 0.0, "heading": None}  # ★ heading 추가

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
TMAP_RG_URL  = "https://apis.openapi.sk.com/tmap/geo/reversegeocoding"  # ★ 추가: 역지오코딩
TRAFFIC_UPDATE_INTERVAL = 120
ZOOM_LEVEL = 14
GPS_PORT = 11123
PARAM_FILE = "/data/params.json"

save_lock = threading.Lock()
app = Flask(__name__)
params = Params()

# ------------------ 기본값 & 유틸 ------------------
DEFAULTS = {
    "AccelControl":  "AUTO",
    "DynamicTRGap":  "AUTO",
    "minTR":         "1.0",
    "globalDfMod":   "1.0",
    "accelBoost":    0,       # 0 / 5 / 10 / 15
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
    return (lat, lon) if lat is not None and lon is not None else (None, None)

# ------------------ SubMaster ------------------
def sm_updater():
    global _latest_is_highway
    while True:
        try:
            sm.update(0)  # 논블록킹
            if sm.alive.get('controlsState'):
                try:
                    _latest_is_highway = bool(sm['controlsState'].isHighway)
                except Exception:
                    _latest_is_highway = False
        except Exception as e:
            print("[SM Error]", e)
        time.sleep(0.05)  # 20Hz 정도

def get_is_highway():
    # 1순위: SubMaster 최신 값
    if sm.alive.get('controlsState') and sm.updated.get('controlsState'):
        return _latest_is_highway
    # 2순위: TMap 기반 추정
    if latest_traffic.get("features"):
        road_type = latest_traffic["features"][0].get("roadType")
        return road_type in ["001", "002"]
    # 최종 fallback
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
            set_last_gps(None, None, 0.0, None)  # ★ heading도 초기화
            print(f"[GPS] Error: {e}")

        if time.time() - last_received_time > 3:
            set_last_gps(None, None, 0.0, None)  # ★ heading도 초기화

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
# 전역 세션 하나 생성
_http = requests.Session()
_retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
_adapter = HTTPAdapter(max_retries=_retry, pool_connections=10, pool_maxsize=10)
_http.mount("http://", _adapter)
_http.mount("https://", _adapter)

def fetch_traffic(lat, lon):
    url = (f"https://apis.openapi.sk.com/tmap/traffic"
           f"?version=1&centerLat={lat}&centerLon={lon}"
           f"&trafficType=AUTO&radius=4&zoomLevel={ZOOM_LEVEL}")
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    # (연결 3초, 응답 8초)로 분리 타임아웃
    r = _http.get(url, headers=headers, timeout=(3, 8))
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
    try:
        headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
        params = {
            "coordType": "WGS84GEO",
            "addressType": "A10",
            "lon": lon_r,
            "lat": lat_r,
        }
        r = _http.get(TMAP_RG_URL, headers=headers, params=params, timeout=(3, 3))
        r.raise_for_status()
        j = r.json()
        info = j.get("addressInfo") or {}
        # 선호 순서
        return (info.get("legalDong")
                or info.get("dong")
                or info.get("roadName")
                or info.get("fullAddress"))
    except Exception:
        return None

def reverse_geocode_name(lon, lat, round_digits=5):
    if lon is None or lat is None:
        return None
    # 캐시 키로 반올림 사용
    return _reverse_geocode_cached(round(float(lon), round_digits), round(float(lat), round_digits))

# ★ 통합: 역지오코딩 '풀정보' 캐시 + 동 추출/다수결 유틸
@lru_cache(maxsize=1024)
def _reverse_geocode_info_cached(lon_r, lat_r):
    try:
        headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
        params = {
            "coordType": "WGS84GEO",
            "addressType": "A10",
            "lon": lon_r,
            "lat": lat_r,
        }
        r = _http.get(TMAP_RG_URL, headers=headers, params=params, timeout=(3, 3))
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

def reverse_geocode_info(lon, lat, round_digits=5):
    if lon is None or lat is None:
        return {}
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
    폴리라인을 따라 -120, -60, 0, +60, +120 m 지점의 '동'을 수집해 다수결.
    """
    # 0m는 현위치
    coords = [(base_lon, base_lat)]

    # ±60m, ±120m
    for d in (60, 120):
        # 앞쪽
        _, f = _walk_along_polyline(seg, base_idx, forward_step, d)
        # 뒤쪽
        _, b = _walk_along_polyline(seg, base_idx, -forward_step, d)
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

"""def traffic_updater():
    global latest_traffic
    while True:

        lat, lon = get_current_gps()

        if lat is None or lon is None:
            time.sleep(TRAFFIC_UPDATE_INTERVAL)
            continue

        try:
            data = fetch_traffic(lat, lon)
            features = data.get("features", [])
            if not features:
                latest_traffic = {"features": []}
                time.sleep(TRAFFIC_UPDATE_INTERVAL)
                continue

            weighted_speed_sum = 0.0
            congestion_counts = {0:0,1:0,2:0,3:0,4:0}
            road_type_counts = {}
            total_weight = 0.0

            # [추가] 전체 중 최단거리 및 세그/인덱스/props 추적
            global_min_dist = float('inf')
            best_props = None
            best_seg = None
            best_idx = None

            for f in features:
                props = f.get("properties", {})
                geom = f.get("geometry", {})
                coords_list = segments_from_coords(geom.get("coordinates", []))

                min_dist = float('inf')
                nearest_seg = None
                nearest_idx = None

                for seg in coords_list:
                    for i, point in enumerate(seg):
                        # point = [lon, lat]
                        plat, plon = point[1], point[0]
                        dist = haversine(lat, lon, plat, plon)
                        if dist < min_dist:
                            min_dist = dist
                            nearest_seg = seg
                            nearest_idx = i

                if min_dist <= 1000:
                    # [추가] 전체 최소거리 갱신 및 세그/인덱스 기억
                    if min_dist < global_min_dist:
                        global_min_dist = min_dist
                        best_props = props
                        best_seg   = nearest_seg
                        best_idx   = nearest_idx

                    weight = 1/(min_dist+1)
                    total_weight += weight
                    speed = props.get("speed")
                    if speed is not None:
                        try:
                            weighted_speed_sum += float(speed) * weight
                        except Exception:
                            pass
                    congestion = props.get("congestion")
                    if congestion in congestion_counts:
                        congestion_counts[congestion] += weight
                    road_type = props.get("roadType")
                    if road_type:
                        road_type_counts[road_type] = road_type_counts.get(road_type, 0) + weight

            if total_weight > 0:
                avg_speed = round(weighted_speed_sum / total_weight, 2)
                max_congestion = max(congestion_counts.items(), key=lambda x: x[1])[0]
                most_common_road_type = max(road_type_counts.items(), key=lambda x: x[1])[0]

                # === 이름/방향 결정 ===
                start_name = None
                end_name = None
                local_dong = None

                # 현위치 동(오버라이드 포함) 최우선 확보
                local_dong = _dong_at(lon, lat)

                if best_seg is not None and best_idx is not None:
                    gps_heading = last_gps_status.get("heading")
                    seg_brg = _seg_bearing_for_idx(best_seg, best_idx)

                    # '앞' 방향 판정: GPS heading 우선, 없으면 세그 방향
                    forward_step = +1
                    if gps_heading is not None and seg_brg is not None:
                        diff = abs(seg_brg - float(gps_heading)) % 360.0
                        diff = diff if diff <= 180.0 else 360.0 - diff
                        forward_step = +1 if diff <= 90.0 else -1
                    elif seg_brg is not None:
                        forward_step = +1  # heading 없으면 세그 진행을 정방향으로

                    # 폴리라인을 따라 앞/뒤로 LOCAL_NAMING_RANGE_M 만큼 이동해 좌표 추출
                    step_m = globals().get("LOCAL_NAMING_RANGE_M", 120)
                    f_idx, f_coord = _walk_along_polyline(best_seg, best_idx, forward_step, step_m)
                    b_idx, b_coord = _walk_along_polyline(best_seg, best_idx, -forward_step, step_m)

                    # props의 노드명 먼저 시도
                    prop_s, prop_e = (None, None)
                    if best_props:
                        prop_s, prop_e = _pick_node_names_from_props(best_props)

                    # 다수결로 대표 동 산출
                    dominant = _dong_majority_along(best_seg, best_idx, forward_step, lon, lat)

                    # 출발 이름: 현위치 동 > prop_s > 다수결
                    start_name = (local_dong or prop_s or dominant)

                    # 방면 이름: prop_e > 다수결 > 현위치 동
                    end_name = (prop_e or dominant or local_dong)

                # 최종 안전망
                if not start_name:
                    start_name = local_dong or reverse_geocode_name(lon, lat) or "-"
                if not end_name:
                    end_name = local_dong or "-"

                latest_traffic = {
                    "features": [{
                        "speed": avg_speed,
                        "nearestSpeed": best_props.get("speed") if best_props else None,  # 가장 가까운 세그먼트의 원시 속도
                        "congestion": max_congestion,
                        "roadType": most_common_road_type,
                        "updateTime": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                        "distance": None if global_min_dist == float('inf') else round(global_min_dist),
                        "startNodeName": start_name,
                        "endNodeName": end_name,
                        "localDong": local_dong,  # ★ 현위치 동 포함
                    }]
                }
                print("latest_traffic ========== : ", latest_traffic)
            else:
                latest_traffic = {"features": []}
        except Exception as e:
            print("[Traffic update error]", e)

        time.sleep(TRAFFIC_UPDATE_INTERVAL)"""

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


def traffic_updater():
    global latest_traffic
    while True:
        loop_t0 = time.perf_counter()
        proc_t0 = time.process_time()
        sys0    = _read_proc_stat()           # ★ 시스템 CPU 스냅샷
        wall_t0 = datetime.now(KST)

        lat, lon = get_current_gps()
        if lat is None or lon is None:
            # CPU 측정(처리구간만)
            p_core, p_tot, s_pct = _cpu_metrics(proc_t0, loop_t0, sys0)
            total_ms = int((time.perf_counter() - loop_t0) * 1000)
            latest_traffic = {"features": [], "meta": {
                "reason": "no_gps",
                "startedAt": wall_t0.strftime("%Y-%m-%d %H:%M:%S"),
                "fetchMs": 0, "procMs": 0, "totalMs": total_ms,
                "cpu": {"procCorePct": p_core, "procTotalPct": p_tot, "sysPct": s_pct}
            }}
            print(f"[Traffic] {wall_t0.strftime('%H:%M:%S')} reason=no_gps "
                  f"totalMs={total_ms}ms cpu(procCore%={p_core} procTot%={p_tot} sys%={s_pct})")
            time.sleep(max(0.0, TRAFFIC_UPDATE_INTERVAL - (time.perf_counter() - loop_t0)))
            continue

        fetch_ms = 0
        proc_ms  = 0
        try:
            t_fetch0 = time.perf_counter()
            data = fetch_traffic(lat, lon)
            fetch_ms = int((time.perf_counter() - t_fetch0) * 1000)

            t_proc0 = time.perf_counter()
            features = data.get("features", [])
            if not features:
                proc_ms = int((time.perf_counter() - t_proc0) * 1000)
                # CPU 측정
                p_core, p_tot, s_pct = _cpu_metrics(proc_t0, loop_t0, sys0)
                total_ms = int((time.perf_counter() - loop_t0) * 1000)
                latest_traffic = {"features": [], "meta": {
                    "reason": "no_features",
                    "startedAt": wall_t0.strftime("%Y-%m-%d %H:%M:%S"),
                    "fetchMs": fetch_ms, "procMs": proc_ms, "totalMs": total_ms,
                    "cpu": {"procCorePct": p_core, "procTotalPct": p_tot, "sysPct": s_pct}
                }}
                print(f"[Traffic] {wall_t0.strftime('%H:%M:%S')} reason=no_features "
                      f"fetchMs={fetch_ms}ms procMs={proc_ms}ms totalMs={total_ms}ms "
                      f"cpu(procCore%={p_core} procTot%={p_tot} sys%={s_pct})")
                time.sleep(max(0.0, TRAFFIC_UPDATE_INTERVAL - (time.perf_counter() - loop_t0)))
                continue

            weighted_speed_sum = 0.0
            congestion_counts = {0:0,1:0,2:0,3:0,4:0}
            road_type_counts = {}
            total_weight = 0.0

            global_min_dist = float('inf')
            best_props = None
            best_seg = None
            best_idx = None

            for f in features:
                props = f.get("properties", {}) or {}
                geom  = f.get("geometry", {}) or {}
                coords_list = segments_from_coords(geom.get("coordinates", []))

                min_dist = float('inf'); nearest_seg = None; nearest_idx = None
                for seg in coords_list:
                    for i, point in enumerate(seg):
                        plat, plon = point[1], point[0]
                        dist = haversine(lat, lon, plat, plon)
                        if dist < min_dist:
                            min_dist = dist; nearest_seg = seg; nearest_idx = i

                if min_dist <= 1000.0:
                    if min_dist < global_min_dist:
                        global_min_dist = min_dist
                        best_props = props; best_seg = nearest_seg; best_idx = nearest_idx

                    w = 1.0 / (min_dist + 1.0)
                    total_weight += w
                    sp = props.get("speed")
                    if sp is not None:
                        try: weighted_speed_sum += float(sp) * w
                        except: pass
                    cg = props.get("congestion")
                    if cg in congestion_counts: congestion_counts[cg] += w
                    rt = props.get("roadType")
                    if rt: road_type_counts[rt] = road_type_counts.get(rt, 0.0) + w

            if total_weight > 0.0:
                avg_speed = round(weighted_speed_sum / total_weight, 2)
                max_congestion = max(congestion_counts.items(), key=lambda x: x[1])[0]
                most_common_road_type = max(road_type_counts.items(), key=lambda x: x[1])[0]

                start_name = None; end_name = None
                local_dong = _dong_at(lon, lat)

                if best_seg is not None and best_idx is not None:
                    gps_heading = last_gps_status.get("heading")
                    seg_brg = _seg_bearing_for_idx(best_seg, best_idx)
                    forward_step = +1
                    if gps_heading is not None and seg_brg is not None:
                        diff = abs(seg_brg - float(gps_heading)) % 360.0
                        diff = diff if diff <= 180.0 else 360.0 - diff
                        forward_step = +1 if diff <= 90.0 else -1
                    elif seg_brg is not None:
                        forward_step = +1

                    step_m = globals().get("LOCAL_NAMING_RANGE_M", 120)
                    _walk_along_polyline(best_seg, best_idx,  forward_step,  step_m)
                    _walk_along_polyline(best_seg, best_idx, -forward_step,  step_m)

                    prop_s, prop_e = (None, None)
                    if best_props:
                        prop_s, prop_e = _pick_node_names_from_props(best_props)
                    dominant = _dong_majority_along(best_seg, best_idx, forward_step, lon, lat)
                    start_name = (local_dong or prop_s or dominant)
                    end_name   = (prop_e or dominant or local_dong)

                if not start_name:
                    start_name = local_dong or reverse_geocode_name(lon, lat) or "-"
                if not end_name:
                    end_name = local_dong or "-"

                proc_ms  = int((time.perf_counter() - t_proc0) * 1000)
                total_ms = int((time.perf_counter() - loop_t0) * 1000)

                # ★ CPU 측정(처리구간만)
                p_core, p_tot, s_pct = _cpu_metrics(proc_t0, loop_t0, sys0)

                latest_traffic = {
                    "features": [{
                        "speed": avg_speed,
                        "nearestSpeed": best_props.get("speed") if best_props else None,
                        "congestion": max_congestion,
                        "roadType": most_common_road_type,
                        "updateTime": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                        "distance": None if global_min_dist == float('inf') else round(global_min_dist),
                        "startNodeName": start_name,
                        "endNodeName": end_name,
                        "localDong": local_dong,
                        "execMs": total_ms,
                        "fetchMs": fetch_ms,
                        "procMs": proc_ms,
                    }],
                    "meta": {
                        "startedAt": wall_t0.strftime("%Y-%m-%d %H:%M:%S"),
                        "fetchMs": fetch_ms, "procMs": proc_ms, "totalMs": total_ms,
                        "featuresCount": len(features),
                        "cpu": {"procCorePct": p_core, "procTotalPct": p_tot, "sysPct": s_pct}
                    }
                }

                min_dist_log = "-" if global_min_dist == float('inf') else str(round(global_min_dist))
                best_spd_log = best_props.get("speed") if best_props else None
                print(f"[Traffic] {wall_t0.strftime('%H:%M:%S')} OK "
                      f"fetchMs={fetch_ms}ms procMs={proc_ms}ms totalMs={total_ms}ms "
                      f"cpu(procCore%={p_core} procTot%={p_tot} sys%={s_pct}) "
                      f"feats={len(features)} avgSpeed={avg_speed} nearestSpeed={best_spd_log} "
                      f"minDist={min_dist_log}m")
            else:
                proc_ms  = int((time.perf_counter() - t_proc0) * 1000)
                total_ms = int((time.perf_counter() - loop_t0) * 1000)
                p_core, p_tot, s_pct = _cpu_metrics(proc_t0, loop_t0, sys0)
                latest_traffic = {"features": [], "meta": {
                    "reason": "no_weight",
                    "startedAt": wall_t0.strftime("%Y-%m-%d %H:%M:%S"),
                    "fetchMs": fetch_ms, "procMs": proc_ms, "totalMs": total_ms,
                    "cpu": {"procCorePct": p_core, "procTotalPct": p_tot, "sysPct": s_pct}
                }}
                print(f"[Traffic] {wall_t0.strftime('%H:%M:%S')} reason=no_weight "
                      f"fetchMs={fetch_ms}ms procMs={proc_ms}ms totalMs={total_ms}ms "
                      f"cpu(procCore%={p_core} procTot%={p_tot} sys%={s_pct}) "
                      f"feats={len(features)}")

        except Exception as e:
            total_ms = int((time.perf_counter() - loop_t0) * 1000)
            p_core, p_tot, s_pct = _cpu_metrics(proc_t0, loop_t0, sys0)
            print("[Traffic update error]", e)
            print(f"[Traffic] {wall_t0.strftime('%H:%M:%S')} reason=exception "
                  f"fetchMs=~ procMs=~ totalMs={total_ms}ms "
                  f"cpu(procCore%={p_core} procTot%={p_tot} sys%={s_pct}) error={e}")
            latest_traffic = {"features": [], "meta": {
                "reason": "exception", "error": str(e),
                "startedAt": wall_t0.strftime("%Y-%m-%d %H:%M:%S"),
                "fetchMs": 0, "procMs": 0, "totalMs": total_ms,
                "cpu": {"procCorePct": p_core, "procTotalPct": p_tot, "sysPct": s_pct}
            }}

        # 주기 보정 슬립(처리 시간 제외)
        time.sleep(max(0.0, TRAFFIC_UPDATE_INTERVAL - (time.perf_counter() - loop_t0)))



# ------------------ 교통 기반 권고 (get_is_highway() 고정 사용) ------------------
# === TMAP 표/규칙 적용용 하드 캡(절대상한) ===
ABS_MINTR_MAX = 2.40
ABS_GDF_MAX   = 2.20

# 도로유형 기본값 (신선도 감쇠 시 복귀 기준)
URBAN_MINTR_BASE = 1.40
HW_MINTR_BASE    = 1.65

def decide_params_from_traffic(tr):
    """
    반환 형식:
      - minTR: "0.50" ~ "3.00"
      - globalDfMod: "1.00" ~ "2.50"  (내부 절대상한은 ABS_GDF_MAX로 제한)
      - accelProfile ∈ {"ECO","NORMAL","SPORT","TRAFFIC"}
      - distanceProfile ∈ {"LONG","MEDIUM","SHORT"}
      - pedal: 콤마페달 관련 추천
      - dyntr: DynTR/TTC/THW/ΔTR 캡 추천
      - basis / applyEnabled
    """

    # ---- helpers --------------------------------------------------------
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

    def _secs_since_update(ts_str):
        if not ts_str: return None
        try:
            dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST)
            return max(0, int((datetime.now(KST) - dt).total_seconds()))
        except Exception:
            return None

    def _neutral(basis):
        ped = _compute_pedal_overrides()
        dyn = _compute_dyntr_overrides(bool(get_is_highway()))
        return {
            "minTR": "1.3",
            "globalDfMod": "1.0",
            "accelProfile": "NORMAL",
            "distanceProfile": "MEDIUM",
            "pedal": ped,
            "dyntr": dyn,
            "basis": basis,
            "applyEnabled": False
        }

    def _speed_congestion(speed_kph, is_hw):
        if speed_kph is None: return 0  # 자료없음
        v = max(0.0, float(speed_kph))
        if is_hw:
            if v >= 90:  return 1  # 원활
            if v >= 60:  return 2  # 서행
            if v >= 30:  return 3  # 지체
            return 4               # 정체
        else:
            if v >= 40:  return 1
            if v >= 25:  return 2
            if v >= 15:  return 3
            return 4

    def _distance_weight(meters):
        if meters is None: return 1.00
        try: d = float(meters)
        except Exception: return 1.00
        if d < 150:   return 0.60
        if d < 400:   return 0.80
        if d < 1000:  return 1.00
        return 1.10  # 아주 긴 구간은 소폭 강화

    # ---- input guard ----------------------------------------------------
    if not tr or not tr.get("features"):
        return _neutral({"reason": "no_traffic_data"})

    f        = tr["features"][0]
    cong_raw = f.get("congestion", 0)
    spd      = f.get("nearestSpeed", None) or f.get("speed", None)
    dist     = f.get("distance", None)
    rtyp     = f.get("roadType", None)
    ts       = f.get("updateTime", None)
    sname    = f.get("startNodeName")
    ename    = f.get("endNodeName")

    # 속도 소스: TMAP 없으면 GPS
    try:
        gps_speed = float(last_gps_status.get("speed") or 0.0)
    except Exception:
        gps_speed = 0.0
    has_tmap_speed = isinstance(spd, (int, float))
    speed   = float(spd) if has_tmap_speed else gps_speed
    speed_ok = isinstance(speed, (int, float))

    age_s     = _secs_since_update(ts)
    close_ok  = (dist is None) or (isinstance(dist, (int, float)) and dist <= 250)
    fresh_ok  = (age_s is None) or (age_s <= 300)
    conf_score = int(bool(close_ok)) + int(bool(fresh_ok)) + int(bool(speed_ok))
    confidence = "high" if conf_score == 3 else ("mid" if conf_score == 2 else "low")

    is_hw = bool(get_is_highway())

    # ---- baseline table --------------------------------------------------------
    # 효과: TR 약간 짧게, df 약간 낮게 → 추종/재가속 빨라짐. (브레이크는 직접 밟으시니 df 하향이 유리)
    URBAN_TABLE = {
        1: dict(d="MEDIUM", a="NORMAL", min=1.35, min_cap=1.55, df=1.25, df_cap=1.35),
        2: dict(d="LONG", a="TRAFFIC", min=1.55, min_cap=1.75, df=1.45, df_cap=1.55),
        3: dict(d="LONG", a="ECO", min=1.85, min_cap=2.05, df=1.70, df_cap=1.85),
        4: dict(d="LONG", a="ECO", min=2.05, min_cap=2.25, df=1.90, df_cap=2.05),
    }
    HW_TABLE = {
        1: dict(d="LONG", a="NORMAL", min=1.60, min_cap=1.80, df=1.40, df_cap=1.45),
        2: dict(d="LONG", a="TRAFFIC", min=1.80, min_cap=1.95, df=1.60, df_cap=1.65),
        3: dict(d="LONG", a="ECO", min=2.00, min_cap=2.15, df=1.80, df_cap=1.95),
        4: dict(d="LONG", a="ECO", min=2.20, min_cap=2.35, df=2.00, df_cap=2.15),
    }

    # ---- congestion blending (완화) -------------------------------------
    cong_api   = _to_congestion_code(cong_raw)        # 0~4
    cong_speed = _speed_congestion(speed if speed_ok else None, is_hw)

    if (cong_api >= 3 and cong_speed <= 2) and ((age_s is None) or age_s > 60 or not close_ok):
        # API는 지체/정체인데 데이터가 낡았거나 구간이 멀고, GPS는 잘 가는 경우 → 과보수 방지
        cong = max(1, cong_speed)
    else:
        cong = max(cong_api, cong_speed)

    # 혼잡도 블렌딩: “내 속도 우선” 트리거 강화
    if speed_ok and speed <= 20 and (age_s is None or age_s <= 90) and (
            dist is None or (isinstance(dist, (int, float)) and dist <= 200)):
        cong = max(cong, cong_speed)

    # ---- choose baseline ------------------------------------------------
    if is_hw:
        choice = HW_TABLE.get(cong, dict(d="LONG", a="NORMAL",
                                         min=HW_MINTR_BASE, min_cap=1.85,
                                         df=1.45, df_cap=1.50))
        base_min = HW_MINTR_BASE
    else:
        choice = URBAN_TABLE.get(cong, dict(d="MEDIUM", a="NORMAL",
                                            min=URBAN_MINTR_BASE, min_cap=1.60,
                                            df=1.30, df_cap=1.40))
        base_min = URBAN_MINTR_BASE

    minTR = float(choice["min"])
    dprof = choice["d"]
    aprof = choice["a"]
    df    = float(choice["df"])

    # 혼잡도별 소프트 캡(최대값 제한)
    minTR = min(minTR, float(choice["min_cap"]))
    df    = min(df,    float(choice["df_cap"]))

    # ---- distance/time weighting ---------------------------------------
    w_dist = _distance_weight(dist)  # 0.60 ~ 1.10
    if age_s is not None and age_s > 60:
        w_time = max(0.0, min(1.0, (120 - age_s) / 120.0))  # 60~120s: 1 → 0
    else:
        w_time = 1.0
    w = w_dist * w_time

    minTR = base_min + (minTR - base_min) * w
    df    = 1.00    + (df - 1.00)       * w

    # ---- personality & brake-frequency bias ----------------------------
    ped = _compute_pedal_overrides()
    df     = df    + float(ped.get("df_bias", 0.0))
    minTR  = minTR + float(ped.get("mintr_bias", 0.0))

    # 고속도로 쾌속 주행 시(고속/원활) 보수성 과도 상승 방지
    if is_hw and speed_ok and speed >= 110 and cong <= 1:
        minTR = max(minTR, 1.80)
        dprof = "LONG"
        aprof = "SPORT"
        df = min(df, 1.55)

    # 절대 상/하한
    try:
        minTR = max(0.50, min(ABS_MINTR_MAX, float(minTR)))
        df    = max(1.00,  min(ABS_GDF_MAX,   float(df)))
    except Exception:
        minTR, df = 1.30, 1.00

    # ---- 저속/정체 추종성 강화 & 페달 킥 부스트 -------------------------
    # decide_params_from_traffic 내부 저속 블록(교체)
    if speed_ok and speed < 25.0:
        ped = dict(ped or {})

        if speed < 8.0:
            # 더 바짝 붙고, 제동 성향 더 축소
            minTR = min(minTR, 1.40 if not is_hw else 1.55)
            df = min(df, 1.15)
            dprof = "SHORT"
            if aprof in ("ECO", "TRAFFIC"):
                aprof = "NORMAL"

            ped["accelBoost"] = max(int(ped.get("accelBoost", 0) or 0), 15)
            try:
                ga = float(ped.get("GlideAggressiveness", 0.5))
            except Exception:
                ga = 0.5
            ped["GlideAggressiveness"] = f"{min(ga, 0.40):.2f}"
            try:
                jl = float(ped.get("JerkLimit", 2.5))
            except Exception:
                jl = 2.5
            ped["JerkLimit"] = f"{max(jl, 2.40):.2f}"
            try:
                ab = float(ped.get("AgilityBump", 0.02))
            except Exception:
                ab = 0.02
            ped["AgilityBump"] = f"{max(ab, 0.10):.2f}"

        else:
            # 8~25km/h: 한 단계만 완화
            minTR = min(minTR, 1.55 if not is_hw else 1.65)
            df = min(df, 1.25)
            if dprof == "LONG":
                dprof = "MEDIUM"
            if aprof == "ECO":
                aprof = "TRAFFIC"

            ped["accelBoost"] = max(int(ped.get("accelBoost", 0) or 0), 10)
            try:
                ga = float(ped.get("GlideAggressiveness", 0.5))
            except Exception:
                ga = 0.5
            ped["GlideAggressiveness"] = f"{min(ga, 0.50):.2f}"
            try:
                jl = float(ped.get("JerkLimit", 2.5))
            except Exception:
                jl = 2.5
            ped["JerkLimit"] = f"{max(jl, 2.20):.2f}"
            try:
                ab = float(ped.get("AgilityBump", 0.02))
            except Exception:
                ab = 0.02
            ped["AgilityBump"] = f"{max(ab, 0.08):.2f}"

    # 최종 안전 클램프(감소 방향만 있었지만 한 번 더 보장)
    try:
        minTR = max(0.50, min(ABS_MINTR_MAX, float(minTR)))
        df    = max(1.00,  min(ABS_GDF_MAX,   float(df)))
    except Exception:
        minTR, df = 1.30, 1.00

    # ---- basis & enable -------------------------------------------------
    basis = {
        "congestion":        get_congestion_text(cong),
        "congestion_api":    get_congestion_text(cong_api),
        "congestion_speed":  get_congestion_text(cong_speed),
        "speed":             float(speed) if speed_ok else None,
        "speedSource":       "tmap" if has_tmap_speed else "gps",
        "roadType":          get_road_type_text(rtyp),
        "distance":          dist,
        "distanceWeight":    w_dist,
        "ageSeconds":        age_s,
        "isHighway":         is_hw,
        "confidence":        confidence,
        "startNodeName":     sname,
        "endNodeName":       ename,
        "personality": {
            "brake_sens": DRIVER_PROFILE.get("brake_sens"),
            "accel_sens": DRIVER_PROFILE.get("accel_sens"),
        },
        "brakeMetrics": {
            "freq_per_min": BRAKE_METRICS["freq_per_min"],
            "score":        BRAKE_METRICS["score"],
        }
    }

    good_cong  = basis["congestion"] in ("원활","서행","지체","정체")
    good_speed = isinstance(basis["speed"], (int, float))
    good_road  = basis["roadType"] and basis["roadType"] != "-"
    good_dist  = basis["distance"] is not None
    apply_enabled = (good_cong or good_speed or good_road or good_dist) and (confidence in ("mid","high"))

    dyn = _compute_dyntr_overrides(is_hw)

    return {
        "minTR":         f"{minTR:.1f}",
        "globalDfMod":   f"{df:.1f}",
        "accelProfile":  aprof,
        "distanceProfile": dprof,
        "basis":         basis,
        "applyEnabled":  apply_enabled,
        "profile":       "tmap",
        "pedal":         ped,
        "dyntr":         dyn,
    }

def _rate_limit_seconds():
    v = _get_speed_kmh()
    cong = 0
    try:
        if latest_traffic.get("features"):
            cong = int(latest_traffic["features"][0].get("congestion") or 0)
    except Exception:
        cong = 0

    # 지체/정체 또는 저속이면 짧게, 그 외는 길게
    # 효과: 막힐수록 빨리 재튜닝. 원활/고속에선 튐 방지.
    if v < 10.0 or cong >= 4:   # 정체
        return 15
    if v < 25.0 or cong == 3:   # 지체
        return 20
    if cong == 2:               # 서행
        return 35
    return 45



# --------- 운전자 성향 → 콤마페달/제동 파라미터 매핑 ---------
def _compute_pedal_overrides():
    bs = _clamp01(DRIVER_PROFILE.get("brake_sens", 0.5))
    aS = _clamp01(DRIVER_PROFILE.get("accel_sens", 0.5))

    # accelBoost 단계
    boost_steps = [0, 5, 10, 15]
    accel_boost = boost_steps[int(round(aS * 3))]

    # AccelControl 힌트
    if aS >= 0.75: accel_mode = "SPORT"
    elif aS <= 0.25: accel_mode = "ECO"
    else: accel_mode = "NORMAL"

    # 글라이드/민첩/저크
    glide = round(_lerp(0.30, 0.80, 1.0 - aS), 2)  # 차분할수록 ↑
    agility = round(_lerp(0.02, 0.10, aS), 2)
    jerk = 1.2 + 2.8 * (0.65 * aS - 0.35 * bs)     # 대략 1.2~4.0
    jerk = float(_clamp_float(jerk, 1.20, 4.00, digits=2))

    # 브레이크 쪽 bias 소폭
    df_bias    = round(0.10 * bs, 2)  # globalDfMod +0~+0.10
    mintr_bias = round(0.10 * bs, 2)  # minTR      +0~+0.10

    return {
        "AccelControl": accel_mode,
        "accelBoost": accel_boost,
        "GlideAggressiveness": f"{glide:.2f}",
        "AgilityBump": f"{agility:.2f}",
        "JerkLimit": f"{jerk:.2f}",
        "df_bias": df_bias,
        "mintr_bias": mintr_bias,
    }

# --------- 운전자 성향 + 브레이크 빈도 → DynTR/TTC/THW/ΔTR 캡 ---------
def _compute_dyntr_overrides(is_hw: bool):
    bs = _clamp01(DRIVER_PROFILE.get("brake_sens", 0.5))
    brake_freq_score = _clamp01(BRAKE_METRICS["score"])
    eff = max(bs, brake_freq_score)  # 더 보수적으로

    # 사용자가 요청한 권장 범위에 맞춤
    # - 고속도로 ΔTR 캡: 1.2~1.4
    # - 도심 ΔTR 캡: 0.8~1.0
    max_delta_hw    = _lerp(1.20, 1.40, eff)
    max_delta_urban = _lerp(0.80, 1.00, eff)

    # 브레이크 자주 밟음 → TTC 게이트/게인 상향
    ttc_gate_s = _lerp(3.50, 4.00, eff)          # 3.5 ~ 4.0
    thw_gain   = 1.00 + _lerp(0.10, 0.20, eff)   # +0.10 ~ +0.20
    ttc_gain   = 1.00 + _lerp(0.10, 0.20, eff)   # +0.10 ~ +0.20

    return {
        "TTCGateS": round(ttc_gate_s, 2),
        "THWGain":  round(thw_gain, 2),
        "TTCGain":  round(ttc_gain, 2),
        "MaxDeltaHW": round(max_delta_hw, 2),
        "MaxDeltaUrban": round(max_delta_urban, 2),
    }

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
            "distance": f.get("distance"),
            "updateTime": f.get("updateTime"),
            "startNodeName": f.get("startNodeName"),
            "endNodeName": f.get("endNodeName"),
            "localDong": f.get("localDong"),  # ★ 응답에 현위치 동 포함
        })
    return jsonify({"features": transformed})

@app.route("/traffic_decision")
def traffic_decision():
    return jsonify(decide_params_from_traffic(latest_traffic))

@app.route("/apply_traffic_decision", methods=["POST"])
def apply_traffic_decision():
    """교통/상황 기반 파라미터를 안전하게 적용.
    - 숫자/문자 혼합을 한 번만 정규화(_f, _fmt2)
    - 변화 없으면 쓰지 않음(디바운스)
    - 저속 재가속(앞차 재획득) 경우만 쿨다운 완화
    - 적용 직후 스톨가드로 '멍때림' 발생 시 자동 롤백
    """
    global _last_apply_ts, _last_apply_thread

    # --- 의사결정 산출
    dec = decide_params_from_traffic(latest_traffic)
    if not dec.get("applyEnabled", False):
        return jsonify({
            "status": "blocked",
            "reason": "basis_not_ready",
            "decision": dec
        }), 409

    # --- 목표 기본값(문자일 수 있음)을 안전 범위로 문자열로 클램프
    acc   = dec["accelProfile"]
    dist  = dec["distanceProfile"]
    mintr = _clamp_float(dec["minTR"],       0.50, ABS_MINTR_MAX, digits=2)
    gdf   = _clamp_float(dec["globalDfMod"], 1.00, ABS_GDF_MAX,   digits=2)

    ped   = dec.get("pedal", {}) or {}
    v_now = _get_speed_kmh()
    if v_now < 5.0:
        # 정지/초저속: ECO/TRAFFIC면 최소 NORMAL, 킥 보강
        if acc in ("ECO", "TRAFFIC"):
            acc = "NORMAL"
        ped = _boost_when_stopped(ped)

    # --- 현재 파라미터 로드 & 안전 숫자/문자 헬퍼
    cur = load_params()

    def _f(v, dflt=0.0):
        """숫자/문자/None 모두 안전하게 float 변환"""
        try:
            return float(v)
        except Exception:
            try:
                return float(str(v).strip())
            except Exception:
                return float(dflt)

    def _fmt2(x):
        """소수점 2자리 문자열로 일관 저장"""
        return f"{_f(x):.2f}"

    # 현재값(혼합 타입 방어)
    cur_tr   = _f(cur.get("minTR", 1.3), 1.3)
    cur_df   = _f(cur.get("globalDfMod", 1.0), 1.0)
    cur_acc  = str(cur.get("AccelControl"))
    cur_dist = str(cur.get("DynamicTRGap"))

    cur_pedal = {
        "AccelControl":        cur_acc,
        "accelBoost":          int(_f(cur.get("accelBoost", 0), 0)),
        "GlideAggressiveness": _fmt2(cur.get("GlideAggressiveness", 0.50)),
        "AgilityBump":         _fmt2(cur.get("AgilityBump",         0.02)),
        "JerkLimit":           _fmt2(cur.get("JerkLimit",           2.50)),
    }

    # 목표값(문자 서식 정규화)
    want_tr = _f(mintr)  # _clamp_float가 문자열을 반환하므로 float으로 정규화
    want_df = _f(gdf)

    want_pedal = {
        "AccelControl":        str(ped.get("AccelControl",        cur_pedal["AccelControl"])),
        "accelBoost":          int(ped.get("accelBoost",          cur_pedal["accelBoost"])),
        "GlideAggressiveness": _fmt2(ped.get("GlideAggressiveness", cur_pedal["GlideAggressiveness"])),
        "AgilityBump":         _fmt2(ped.get("AgilityBump",         cur_pedal["AgilityBump"])),
        "JerkLimit":           _fmt2(ped.get("JerkLimit",           cur_pedal["JerkLimit"])),
    }

    dyn = dec.get("dyntr", {}) or {}
    want_dyn = {
        "DynTR_TTCGateS":      _fmt2(dyn.get("TTCGateS",      cur.get("DynTR_TTCGateS",      3.50))),
        "DynTR_THWGain":       _fmt2(dyn.get("THWGain",       cur.get("DynTR_THWGain",       1.00))),
        "DynTR_TTCGain":       _fmt2(dyn.get("TTCGain",       cur.get("DynTR_TTCGain",       1.00))),
        "DynTR_MaxDeltaHW":    _fmt2(dyn.get("MaxDeltaHW",    cur.get("DynTR_MaxDeltaHW",    1.20))),
        "DynTR_MaxDeltaUrban": _fmt2(dyn.get("MaxDeltaUrban", cur.get("DynTR_MaxDeltaUrban", 0.80))),
    }
    cur_dyn = {
        "DynTR_TTCGateS":      _fmt2(cur.get("DynTR_TTCGateS",      3.50)),
        "DynTR_THWGain":       _fmt2(cur.get("DynTR_THWGain",       1.00)),
        "DynTR_TTCGain":       _fmt2(cur.get("DynTR_TTCGain",       1.00)),
        "DynTR_MaxDeltaHW":    _fmt2(cur.get("DynTR_MaxDeltaHW",    1.20)),
        "DynTR_MaxDeltaUrban": _fmt2(cur.get("DynTR_MaxDeltaUrban", 0.80)),
    }

    # --- 변화 감지(숫자 의미/서식 포함 비교)
    EPS_TR = 0.03
    EPS_DF = 0.03
    tr_changed    = abs(want_tr - cur_tr) >= EPS_TR
    df_changed    = abs(want_df - cur_df) >= EPS_DF
    prof_changed  = (str(acc) != cur_acc) or (str(dist) != cur_dist)
    pedal_changed = any([
        want_pedal["AccelControl"]        != cur_pedal["AccelControl"],
        want_pedal["accelBoost"]          != cur_pedal["accelBoost"],
        want_pedal["GlideAggressiveness"] != cur_pedal["GlideAggressiveness"],
        want_pedal["AgilityBump"]         != cur_pedal["AgilityBump"],
        want_pedal["JerkLimit"]           != cur_pedal["JerkLimit"],
    ])
    dyn_changed   = any([want_dyn[k] != cur_dyn[k] for k in cur_dyn.keys()])

    # --- 저속 킥(앞차 재획득/출발) 판단: v<12 & accelBoost↑ 또는 JerkLimit↑
    try:
        ped_kick = (
            v_now < 12.0 and (
                want_pedal["accelBoost"] > cur_pedal["accelBoost"] or
                _f(want_pedal["JerkLimit"]) > _f(cur_pedal["JerkLimit"]) - 1e-6
            )
        )
    except Exception:
        ped_kick = False

    # --- 연속 적용 차단(쿨다운) — 저속 킥만 8초로 완화
    now = time.time()
    cooldown = _rate_limit_seconds()
    if ped_kick and cooldown > 8:
        cooldown = 8
    if (now - _last_apply_ts) < cooldown:
        return jsonify({
            "status": "blocked",
            "reason": "rate_limited",
            "cooldown_s": int(cooldown - (now - _last_apply_ts)),
            "decision": dec
        }), 429

    # --- 변경 없으면 쓰지 않음(디바운스)
    if not (tr_changed or df_changed or prof_changed or pedal_changed or dyn_changed):
        return jsonify({
            "status": "skipped",
            "reason": "below_eps_or_no_change",
            "decision": dec
        }), 200

    # --- 적용 전 스냅샷(롤백 대비)
    snapshot_keys = [
        "AccelControl","DynamicTRGap","minTR","globalDfMod","accelBoost",
        "AgilityBump","GlideAggressiveness","JerkLimit","currentProfile",
        "DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban"
    ]
    snap = _snapshot_params_for(snapshot_keys)
    _atomic_write_json(ROLLBACK_FILE, snap)

    # --- 파일 저장(문자열 일관) + Params.put(변경 시에만)
    data = load_params()
    data["AccelControl"]   = str(acc)
    data["DynamicTRGap"]   = str(dist)
    data["minTR"]          = _fmt2(mintr)
    data["globalDfMod"]    = _fmt2(gdf)
    data["currentProfile"] = "tmap"
    save_params(data)

    def _safe_put(k, v):
        try:
            params.put(k, str(v))
        except Exception as e:
            print("[Params.put error]", k, e)

    # pedal
    if pedal_changed:
        _safe_put("AccelControl",        want_pedal["AccelControl"])
        _safe_put("accelBoost",          int(want_pedal["accelBoost"]))
        _safe_put("GlideAggressiveness", want_pedal["GlideAggressiveness"])
        _safe_put("AgilityBump",         want_pedal["AgilityBump"])
        _safe_put("JerkLimit",           want_pedal["JerkLimit"])

    # DynTR/TTC/THW/ΔTR
    if dyn_changed:
        _safe_put("DynTR_TTCGateS",      want_dyn["DynTR_TTCGateS"])
        _safe_put("DynTR_THWGain",       want_dyn["DynTR_THWGain"])
        _safe_put("DynTR_TTCGain",       want_dyn["DynTR_TTCGain"])
        _safe_put("DynTR_MaxDeltaHW",    want_dyn["DynTR_MaxDeltaHW"])
        _safe_put("DynTR_MaxDeltaUrban", want_dyn["DynTR_MaxDeltaUrban"])

    # --- 스톨가드 시작(차가 못 움직이면 자동 롤백)
    _last_apply_ts = time.time()
    try:
        if not (_last_apply_thread and _last_apply_thread.is_alive()):
            _last_apply_thread = threading.Thread(
                target=_stall_guard_after_apply,
                args=(_last_apply_ts, snapshot_keys),
                daemon=True
            )
            _last_apply_thread.start()
    except Exception as e:
        print("[SAFE] failed to start stall-guard:", e)

    return jsonify({
        "status": "ok",
        "applied": {
            "AccelControl":  acc,
            "DynamicTRGap":  dist,
            "minTR":         _fmt2(mintr),
            "globalDfMod":   _fmt2(gdf),
            "currentProfile":"tmap",
            "pedal":         want_pedal,
            "dyntr":         want_dyn,
        },
        "decision": dec
    })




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
    }
    for key, value in new_data.items():
        try:
            mapped = param_key_map.get(key, key)

            if mapped in ["AccelControl","DynamicTRGap","currentProfile"]:
                data[mapped] = str(value); params.put(mapped, str(value))

            elif mapped == "minTR":
                norm = _clamp_float(value, 0.50, ABS_MINTR_MAX, digits=2)
                data[mapped] = norm; params.put(mapped, norm)

            elif mapped == "globalDfMod":
                norm = _clamp_float(value, 1.00, ABS_GDF_MAX, digits=2)
                data[mapped] = norm; params.put(mapped, norm)

            elif mapped == "accelBoost":
                try: iv = int(value)
                except Exception: iv = 0
                iv = iv if iv in (0,5,10,15) else 0
                data[mapped] = iv; params.put(mapped, str(iv))

            elif mapped == "AgilityBump":
                norm = _clamp_float(value, 0.00, 0.10, digits=2)
                data[mapped] = norm; params.put(mapped, norm)

            elif mapped == "GlideAggressiveness":
                norm = _clamp_float(value, 0.00, 1.00, digits=2)
                data[mapped] = norm; params.put(mapped, norm)

            elif mapped == "JerkLimit":
                norm = _nonneg_float(value, default=DEFAULTS["JerkLimit"], digits=2, hi=10.0)
                data[mapped] = norm; params.put(mapped, norm)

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
                data[mapped] = norm; params.put(mapped, norm)

            else:
                data[mapped] = str(value)

        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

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
                "ts": cur.get("ts"),
            }

            need_send = False
            now = time.time()

            if prev is None:
                need_send = True
            else:
                d_spd = abs((out["speed"] or 0.0) - (prev["speed"] or 0.0))
                d_m = meters_between(prev["lat"], prev["lon"], out["lat"], out["lon"])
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
            "DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban"]
    for key in keys:
        if key not in new_data: continue
        val = new_data[key]
        try:
            if key in ["AccelControl","DynamicTRGap","currentProfile"]:
                data[key] = str(val); params.put(key, str(val))

            elif key == "minTR":
                norm = _clamp_float(val, 0.50, ABS_MINTR_MAX, digits=2)
                data[key] = norm; params.put(key, norm)

            elif key == "globalDfMod":
                norm = _clamp_float(val, 1.00, ABS_GDF_MAX, digits=2)
                data[key] = norm; params.put(key, norm)

            elif key == "accelBoost":
                try: iv = int(val)
                except Exception: iv = 0
                iv = iv if iv in (0,5,10,15) else 0
                data[key] = iv; params.put(key, str(iv))

            elif key == "AgilityBump":
                norm = _clamp_float(val, 0.00, 0.10, digits=2)
                data[key] = norm; params.put(key, norm)

            elif key == "GlideAggressiveness":
                norm = _clamp_float(val, 0.00, 1.00, digits=2)
                data[key] = norm; params.put(key, norm)

            elif key == "JerkLimit":
                norm = _nonneg_float(val, default=DEFAULTS["JerkLimit"], digits=2, hi=10.0)
                data[key] = norm; params.put(key, norm)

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
                data[key] = norm; params.put(key, norm)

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
    threading.Thread(target=gps_listener, daemon=True).start()
    threading.Thread(target=traffic_updater, daemon=True).start()
    threading.Thread(target=sm_updater, daemon=True).start()
    threading.Thread(target=_heartbeat_writer, daemon=True).start()   # ★ 추가
    threading.Thread(target=driving_metrics_updater, daemon=True).start()  # ★ 추가

    # Flask 개발서버는 reloader 끄고 쓰세요(중복 프로세스 방지)
    app.run(host="0.0.0.0", port=8080, debug=False, use_reloader=False, threaded=True)

if __name__=="__main__":
    main()
