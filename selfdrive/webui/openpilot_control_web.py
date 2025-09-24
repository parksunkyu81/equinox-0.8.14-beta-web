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
from datetime import datetime, timezone, timedelta
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from functools import lru_cache
from collections import deque
import subprocess
import logging

# ───────────────────────── Logging ───────────────────────── #
logging.getLogger("werkzeug").setLevel(logging.ERROR)
logging.getLogger("werkzeug").propagate = False
for noisy in ("urllib3", "urllib3.connectionpool", "requests"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger(noisy).propagate = False

# ───────────────────────── Healthcheck ───────────────────────── #
MONITOR_SCRIPT   = "/data/openpilot/selfdrive/webui/webui_root_monitor.sh"
HEALTH_MARKER    = "/data/openpilot/selfdrive/webui/.healthcheck.boot"
SHELL_BIN        = "/system/bin/sh" if os.path.exists("/system/bin/sh") else "/bin/sh"

APPLY_RATE_LIMIT_S   = 45
STALL_GUARD_WINDOW_S = 12
STALL_GUARD_SPEED_KMH = 3.0
ROLLBACK_FILE = "/data/openpilot/selfdrive/webui/last_apply.json"

_last_apply_ts = 0.0
_last_apply_thread = None

def _read_boot_id() -> str:
    p = "/proc/sys/kernel/random/boot_id"
    try:
        with open(p, "r") as f:
            return f.read().strip()
    except Exception:
        try:
            with open("/proc/uptime", "r") as f:
                up = float((f.read().split() or ["0"])[0])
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

def _write_marker():
    _ensure_dir(HEALTH_MARKER)
    try:
        with open(HEALTH_MARKER, "w") as f:
            f.write(_read_boot_id() + "\n")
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
    proc = subprocess.Popen(
        [SHELL_BIN, MONITOR_SCRIPT],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
        close_fds=True, cwd="/" if os.path.isdir("/") else None,
        preexec_fn=os.setsid, env=dict(os.environ, LANG="C", LC_ALL="C"),
    )
    return proc.pid

# ───────────────────────── Globals ───────────────────────── #
KST = timezone(timedelta(hours=9))
sm = messaging.SubMaster(['controlsState'])
_latest_is_highway = False

latest_traffic = {"features": []}

GPS_LOCK = threading.RLock()
last_gps_status = {"lat": None, "lon": None, "speed": 0.0, "ts": 0.0, "heading": None}

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
TMAP_RG_URL  = "https://apis.openapi.sk.com/tmap/geo/reversegeocoding"
TRAFFIC_UPDATE_INTERVAL = 120
ZOOM_LEVEL = 14
GPS_PORT = 11123
PARAM_FILE = "/data/params.json"

save_lock = threading.Lock()
app = Flask(__name__)
params = Params()

DEFAULTS = {
    "AccelControl":  "AUTO",
    "DynamicTRGap":  "AUTO",
    "minTR":         "1.0",
    "globalDfMod":   "1.0",
    "accelBoost":    0,
    "AgilityBump":         "0.00",
    "GlideAggressiveness": "0.50",
    "JerkLimit":           "2.50",
    "currentProfile":      "custom",
    "DynTR_TTCGateS":      "3.50",
    "DynTR_THWGain":       "1.00",
    "DynTR_TTCGain":       "1.00",
    "DynTR_MaxDeltaHW":    "1.20",
    "DynTR_MaxDeltaUrban": "0.80",
}

DRIVER_PROFILE = {"brake_sens": 0.50, "accel_sens": 0.50}
BRAKE_METRICS = {"events_5m": deque(), "freq_per_min": 0.0, "score": 0.0}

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
    try: v = float(val)
    except Exception: v = float(lo)
    v = max(lo, min(hi, v))
    fmt = "{:." + str(digits) + "f}"
    return fmt.format(v)

def _clamp01(x):
    try: x = float(x)
    except Exception: return 0.0
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

def _lerp(a, b, t): return a + (b - a) * _clamp01(t)

def set_last_gps(lat, lon, speed, heading=None):
    with GPS_LOCK:
        last_gps_status["lat"] = lat
        last_gps_status["lon"] = lon
        last_gps_status["speed"] = speed
        last_gps_status["ts"] = time.time()
        if heading is not None:
            try: last_gps_status["heading"] = float(heading) % 360.0
            except Exception: last_gps_status["heading"] = None

def get_last_gps_copy():
    with GPS_LOCK:
        return dict(last_gps_status)

# ─────────── Fast distance helpers (틱당 준비) ─────────── #
def _mk_fastmeter(lat_ref):
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat_ref if lat_ref is not None else 0.0))
    def dist(lat1, lon1, lat2, lon2):
        dx = (lon2 - lon1) * m_per_deg_lon
        dy = (lat2 - lat1) * m_per_deg_lat
        return math.hypot(dx, dy)
    return dist

# 좌표순서 자동판별(가벼운 근사 거리)
def _dist_point_auto(lat, lon, p, fastdist):
    try:
        x = float(p[0]); y = float(p[1])
    except Exception:
        return float('inf')
    d1 = fastdist(lat, lon, y, x)  # [lon,lat] 가정
    d2 = fastdist(lat, lon, x, y)  # [lat,lon] 가정
    return d1 if d1 <= d2 else d2

def _seg_bearing_for_idx(seg, idx):
    if not seg or idx is None or len(seg) < 2:
        return None
    if idx < len(seg) - 1:
        a, b = seg[idx], seg[idx+1]
    else:
        a, b = seg[idx-1], seg[idx]
    return bearing_between(a[1], a[0], b[1], b[0])

def bearing_between(lat1, lon1, lat2, lon2):
    if None in (lat1, lon1, lat2, lon2): return None
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    λ1, λ2 = math.radians(lon1), math.radians(lon2)
    y = math.sin(λ2-λ1) * math.cos(φ2)
    x = math.cos(φ1)*math.sin(φ2) - math.sin(φ1)*math.cos(φ2)*math.cos(λ2-λ1)
    θ = math.degrees(math.atan2(y, x))
    return (θ + 360.0) % 360.0

def meters_between(lat1, lon1, lat2, lon2):
    if None in (lat1, lon1, lat2, lon2): return 0.0
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians((lat1 + lat2) / 2.0))
    dx = (lon2 - lon1) * m_per_deg_lon
    dy = (lat2 - lat1) * m_per_deg_lat
    return math.hypot(dx, dy)

def nmea_to_decimal(coord, direction):
    if not coord or coord == "0": return None
    if "." not in coord: return None
    parts = coord.split(".")
    degrees_len = 2 if len(parts[0]) <= 4 else 3
    degrees = float(coord[:degrees_len]); minutes = float(coord[degrees_len:])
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

# ───────────────── SubMaster (주기 완화) ───────────────── #
def sm_updater():
    global _latest_is_highway
    while True:
        try:
            sm.update(0)
            if sm.alive.get('controlsState'):
                try:
                    _latest_is_highway = bool(sm['controlsState'].isHighway)
                except Exception:
                    _latest_is_highway = False
        except Exception as e:
            print("[SM Error]", e)
        time.sleep(0.10)  # 10Hz (was 20Hz)

def get_is_highway():
    if sm.alive.get('controlsState') and sm.updated.get('controlsState'):
        return _latest_is_highway
    if latest_traffic.get("features"):
        road_type = latest_traffic["features"][0].get("roadType")
        return road_type in ["001", "002"]
    return False

# ───────────────── GPS Listener ───────────────── #
def gps_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 256 * 1024)
    except Exception:
        pass
    sock.bind(("", GPS_PORT))
    sock.setblocking(False)
    last_received_time = 0
    print(f"[GPS] Listening on UDP port {GPS_PORT}...")

    prev_lat, prev_lon = None, None

    while True:
        try:
            data, _ = sock.recvfrom(1024)
            line = data.decode("utf-8", errors="ignore").strip()
            if line.startswith("$GPRMC") or line.startswith("$GNRMC") or line.startswith("$GARMC") or line.startswith("$GLRMC"):
                parts = line.split(",")
                if len(parts) >= 12 and parts[2] == "A":
                    lat = nmea_to_decimal(parts[3], parts[4])
                    lon = nmea_to_decimal(parts[5], parts[6])
                    speed_knots = float(parts[7]) if parts[7] else 0.0
                    speed_kmh = round(speed_knots * 1.852, 2)
                    heading = None
                    try:
                        if parts[8]:
                            heading = float(parts[8]) % 360.0
                    except Exception:
                        heading = None
                    if heading is None and prev_lat is not None and prev_lon is not None and lat and lon:
                        if meters_between(prev_lat, prev_lon, lat, lon) >= 2.0:
                            heading = bearing_between(prev_lat, prev_lon, lat, lon)
                    set_last_gps(round(lat, 6) if lat is not None else None,
                                 round(lon, 6) if lon is not None else None,
                                 speed_kmh, heading)
                    prev_lat, prev_lon = lat, lon
                    last_received_time = time.time()
        except BlockingIOError:
            pass
        except Exception as e:
            set_last_gps(None, None, 0.0, None)
            print(f"[GPS] Error: {e}")

        if time.time() - last_received_time > 3:
            set_last_gps(None, None, 0.0, None)

        time.sleep(0.06)  # ~16Hz → 약간 완화

# ─────────────── 주행 메트릭(주기 완화) ─────────────── #
def driving_metrics_updater():
    last_v = None; last_t = None; cooldown_until = 0.0
    A_THRESH = -1.8; COOLDOWN = 1.5; WINDOW_S = 300.0
    while True:
        cur = get_last_gps_copy()
        v_ms = float(cur.get("speed") or 0.0) / 3.6
        now  = time.time()
        if last_v is not None and last_t is not None:
            dt = max(0.08, now - last_t)  # 8~12Hz
            a  = (v_ms - last_v) / dt
            if (a <= A_THRESH) and (now >= cooldown_until) and v_ms > 0.5:
                BRAKE_METRICS["events_5m"].append(now)
                cooldown_until = now + COOLDOWN
        while BRAKE_METRICS["events_5m"] and (now - BRAKE_METRICS["events_5m"][0] > WINDOW_S):
            BRAKE_METRICS["events_5m"].popleft()
        freq_per_min = (len(BRAKE_METRICS["events_5m"]) / (WINDOW_S / 60.0))
        BRAKE_METRICS["freq_per_min"] = round(freq_per_min, 3)
        BRAKE_METRICS["score"] = max(0.0, min(1.0, freq_per_min / 1.0))
        last_v = v_ms; last_t = now
        time.sleep(0.12)

# ───────────────── HTTP session ───────────────── #
_http = requests.Session()
_retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
_adapter = HTTPAdapter(max_retries=_retry, pool_connections=10, pool_maxsize=10)
_http.mount("http://", _adapter); _http.mount("https://", _adapter)

def fetch_traffic(lat, lon):
    url = (f"https://apis.openapi.sk.com/tmap/traffic"
           f"?version=1&centerLat={lat}&centerLon={lon}"
           f"&trafficType=AUTO&radius=4&zoomLevel={ZOOM_LEVEL}")
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    r = _http.get(url, headers=headers, timeout=(3, 8))
    r.raise_for_status()
    return r.json()

# ───────────────── Reverse Geocoding ───────────────── #
@lru_cache(maxsize=512)
def _reverse_geocode_cached(lon_r, lat_r):
    try:
        headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
        params = {"coordType": "WGS84GEO", "addressType": "A10", "lon": lon_r, "lat": lat_r}
        r = _http.get(TMAP_RG_URL, headers=headers, params=params, timeout=(3, 3))
        r.raise_for_status()
        j = r.json(); info = j.get("addressInfo") or {}
        return (info.get("legalDong") or info.get("dong") or info.get("roadName") or info.get("fullAddress"))
    except Exception:
        return None

def reverse_geocode_name(lon, lat, round_digits=5):
    if lon is None or lat is None: return None
    return _reverse_geocode_cached(round(float(lon), round_digits), round(float(lat), round_digits))

@lru_cache(maxsize=1024)
def _reverse_geocode_info_cached(lon_r, lat_r):
    try:
        headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
        params = {"coordType": "WGS84GEO", "addressType": "A10", "lon": lon_r, "lat": lat_r}
        r = _http.get(TMAP_RG_URL, headers=headers, params=params, timeout=(3, 3))
        r.raise_for_status()
        j = r.json() or {}; info = j.get("addressInfo") or {}
        return {"legalDong": info.get("legalDong"),
                "adminDong": info.get("adminDong") or info.get("dong"),
                "roadName":  info.get("roadName"),
                "fullAddress": info.get("fullAddress")}
    except Exception:
        return {}

def reverse_geocode_info(lon, lat, round_digits=5):
    if lon is None or lat is None: return {}
    return _reverse_geocode_info_cached(round(float(lon), round_digits),
                                        round(float(lat), round_digits))

def _pick_best_dong(info_dict):
    a = (info_dict or {}).get("adminDong"); l = (info_dict or {}).get("legalDong")
    for v in (a, l):
        if v and isinstance(v, str) and v.strip():
            return v.strip()
    return None

# dong override (옵션)
DONG_OVERRIDE_FILE = "/data/openpilot/selfdrive/webui/dong_overrides.json"
_DONG_OVERRIDES = None
def _load_dong_overrides():
    global _DONG_OVERRIDES
    if _DONG_OVERRIDES is not None: return _DONG_OVERRIDES
    try:
        with open(DONG_OVERRIDE_FILE, "r") as f:
            _DONG_OVERRIDES = json.load(f) or []
    except Exception:
        _DONG_OVERRIDES = []
    return _DONG_OVERRIDES

def _override_name(lon, lat):
    try:
        for o in _load_dong_overrides():
            bbox = o.get("bbox")
            if not bbox or len(bbox) != 4: continue
            minlon, minlat, maxlon, maxlat = map(float, bbox)
            if minlon <= lon <= maxlon and minlat <= lat <= maxlat:
                nm = (o.get("name") or "").strip()
                if nm: return nm
    except Exception:
        pass
    return None

# dong 캐시(자주 안 바뀌게)
_LOCAL_DONG_CACHE = {"lon": None, "lat": None, "name": None, "ts": 0.0}
def _dong_at(lon, lat):
    if lon is None or lat is None: return None
    now = time.time()
    prev = _LOCAL_DONG_CACHE
    if (prev["name"] is not None and
        meters_between(prev["lat"], prev["lon"], lat, lon) < 80.0 and
        (now - prev["ts"]) < 600.0):
        return prev["name"]
    ov = _override_name(float(lon), float(lat))
    if ov:
        _LOCAL_DONG_CACHE.update({"lon": lon, "lat": lat, "name": ov, "ts": now})
        return ov
    info = reverse_geocode_info(lon, lat)
    name = _pick_best_dong(info)
    if name:
        _LOCAL_DONG_CACHE.update({"lon": lon, "lat": lat, "name": name, "ts": now})
    return name

def _pick_node_names_from_props(props):
    def first_non_empty(*vals):
        for v in vals:
            if v is None: continue
            s = str(v).strip()
            if s: return s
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

# ─────────────── Polyline walk (이름용) ─────────────── #
def _walk_along_polyline(seg, start_idx, step, limit_m=120, fastdist=None):
    if not seg or start_idx is None: return start_idx, None
    i = max(0, min(len(seg)-1, int(start_idx)))
    cur = seg[i]; acc = 0.0
    while True:
        j = i + step
        if j < 0 or j >= len(seg): return i, cur
        nxt = seg[j]
        la1, lo1 = cur[1], cur[0]; la2, lo2 = nxt[1], nxt[0]
        d = fastdist(la1, lo1, la2, lo2) if fastdist else meters_between(la1, lo1, la2, lo2)
        acc += d; i = j; cur = nxt
        if acc >= float(limit_m): return i, cur

def _dominant_dong(*dongs):
    cand = [d for d in dongs if d]
    if not cand: return None
    best, cnt = None, 0
    for d in set(cand):
        c = cand.count(d)
        if c > cnt: best, cnt = d, c
    return best or cand[0]

# ───────────────── Traffic updater (CPU↓) ───────────────── #
ABS_MINTR_MAX = 2.40
ABS_GDF_MAX   = 2.20
URBAN_MINTR_BASE = 1.40
HW_MINTR_BASE    = 1.65

def traffic_updater():
    """
    성능 핵심:
      1) coarse pass: 전체 세그먼트를 성긴 stride로 스캔해 상위 후보 N개(min-dist)만 수집
      2) fine pass: 최상위 1개 세그먼트 주변만 정밀 스캔
      3) 평균속도/혼잡도는 후보 N개만 가중 평균
    """
    global latest_traffic

    FEATURE_MAX       = 250      # 서버 응답에서 최대 고려할 feature 수
    CANDIDATE_LIMIT   = 12       # coarse 상위 후보 수 (가중 평균 대상)
    COARSE_TARGET_SAMPLES_PER_SEG = 40  # 각 세그먼트 coarse 최대 샘플 수
    EARLY_HIT_M       = 60.0
    CUT_DISTANCE_M    = 3000.0   # coarse 후보 컷
    LABEL_RECOMPUTE_MIN_S = 60.0 # 라벨 재계산 최소 간격

    last_label_ts = 0.0
    last_best_keys = None  # (best_props signature) → 변동 감지용

    while True:
        lat, lon = get_current_gps()
        if lat is None or lon is None:
            latest_traffic = {"features": []}
            time.sleep(TRAFFIC_UPDATE_INTERVAL)
            continue

        fastdist = _mk_fastmeter(lat)

        try:
            data = fetch_traffic(lat, lon)
            raw_features = (data.get("features") or [])[:FEATURE_MAX]
            if not raw_features:
                latest_traffic = {"features": []}
                time.sleep(TRAFFIC_UPDATE_INTERVAL)
                continue

            # ───── coarse pass ─────
            candidates = []  # (min_dist, props, seg, idx)
            global_min_dist = float('inf')
            best_props = None; best_seg = None; best_idx = None

            for f in raw_features:
                props = f.get("properties") or {}
                geom  = f.get("geometry") or {}
                coords_list = segments_from_coords(geom.get("coordinates", []))
                if not coords_list: continue

                min_dist = float('inf'); nearest_seg = None; nearest_idx = None

                for seg in coords_list:
                    L = len(seg)
                    if L == 0: continue
                    # 세그 길이에 따라 stride 조절(최대 COARSE_TARGET_SAMPLES_PER_SEG)
                    stride = max(1, L // COARSE_TARGET_SAMPLES_PER_SEG)
                    for i in range(0, L, stride):
                        p = seg[i]
                        dist = _dist_point_auto(lat, lon, p, fastdist)
                        if dist < min_dist:
                            min_dist = dist; nearest_seg = seg; nearest_idx = i
                            if dist <= EARLY_HIT_M: break
                    if min_dist <= EARLY_HIT_M: break

                if min_dist <= CUT_DISTANCE_M:
                    candidates.append((min_dist, props, nearest_seg, nearest_idx))
                    if min_dist < global_min_dist:
                        global_min_dist = min_dist
                        best_props = props; best_seg = nearest_seg; best_idx = nearest_idx

            if not candidates:
                latest_traffic = {"features": []}
                time.sleep(TRAFFIC_UPDATE_INTERVAL)
                continue

            # 상위 N개만 사용 (정렬 비용↓: nsmallest 대체로 간단 정렬)
            candidates.sort(key=lambda x: x[0])
            top = candidates[:CANDIDATE_LIMIT]

            # ───── fine pass (최상위 1개 세그먼트만) ─────
            if best_seg is not None and best_idx is not None:
                # 주변 ±window 범위만 정밀 스캔
                window = 15
                L = len(best_seg)
                i0 = max(0, min(L-1, int(best_idx)))
                lo = max(0, i0 - window); hi = min(L, i0 + window + 1)
                ref_min = float('inf'); ref_idx = i0
                for i in range(lo, hi):
                    p = best_seg[i]
                    d = _dist_point_auto(lat, lon, p, fastdist)
                    if d < ref_min:
                        ref_min = d; ref_idx = i
                global_min_dist = ref_min
                best_idx = ref_idx

            # ───── 가중 평균 (상위 후보만) ─────
            weighted_speed_sum = 0.0
            total_weight = 0.0
            congestion_counts = {0:0,1:0,2:0,3:0,4:0}
            road_type_counts = {}

            for dist, props, _, _ in top:
                w = 1.0 / (dist + 1.0)
                sp = props.get("speed")
                if sp is not None:
                    try: weighted_speed_sum += float(sp) * w
                    except Exception: pass
                total_weight += w

                cong = props.get("congestion")
                if isinstance(cong, (int, float)) and cong in congestion_counts:
                    congestion_counts[int(cong)] += w
                elif isinstance(cong, str):
                    m = {"자료없음":0, "원활":1, "서행":2, "지체":3, "정체":4}
                    if cong in m: congestion_counts[m[cong]] += w

                rtyp = props.get("roadType")
                if rtyp:
                    road_type_counts[rtyp] = road_type_counts.get(rtyp, 0) + w

            avg_speed = round((weighted_speed_sum / total_weight), 2) if total_weight > 0 else None
            max_congestion = max(congestion_counts.items(), key=lambda x: x[1])[0] if any(congestion_counts.values()) else 0
            most_common_road_type = max(road_type_counts.items(), key=lambda x: x[1])[0] if road_type_counts else None

            # ───── 라벨/방향 (스로틀링) ─────
            need_relabel = (time.time() - last_label_ts) > LABEL_RECOMPUTE_MIN_S
            start_name = end_name = None

            local_dong = _dong_at(lon, lat)

            if need_relabel and best_props and best_seg is not None and best_idx is not None:
                gps_heading = last_gps_status.get("heading")
                seg_brg = _seg_bearing_for_idx(best_seg, best_idx)
                forward_step = +1
                if gps_heading is not None and seg_brg is not None:
                    diff = abs(seg_brg - float(gps_heading)) % 360.0
                    diff = diff if diff <= 180.0 else 360.0 - diff
                    forward_step = +1 if diff <= 90.0 else -1

                f_idx, f_coord = _walk_along_polyline(best_seg, best_idx, forward_step, 120, fastdist)
                b_idx, b_coord = _walk_along_polyline(best_seg, best_idx, -forward_step, 120, fastdist)

                prop_s, prop_e = _pick_node_names_from_props(best_props)
                # 다수결은 필요할 때만(캐시/스로틀)
                dominant = _dominant_dong(local_dong, reverse_geocode_name(lon, lat))
                start_name = (local_dong or prop_s or dominant or "-")
                end_name   = (prop_e or dominant or local_dong or "-")
                last_label_ts = time.time()
            else:
                # 이전과 동일 세그일 가능성: 최소 안전망만
                start_name = local_dong or reverse_geocode_name(lon, lat) or "-"
                end_name   = local_dong or "-"

            # ───── 결과 저장 ─────
            latest_traffic = {
                "features": [{
                    "speed": avg_speed,
                    "nearestSpeed": (best_props.get("speed") if best_props else None),
                    "congestion": max_congestion,
                    "roadType": most_common_road_type,
                    "updateTime": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                    "distance": None if not math.isfinite(global_min_dist) else int(round(global_min_dist)),
                    "startNodeName": start_name,
                    "endNodeName": end_name,
                    "localDong": local_dong,
                }]
            }

        except Exception as e:
            print("[Traffic update error]", e)
            latest_traffic = {"features": []}

        time.sleep(TRAFFIC_UPDATE_INTERVAL)

# ──────────── Decision / Apply (기존 로직 유지) ──────────── #
def get_congestion_text(congestion):
    return {0:"자료없음",1:"원활",2:"서행",3:"지체",4:"정체"}.get(congestion,"-")

def get_road_type_text(rt):
    return {"001":"고속도로","002":"도시고속도로","004":"주요도로","005":"터널",
            "006":"한강교량","007":"한강주변도로","013":"수도권 주요국도"}.get(rt,"-")

def _get_speed_kmh():
    try:
        return float(get_last_gps_copy().get("speed") or 0.0)
    except Exception:
        return 0.0

def _compute_pedal_overrides():
    bs = _clamp01(DRIVER_PROFILE.get("brake_sens", 0.5))
    aS = _clamp01(DRIVER_PROFILE.get("accel_sens", 0.5))
    boost_steps = [0, 5, 10, 15]
    accel_boost = boost_steps[int(round(aS * 3))]
    accel_mode = "SPORT" if aS >= 0.75 else ("ECO" if aS <= 0.25 else "NORMAL")
    glide = round(_lerp(0.30, 0.80, 1.0 - aS), 2)
    agility = round(_lerp(0.02, 0.10, aS), 2)
    jerk = 1.2 + 2.8 * (0.65 * aS - 0.35 * bs)
    jerk = float(_clamp_float(jerk, 1.20, 4.00, digits=2))
    df_bias    = round(0.10 * bs, 2)
    mintr_bias = round(0.10 * bs, 2)
    return {
        "AccelControl": accel_mode,
        "accelBoost": accel_boost,
        "GlideAggressiveness": f"{glide:.2f}",
        "AgilityBump": f"{agility:.2f}",
        "JerkLimit": f"{jerk:.2f}",
        "df_bias": df_bias,
        "mintr_bias": mintr_bias,
    }

def _compute_dyntr_overrides(is_hw: bool):
    bs = _clamp01(DRIVER_PROFILE.get("brake_sens", 0.5))
    brake_freq_score = _clamp01(BRAKE_METRICS["score"])
    eff = max(bs, brake_freq_score)
    max_delta_hw    = _lerp(1.20, 1.40, eff)
    max_delta_urban = _lerp(0.80, 1.00, eff)
    ttc_gate_s = _lerp(3.50, 4.00, eff)
    thw_gain   = 1.00 + _lerp(0.10, 0.20, eff)
    ttc_gain   = 1.00 + _lerp(0.10, 0.20, eff)
    return {
        "TTCGateS": round(ttc_gate_s, 2),
        "THWGain":  round(thw_gain, 2),
        "TTCGain":  round(ttc_gain, 2),
        "MaxDeltaHW": round(max_delta_hw, 2),
        "MaxDeltaUrban": round(max_delta_urban, 2),
    }

def decide_params_from_traffic(tr):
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
            "minTR": "1.3", "globalDfMod": "1.0", "accelProfile": "NORMAL",
            "distanceProfile": "MEDIUM", "pedal": ped, "dyntr": dyn,
            "basis": basis, "applyEnabled": False
        }
    def _speed_congestion(speed_kph, is_hw):
        if speed_kph is None: return 0
        v = max(0.0, float(speed_kph))
        if is_hw:
            if v >= 90:  return 1
            if v >= 60:  return 2
            if v >= 30:  return 3
            return 4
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
        return 1.10

    if not tr or not tr.get("features"):
        return _neutral({"reason":"no_traffic_data"})

    f        = tr["features"][0]
    cong_raw = f.get("congestion", 0)
    spd      = f.get("nearestSpeed", None) or f.get("speed", None)
    dist     = f.get("distance", None)
    rtyp     = f.get("roadType", None)
    ts       = f.get("updateTime", None)
    sname    = f.get("startNodeName"); ename = f.get("endNodeName")

    try: gps_speed = float(last_gps_status.get("speed") or 0.0)
    except Exception: gps_speed = 0.0
    has_tmap_speed = isinstance(spd, (int, float))
    speed   = float(spd) if has_tmap_speed else gps_speed
    speed_ok = isinstance(speed, (int, float))

    age_s     = _secs_since_update(ts)
    close_ok  = (dist is None) or (isinstance(dist, (int, float)) and dist <= 250)
    fresh_ok  = (age_s is None) or (age_s <= 300)
    conf_score = int(bool(close_ok)) + int(bool(fresh_ok)) + int(bool(speed_ok))
    confidence = "high" if conf_score == 3 else ("mid" if conf_score == 2 else "low")

    is_hw = bool(get_is_highway())

    URBAN_TABLE = {
        1: dict(d="MEDIUM", a="NORMAL", min=1.35, min_cap=1.55, df=1.25, df_cap=1.35),
        2: dict(d="LONG", a="TRAFFIC", min=1.55, min_cap=1.75, df=1.45, df_cap=1.55),
        3: dict(d="LONG", a="ECO",    min=1.85, min_cap=2.05, df=1.70, df_cap=1.85),
        4: dict(d="LONG", a="ECO",    min=2.05, min_cap=2.25, df=1.90, df_cap=2.05),
    }
    HW_TABLE = {
        1: dict(d="LONG", a="NORMAL", min=1.60, min_cap=1.80, df=1.40, df_cap=1.45),
        2: dict(d="LONG", a="TRAFFIC",min=1.80, min_cap=1.95, df=1.60, df_cap=1.65),
        3: dict(d="LONG", a="ECO",    min=2.00, min_cap=2.15, df=1.80, df_cap=1.95),
        4: dict(d="LONG", a="ECO",    min=2.20, min_cap=2.35, df=2.00, df_cap=2.15),
    }

    cong_api   = _to_congestion_code(cong_raw)
    cong_speed = _speed_congestion(speed if speed_ok else None, is_hw)
    if (cong_api >= 3 and cong_speed <= 2) and ((age_s is None) or age_s > 60 or not close_ok):
        cong = max(1, cong_speed)
    else:
        cong = max(cong_api, cong_speed)
    if speed_ok and speed <= 20 and (age_s is None or age_s <= 90) and (
        dist is None or (isinstance(dist, (int, float)) and dist <= 200)):
        cong = max(cong, cong_speed)

    if is_hw:
        choice = HW_TABLE.get(cong, dict(d="LONG", a="NORMAL", min=HW_MINTR_BASE, min_cap=1.85, df=1.45, df_cap=1.50))
        base_min = HW_MINTR_BASE
    else:
        choice = URBAN_TABLE.get(cong, dict(d="MEDIUM", a="NORMAL", min=URBAN_MINTR_BASE, min_cap=1.60, df=1.30, df_cap=1.40))
        base_min = URBAN_MINTR_BASE

    minTR = float(choice["min"]); dprof = choice["d"]; aprof = choice["a"]; df = float(choice["df"])
    minTR = min(minTR, float(choice["min_cap"])); df = min(df, float(choice["df_cap"]))

    w_dist = (0.60 if (dist is not None and float(dist) < 150) else
              0.80 if (dist is not None and float(dist) < 400) else
              1.00 if (dist is None or float(dist) < 1000) else 1.10)
    if age_s is not None and age_s > 60:
        w_time = max(0.0, min(1.0, (120 - age_s) / 120.0))
    else:
        w_time = 1.0
    w = w_dist * w_time

    minTR = base_min + (minTR - base_min) * w
    df    = 1.00    + (df - 1.00)       * w

    ped = _compute_pedal_overrides()
    df     = df    + float(ped.get("df_bias", 0.0))
    minTR  = minTR + float(ped.get("mintr_bias", 0.0))

    if is_hw and speed_ok and speed >= 110 and cong <= 1:
        minTR = max(minTR, 1.80); dprof = "LONG"; aprof = "SPORT"; df = min(df, 1.55)

    try:
        minTR = max(0.50, min(ABS_MINTR_MAX, float(minTR)))
        df    = max(1.00,  min(ABS_GDF_MAX,   float(df)))
    except Exception:
        minTR, df = 1.30, 1.00

    if speed_ok and speed < 25.0:
        ped = dict(ped or {})
        if speed < 8.0:
            minTR = min(minTR, 1.55 if is_hw else 1.40)
            df = min(df, 1.15); dprof = "SHORT"
            if aprof in ("ECO","TRAFFIC"): aprof = "NORMAL"
            ped["accelBoost"] = max(int(ped.get("accelBoost", 0) or 0), 15)
            ped["GlideAggressiveness"] = f"{min(float(ped.get('GlideAggressiveness', 0.5)), 0.40):.2f}"
            ped["JerkLimit"] = f"{max(float(ped.get('JerkLimit', 2.5)), 2.40):.2f}"
            ped["AgilityBump"] = f"{max(float(ped.get('AgilityBump', 0.02)), 0.10):.2f}"
        else:
            minTR = min(minTR, 1.65 if is_hw else 1.55)
            df = min(df, 1.25)
            if dprof == "LONG": dprof = "MEDIUM"
            if aprof == "ECO":  aprof = "TRAFFIC"
            ped["accelBoost"] = max(int(ped.get("accelBoost", 0) or 0), 10)
            ped["GlideAggressiveness"] = f"{min(float(ped.get('GlideAggressiveness', 0.5)), 0.50):.2f}"
            ped["JerkLimit"] = f"{max(float(ped.get('JerkLimit', 2.5)), 2.20):.2f}"
            ped["AgilityBump"] = f"{max(float(ped.get('AgilityBump', 0.02)), 0.08):.2f}"

    try:
        minTR = max(0.50, min(ABS_MINTR_MAX, float(minTR)))
        df    = max(1.00,  min(ABS_GDF_MAX,   float(df)))
    except Exception:
        minTR, df = 1.30, 1.00

    basis = {
        "congestion":        get_congestion_text(cong),
        "congestion_api":    get_congestion_text(cong_api),
        "congestion_speed":  get_congestion_text(cong_speed),
        "speed":             float(speed) if speed_ok else None,
        "speedSource":       "tmap" if has_tmap_speed else "gps",
        "roadType":          get_road_type_text(rtyp),
        "distance":          dist,
        "distanceWeight":    w_dist,
        "ageSeconds":        _secs_since_update(ts),
        "isHighway":         is_hw,
        "confidence":        "high" if conf_score == 3 else ("mid" if conf_score == 2 else "low"),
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
    apply_enabled = (good_cong or good_speed or good_road or good_dist) and (basis["confidence"] in ("mid","high"))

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
    if v < 10.0 or cong >= 4:   return 15
    if v < 25.0 or cong == 3:   return 20
    if cong == 2:               return 35
    return 45

def _boost_when_stopped(ped: dict) -> dict:
    out = dict(ped or {})
    try:
        if int(out.get("accelBoost", 0)) < 5:
            out["accelBoost"] = 5
    except Exception:
        out["accelBoost"] = 5
    try:
        j = float(out.get("JerkLimit", 2.5))
    except Exception:
        j = 2.5
    if j < 1.80:
        out["JerkLimit"] = "1.80"
    return out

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
        if k.startswith("_"): continue
        data[k] = v
        try: params.put(k, str(v))
        except Exception: pass
    save_params(data)
    return True

def _stall_guard_after_apply(start_ts, snapshot_keys):
    deadline = start_ts + STALL_GUARD_WINDOW_S
    ever_moved = False
    while time.time() < deadline:
        v = _get_speed_kmh()
        if v >= STALL_GUARD_SPEED_KMH:
            ever_moved = True; break
        time.sleep(0.5)
    if ever_moved:
        print("[SAFE] stall-guard: ok (vehicle moved)")
        return
    try:
        with open(ROLLBACK_FILE, "r") as f:
            snap = json.load(f)
    except Exception:
        snap = None
    if snap:
        print("[SAFE] stall-guard: rolling back to previous params")
        _restore_params(snap)
        try: params.put("currentProfile", "custom")
        except Exception: pass
    else:
        print("[SAFE] stall-guard: snapshot not found; nothing to rollback")

# ───────────────── Flask endpoints ───────────────── #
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
            "localDong": f.get("localDong"),
        })
    return jsonify({"features": transformed})

@app.route("/traffic_decision")
def traffic_decision():
    return jsonify(decide_params_from_traffic(latest_traffic))

@app.route("/apply_traffic_decision", methods=["POST"])
def apply_traffic_decision():
    global _last_apply_ts, _last_apply_thread
    dec = decide_params_from_traffic(latest_traffic)
    if not dec.get("applyEnabled", False):
        return jsonify({"status":"blocked","reason":"basis_not_ready","decision":dec}), 409

    acc   = dec["accelProfile"]
    dist  = dec["distanceProfile"]
    mintr = _clamp_float(dec["minTR"],       0.50, ABS_MINTR_MAX, digits=2)
    gdf   = _clamp_float(dec["globalDfMod"], 1.00, ABS_GDF_MAX,   digits=2)
    ped   = dec.get("pedal", {}) or {}
    v_now = _get_speed_kmh()
    if v_now < 5.0:
        if acc in ("ECO", "TRAFFIC"): acc = "NORMAL"
        ped = _boost_when_stopped(ped)

    cur = load_params()
    def _f(v, dflt=0.0):
        try: return float(v)
        except Exception:
            try: return float(str(v).strip())
            except Exception: return float(dflt)
    def _fmt2(x): return f"{_f(x):.2f}"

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
    want_tr = _f(mintr); want_df = _f(gdf)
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

    EPS_TR = 0.03; EPS_DF = 0.03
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

    try:
        ped_kick = (
            v_now < 12.0 and (
                want_pedal["accelBoost"] > cur_pedal["accelBoost"] or
                _f(want_pedal["JerkLimit"]) > _f(cur_pedal["JerkLimit"]) - 1e-6
            )
        )
    except Exception:
        ped_kick = False

    now = time.time()
    cooldown = _rate_limit_seconds()
    if ped_kick and cooldown > 8: cooldown = 8
    if (now - _last_apply_ts) < cooldown:
        return jsonify({
            "status":"blocked","reason":"rate_limited",
            "cooldown_s": int(cooldown - (now - _last_apply_ts)),
            "decision": dec
        }), 429

    if not (tr_changed or df_changed or prof_changed or pedal_changed or dyn_changed):
        return jsonify({"status":"skipped","reason":"below_eps_or_no_change","decision":dec}), 200

    snapshot_keys = [
        "AccelControl","DynamicTRGap","minTR","globalDfMod","accelBoost",
        "AgilityBump","GlideAggressiveness","JerkLimit","currentProfile",
        "DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban"
    ]
    snap = _snapshot_params_for(snapshot_keys)
    _atomic_write_json(ROLLBACK_FILE, snap)

    data = load_params()
    data["AccelControl"]   = str(acc)
    data["DynamicTRGap"]   = str(dist)
    data["minTR"]          = _fmt2(mintr)
    data["globalDfMod"]    = _fmt2(gdf)
    data["currentProfile"] = "tmap"
    save_params(data)

    def _safe_put(k, v):
        try: params.put(k, str(v))
        except Exception as e: print("[Params.put error]", k, e)

    if pedal_changed:
        _safe_put("AccelControl",        want_pedal["AccelControl"])
        _safe_put("accelBoost",          int(want_pedal["accelBoost"]))
        _safe_put("GlideAggressiveness", want_pedal["GlideAggressiveness"])
        _safe_put("AgilityBump",         want_pedal["AgilityBump"])
        _safe_put("JerkLimit",           want_pedal["JerkLimit"])

    if dyn_changed:
        _safe_put("DynTR_TTCGateS",      want_dyn["DynTR_TTCGateS"])
        _safe_put("DynTR_THWGain",       want_dyn["DynTR_THWGain"])
        _safe_put("DynTR_TTCGain",       want_dyn["DynTR_TTCGain"])
        _safe_put("DynTR_MaxDeltaHW",    want_dyn["DynTR_MaxDeltaHW"])
        _safe_put("DynTR_MaxDeltaUrban", want_dyn["DynTR_MaxDeltaUrban"])

    _last_apply_ts = time.time()
    try:
        if not (_last_apply_thread and _last_apply_thread.is_alive()):
            _last_apply_thread = threading.Thread(
                target=_stall_guard_after_apply, args=(_last_apply_ts, snapshot_keys),
                daemon=True
            ); _last_apply_thread.start()
    except Exception as e:
        print("[SAFE] failed to start stall-guard:", e)

    return jsonify({
        "status":"ok",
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
    if not new_data: return jsonify({"error":"No JSON received"}), 400
    data = load_params()
    param_key_map = {
        "accelProfile":"AccelControl","distanceProfile":"DynamicTRGap","minTR":"minTR",
        "globalDfMod":"globalDfMod","accelBoost":"accelBoost","AgilityBump":"AgilityBump",
        "GlideAggressiveness":"GlideAggressiveness","JerkLimit":"JerkLimit",
        "currentProfile":"currentProfile",
        "DynTR_TTCGateS":"DynTR_TTCGateS","DynTR_THWGain":"DynTR_THWGain",
        "DynTR_TTCGain":"DynTR_TTCGain","DynTR_MaxDeltaHW":"DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban":"DynTR_MaxDeltaUrban",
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
                norm = _clamp_float(max(float(value), 0.0), 0.00, 10.00, digits=2)
                data[mapped] = norm; params.put(mapped, norm)
            elif mapped in ["DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban"]:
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
    # 부하 완화: 5Hz, 강제 전송 0.5s, 임계 상향
    THRESH_SPEED_KMH = 0.3
    THRESH_MOVE_M    = 7.0
    FORCE_INTERVAL_S = 0.5
    LOOP_SLEEP_S     = 0.20

    def event_stream():
        prev = None; last_sent_t = 0.0; hb_t0 = time.time()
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
            if prev is None: need_send = True
            else:
                d_spd = abs((out["speed"] or 0.0) - (prev["speed"] or 0.0))
                d_m = meters_between(prev["lat"], prev["lon"], out["lat"], out["lon"])
                if d_spd >= THRESH_SPEED_KMH or d_m >= THRESH_MOVE_M:
                    need_send = True
                elif (now - last_sent_t) >= FORCE_INTERVAL_S:
                    need_send = True
            if need_send:
                yield f"data: {json.dumps(out, ensure_ascii=False)}\n\n"
                prev = out; last_sent_t = now
            if now - hb_t0 >= 15:
                yield ": ping\n\n"; hb_t0 = now
            time.sleep(LOOP_SLEEP_S)

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return Response(stream_with_context(event_stream()), mimetype="text/event-stream", headers=headers)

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
def healthz(): return jsonify({"status":"ok","ts": datetime.now(KST).isoformat()})

@app.route("/update_params",methods=["POST"])
def update_params():
    data = load_params()
    new_data = request.json or {}
    keys = ["AccelControl","DynamicTRGap","minTR","globalDfMod","accelBoost",
            "AgilityBump","GlideAggressiveness","JerkLimit","currentProfile",
            "DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban"]
    for key in keys:
        if key not in new_data: continue
        val = new_data[key]
        try:
            if key in ["AccelControl","DynamicTRGap","currentProfile"]:
                data[key] = str(val); params.put(key, str(val))
            elif key == "minTR":
                norm = _clamp_float(val, 0.50, ABS_MINTR_MAX, digits=2); data[key] = norm; params.put(key, norm)
            elif key == "globalDfMod":
                norm = _clamp_float(val, 1.00, ABS_GDF_MAX, digits=2); data[key] = norm; params.put(key, norm)
            elif key == "accelBoost":
                try: iv = int(val)
                except Exception: iv = 0
                iv = iv if iv in (0,5,10,15) else 0
                data[key] = iv; params.put(key, str(iv))
            elif key == "AgilityBump":
                norm = _clamp_float(val, 0.00, 0.10, digits=2); data[key] = norm; params.put(key, norm)
            elif key == "GlideAggressiveness":
                norm = _clamp_float(val, 0.00, 1.00, digits=2); data[key] = norm; params.put(key, norm)
            elif key == "JerkLimit":
                norm = _clamp_float(max(float(val), 0.0), 0.00, 10.00, digits=2); data[key] = norm; params.put(key, norm)
            elif key in ["DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban"]:
                if key == "DynTR_TTCGateS":       norm = _clamp_float(val, 2.0, 5.0, digits=2)
                elif key in ["DynTR_THWGain","DynTR_TTCGain"]:
                    norm = _clamp_float(val, 0.50, 2.50, digits=2)
                elif key == "DynTR_MaxDeltaHW":   norm = _clamp_float(val, 1.00, 2.00, digits=2)
                elif key == "DynTR_MaxDeltaUrban":norm = _clamp_float(val, 0.50, 1.50, digits=2)
                else: norm = str(val)
                data[key] = norm; params.put(key, norm)
        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data); return jsonify({"status":"ok"})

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
        pid = _start_monitor_bg(); _write_marker()
        return jsonify({"status":"ok", "pid": pid})
    except FileNotFoundError:
        return jsonify({"status":"error", "error":"script_not_found"}), 404
    except PermissionError:
        return jsonify({"status":"error", "error":"permission_denied"}), 403
    except Exception as e:
        return jsonify({"status":"error", "error": str(e)}), 500

@app.route("/driver_personality", methods=["GET","POST"])
def driver_personality():
    if request.method == "GET":
        return jsonify({"brake_sens": DRIVER_PROFILE["brake_sens"],
                        "accel_sens": DRIVER_PROFILE["accel_sens"]})
    j = request.json or {}
    if "brake_sens" in j: DRIVER_PROFILE["brake_sens"] = _clamp01(j["brake_sens"])
    if "accel_sens" in j: DRIVER_PROFILE["accel_sens"] = _clamp01(j["accel_sens"])
    return jsonify({"status":"ok", "profile": DRIVER_PROFILE})

@app.route("/driving_metrics", methods=["GET"])
def driving_metrics():
    return jsonify({
        "events_last_5m": len(BRAKE_METRICS["events_5m"]),
        "freq_per_min": BRAKE_METRICS["freq_per_min"],
        "score": BRAKE_METRICS["score"],
    })

def load_params():
    data = {}
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE,"r") as f:
                data = json.load(f) or {}
        except Exception:
            data = {}
    for k, v in DEFAULTS.items():
        if k not in data: data[k] = v
    return data

def save_params(data):
    with save_lock:
        try:
            with open(PARAM_FILE,"w") as f:
                json.dump(data,f)
        except Exception as e:
            print("Error saving params:",e)

# ───────────────── Server ───────────────── #
def main():
    threading.Thread(target=gps_listener, daemon=True).start()
    threading.Thread(target=traffic_updater, daemon=True).start()
    threading.Thread(target=sm_updater, daemon=True).start()
    threading.Thread(target=_heartbeat_writer, daemon=True).start()
    threading.Thread(target=driving_metrics_updater, daemon=True).start()
    app.run(host="0.0.0.0", port=8080, debug=False, use_reloader=False, threaded=True)

if __name__=="__main__":
    main()
