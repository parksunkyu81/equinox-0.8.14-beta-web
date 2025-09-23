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
from functools import lru_cache
from collections import deque  # ★ 추가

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
# 기존: ['controlsState'] → 확장
sm = messaging.SubMaster(['controlsState', 'radarState', 'modelV2', 'carState'])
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
    "currentProfile":      "custom"
}

# === Dynamic TR(시간갭) Overlay 설정 ===
DYNTR_ENABLED     = True
DYNTR_AUTO_APPLY  = False   # 실시간 Params.put 적용하려면 True

# (기본값) 위험도→ΔTR 계산용 파라미터
DYNTR_CFG = {
    "min_speed_kph": 5.0,      # 너무 저속은 무시
    "ttc_gate_s":    3.0,      # TTC가 이 값보다 작을수록 가산
    "ttc_hard_s":    1.2,      # 매우 촉박
    "thw_gain":      0.6,      # (목표THW-현재THW) * gain
    "ttc_gain":      0.5,      # (gate-TTC)/gate * gain
    "arel_gain":     0.20,     # 선차 급감속 가중
    "max_delta_urban": 0.9,    # 도심 ΔTR 상한(권장: 0.8~1.0)
    "max_delta_hw":    1.3,    # 고속 ΔTR 상한(권장: 1.2~1.4)
    "rate_up_per_s":   0.60,   # ΔTR 상승 속도(초당)
    "rate_dn_per_s":   0.25,   # ΔTR 하강 속도(초당)
    "hold_after_strong_decel_s": 1.2,  # 내가 급감속 시 해제 지연
    "strong_decel_ms2": 1.2,          # 급감속 판단 임계 (m/s^2)
}

# === ‘편안함 캡’ & ‘브레이크 적응’ 자동 튜너 ===
DYNTR_ADAPT = {
    "auto_comfort": True,       # 고속/도심에 따라 캡 자동 조정
    "comfort_delta_hw": 1.3,    # 고속 추천 1.2~1.4
    "comfort_delta_urban": 0.9, # 도심 추천 0.8~1.0
    "brake_adapt": True,        # 브레이크 자주 밟으면 게이트/게인 ↑
    "brake_window_s": 60,       # 초 단위 윈도우
    "brake_soft_rpm": 6,        # 분당 6회 이상이면 soft 대응
    "brake_hard_rpm": 10,       # 분당 10회 이상이면 hard 대응
}

dynamic_tr_state = {
    "overlay": 0.0,       # 현재 ΔTR (sec)
    "thw": None,          # 시간두정(sec)
    "ttc": None,          # 추돌까지 시간(sec, closing일 때만)
    "leadDist": None,     # 선차거리(m)
    "vRel": None,         # 상대속도(m/s, 음수면 접근)
    "aRel": None,         # 상대가속(m/s^2, 음수면 선차 감속)
    "confidence": "low",
    "last_ts": 0.0,
    "hold_until": 0.0,    # 급감속 해제 지연 타임스탬프
    "brake_rate_per_min": 0.0,  # 브레이크 분당 상승 에지 횟수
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

LOCAL_NAMING_RANGE_M = 250  # 앞/뒤로 이 거리만큼 따라가 이름 산출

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
        except BlockingIOError:
            pass
        except Exception as e:
            set_last_gps(None, None, 0.0, None)  # ★ heading도 초기화
            print(f"[GPS] Error: {e}")

        if time.time() - last_received_time > 3:
            set_last_gps(None, None, 0.0, None)  # ★ heading도 초기화

        time.sleep(0.05)  # 20Hz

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

# ★ 추가: 역지오코딩(간단 캐시)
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

def traffic_updater():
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
            best_seg = None          # ★ 가장 가까웠던 세그 전체
            best_idx = None          # ★ 그 세그에서 가장 가까운 점의 인덱스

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

                # 세그/인덱스가 없으면 이름 계산 불가
                if best_seg is not None and best_idx is not None:
                    gps_heading = last_gps_status.get("heading")

                    # 1) 국부 세그 진행방향
                    seg_brg = _seg_bearing_for_idx(best_seg, best_idx)

                    # 2) '앞' 방향 판정: GPS heading 우선, 없으면 세그 방향
                    forward_step = +1
                    if gps_heading is not None and seg_brg is not None:
                        diff = abs(seg_brg - float(gps_heading)) % 360.0
                        diff = diff if diff <= 180.0 else 360.0 - diff
                        forward_step = +1 if diff <= 90.0 else -1
                    elif seg_brg is not None:
                        forward_step = +1  # heading 없으면 세그 진행을 정방향으로

                    # 3) 폴리라인을 따라 앞/뒤로 LOCAL_NAMING_RANGE_M 만큼 이동해 좌표 추출
                    step_m = globals().get("LOCAL_NAMING_RANGE_M", 250)
                    f_idx, f_coord = _walk_along_polyline(best_seg, best_idx, forward_step, step_m)
                    b_idx, b_coord = _walk_along_polyline(best_seg, best_idx, -forward_step, step_m)

                    # 4) props의 노드명 먼저 시도
                    prop_s, prop_e = (None, None)
                    if best_props:
                        prop_s, prop_e = _pick_node_names_from_props(best_props)

                    # 5) 방향을 반영해서 'start=뒤쪽, end=앞쪽'
                    #    (props가 있으면 우선, 없으면 근거리 역지오코딩)
                    start_name = prop_s or (reverse_geocode_name(b_coord[0], b_coord[1]) if b_coord else None)
                    end_name = prop_e or (reverse_geocode_name(f_coord[0], f_coord[1]) if f_coord else None)

                    # 6) 양쪽 다 비면 가까운 점 기준 보정(마지막 안전망)
                    if not start_name and b_coord:
                        start_name = reverse_geocode_name(b_coord[0], b_coord[1])
                    if not end_name and f_coord:
                        end_name = reverse_geocode_name(f_coord[0], f_coord[1])

                latest_traffic = {
                    "features": [{
                        "speed": avg_speed,
                        "congestion": max_congestion,
                        "roadType": most_common_road_type,
                        # KST 기준 업데이트 시각 저장
                        "updateTime": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                        # 전체 최소거리 사용
                        "distance": None if global_min_dist == float('inf') else round(global_min_dist),
                        # ★ 노드명
                        "startNodeName": start_name,
                        "endNodeName": end_name,
                    }]
                }
                print("latest_traffic ========== : ", latest_traffic)
            else:
                latest_traffic = {"features": []}
        except Exception as e:
            print("[Traffic update error]", e)

        time.sleep(TRAFFIC_UPDATE_INTERVAL)

# ------------------ DynTR: 리드 추출 + 워커 ------------------
def _get_lead_from_sm():
    """radarState → modelV2 순으로 리드 추출. (거리m, vRel m/s, aRel m/s^2, conf 0~1) 없으면 None."""
    try:
        if sm.alive.get('radarState') and sm.updated.get('radarState'):
            rs = sm['radarState']
            lead = getattr(rs, 'leadOne', None)
            if lead and getattr(lead, 'status', 0):
                d   = float(getattr(lead, 'dRel', 0.0))
                vr  = float(getattr(lead, 'vRel', 0.0))
                ar  = float(getattr(lead, 'aRel', 0.0)) if hasattr(lead, 'aRel') else None
                pr  = float(getattr(lead, 'status', 1))  # 상태 있으면 1 가정
                return d, vr, ar, pr
        if sm.alive.get('modelV2') and sm.updated.get('modelV2'):
            mv = sm['modelV2']
            leads = getattr(mv, 'leads', None) or []
            cand = leads[0] if isinstance(leads, (list, tuple)) and len(leads) > 0 else getattr(mv, 'lead', None)
            if cand:
                d   = float(getattr(cand, 'x', getattr(cand, 'dist', 0.0)))
                vr  = float(getattr(cand, 'v', getattr(cand, 'vRel', 0.0)))  # 상대속도
                ar  = getattr(cand, 'a', None)
                ar  = float(ar) if ar is not None else None
                pr  = float(getattr(cand, 'prob', 1.0))
                return d, vr, ar, pr
    except Exception:
        pass
    return None

def get_dynamic_tr_snapshot():
    return dict(dynamic_tr_state)

def _dynamic_tr_worker():
    prev_ego_v = None
    prev_vrel  = None
    prev_t     = time.time()

    # 브레이크 이벤트(상승 에지) 타임스탬프
    brake_edges = deque(maxlen=120)
    last_brake = False

    while True:
        try:
            if not DYNTR_ENABLED:
                time.sleep(0.05)
                continue

            now = time.time()
            dt  = max(1e-3, now - prev_t)
            prev_t = now

            # 내 속도/감속(가속도) 계산
            snap = get_last_gps_copy()
            ego_kph = float(snap.get("speed") or 0.0)
            ego_v   = max(0.0, ego_kph / 3.6)  # m/s
            ego_decel = 0.0
            if prev_ego_v is not None:
                ego_decel = max(0.0, (prev_ego_v - ego_v) / dt)  # m/s^2
            prev_ego_v = ego_v

            # 브레이크 pressed 감지 → 분당 횟수 계산
            try:
                brake = False
                if sm.alive.get('carState') and sm.updated.get('carState'):
                    brake = bool(getattr(sm['carState'], 'brakePressed', False))
                # 상승 에지 기록
                if brake and not last_brake:
                    brake_edges.append(now)
                last_brake = brake
                # 윈도우 밖 제거
                win = float(DYNTR_ADAPT["brake_window_s"])
                while brake_edges and (now - brake_edges[0] > win):
                    brake_edges.popleft()
                rpm = (len(brake_edges) / max(1e-3, min(win, now - (brake_edges[0] if brake_edges else now)))) * 60.0 if brake_edges else 0.0
            except Exception:
                rpm = 0.0

            # 리드 정보
            lead = _get_lead_from_sm()

            # === 효과적 CFG(effective cfg) 생성: 편안함 캡 + 브레이크 적응 적용 ===
            is_hw = get_is_highway()
            eff = dict(DYNTR_CFG)
            if DYNTR_ADAPT.get("auto_comfort", True):
                eff["max_delta_hw"]    = float(DYNTR_ADAPT.get("comfort_delta_hw", eff["max_delta_hw"]))
                eff["max_delta_urban"] = float(DYNTR_ADAPT.get("comfort_delta_urban", eff["max_delta_urban"]))

            if DYNTR_ADAPT.get("brake_adapt", True):
                soft = float(DYNTR_ADAPT["brake_soft_rpm"])
                hard = float(DYNTR_ADAPT["brake_hard_rpm"])
                boost = 0.0
                if rpm >= hard:
                    eff["ttc_gate_s"] = max(eff["ttc_gate_s"], 4.0)
                    boost = 0.2
                elif rpm >= soft:
                    eff["ttc_gate_s"] = max(eff["ttc_gate_s"], 3.5)
                    boost = 0.1
                # 게인 보너스(상한 1.2)
                eff["thw_gain"] = min(1.2, eff["thw_gain"] + boost)
                eff["ttc_gain"] = min(1.2, eff["ttc_gain"] + boost)

            # 리드 없거나 너무 저속이면 ΔTR 서서히 감소
            if not lead or ego_kph < eff["min_speed_kph"]:
                tgt = 0.0
                cur = dynamic_tr_state["overlay"]
                new = max(0.0, cur - eff["rate_dn_per_s"] * dt)
                dynamic_tr_state.update({
                    "overlay": new,
                    "thw": None, "ttc": None, "leadDist": None, "vRel": None, "aRel": None,
                    "confidence": "low", "last_ts": now,
                    "brake_rate_per_min": round(rpm, 1),
                })
                time.sleep(0.05); continue

            d, vrel, arel, conf = lead
            # 상대가속 보정
            if arel is None and prev_vrel is not None:
                arel = (vrel - prev_vrel) / dt
            prev_vrel = vrel

            # 지표 계산
            thw = (d / ego_v) if ego_v > 0.1 else None
            ttc = (d / (-vrel)) if vrel < -0.1 else None  # closing일 때만

            # 위험도 → ΔTR 후보
            delta_thw = 0.0
            if thw is not None:
                cur_params = load_params()
                goal_thw = max(0.5, float(cur_params.get("minTR", "1.3")))
                if thw < goal_thw:
                    delta_thw = (goal_thw - thw) * eff["thw_gain"]

            delta_ttc = 0.0
            if ttc is not None:
                gate = eff["ttc_gate_s"]
                if ttc < gate:
                    delta_ttc = ((gate - ttc) / gate) * eff["ttc_gain"]
                if ttc < DYNTR_CFG["ttc_hard_s"]:
                    delta_ttc += 0.15

            delta_arel = 0.0
            if arel is not None and arel < 0.0:
                delta_arel = min(0.4, (-arel) * eff["arel_gain"])

            delta_raw = max(0.0, max(delta_thw, delta_ttc, delta_arel))

            # 캡(고속/도심)
            cap = eff["max_delta_hw"] if is_hw else eff["max_delta_urban"]
            tgt = max(0.0, min(cap, delta_raw))

            # 급감속 시 해제 지연
            if ego_decel >= DYNTR_CFG["strong_decel_ms2"]:
                dynamic_tr_state["hold_until"] = now + DYNTR_CFG["hold_after_strong_decel_s"]

            # 레이트 리미트 적용
            cur = dynamic_tr_state["overlay"]
            if tgt > cur:
                new = min(tgt, cur + eff["rate_up_per_s"] * dt)
            else:
                if now < dynamic_tr_state.get("hold_until", 0.0):
                    new = cur
                else:
                    new = max(tgt, cur - eff["rate_dn_per_s"] * dt)

            dynamic_tr_state.update({
                "overlay": new,
                "thw": thw, "ttc": ttc, "leadDist": d, "vRel": vrel, "aRel": arel,
                "confidence": "mid" if (conf or 0.0) >= 0.5 else "low",
                "last_ts": now,
                "brake_rate_per_min": round(rpm, 1),
            })

            # (옵션) 실시간 적용
            if DYNTR_AUTO_APPLY:
                cur_params = load_params()
                base_mintr = float(cur_params.get("minTR", "1.3"))
                new_mintr  = max(0.5, min(ABS_MINTR_MAX, base_mintr + new))
                params.put("minTR", _clamp_float(new_mintr, 0.50, ABS_MINTR_MAX, digits=2))

        except Exception:
            pass

        time.sleep(0.05)  # 20Hz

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
      - basis / applyEnabled
    """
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
        return {
            "minTR": "1.3",
            "globalDfMod": "1.0",
            "accelProfile": "NORMAL",
            "distanceProfile": "MEDIUM",
            "basis": basis,
            "applyEnabled": False
        }

    # --- 신규: 속도기반 혼잡도 추정(도로유형별 컷오프)
    def _speed_congestion(speed_kph, is_hw):
        if speed_kph is None: return 0  # 자료없음
        v = max(0.0, float(speed_kph))
        if is_hw:
            # 고속도로 기준
            if v >= 90:  return 1  # 원활
            if v >= 60:  return 2  # 서행
            if v >= 30:  return 3  # 지체
            return 4               # 정체
        else:
            # 도심/국도 기준
            if v >= 40:  return 1
            if v >= 25:  return 2
            if v >= 15:  return 3
            return 4

    # --- 신규: 거리 가중치(짧은 구간은 과반응 억제, 긴 구간은 소폭 강화)
    def _distance_weight(meters):
        if meters is None: return 1.00
        try: d = float(meters)
        except Exception: return 1.00
        if d < 150:   return 0.60
        if d < 400:   return 0.80
        if d < 1000:  return 1.00
        return 1.10  # 아주 긴 구간은 소폭 강화(상한 1.10)

    if not tr or not tr.get("features"):
        # DynTR 디버그 포함
        dyn = get_dynamic_tr_snapshot()
        return _neutral({
            "reason": "no_traffic_data",
            "dynamicTR": {
                "overlay": dyn.get("overlay"),
                "thw": dyn.get("thw"),
                "ttc": dyn.get("ttc"),
                "leadDist": dyn.get("leadDist"),
                "vRel": dyn.get("vRel"),
                "aRel": dyn.get("aRel"),
                "brakeRatePerMin": dyn.get("brake_rate_per_min"),
            }
        })

    f    = tr["features"][0]
    cong_raw = f.get("congestion", 0)
    spd      = f.get("speed", None)
    dist     = f.get("distance", None)  # meters 가정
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
    speed = float(spd) if has_tmap_speed else gps_speed
    speed_src = "tmap" if has_tmap_speed else "gps"

    age_s   = _secs_since_update(ts)
    # 거리/신선도/속도 신뢰도
    close_ok   = (dist is None) or (isinstance(dist, (int, float)) and dist <= 250)
    fresh_ok   = (age_s is None) or (age_s <= 300)
    speed_ok   = isinstance(speed, (int, float)) and speed >= 0
    conf_score = int(bool(close_ok)) + int(bool(fresh_ok)) + int(bool(speed_ok))
    confidence = "high" if conf_score == 3 else ("mid" if conf_score == 2 else "low")

    is_hw = bool(get_is_highway())

    # --- 표(기본 권고)
    URBAN_TABLE = {
        1: dict(d="MEDIUM", a="NORMAL",  min=1.40, min_cap=1.60, df=1.30, df_cap=1.40),  # 원활
        2: dict(d="LONG",   a="TRAFFIC", min=1.65, min_cap=1.80, df=1.55, df_cap=1.60),  # 서행
        3: dict(d="LONG",   a="ECO",     min=1.95, min_cap=2.10, df=1.80, df_cap=1.90),  # 지체
        4: dict(d="LONG",   a="ECO",     min=2.15, min_cap=2.30, df=2.00, df_cap=2.10),  # 정체
    }
    HW_TABLE = {
        1: dict(d="LONG", a="NORMAL",  min=1.65, min_cap=1.85, df=1.45, df_cap=1.50),  # 원활
        2: dict(d="LONG", a="TRAFFIC", min=1.85, min_cap=2.00, df=1.65, df_cap=1.70),  # 서행
        3: dict(d="LONG", a="ECO",     min=2.05, min_cap=2.20, df=1.85, df_cap=2.00),  # 지체
        4: dict(d="LONG", a="ECO",     min=2.25, min_cap=2.40, df=2.05, df_cap=2.20),  # 정체
    }

    # 혼잡도 결합(보수적): API vs 속도
    cong_api   = _to_congestion_code(cong_raw)  # 0~4
    cong_speed = _speed_congestion(speed if speed_ok else None, is_hw)
    cong = max(cong_api, cong_speed) if cong_api != 0 or cong_speed != 0 else 0

    # 기본선택(자료없음 포함)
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

    # --- 속도 기반 추가 가드/미세조정
    if speed_ok:
        # 초저속: 더 안전/부드럽게
        if speed < 12:
            minTR = max(minTR, 2.10 if not is_hw else 2.00)
            dprof = "LONG"
            aprof = "ECO"
            df   = max(df, 1.85)
        elif speed < 20:
            minTR = max(minTR, 2.00)
            dprof = "LONG"
            if cong <= 1:
                aprof = "TRAFFIC"
        # 고속도로 초고속 주행 시: 응답성 ↑
        if is_hw and speed >= 110 and cong <= 1:
            minTR = max(minTR, 1.80)
            dprof = "LONG"
            aprof = "SPORT"
            # 제동계수는 과도하게 키우지 않음(고속 주행 안정성)
            df = min(df, 1.55)

        # 저속 브레이크 최소화용 df 보정(상한 내 가산)
        if speed < 10:
            df += 0.10
        elif speed < 20:
            df += 0.05

    # 혼잡도별 소프트 캡
    minTR = min(minTR, float(choice["min_cap"]))
    df    = min(df,    float(choice["df_cap"]))

    # --- 신규: 거리 가중 + 기존 신선도 감쇠 결합
    w_dist = _distance_weight(dist)  # 0.60 ~ 1.10
    if age_s is not None and age_s > 60:
        w_time = max(0.0, min(1.0, (120 - age_s) / 120.0))  # 60~120s: 1→0
    else:
        w_time = 1.0
    w = w_dist * w_time

    # 이동폭을 base에서 가중 이동(시간/거리 복합)
    minTR = base_min + (minTR - base_min) * w
    df    = 1.00    + (df - 1.00)       * w

    # === DynTR 오버레이 반영 (절대 클램프 전에) ===
    dyn = get_dynamic_tr_snapshot()
    dyn_overlay = float(dyn.get("overlay") or 0.0)
    minTR = float(minTR) + max(0.0, dyn_overlay)

    # --- 신뢰도 낮음 + 원활 시 중립 복귀(보수적)
    if confidence == "low" and max(cong, cong_api, cong_speed) <= 1:
        return _neutral({
            "congestion": get_congestion_text(cong),
            "congestion_api": get_congestion_text(cong_api),
            "congestion_speed": get_congestion_text(cong_speed),
            "speed": float(speed) if speed_ok else None,
            "speedSource": speed_src,
            "roadType": get_road_type_text(rtyp),
            "distance": dist,
            "distanceWeight": w_dist,
            "ageSeconds": age_s,
            "isHighway": is_hw,
            "confidence": confidence,
            "startNodeName": sname,
            "endNodeName": ename,
            # DynTR 디버그
            "dynamicTR": {
                "overlay": dyn.get("overlay"),
                "thw": dyn.get("thw"),
                "ttc": dyn.get("ttc"),
                "leadDist": dyn.get("leadDist"),
                "vRel": dyn.get("vRel"),
                "aRel": dyn.get("aRel"),
                "brakeRatePerMin": dyn.get("brake_rate_per_min"),
            }
        })

    # 절대 상한/하한 (서버 가드)
    try:
        minTR = max(0.50, min(ABS_MINTR_MAX, float(minTR)))
        df    = max(1.00,  min(ABS_GDF_MAX,   float(df)))
    except Exception:
        minTR, df = 1.30, 1.00

    basis = {
        "congestion": get_congestion_text(cong),
        "congestion_api": get_congestion_text(cong_api),
        "congestion_speed": get_congestion_text(cong_speed),
        "speed": float(speed) if speed_ok else None,
        "speedSource": speed_src,
        "roadType": get_road_type_text(rtyp),
        "distance": dist,
        "distanceWeight": w_dist,
        "ageSeconds": age_s,
        "isHighway": is_hw,
        "confidence": confidence,
        "startNodeName": sname,
        "endNodeName": ename,
        # DynTR 디버그
        "dynamicTR": {
            "overlay": dyn.get("overlay"),
            "thw": dyn.get("thw"),
            "ttc": dyn.get("ttc"),
            "leadDist": dyn.get("leadDist"),
            "vRel": dyn.get("vRel"),
            "aRel": dyn.get("aRel"),
            "brakeRatePerMin": dyn.get("brake_rate_per_min"),
        }
    }

    # 버튼 활성화: 근거 ≥1 + 신뢰 mid/high
    good_cong  = basis["congestion"] in ("원활","서행","지체","정체")
    good_speed = isinstance(basis["speed"], (int, float))
    good_road  = basis["roadType"] and basis["roadType"] != "-"
    good_dist  = basis["distance"] is not None
    apply_enabled = (good_cong or good_speed or good_road or good_dist) and (confidence in ("mid","high"))

    return {
        "minTR": f"{minTR:.1f}",
        "globalDfMod": f"{df:.1f}",
        "accelProfile": aprof,
        "distanceProfile": dprof,
        "basis": basis,
        "applyEnabled": apply_enabled,
        "profile": "tmap"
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
            # ★ 추가: 노드명 그대로 전달
            "startNodeName": f.get("startNodeName"),
            "endNodeName": f.get("endNodeName"),
        })
    return jsonify({"features": transformed})

@app.route("/traffic_decision")
def traffic_decision():
    return jsonify(decide_params_from_traffic(latest_traffic))

@app.route("/apply_traffic_decision", methods=["POST"])
def apply_traffic_decision():
    dec = decide_params_from_traffic(latest_traffic)
    if not dec.get("applyEnabled", False):
        return jsonify({
            "status": "blocked",
            "reason": "basis_not_ready",
            "decision": dec
        }), 409

    # 저장 값 구성
    acc = dec["accelProfile"]
    dist = dec["distanceProfile"]
    mintr = _clamp_float(dec["minTR"], 0.50, ABS_MINTR_MAX, digits=2)
    gdf = _clamp_float(dec["globalDfMod"], 1.00, ABS_GDF_MAX, digits=2)

    data = load_params()
    data["AccelControl"]  = str(acc);  params.put("AccelControl", str(acc))
    data["DynamicTRGap"]  = str(dist); params.put("DynamicTRGap", str(dist))
    data["minTR"]         = mintr;     params.put("minTR", mintr)
    data["globalDfMod"]   = gdf;       params.put("globalDfMod", gdf)
    data["currentProfile"]= "tmap"     # 파일에만 저장 (Params.put 금지)
    save_params(data)

    return jsonify({
        "status": "ok",
        "applied": {
            "AccelControl": acc,
            "DynamicTRGap": dist,
            "minTR": mintr,
            "globalDfMod": gdf,
            "currentProfile": "tmap"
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
    }
    for key, value in new_data.items():
        try:
            mapped = param_key_map.get(key, key)

            if mapped in ["AccelControl","DynamicTRGap"]:
                data[mapped] = str(value); params.put(mapped, str(value))

            elif mapped == "minTR":
                norm = _clamp_float(value, 0.50, ABS_MINTR_MAX, digits=2)
                data[mapped] = norm
                params.put(mapped, norm)

            elif mapped == "globalDfMod":
                norm = _clamp_float(value, 1.00, ABS_GDF_MAX, digits=2)
                data[mapped] = norm; params.put(mapped, norm)

            elif mapped == "currentProfile":
                # UI 전용: 파일에만 저장, Params.put 호출 금지
                data[mapped] = str(value)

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

            elif mapped == "currentProfile":
                data[mapped] = str(value)
                params.put("currentProfile", str(value))

            else:
                data[mapped] = str(value)

        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

# === DynTR 모니터/튜닝 엔드포인트 ===
@app.route("/dyntr_status")
def dyntr_status():
    st = get_dynamic_tr_snapshot()
    return jsonify({
        "enabled": DYNTR_ENABLED,
        "overlay": round(float(st.get("overlay") or 0.0), 2),
        "thw": st.get("thw"),
        "ttc": st.get("ttc"),
        "leadDist": st.get("leadDist"),
        "vRel": st.get("vRel"),
        "aRel": st.get("aRel"),
        "confidence": st.get("confidence"),
        "brakeRatePerMin": st.get("brake_rate_per_min"),
        "cfg": DYNTR_CFG,
        "adapt": DYNTR_ADAPT,
        "ts": st.get("last_ts"),
    })

@app.route("/dyntr_config", methods=["POST"])
def dyntr_config():
    j = request.json or {}
    touched = {}
    # DYNTR_CFG 수정
    for k, v in j.items():
        if k in DYNTR_CFG:
            try:
                DYNTR_CFG[k] = float(v) if isinstance(DYNTR_CFG[k], (int, float)) else v
                touched[k] = DYNTR_CFG[k]
            except Exception:
                pass
    # DYNTR_ADAPT 수정
    for k, v in j.items():
        if k in DYNTR_ADAPT:
            try:
                if isinstance(DYNTR_ADAPT[k], bool):
                    DYNTR_ADAPT[k] = bool(v)
                elif isinstance(DYNTR_ADAPT[k], (int, float)):
                    DYNTR_ADAPT[k] = float(v)
                else:
                    DYNTR_ADAPT[k] = v
                touched[k] = DYNTR_ADAPT[k]
            except Exception:
                pass
    return jsonify({"status":"ok","updated":touched,"cfg":DYNTR_CFG,"adapt":DYNTR_ADAPT})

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
        "X-Accel-Buffering": "no",  # nginx 등 사용 시 중간버퍼 비활성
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
            "AgilityBump","GlideAggressiveness","JerkLimit","currentProfile"]
    for key in keys:
        if key not in new_data: continue
        val = new_data[key]
        try:
            if key in ["AccelControl","DynamicTRGap","currentProfile"]:
                data[key] = str(val); params.put(key, str(val))

            elif key == "minTR":
                norm = _clamp_float(val, 0.50, ABS_MINTR_MAX, digits=2)
                data[key] = norm
                params.put(key, norm)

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

        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

@app.route("/healthcheck_status", methods=["GET"])
def healthcheck_status():
    ran = _already_ran_this_boot()
    # 마커의 mtime도 같이 반환(디버깅 용)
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
    threading.Thread(target=_heartbeat_writer, daemon=True).start()
    threading.Thread(target=_dynamic_tr_worker, daemon=True).start()   # ★ DynTR 워커 추가

    # Flask 개발서버는 reloader 끄고 쓰세요(중복 프로세스 방지)
    app.run(host="0.0.0.0", port=8080, debug=False, use_reloader=False, threaded=True)

if __name__=="__main__":
    main()
