import json
import threading
import time
import socket
from flask import Flask, jsonify, request, render_template, send_from_directory
from common.params import Params
import os
import math
import requests
import cereal.messaging as messaging
# 표준 라이브러리 추가
import traceback
from collections import deque
from datetime import datetime as dt, timedelta, timezone
from pathlib import Path
from jinja2 import FileSystemLoader

"""
통합 핵심

- 쿼터 보호: 일일/분당 제한, 타일 캐시(≈1km, TTL 120초), 이동·속도·도로유형 기반 호출 억제, 소진도에 따른 주기 가변.
- 정확도: 진행방향 각도 가중 + 가우시안 거리 가중 + 고속도로 반경 1.5km, EWMA 스무딩, 급변시(여유시) 15초 재폴링.
- 버그 수정: GPS 수신 타임아웃 판정 수정, distance는 글로벌 최소거리.
- 확장 파라미터: agilityBump/glideAggressiveness/jerkLimit/accelboost/currentProfile 저장 + 바운드 검증.
- 보안: TMAP_APP_KEY 환경변수 우선.
"""

BASE_DIR = Path(__file__).resolve().parent  # .../selfdrive/webui
TEMPLATES_DIR = BASE_DIR / "templates"

app = Flask(__name__)  # 기존에 template_folder="." 같은 건 빼세요.

# 🔒 어떤 기존 설정이 있더라도 강제로 templates 폴더를 보게 고정
app.jinja_loader = FileSystemLoader(str(TEMPLATES_DIR))


# ------------------ 전역 ------------------
sm = messaging.SubMaster(['controlsState'])
_latest_is_highway = False

latest_traffic = {"features": []}
last_gps_status = {"lat": None, "lon": None, "speed": 0.0, "heading": None}

TMAP_APP_KEY_FALLBACK = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
TRAFFIC_UPDATE_INTERVAL = 120
QUICK_POLL_SECS = 15
ZOOM_LEVEL = 14
GPS_PORT = 11123
PARAM_FILE = "/data/params.json"

# 쿼터/캐시
HTTP_TIMEOUT = 8
DAILY_LIMIT = int(os.getenv("TMAP_DAILY_LIMIT", "10000"))
PER_MIN_LIMIT = int(os.getenv("TMAP_PER_MIN_LIMIT", "20"))
QUOTA_FILE = "/data/traffic_quota.json"

TILE_RES_DEG = 0.01
CACHE_TTL_SEC = 120

# 스무딩
EWMA_ALPHA = 0.35
_smooth = {"cong": None, "speed": None}
_last_decision = None

# HTTP 세션
_http = requests.Session()
_http.headers.update({
  "Accept": "application/json",
  "appKey": os.getenv("TMAP_APP_KEY", TMAP_APP_KEY_FALLBACK)
})

_tile_cache = {}
_last_fetch_pos = {"lat": None, "lon": None, "t": 0}

KST = timezone(timedelta(hours=9))

save_lock = threading.Lock()
app = Flask(__name__, template_folder=".")
params = Params()

# ------------------ 유틸 ------------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlambda = math.radians(lat2-lat1), math.radians(lon2-lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1-a))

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

def tile_of(lat, lon, res=TILE_RES_DEG):
    return f"{math.floor(lat / res)}_{math.floor(lon / res)}"

def moved_since_last(lat, lon, thresh_m=300.0):
    if _last_fetch_pos["lat"] is None: return True
    d = haversine(lat, lon, _last_fetch_pos["lat"], _last_fetch_pos["lon"])
    return d >= thresh_m

def bearing_deg(lat1, lon1, lat2, lon2):
    if None in (lat1, lon1, lat2, lon2): return None
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    λ1, λ2 = math.radians(lon1), math.radians(lon2)
    dλ = λ2 - λ1
    y = math.sin(dλ) * math.cos(φ2)
    x = math.cos(φ1)*math.sin(φ2) - math.sin(φ1)*math.cos(φ2)*math.cos(dλ)
    brng = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    return brng

HEADING_MATCH_BIAS = 0.5

def ang_weight(heading, seg_bearing):
    if heading is None or seg_bearing is None:
        return 1.0
    diff = abs((heading - seg_bearing + 180) % 360 - 180)
    return HEADING_MATCH_BIAS + (1.0 - HEADING_MATCH_BIAS) * max(0.0, math.cos(math.radians(diff)))

def dist_weight_m(dist_m, sigma=400.0):
    return math.exp(-0.5 * (dist_m/sigma)**2)

# ------------------ SubMaster ------------------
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
        time.sleep(0.05)

def get_is_highway():
    if sm.alive.get('controlsState') and sm.updated.get('controlsState'):
        return _latest_is_highway
    if latest_traffic.get("features"):
        road_type = latest_traffic["features"][0].get("roadType")
        return road_type in ["001", "002"]
    return False

# ------------------ GPS ------------------
def gps_listener():
    global last_gps_status
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", GPS_PORT))
    sock.setblocking(False)
    last_received_time = 0
    print(f"[GPS] Listening on UDP port {GPS_PORT}...")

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
                    try:
                        course_deg = float(parts[8]) if len(parts) > 8 and parts[8] else None
                    except Exception:
                        course_deg = None
                    last_gps_status = {
                        "lat": round(lat,6) if lat else None,
                        "lon": round(lon,6) if lon else None,
                        "speed": speed_kmh,
                        "heading": course_deg
                    }
                    last_received_time = time.time()
        except BlockingIOError:
            pass
        except Exception as e:
            last_gps_status = {"lat": None, "lon": None, "speed": 0.0, "heading": None}
            print(f"[GPS] Error: {e}")

        # ★ 시간 기준 타임아웃
        if time.time() - last_received_time > 3:
            last_gps_status = {"lat": None, "lon": None, "speed": 0.0, "heading": None}

        time.sleep(0.1)

# ------------------ 쿼터 ------------------
class QuotaManager:
    def __init__(self, daily_limit=DAILY_LIMIT, per_min_limit=PER_MIN_LIMIT, path=QUOTA_FILE):
        self.daily_limit = daily_limit
        self.per_min_limit = per_min_limit
        self.path = path
        self.day = None
        self.used = 0
        self.recent = deque()
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r") as f:
                    obj = json.load(f)
                    self.day = obj.get("day")
                    self.used = int(obj.get("used", 0))
            except Exception:
                self.day = None
                self.used = 0

    def _save(self):
        try:
            with open(self.path, "w") as f:
                json.dump({"day": self.day, "used": self.used}, f)
        except Exception as e:
            print("[Quota] save error:", e)

    def _roll_day_if_needed(self):
        today = dt.now(KST).date().isoformat()
        if self.day != today:
            self.day = today
            self.used = 0
            self.recent.clear()
            self._save()

    def _gc_recent(self):
        now = time.time()
        while self.recent and now - self.recent[0] > 60.0:
            self.recent.popleft()

    def can_consume(self, n=1):
        self._roll_day_if_needed()
        self._gc_recent()
        if self.used + n > self.daily_limit: return False
        if len(self.recent) + n > self.per_min_limit: return False
        return True

    def consume(self, n=1):
        self._roll_day_if_needed()
        self._gc_recent()
        if not self.can_consume(n): return False
        for _ in range(n): self.recent.append(time.time())
        self.used += n
        self._save()
        return True

    def usage_ratio(self):
        self._roll_day_if_needed()
        return 0.0 if self.daily_limit <= 0 else self.used / float(self.daily_limit)

QUOTA = QuotaManager()

# ------------------ TMap ------------------
def fetch_traffic(lat, lon):
    url = (f"https://apis.openapi.sk.com/tmap/traffic?version=1"
           f"&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius=4&zoomLevel={ZOOM_LEVEL}")
    r = _http.get(url, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    return r.json()

def get_cached_or_fetch(lat, lon):
    tile = tile_of(lat, lon)
    now = time.time()

    c = _tile_cache.get(tile)
    if c and (now - c["t"] <= CACHE_TTL_SEC):
        return c["data"], True

    if not QUOTA.consume(1):
        if c: return c["data"], True
        return latest_traffic if latest_traffic.get("features") else {"features": []}, True

    data = fetch_traffic(lat, lon)
    _tile_cache[tile] = {"t": now, "data": data}
    _last_fetch_pos.update({"lat": lat, "lon": lon, "t": now})
    return data, False

def traffic_updater():
    global latest_traffic, _smooth, _last_decision
    base_interval = TRAFFIC_UPDATE_INTERVAL
    while True:
        lat, lon = get_current_gps()
        if lat is None or lon is None:
            time.sleep(base_interval)
            continue

        try:
            speed = last_gps_status.get("speed", 0.0) or 0.0
            is_hwy = get_is_highway()
            tile = tile_of(lat, lon)
            moved = moved_since_last(lat, lon, 500.0 if is_hwy else 300.0)
            same_tile_cached = _tile_cache.get(tile) and (time.time() - _tile_cache[tile]["t"] <= CACHE_TTL_SEC)

            if (not is_hwy) and speed < 5.0 and same_tile_cached:
                data = _tile_cache[tile]["data"]
            else:
                if (not moved) and same_tile_cached:
                    data = _tile_cache[tile]["data"]
                else:
                    data, _ = get_cached_or_fetch(lat, lon)

            features = data.get("features", [])
            if not features:
                latest_traffic = {"features": []}
            else:
                heading = last_gps_status.get("heading")
                weighted_speed_sum = 0.0
                total_w = 0.0
                cong_weighted = {0:0.0,1:0.0,2:0.0,3:0.0,4:0.0}
                road_type_w = {}
                global_min_dist = float('inf')

                for f in features:
                    props = f.get("properties", {})
                    geom  = f.get("geometry", {})
                    coords_list = segments_from_coords(geom.get("coordinates", []))

                    seg_bearing = None
                    try:
                        if coords_list and coords_list[0] and len(coords_list[0]) >= 2:
                            a = coords_list[0][0]; b = coords_list[0][-1]
                            seg_bearing = bearing_deg(a[1], a[0], b[1], b[0])
                    except Exception:
                        seg_bearing = None

                    min_dist = float('inf')
                    for seg in coords_list:
                        for point in seg:
                            plat, plon = point[1], point[0]
                            d = haversine(lat, lon, plat, plon)
                            if d < min_dist: min_dist = d
                    if min_dist < global_min_dist: global_min_dist = min_dist

                    dist_gate = 1500.0 if is_hwy else 1000.0
                    if min_dist <= dist_gate:
                        w = dist_weight_m(min_dist) * ang_weight(heading, seg_bearing)
                        spd = props.get("speed")
                        if isinstance(spd, (int, float)):
                            weighted_speed_sum += spd * w
                            total_w += w
                        cong = props.get("congestion")
                        if cong in cong_weighted:
                            cong_weighted[cong] += w
                        rt = props.get("roadType")
                        if rt:
                            road_type_w[rt] = road_type_w.get(rt, 0.0) + w

                if total_w > 0:
                    avg_speed = round(weighted_speed_sum / total_w, 2)
                    idx = max(cong_weighted.items(), key=lambda x: x[1])[0]
                    cong_score_map = {0:0.5, 1:0.3, 2:0.6, 3:0.8, 4:1.0}
                    cong_score_now = cong_score_map.get(idx, 0.6)

                    if _smooth["cong"] is None: _smooth["cong"] = cong_score_now
                    if _smooth["speed"] is None: _smooth["speed"] = avg_speed
                    _smooth["cong"]  = EWMA_ALPHA*cong_score_now + (1-EWMA_ALPHA)*_smooth["cong"]
                    _smooth["speed"] = EWMA_ALPHA*avg_speed     + (1-EWMA_ALPHA)*_smooth["speed"]

                    most_common_rt = max(road_type_w.items(), key=lambda x:x[1])[0] if road_type_w else None

                    latest_traffic = {
                        "features": [{
                            "speed": round(_smooth["speed"], 2),
                            "congestion": idx,
                            "congestion_score": round(_smooth["cong"], 3),
                            "roadType": most_common_rt,
                            "updateTime": dt.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                            "distance": int(global_min_dist if global_min_dist != float('inf') else -1)
                        }]}
                    _last_decision = {"cong": cong_score_now, "speed": avg_speed}
                else:
                    latest_traffic = {"features": []}

        except Exception as e:
            print("[Traffic update error]", e)

        ratio = QUOTA.usage_ratio()
        interval = base_interval
        if ratio >= 0.99: interval = 600
        elif ratio >= 0.95: interval = 300
        elif ratio >= 0.80: interval = 180

        quick_poll = False
        f0 = (latest_traffic.get("features") or [None])[0]
        if f0 and _last_decision:
            cong_score = f0.get("congestion_score")
            prev = _last_decision.get("cong")
            if (cong_score is not None) and (prev is not None):
                if (cong_score - prev) >= 0.2 and QUOTA.can_consume(1):
                    quick_poll = True

        time.sleep(QUICK_POLL_SECS if quick_poll else interval)

# ------------------ Flask Endpoints ------------------
def get_congestion_text(congestion):
    return {0:"자료없음",1:"원활",2:"서행",3:"지체",4:"정체"}.get(congestion,"-")

def get_road_type_text(rt):
    return {"001":"고속도로","002":"도시고속도로","004":"주요도로","005":"터널",
            "006":"한강교량","007":"한강주변도로","013":"수도권 주요국도"}.get(rt,"-")

@app.route("/current_road_status")
def current_road_status():
    feats = latest_traffic.get("features", [])
    out = []
    for f in feats:
        idx = f.get("congestion")
        out.append({
            "speed_kmh": f.get("speed"),
            "congestion_idx": idx,
            "congestion_text": get_congestion_text(idx),
            "congestion_score": f.get("congestion_score"),
            "roadType_code": f.get("roadType"),
            "roadType_text": get_road_type_text(f.get("roadType")),
            "distance_m": f.get("distance"),
            "updateTime": f.get("updateTime")
        })
    return jsonify({"features": out})

@app.route("/update_json", methods=["POST"])
def update_json():
    new_data = request.json
    if not new_data:
        return jsonify({"error":"No JSON received"}), 400
    data = load_params()

    passthrough_all = {
        "accelProfile":"AccelControl",
        "distanceProfile":"DynamicTRGap",
        "minTR":"minTR",
        "globalDfMod":"globalDfMod",
        "agilityBump":"agilityBump",
        "glideAggressiveness":"glideAggressiveness",
        "jerkLimit":"jerkLimit",
        "accelboost":"accelboost",
        "currentProfile":"currentProfile",
    }

    for key, mapped in passthrough_all.items():
        if key in new_data:
            try:
                data[mapped] = str(new_data[key])
                params.put(mapped, str(new_data[key]))
            except Exception as e:
                print(f"[update_json] invalid {key}: {e}")

    save_params(data)
    return jsonify({"status":"ok"})

@app.route("/gps_status")
def gps_status():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        response = last_gps_status.copy()
        response["isHighway"] = get_is_highway()
        return jsonify(response)
    return jsonify({"error":"No GPS data"}),503

@app.route("/")
def index():
    return render_template("index.html")

# 디버그용: 실제 탐색 경로 확인
@app.before_first_request
def _debug_paths():
    print("TEMPLATE SEARCH:", app.jinja_loader.searchpath)


@app.route("/get_params",methods=["GET"])
def get_params():
    return jsonify(load_params())

@app.route("/update_params",methods=["POST"])
def update_params():
    data = load_params()
    new_data = request.json or {}

    # 수치 파라미터 바운드
    bounds = {
      "minTR": (0.6, 2.0),
      "globalDfMod": (0.8, 2.5),
      "agilityBump": (0.00, 0.10),
      "glideAggressiveness": (0.30, 0.90),
      "jerkLimit": (0.20, 1.00),
    }
    passthrough_str = [
        "AccelControl","DynamicTRGap","AccelProfile","DistanceProfile",
        "accelboost","currentProfile"
    ]
    # ★ 별칭(소문자 UI 키 → 내부 키)도 허용
    alias_map = {
        "accelProfile":"AccelControl",
        "distanceProfile":"DynamicTRGap",
        "minTR":"minTR",
        "globalDfMod":"globalDfMod",
    }

    # 수치 저장
    for k, (lo, hi) in bounds.items():
        if k in new_data:
            try:
                v = float(new_data[k])
                v = max(lo, min(hi, v))
                data[k] = f"{v:.3f}"
                params.put(k, str(v))
            except Exception as e:
                print(f"[update_params] invalid {k}: {e}")

    # 문자열 저장(원 키와 별칭 모두)
    for k in passthrough_str:
        if k in new_data:
            try:
                data[k] = str(new_data[k])
                params.put(k, str(new_data[k]))
            except Exception as e:
                print(f"[update_params] invalid {k}: {e}")
    for ui_k, real_k in alias_map.items():
        if ui_k in new_data:
            try:
                data[real_k] = str(new_data[ui_k])
                params.put(real_k, str(new_data[ui_k]))
            except Exception as e:
                print(f"[update_params] alias invalid {ui_k}->{real_k}: {e}")

    save_params(data)
    return jsonify({"status":"ok"})

def load_params():
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE,"r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "AccelControl":"AUTO",
        "DynamicTRGap":"AUTO",
        "minTR":"1.0",
        "globalDfMod":"1.0",
        "agilityBump":"0.00",
        "glideAggressiveness":"0.60",
        "jerkLimit":"0.40",
        "accelboost":"0%",
        "currentProfile":"custom",
    }

def save_params(data):
    with save_lock:
        try:
            with open(PARAM_FILE,"w") as f:
                json.dump(data,f)
        except Exception as e:
            print("Error saving params:",e)

# ------------------ 실행 ------------------
def main():
    threading.Thread(target=gps_listener, daemon=True).start()
    threading.Thread(target=traffic_updater, daemon=True).start()
    threading.Thread(target=sm_updater, daemon=True).start()
    app.run(host="0.0.0.0", port=8080, threaded=True)

if __name__=="__main__":
    main()
