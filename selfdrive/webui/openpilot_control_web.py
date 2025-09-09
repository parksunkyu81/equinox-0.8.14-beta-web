import json
import threading
import time
import socket
from flask import Flask, jsonify, request, render_template, Response
from common.params import Params
import os
import math
import requests
import cereal.messaging as messaging

app = Flask(__name__)
params = Params()
PARAM_FILE = "/data/params.json"

# ---------------- GPS 수신 관련 ----------------
GPS_PORT = 11123
last_gps_status = {"lat": None, "lon": None, "speed": 0.0}
last_api_gps = {"lat": None, "lon": None}

# ------------------ 파일 I/O 안전 처리 ------------------
save_lock = threading.Lock()

# ------------------- Tmap 교통상황 ---------------------- #

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
TRAFFIC_UPDATE_INTERVAL = 5  # 초 (API 호출 간격, 5~10 추천)
SEARCH_RADIUS = 300          # m (주변 도로 반경)
SAMPLE_INTERVAL = 5          # m (선분 샘플링 간격)
ZOOM_LEVEL = 14              # TMap ZoomLevel

# === Flask ===
app = Flask(__name__)
latest_traffic = {"features": []}

# === 거리 계산 ===
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1-a))

# === 좌표 정규화 ===
def segments_from_coords(coords):
    if not coords:
        return []
    if isinstance(coords[0], (int, float)):
        return [[coords]]
    if isinstance(coords[0], (list, tuple)) and isinstance(coords[0][0], (int, float)):
        return [list(coords)]
    segs = []
    for item in coords:
        segs.extend(segments_from_coords(item))
    return segs

# === bbox 필터 (빠른 제외) ===
def bbox_too_far(lat, lon, seg, radius_m):
    lons = [p[0] for p in seg if isinstance(p[0], (int,float))]
    lats = [p[1] for p in seg if isinstance(p[1], (int,float))]
    if not lons or not lats:
        return True
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)
    deg_margin = radius_m / 111000.0
    if lat < (min_lat - deg_margin) or lat > (max_lat + deg_margin):
        return True
    if lon < (min_lon - deg_margin) or lon > (max_lon + deg_margin):
        return True
    return False

# === 선분 샘플링 ===
def sample_line(lat1, lon1, lat2, lon2, interval_m=5):
    dist = haversine(lat1, lon1, lat2, lon2)
    n = max(1, int(dist / interval_m))
    return [(lat1 + (lat2 - lat1) * i / n, lon1 + (lon2 - lon1) * i / n) for i in range(n+1)]

# === Tmap API 호출 ===
def fetch_traffic(lat, lon):
    url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius=1&zoomLevel={ZOOM_LEVEL}"
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=8)
    r.raise_for_status()
    return r.json()

# === GPS 모듈 (openpilot에서 받아오기 or 테스트용) ===
def get_current_gps():
    # TODO: 실제 OpenPilot GPS 연동 필요
    # 임시 테스트용 (서울시청)
    return 37.5665, 126.9780

# === 도로 상태 업데이트 ===
def traffic_updater():
    global latest_traffic
    while True:
        lat, lon = get_current_gps()
        print('lat : ', lat)
        print('lon : ', lon)
        try:
            data = fetch_traffic(lat, lon)
            features = data.get("features", []) or []
            nearby = []

            for f in features:
                geom = f.get("geometry", {}) or {}
                props = f.get("properties", {}) or {}
                segments = segments_from_coords(geom.get("coordinates", []))

                for seg in segments:
                    if bbox_too_far(lat, lon, seg, SEARCH_RADIUS):
                        continue
                    # 선분 거리 검사
                    for i in range(len(seg)-1):
                        lon1, lat1 = seg[i][0], seg[i][1]
                        lon2, lat2 = seg[i+1][0], seg[i+1][1]
                        for plat, plon in sample_line(lat1, lon1, lat2, lon2, SAMPLE_INTERVAL):
                            if haversine(lat, lon, plat, plon) <= SEARCH_RADIUS:
                                nearby.append({
                                    "speed": props.get("speed"),
                                    "congestion": props.get("congestion"),
                                    "roadType": props.get("roadType"),
                                    "trafficIndex": props.get("trafficIndex")
                                })
                                break
                        else:
                            continue
                        break

            latest_traffic = {"features": nearby}
            print(f"[Traffic update] {len(nearby)} nearby features (total raw: {len(features)})")

        except Exception as e:
            print("[Traffic update error]", e)

        time.sleep(TRAFFIC_UPDATE_INTERVAL)

# === Flask Endpoint ===
@app.route("/current_road_status")
def current_road_status():
    return app.response_class(
        response=json.dumps(latest_traffic, ensure_ascii=False),
        status=200,
        mimetype="application/json"
    )




# -------------------------------------------------------- #

def load_params():
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"AccelControl": "AUTO", "DynamicTRGap": "AUTO", "minTR": "1.0", "globalDfMod": "1.0"}

def save_params(data):
    with save_lock:
        try:
            with open(PARAM_FILE, "w") as f:
                json.dump(data, f)
        except Exception as e:
            print("Error saving params:", e)

# ------------------ Flask 엔드포인트 ------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/get_params", methods=["GET"])
def get_params():
    return jsonify(load_params())

@app.route("/update_params", methods=["POST"])
def update_params():
    data = load_params()
    new_data = request.json
    for key in ["AccelControl", "DynamicTRGap", "minTR", "globalDfMod"]:
        if key in new_data:
            val = new_data[key]
            try:
                if key in ["minTR", "globalDfMod"]:
                    val = float(val)
                    data[key] = f"{val:.2f}"
                    params.put(key, str(val))
                else:
                    data[key] = str(val)
                    params.put(key, str(val))
            except Exception as e:
                print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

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
        "globalDfMod":"globalDfMod"
    }
    for key, value in new_data.items():
        try:
            if key in param_key_map:
                data[param_key_map[key]] = str(value)
                params.put(param_key_map[key], str(value))
            else:
                data[key] = str(value)
        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

# ---------------- GPS 상태 ----------------
@app.route("/gps_status")
def gps_status():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        return jsonify(last_gps_status)
    else:
        return jsonify({"error": "No GPS data"}), 503

# ---------------- GPS 상태 가져오기 ----------------

def nmea_to_decimal(coord, direction):
    """NMEA 좌표를 소수점 좌표로 변환"""
    if not coord or coord == "0":
        return None
    if "." not in coord:
        return None
    parts = coord.split(".")
    degrees_len = 2 if len(parts[0]) <= 4 else 3
    degrees = float(coord[:degrees_len])
    minutes = float(coord[degrees_len:])
    decimal = degrees + minutes / 60.0
    if direction in ["S", "W"]:
        decimal = -decimal
    return decimal


"""def get_current_gps():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        return last_gps_status["lat"], last_gps_status["lon"]
    return None, None"""


def gps_listener():
    global last_gps_status
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", GPS_PORT))
    sock.setblocking(False)  # 논블로킹 모드 (데이터 없으면 바로 넘어감, 프로그램 멈추지 않음)
    print(f"[GPS] Listening on UDP port {GPS_PORT}...")

    last_received_time = 0

    while True:
        try:
            data, addr = sock.recvfrom(1024)
            line = data.decode("utf-8", errors="ignore").strip()
            if line.startswith("$GPRMC"):
                parts = line.split(",")
                if len(parts) >= 12 and parts[2] == "A":  # 위치 유효
                    lat = nmea_to_decimal(parts[3], parts[4])
                    lon = nmea_to_decimal(parts[5], parts[6])
                    speed_knots = float(parts[7]) if parts[7] else None
                    speed_kmh = round(speed_knots * 1.852, 2) if speed_knots is not None else None

                    last_gps_status = {
                        "lat": round(lat, 6) if lat is not None else None,
                        "lon": round(lon, 6) if lon is not None else None,
                        "speed": speed_kmh
                    }
                    last_received_time = time.time()
                    #print("[GPS] Updated:", last_gps_status)
                else:
                    # GPS 데이터 무효
                    last_gps_status = {"lat": None, "lon": None, "speed": None}
                    print("[GPS] Invalid GPS signal, set to None")
        except BlockingIOError:
            # 데이터 없음
            pass
        except Exception as e:
            # 기타 오류 발생 시 초기화
            last_gps_status = {"lat": None, "lon": None, "speed": None}
            print(f"[GPS] Error: {e}, resetting to None")

        # 마지막 수신 5초 경과 시 초기화
        if time.time() - last_received_time > 3:
            last_gps_status = {"lat": None, "lon": None, "speed": None}

        time.sleep(0.1)  # CPU 부담 줄이기


# ------------------ 서버 실행 ------------------
def main():
    threading.Thread(target=gps_listener, daemon=True).start()
    threading.Thread(target=traffic_updater, daemon=True).start()
    app.run(host="0.0.0.0", port=8080, threaded=True)

if __name__ == "__main__":
    main()
