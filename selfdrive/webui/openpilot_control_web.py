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

# ---------------- 최신 트래픽 캐시 초기값 ----------------
latest_traffic = {"features": []}  # 빈 구조라도 존재하도록 초기화

# ------------------ 파일 I/O 안전 처리 ------------------
save_lock = threading.Lock()

# ------------------- Tmap 교통상황 ---------------------- #

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"  # 발급 받은 AppKey로 교체
SAMPLE_INTERVAL = 5  # 선분 샘플링 간격(m)
SEARCH_RADIUS = 150   # GPS 주변 탐색 반경(m)
TRAFFIC_UPDATE_INTERVAL = 2  # 초 단위 갱신

# ---------------- GPS 가져오기 ----------------
def get_current_gps():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        return last_gps_status["lat"], last_gps_status["lon"]
    return None, None

# ---------------- 거리 계산 ----------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

# ---------------- 선분 샘플링 ----------------
def sample_line(lat1, lon1, lat2, lon2, interval_m=SAMPLE_INTERVAL):
    distance = haversine(lat1, lon1, lat2, lon2)
    n_points = max(1, int(distance / interval_m))
    points = [
        (lat1 + (lat2 - lat1) * i / n_points,
         lon1 + (lon2 - lon1) * i / n_points)
        for i in range(n_points + 1)
    ]
    return points

# ---------------- TMap traffic API 호출 ----------------
def fetch_traffic_sync(lat, lon, TMAP_APPKEY=None):
    url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius=1&zoomLevel=10"
    headers = {"appKey": TMAP_APPKEY, "Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=5)
    r.raise_for_status()
    return r.json()

# ---------------- 좌표 안전 처리 ----------------
def normalize_coords(coords):
    if not coords:
        return []
    if isinstance(coords[0], (int, float)):
        return [coords]
    if isinstance(coords[0], (list, tuple)) and isinstance(coords[0][0], (int, float)):
        return coords
    if isinstance(coords[0], (list, tuple)) and isinstance(coords[0][0], (list, tuple)):
        return coords[0]
    return []

# ---------------- 도로 상태 계산 ----------------
def get_current_road_status(lat, lon, features, radius=SEARCH_RADIUS):
    nearest = None
    min_dist = float("inf")

    for f in features:
        coords_raw = f.get("geometry", {}).get("coordinates", [])
        props = f.get("properties", {})

        coords = normalize_coords(coords_raw)
        if len(coords) < 2:
            continue

        for i in range(len(coords) - 1):
            lon1, lat1 = coords[i][:2]
            lon2, lat2 = coords[i + 1][:2]
            points = sample_line(lat1, lon1, lat2, lon2)
            for plat, plon in points:
                dist = haversine(lat, lon, plat, plon)
                if dist < min_dist and dist <= radius:
                    min_dist = dist
                    nearest = props

    if nearest is None:
        return None

    # 반환 데이터에 roadType 포함
    """
    [congestion]
    0: 정보없음
    1: 원할
    2: 서행
    3: 지체
    4: 정체
    [roadTypr]
    001: 고속도로
    002: 도시고속도로
    004: 주요도로
    005: 터널
    006: 한강교량
    007: 한강주변도로
    013: 수도권 주요국도
    """
    return {
        "speed": nearest.get("speed"),
        "congestion": {0: "정보없음", 1: "원활", 2: "서행", 3: "지체", 4: "정체"}.get(nearest.get("congestion"), "알수없음"),
        "roadType": {"001": "고속도로", "002": "도시고속도로", "004": "주요도로", "005": "터널", "006": "한강교량", "007": "한강주변도로", "013": "수도권 주요국도"}
        .get(nearest.get("congestion"), "알수없음")
    }


# ---------------- 백그라운드 트래픽 갱신 ----------------
def traffic_updater():
    global latest_traffic
    while True:
        lat, lon = get_current_gps()
        if lat is None or lon is None:
            print("[Traffic update] Skipped: no GPS yet")
            time.sleep(1)
            continue

        try:
            data = fetch_traffic_sync(lat, lon, TMAP_APP_KEY)
            if "features" in data and data["features"]:
                nearby_features = []
                for f in data["features"]:
                    coords = normalize_coords(f.get("geometry", {}).get("coordinates", []))
                    if not coords:
                        continue

                    for i in range(len(coords) - 1):
                        lon1, lat1 = coords[i][:2]
                        lon2, lat2 = coords[i + 1][:2]
                        points = sample_line(lat1, lon1, lat2, lon2)

                        if any(haversine(lat, lon, plat, plon) <= SEARCH_RADIUS for plat, plon in points):
                            # geometry + properties (roadType 등) 모두 유지
                            props = f.get("properties", {})
                            nearby_features.append({
                                "geometry": f.get("geometry", {}),
                                "properties": {
                                    "roadType": props.get("roadType"),
                                    "trafficIndex": props.get("trafficIndex"),
                                    "speed": props.get("speed"),
                                    **props  # 혹시 다른 속성도 다 같이 유지
                                }
                            })
                            break

                latest_traffic = {"features": nearby_features}
                print(f"[Traffic update] {len(nearby_features)} nearby features updated")

            else:
                print(f"[Traffic update] Empty features: {data}")

        except Exception as e:
            print("[Traffic update error]:", e)

        time.sleep(TRAFFIC_UPDATE_INTERVAL)


# ---------------- Flask 라우트 ----------------
@app.route("/current_road_status")
def current_road_status():
    lat, lon = get_current_gps()
    if lat is None or lon is None:
        return Response(json.dumps({"error": "No GPS data"}, ensure_ascii=False),
                        mimetype="application/json"), 503

    if "features" not in latest_traffic or not latest_traffic["features"]:
        return Response(json.dumps({"error": "No traffic data yet"}, ensure_ascii=False),
                        mimetype="application/json"), 503

    road = get_current_road_status(lat, lon, latest_traffic.get("features", []))
    if road is None:
        return Response(json.dumps({"error": "No nearby road found"}, ensure_ascii=False),
                        mimetype="application/json"), 404

    # 🔹 즉시 반환
    return Response(json.dumps(road, ensure_ascii=False), mimetype="application/json")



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


def get_current_gps():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        return last_gps_status["lat"], last_gps_status["lon"]
    return None, None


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
