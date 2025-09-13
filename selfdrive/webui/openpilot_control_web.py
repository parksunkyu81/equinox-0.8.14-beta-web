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

# SubMaster 초기화 (전역)
sm = messaging.SubMaster(['roadLimitSpeed'])

def sm_updater():
    """SubMaster 주기 업데이트 (roadLimitSpeed 갱신)"""
    while True:
        try:
            sm.update(1000)  # 최대 1초 기다림
        except Exception as e:
            print("[SM Updater Error]", e)
        time.sleep(0.1)  # 10Hz 주기

app = Flask(__name__)
params = Params()
PARAM_FILE = "/data/params.json"

# ---------------- GPS 수신 관련 ----------------
GPS_PORT = 11123
last_gps_status = {"lat": None, "lon": None, "speed": 0.0}

# ------------------ 파일 I/O 안전 처리 ------------------
save_lock = threading.Lock()

# ------------------- Tmap 교통상황 ---------------------- #

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
TRAFFIC_UPDATE_INTERVAL = 120  # 초기준 2분
ZOOM_LEVEL = 14

latest_traffic = {"features": []}  # 현재 위치 가장 가까운 도로 하나

# ---------------- 유틸리티 ----------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1-a))

def nmea_to_decimal(coord, direction, is_lat=True):
    if not coord or coord == "0":
        return None
    try:
        if is_lat:
            degrees = float(coord[:2])
            minutes = float(coord[2:])
        else:
            degrees = float(coord[:3])
            minutes = float(coord[3:])
        decimal = degrees + minutes / 60.0
        if direction in ["S", "W"]:
            decimal = -decimal
        return decimal
    except Exception:
        return None

def segments_from_coords(coords):
    """GeoJSON 좌표 정규화"""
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

def get_current_gps():
    """현재 GPS 위치 반환"""
    lat, lon = last_gps_status.get("lat"), last_gps_status.get("lon")
    if lat is not None and lon is not None:
        return lat, lon
    return None, None

# ---------------- GPS Listener ----------------
def gps_listener():
    global last_gps_status
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", GPS_PORT))
    sock.setblocking(False)
    print(f"[GPS] Listening on UDP port {GPS_PORT}...")

    last_received_time = 0
    while True:
        try:
            data, _ = sock.recvfrom(1024)
            line = data.decode("utf-8", errors="ignore").strip()
            if line.startswith("$GPRMC"):
                parts = line.split(",")
                if len(parts) >= 12 and parts[2] == "A":
                    lat = nmea_to_decimal(parts[3], parts[4], is_lat=True)
                    lon = nmea_to_decimal(parts[5], parts[6], is_lat=False)
                    speed_knots = float(parts[7]) if parts[7] else 0.0
                    speed_kmh = round(speed_knots * 1.852, 2)

                    last_gps_status = {
                        "lat": round(lat, 6) if lat else None,
                        "lon": round(lon, 6) if lon else None,
                        "speed": speed_kmh
                    }
                    last_received_time = time.time()
        except BlockingIOError:
            pass
        except Exception as e:
            print(f"[GPS] Error: {e}")
            last_gps_status = {"lat": None, "lon": None, "speed": 0.0}

        if time.time() - last_received_time > 3:
            last_gps_status = {"lat": None, "lon": None, "speed": 0.0}

        time.sleep(0.1)

# ---------------- TMap API ----------------
def fetch_traffic(lat, lon):
    url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius=4&zoomLevel={ZOOM_LEVEL}"
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=8)
    r.raise_for_status()
    print("fetch_traffic====== : ",r.json())
    return r.json()

# ---------------- Traffic Updater ----------------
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

            # 가중 평균 계산
            weighted_speed_sum = 0
            congestion_counts = {0:0, 1:0, 2:0, 3:0, 4:0}
            road_type_counts = {}
            total_weight = 0

            for f in features:
                props = f.get("properties", {})
                geom = f.get("geometry", {})
                coords_list = segments_from_coords(geom.get("coordinates", []))

                # segment별 최소 거리 계산
                min_dist = float('inf')
                for seg in coords_list:
                    for point in seg:
                        plat, plon = point[1], point[0]
                        dist = haversine(lat, lon, plat, plon)
                        if dist < min_dist:
                            min_dist = dist

                if min_dist <= 1000:  # 1km 반경
                    weight = 1 / (min_dist + 1)
                    total_weight += weight

                    speed = props.get("speed")
                    if speed is not None:
                        weighted_speed_sum += speed * weight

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
                latest_traffic = {
                    "features": [{
                        "speed": avg_speed,
                        "congestion": max_congestion,
                        "roadType": most_common_road_type
                    }]
                }
            else:
                latest_traffic = {"features": []}

        except Exception as e:
            print("[Traffic update error]", e)

        time.sleep(TRAFFIC_UPDATE_INTERVAL)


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
# 혼잡도 한글 변환
def get_congestion_text(congestion):
    return {
        0: "자료없음",
        1: "원활",
        2: "서행",
        3: "지체",
        4: "정체"
    }.get(congestion, "-")

# 도로유형 한글 변환
def get_road_type_text(road_type):
    return {
        "001": "고속도로",
        "002": "도시고속도로",
        "004": "주요도로",
        "005": "터널",
        "006": "한강교량",
        "007": "한강주변도로",
        "013": "수도권 주요국도"
    }.get(road_type, "-")


# 현재 도로 상태 반환
@app.route("/current_road_status")
def current_road_status():
    if not latest_traffic:
        return jsonify({"error": "No traffic data"}), 503

    # 한글로 변환
    transformed = []
    for f in latest_traffic.get("features", []):
        transformed.append({
            "speed": f.get("speed"),
            "congestion": get_congestion_text(f.get("congestion")),
            "roadType": get_road_type_text(f.get("roadType")),
            "trafficIndex": f.get("trafficIndex")
        })

    # transformed 갯수 로그 출력
    #print(f"[current_road_status] transformed count = {len(transformed)}")

    # 첫 번째 구간 속도를 Params 저장
    #if transformed and transformed[0].get("speed") is not None:
    #    params.put("TrafficSpeed", str(transformed[0]["speed"]))

    #if transformed and transformed[0].get("speed") is not None:
    #    params.put("Congestion", str(transformed[0]["congestion"]))



    return jsonify({"features": transformed})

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
        # controlsState.isHighway 가져오기
        try:
            is_highway_flag = bool(sm['roadLimitSpeed'].isHighway)
        except Exception:
            is_highway_flag = None

        response = last_gps_status.copy()
        response["isHighway"] = is_highway_flag

        return jsonify(response)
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
    threading.Thread(target=sm_updater, daemon=True).start()
    app.run(host="0.0.0.0", port=8080, threaded=True)

if __name__ == "__main__":
    main()
