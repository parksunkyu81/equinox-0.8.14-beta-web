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
SEARCH_RADIUS = 150
TRAFFIC_UPDATE_INTERVAL = 2
latest_traffic = {"features":[]}

def nmea_to_decimal(coord, direction):
    if not coord or coord=="0" or "." not in coord:
        return None
    parts = coord.split(".")
    degrees_len = 2 if len(parts[0]) <= 4 else 3
    degrees = float(coord[:degrees_len])
    minutes = float(parts[degrees_len:])
    decimal = degrees + minutes/60.0
    if direction in ["S","W"]:
        decimal = -decimal
    return decimal

def gps_listener():
    global last_gps_status
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", GPS_PORT))
    sock.setblocking(False)
    last_received = 0

    while True:
        try:
            data, _ = sock.recvfrom(1024)
            line = data.decode("utf-8", errors="ignore").strip()
            if line.startswith("$GPRMC"):
                parts = line.split(",")
                if len(parts)>=12 and parts[2]=="A":
                    lat = nmea_to_decimal(parts[3], parts[4])
                    lon = nmea_to_decimal(parts[5], parts[6])
                    speed_kmh = round(float(parts[7])*1.852,2) if parts[7] else None
                    last_gps_status = {"lat": round(lat,6) if lat else None,
                                       "lon": round(lon,6) if lon else None,
                                       "speed": speed_kmh}
                    last_received = time.time()
        except BlockingIOError:
            pass
        except Exception:
            last_gps_status = {"lat": None, "lon": None, "speed": None}

        if time.time()-last_received>3:
            last_gps_status = {"lat": None, "lon": None, "speed": None}

        time.sleep(0.1)

def get_current_gps():
    return last_gps_status["lat"], last_gps_status["lon"]

# ---------------- 거리 계산 ----------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2-lat1)
    dlambda = math.radians(lon2-lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2*R*math.atan2(math.sqrt(a), math.sqrt(1-a))

# ---------------- 좌표 normalize ----------------
def normalize_coords(coords):
    result = []
    if not coords:
        return result
    if isinstance(coords[0], (int,float)):
        return [coords]
    if isinstance(coords[0][0], (int,float)):
        return coords
    # MultiLineString
    for part in coords:
        if isinstance(part[0], (int,float)):
            result.append(part)
        else:
            result.extend(part)
    return result

def fetch_traffic(lat, lon):
    url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius=200&zoomLevel=10"
    headers = {"appKey":TMAP_APP_KEY,"Accept":"application/json"}
    r = requests.get(url, headers=headers, timeout=5)
    r.raise_for_status()
    return r.json()

# ---------------- 최적화 traffic updater ----------------
def traffic_updater():
    global latest_traffic, last_api_gps
    while True:
        lat, lon = get_current_gps()
        if lat is None or lon is None:
            time.sleep(1)
            continue

        # 이전 API 호출 위치와 비교, 50m 이상 이동 시 호출
        if last_api_gps["lat"] and last_api_gps["lon"]:
            dist = haversine(lat, lon, last_api_gps["lat"], last_api_gps["lon"])
            if dist < 50:  # 50m 이하 이동 시 API 호출 생략
                time.sleep(TRAFFIC_UPDATE_INTERVAL)
                continue

        try:
            data = fetch_traffic(lat, lon)
            nearby = []
            for f in data.get("features", []):
                coords = normalize_coords(f.get("geometry", {}).get("coordinates", []))
                if not coords: continue
                props = f.get("properties", {})
                # 주변 반경 체크
                for i in range(len(coords)-1):
                    lon1, lat1 = coords[i][:2]
                    lon2, lat2 = coords[i+1][:2]
                    # 간단히 선분 중점 체크
                    mx, my = (lat1+lat2)/2, (lon1+lon2)/2
                    if haversine(lat, lon, mx, my) <= SEARCH_RADIUS:
                        nearby.append({"geometry": f.get("geometry", {}), "properties": props})
                        break
            latest_traffic = {"features": nearby}
            last_api_gps = {"lat": lat, "lon": lon}
        except Exception as e:
            print("[Traffic update error]", e)

        time.sleep(TRAFFIC_UPDATE_INTERVAL)

# ---------------- 도로 상태 계산 ----------------
congestion_map = {0:"정보없음",1:"원활",2:"서행",3:"지체",4:"정체"}
roadtype_map = {"001":"고속도로","002":"도시고속도로","004":"주요도로","005":"터널","006":"한강교량",
                "007":"한강주변도로","013":"수도권 주요국도"}

def get_current_road_status(lat, lon, features, radius=SEARCH_RADIUS):
    nearest = None
    min_dist = float("inf")
    for f in features:
        props = f.get("properties", {})
        coords = normalize_coords(f.get("geometry", {}).get("coordinates", []))
        if len(coords)<2: continue
        for i in range(len(coords)-1):
            lon1, lat1 = coords[i][:2]
            lon2, lat2 = coords[i+1][:2]
            # 선분 중점 거리
            mx, my = (lat1+lat2)/2, (lon1+lon2)/2
            dist = haversine(lat, lon, mx, my)
            if dist < min_dist:
                min_dist = dist
                nearest = props
    if nearest is None: return None
    return {"speed":nearest.get("speed"),
            "congestion":congestion_map.get(nearest.get("congestion"),"정보없음"),
            "roadType":roadtype_map.get(str(nearest.get("roadType")),"알수없음")}

# ---------------- Flask ----------------
@app.route("/current_road_status")
def current_road_status():
    lat, lon = get_current_gps()
    if lat is None or lon is None:
        return jsonify({"error":"No GPS data"}),503
    if not latest_traffic.get("features"):
        return jsonify({"error":"No traffic data yet"}),503
    road = get_current_road_status(lat, lon, latest_traffic.get("features",[]))
    if road is None:
        return jsonify({"error":"No nearby road found"}),404
    return jsonify(road)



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
