import json
import threading
import time
import socket
from flask import Flask, jsonify, request, render_template
from common.params import Params
import os
import math
import requests

app = Flask(__name__)
params = Params()
PARAM_FILE = "/data/params.json"

# ---------------- GPS ----------------
GPS_PORT = 11123
last_gps_status = {"lat": None, "lon": None, "speed": 0.0}
gps_error_count = 0
gps_thread_active = True
GPS_ERROR_LIMIT = 10

# ---------------- Traffic ----------------
latest_traffic = {"features": []}
traffic_error_count = 0
traffic_thread_active = True
TRAFFIC_ERROR_LIMIT = 10
TRAFFIC_UPDATE_INTERVAL = 5
ZOOM_LEVEL = 14
TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"

# ---------------- 파일 I/O ----------------
save_lock = threading.Lock()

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
    except:
        return None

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

def get_current_gps():
    lat, lon = last_gps_status.get("lat"), last_gps_status.get("lon")
    if lat is not None and lon is not None:
        return lat, lon
    return None, None

# ---------------- GPS Listener ----------------
def gps_listener():
    global last_gps_status, gps_error_count, gps_thread_active
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", GPS_PORT))
    sock.setblocking(False)
    print(f"[GPS] Listening on UDP port {GPS_PORT}...")
    last_received_time = 0

    while gps_thread_active:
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
                        "lat": round(lat,6) if lat else None,
                        "lon": round(lon,6) if lon else None,
                        "speed": speed_kmh
                    }
                    last_received_time = time.time()
        except BlockingIOError:
            pass
        except Exception as e:
            gps_error_count += 1
            last_gps_status = {"lat": None, "lon": None, "speed": 0.0}
            print(f"[GPS] Error: {e}, count={gps_error_count}")
            if gps_error_count >= GPS_ERROR_LIMIT:
                print("[GPS] Error limit reached, stopping GPS listener thread.")
                gps_thread_active = False
        if time.time() - last_received_time > 3:
            last_gps_status = {"lat": None, "lon": None, "speed": 0.0}
        time.sleep(0.1)

# ---------------- Traffic Updater ----------------
def fetch_traffic(lat, lon):
    url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius=1&zoomLevel={ZOOM_LEVEL}"
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=8)
    r.raise_for_status()
    return r.json()

def traffic_updater():
    global latest_traffic, traffic_error_count, traffic_thread_active
    while traffic_thread_active:
        lat, lon = get_current_gps()
        if lat is None or lon is None:
            time.sleep(TRAFFIC_UPDATE_INTERVAL)
            continue
        try:
            data = fetch_traffic(lat, lon)
            features = data.get("features", [])
            closest_feature = None
            min_distance = float('inf')
            for f in features:
                props = f.get("properties", {})
                geom = f.get("geometry", {})
                coords_list = segments_from_coords(geom.get("coordinates", []))
                for seg in coords_list:
                    for point in seg:
                        plat, plon = point[1], point[0]
                        dist = haversine(lat, lon, plat, plon)
                        if dist < min_distance:
                            min_distance = dist
                            closest_feature = {
                                "speed": props.get("speed"),
                                "congestion": props.get("congestion"),
                                "roadType": props.get("roadType")
                            }
            latest_traffic = {"features": [closest_feature] if closest_feature else []}
        except Exception as e:
            traffic_error_count += 1
            print(f"[Traffic] Error: {e}, count={traffic_error_count}")
            if traffic_error_count >= TRAFFIC_ERROR_LIMIT:
                print("[Traffic] Error limit reached, stopping traffic updater thread.")
                traffic_thread_active = False
        time.sleep(TRAFFIC_UPDATE_INTERVAL)

# ---------------- Monitor for auto-restart ----------------
RESTART_INTERVAL = 30

def gps_monitor():
    global gps_thread_active, gps_error_count
    while True:
        if not gps_thread_active:
            print("[GPS Monitor] Restarting GPS listener...")
            gps_error_count = 0
            gps_thread_active = True
            threading.Thread(target=gps_listener, daemon=True).start()
        time.sleep(RESTART_INTERVAL)

def traffic_monitor():
    global traffic_thread_active, traffic_error_count
    while True:
        if not traffic_thread_active:
            print("[Traffic Monitor] Restarting Traffic updater...")
            traffic_error_count = 0
            traffic_thread_active = True
            threading.Thread(target=traffic_updater, daemon=True).start()
        time.sleep(RESTART_INTERVAL)

# ------------------ Flask 엔드포인트 ------------------
def get_congestion_text(congestion):
    return {0:"자료없음",1:"원활",2:"서행",3:"지체",4:"정체"}.get(congestion,"-")

def get_road_type_text(road_type):
    return {"001":"고속도로","002":"도시고속도로","004":"주요도로",
            "005":"터널","006":"한강교량","007":"한강주변도로","013":"수도권 주요국도"}.get(road_type,"-")

@app.route("/current_road_status")
def current_road_status():
    if not latest_traffic:
        return jsonify({"error":"No traffic data"}),503
    transformed=[]
    for f in latest_traffic.get("features",[]):
        transformed.append({
            "speed": f.get("speed"),
            "congestion": get_congestion_text(f.get("congestion")),
            "roadType": get_road_type_text(f.get("roadType"))
        })
    return jsonify({"features":transformed})

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/get_params", methods=["GET"])
def get_params():
    if os.path.exists(PARAM_FILE):
        with open(PARAM_FILE,"r") as f:
            return jsonify(json.load(f))
    return jsonify({"AccelControl":"AUTO","DynamicTRGap":"AUTO","minTR":"1.0","globalDfMod":"1.0"})

@app.route("/update_params", methods=["POST"])
def update_params():
    data = get_params().json
    new_data = request.json
    for key in ["AccelControl","DynamicTRGap","minTR","globalDfMod"]:
        if key in new_data:
            val = new_data[key]
            data[key] = val
            params.put(key,str(val))
    with save_lock:
        with open(PARAM_FILE,"w") as f:
            json.dump(data,f)
    return jsonify({"status":"ok"})

@app.route("/gps_status")
def gps_status():
    if last_gps_status["lat"] is not None:
        return jsonify(last_gps_status)
    else:
        return jsonify({"error":"No GPS data"}),503

# ------------------ 서버 실행 ------------------
def main():
    threading.Thread(target=gps_listener, daemon=True).start()
    threading.Thread(target=traffic_updater, daemon=True).start()
    threading.Thread(target=gps_monitor, daemon=True).start()
    threading.Thread(target=traffic_monitor, daemon=True).start()
    app.run(host="0.0.0.0", port=8080, threaded=True)

if __name__=="__main__":
    main()
