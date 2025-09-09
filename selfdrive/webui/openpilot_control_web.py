import json
import threading
import time
import socket
from flask import Flask, jsonify, request
import os
import math
import requests

app = Flask(__name__)
PARAM_FILE = "/data/params.json"
save_lock = threading.Lock()

# ---------------- GPS 수신 ----------------
GPS_PORT = 11123
last_gps_status = {"lat": None, "lon": None, "speed": 0.0}
gps_thread_active = True
gps_error_count = 0
GPS_ERROR_LIMIT = 10

# ---------------- TMap 트래픽 ----------------
TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
TRAFFIC_UPDATE_INTERVAL = 15
ZOOM_LEVEL = 14
latest_traffic = {"features": []}
traffic_thread_active = True
traffic_error_count = 0
TRAFFIC_ERROR_LIMIT = 5  # 트래픽 에러 5번이면 중지

# ---------------- 유틸 ----------------
def nmea_to_decimal(coord, direction):
    if not coord or coord == "0": return None
    try:
        if "." not in coord: return None
        parts = coord.split(".")
        degrees_len = 2 if len(parts[0]) <= 4 else 3
        degrees = float(coord[:degrees_len])
        minutes = float(coord[degrees_len:])
        decimal = degrees + minutes / 60.0
        if direction in ["S", "W"]:
            decimal = -decimal
        return decimal
    except:
        return None

def get_current_gps():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        return last_gps_status["lat"], last_gps_status["lon"]
    return None, None

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1-a))

def segments_from_coords(coords):
    if not coords: return []
    if isinstance(coords[0], (int, float)): return [[coords]]
    if isinstance(coords[0], (list, tuple)) and isinstance(coords[0][0], (int, float)): return [list(coords)]
    segs=[]
    for item in coords:
        segs.extend(segments_from_coords(item))
    return segs

# ---------------- GPS Listener ----------------
def gps_listener():
    global last_gps_status, gps_thread_active, gps_error_count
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
                    lat = nmea_to_decimal(parts[3], parts[4])
                    lon = nmea_to_decimal(parts[5], parts[6])
                    speed_knots = float(parts[7]) if parts[7] else 0.0
                    speed_kmh = round(speed_knots*1.852,2)
                    last_gps_status = {"lat": round(lat,6) if lat else None,
                                       "lon": round(lon,6) if lon else None,
                                       "speed": speed_kmh}
                    last_received_time = time.time()
        except BlockingIOError:
            pass
        except Exception as e:
            gps_error_count +=1
            print(f"[GPS] Error: {e}, count={gps_error_count}")
            last_gps_status={"lat": None,"lon": None,"speed": 0.0}
            if gps_error_count>=GPS_ERROR_LIMIT:
                print("[GPS] Error limit reached, stopping GPS listener thread.")
                gps_thread_active=False
                break
        if time.time() - last_received_time>3:
            last_gps_status={"lat": None,"lon": None,"speed":0.0}
        time.sleep(0.1)

# ---------------- TMap 트래픽 ----------------
def fetch_traffic(lat, lon):
    url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius=1&zoomLevel={ZOOM_LEVEL}"
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=8)
    r.raise_for_status()
    return r.json()

def traffic_updater():
    global latest_traffic, traffic_thread_active, traffic_error_count
    while traffic_thread_active:
        lat, lon = get_current_gps()
        if lat is None or lon is None:
            time.sleep(TRAFFIC_UPDATE_INTERVAL)
            continue
        try:
            data = fetch_traffic(lat, lon)
            features = data.get("features", [])
            latest_traffic={"features": features} if features else {"features":[]}
        except Exception as e:
            traffic_error_count +=1
            print(f"[Traffic] Error: {e}, count={traffic_error_count}")
            if traffic_error_count>=TRAFFIC_ERROR_LIMIT:
                print("[Traffic] Error limit reached, stopping traffic updater thread.")
                traffic_thread_active=False
        time.sleep(TRAFFIC_UPDATE_INTERVAL)

# ---------------- Flask ----------------
@app.route("/gps_status")
def gps_status():
    if not gps_thread_active:
        return jsonify({"error":"GPS listener stopped"}),503
    if last_gps_status["lat"] is not None:
        return jsonify(last_gps_status)
    return jsonify({"error":"No GPS data"}),503

@app.route("/current_road_status")
def current_road_status():
    if not traffic_thread_active:
        return jsonify({"error":"Traffic updater stopped"}),503
    return jsonify(latest_traffic)

# ---------------- 파일 I/O ----------------
def load_params():
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE,"r") as f: return json.load(f)
        except: pass
    return {"AccelControl":"AUTO","DynamicTRGap":"AUTO","minTR":"1.0","globalDfMod":"1.0"}

def save_params(data):
    with save_lock:
        try:
            with open(PARAM_FILE,"w") as f: json.dump(data,f)
        except Exception as e:
            print("Error saving params:", e)

# ---------------- 서버 실행 ----------------
def main():
    threading.Thread(target=gps_listener,daemon=True).start()
    threading.Thread(target=traffic_updater,daemon=True).start()
    app.run(host="0.0.0.0", port=8080, threaded=True)

if __name__=="__main__":
    main()
