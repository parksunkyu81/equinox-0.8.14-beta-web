import json
import threading
import time
import socket
from flask import Flask, jsonify, request, render_template
from common.params import Params
import os
import math
import requests
import cereal.messaging as messaging
import datetime

# ------------------ 전역 변수 ------------------
sm = messaging.SubMaster(['controlsState'])
_latest_is_highway = False  # 항상 boolean

latest_traffic = {"features": []}
last_gps_status = {"lat": None, "lon": None, "speed": 0.0}

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
TRAFFIC_UPDATE_INTERVAL = 120
ZOOM_LEVEL = 14
GPS_PORT = 11123
PARAM_FILE = "/data/params.json"

save_lock = threading.Lock()
app = Flask(__name__)
params = Params()

# ------------------ 유틸리티 ------------------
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

# ------------------ SubMaster 업데이트 ------------------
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
                    last_gps_status = {
                        "lat": round(lat,6) if lat else None,
                        "lon": round(lon,6) if lon else None,
                        "speed": speed_kmh
                    }
                    last_received_time = time.time()
        except BlockingIOError:
            pass
        except Exception as e:
            last_gps_status = {"lat": None, "lon": None, "speed": 0.0}
            print(f"[GPS] Error: {e}")

        if time.time() - last_received_time > 3:
            last_gps_status = {"lat": None, "lon": None, "speed": 0.0}

        time.sleep(0.1)

# ------------------ TMap Traffic ------------------
def fetch_traffic(lat, lon):
    url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius=4&zoomLevel={ZOOM_LEVEL}"
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=8)
    r.raise_for_status()
    return r.json()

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

            weighted_speed_sum = 0
            congestion_counts = {0:0,1:0,2:0,3:0,4:0}
            road_type_counts = {}
            total_weight = 0

            for f in features:
                props = f.get("properties", {})
                geom = f.get("geometry", {})
                coords_list = segments_from_coords(geom.get("coordinates",[]))

                min_dist = float('inf')
                for seg in coords_list:
                    for point in seg:
                        plat, plon = point[1], point[0]
                        dist = haversine(lat, lon, plat, plon)
                        if dist < min_dist: min_dist = dist

                if min_dist <= 1000:
                    weight = 1/(min_dist+1)
                    total_weight += weight
                    speed = props.get("speed")
                    if speed is not None: weighted_speed_sum += speed*weight
                    congestion = props.get("congestion")
                    if congestion in congestion_counts: congestion_counts[congestion]+=weight
                    road_type = props.get("roadType")
                    if road_type: road_type_counts[road_type] = road_type_counts.get(road_type,0)+weight

            if total_weight>0:
                avg_speed = round(weighted_speed_sum/total_weight,2)
                max_congestion = max(congestion_counts.items(), key=lambda x:x[1])[0]
                most_common_road_type = max(road_type_counts.items(), key=lambda x:x[1])[0]
                latest_traffic = {
                    "features": [ {
                        "speed": avg_speed,
                        "congestion": max_congestion,
                        "roadType": most_common_road_type,
                        "updateTime": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "distance": round(min_dist)
                    } ]
                }
                print("latest_traffic ========== : ", latest_traffic)
            else:
                latest_traffic = {"features":[]}
        except Exception as e:
            print("[Traffic update error]", e)

        time.sleep(TRAFFIC_UPDATE_INTERVAL)

# ------------------ Flask Endpoints ------------------
def get_congestion_text(congestion):
    return {0:"자료없음",1:"원활",2:"서행",3:"지체",4:"정체"}.get(congestion,"-")

def get_road_type_text(rt):
    return {"001":"고속도로","002":"도시고속도로","004":"주요도로","005":"터널",
            "006":"한강교량","007":"한강주변도로","013":"수도권 주요국도"}.get(rt,"-")

@app.route("/current_road_status")
def current_road_status():
    if not latest_traffic: return jsonify({"error":"No traffic data"}),503
    transformed=[]
    for f in latest_traffic.get("features",[]):
        transformed.append({
            "speed": f.get("speed"),
            "congestion": get_congestion_text(f.get("congestion")),
            "roadType": get_road_type_text(f.get("roadType")),
            "trafficIndex": f.get("trafficIndex"),
            "distance": f.get("distance")
        })
    return jsonify({"features":transformed})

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

@app.route("/update_params",methods=["POST"])
def update_params():
    data = load_params()
    new_data = request.json
    for key in ["AccelControl","DynamicTRGap","minTR","globalDfMod"]:
        if key in new_data:
            val = new_data[key]
            try:
                if key in ["minTR","globalDfMod"]:
                    val=float(val)
                    data[key]=f"{val:.2f}"
                    params.put(key,str(val))
                else:
                    data[key]=str(val)
                    params.put(key,str(val))
            except Exception as e:
                print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

def load_params():
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE,"r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"AccelControl":"AUTO","DynamicTRGap":"AUTO","minTR":"1.0","globalDfMod":"1.0"}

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
    app.run(host="0.0.0.0", port=8080, threaded=True)

if __name__=="__main__":
    main()
