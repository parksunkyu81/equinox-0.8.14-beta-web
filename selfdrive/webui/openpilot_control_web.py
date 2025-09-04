from flask import Flask, render_template, request, jsonify
from common.params import Params
import cereal.messaging as messaging
from common.realtime import sec_since_boot
import os
import sys
import threading
import requests

sys.path.append("/data/openpilot/selfdrive")
from road_speed_limiter import RoadLimitSpeedServer

app = Flask(__name__, template_folder='templates', static_folder='static')

params = Params()
road_server = RoadLimitSpeedServer()
pm = messaging.PubMaster(['controlsState'])
pm_lock = threading.Lock()

TMAP_APP_KEY = os.getenv("TMAP_APP_KEY", "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM")

ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT", "TRAFFIC", "AUTO"]
DIST_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]
MIN_TR_OPTIONS = [str(round(0.6 + i*0.1,1)) for i in range(22)]
GLOBAL_DF_OPTIONS = [str(round(1.0 + i*0.1,1)) for i in range(16)]

MODES = {1: "도심 공격적", 2: "도심 보수적", 3: "고속도로 혼잡",
         4: "고속도로 원활", 5: "국도 혼잡", 6: "국도 원활"}

# -----------------------
def fetch_tmap_traffic(lat, lon, traffic_type="AUTO", radius=1, zoom_level=10):
    url = "https://apis.openapi.sk.com/tmap/traffic"
    headers = {"Accept": "application/json", "appKey": TMAP_APP_KEY}
    params_req = {
        "version": "1",
        "centerLat": lat,
        "centerLon": lon,
        "trafficType": traffic_type,
        "radius": radius,
        "zoomLevel": zoom_level
    }
    try:
        resp = requests.get(url, headers=headers, params=params_req, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}

# -----------------------
def get_vehicle_status():
    gps_sm = road_server.gps_sm
    gps_sm.update(0)
    if gps_sm.updated['gpsLocationExternal']:
        loc = gps_sm['gpsLocationExternal']
        return {
            "lat": loc.latitude,
            "lon": loc.longitude,
            "speed": loc.speed,
            "bearingDeg": loc.bearingDeg
        }
    return {"speed":0, "lat":0, "lon":0, "bearingDeg":0}

# -----------------------
@app.route("/")
def index():
    config = {
        "accelProfile": params.get("AccelControl", encoding="utf8") or "NORMAL",
        "distanceProfile": params.get("DynamicTRGap", encoding="utf8") or "MEDIUM",
        "minTR": params.get("minTR", encoding="utf8") or "1.0",
        "globalDfMod": params.get("globalDfMod", encoding="utf8") or "1.0"
    }
    return render_template("dashboard.html",
                           config=config,
                           accel_options=ACCEL_OPTIONS,
                           dist_options=DIST_OPTIONS,
                           minTR_options=MIN_TR_OPTIONS,
                           globalDfMod_options=GLOBAL_DF_OPTIONS)

# -----------------------
@app.route("/status")
def status():
    vehicle_status = get_vehicle_status()
    tmap_data = fetch_tmap_traffic(vehicle_status["lat"], vehicle_status["lon"])
    mode = "알수없음"
    desc = ""
    congestion_ratio = 0
    road_type = "city"
    if "trafficInfo" in tmap_data and tmap_data["trafficInfo"]:
        road = tmap_data["trafficInfo"][0]
        time_val = road.get("time",0)
        distance_val = road.get("distance",1)
        current_speed = vehicle_status.get("speed",0)
        limit_speed = road.get("speedLimit",50)
        congestion_ratio = max(0, min(1 - current_speed/limit_speed,1))
        road_type = road.get("roadType","city")
        desc = f"{road_type} 혼잡률: {congestion_ratio*100:.0f}% 예상 시간: {time_val}s"
        mode = "자동 계산됨"
    return jsonify({
        "mode": mode,
        "description": desc,
        "vehicle_status": vehicle_status,
        "driver_style": {"brake_bias":1.0, "accel_bias":1.0},
        "congestion_ratio": congestion_ratio,
        "road_type": road_type
    })

@app.route("/tmap_sample")
def tmap_sample():
    vehicle_status = get_vehicle_status()
    tmap_data = fetch_tmap_traffic(vehicle_status["lat"], vehicle_status["lon"])
    return jsonify(tmap_data)

@app.route("/update", methods=["POST"])
def update():
    data = request.json
    if "accelProfile" in data: params.put("AccelControl", data["accelProfile"])
    if "distanceProfile" in data: params.put("DynamicTRGap", data["distanceProfile"])
    if "minTR" in data: params.put("minTR", data["minTR"])
    if "globalDfMod" in data: params.put("globalDfMod", data["globalDfMod"])
    msg = messaging.new_message('controlsState')
    cs = msg.controlsState
    cs.accelProfile = params.get("AccelControl", encoding="utf8") or "NORMAL"
    cs.dynamicTRMode = params.get("DynamicTRGap", encoding="utf8") or "MEDIUM"
    cs.minTR = float(params.get("minTR", encoding="utf8") or 1.0)
    cs.globalDfMod = float(params.get("globalDfMod", encoding="utf8") or 1.0)
    cs.startMonoTime = int(sec_since_boot()*1e9)
    with threading.Lock():
        pm.send('controlsState', msg)
    return jsonify({"status":"ok"})

# -----------------------
def main():
    app.run(host="0.0.0.0", port=8080, debug=True, threaded=True)

if __name__=="__main__":
    main()
?