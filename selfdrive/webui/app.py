from flask import Flask, render_template, request, jsonify, send_from_directory
from common.params import Params
import cereal.messaging as messaging
from common.realtime import sec_since_boot
import requests
import os

app = Flask(__name__, static_folder='static', template_folder='templates')

# -----------------------
# Tmap API
TMAP_APP_KEY = os.getenv("TMAP_APP_KEY", "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM")

def fetch_tmap_traffic(lat, lon):
    url = "https://apis.openapi.sk.com/tmap/traffic?version=1&resCoordType=WGS84GEO"
    params = {"centerLat": lat, "centerLon": lon, "radius": 500, "appKey": TMAP_APP_KEY}
    try:
        resp = requests.get(url, params=params, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}

def determine_auto_mode(tmap_data, vehicle_status):
    if "error" in tmap_data or "trafficInfo" not in tmap_data:
        return 1, "데이터 오류: 기본 모드 1"

    traffic_list = tmap_data.get("trafficInfo", [])
    if not traffic_list:
        return 1, "도로 정보 없음: 기본 모드 1"

    road = traffic_list[0]
    road_type = road.get("roadType", "city")
    limit_speed = road.get("speedLimit", 50)
    current_speed = vehicle_status.get("speed", 50)
    congestion_ratio = 1 - (current_speed / limit_speed)
    congestion_ratio = max(0, min(congestion_ratio, 1))
    threshold = 0.5

    if road_type == "highway":
        mode = 3 if congestion_ratio > threshold else 4
        desc = "고속도로 혼잡" if congestion_ratio > threshold else "고속도로 원활"
    elif road_type == "national":
        mode = 5 if congestion_ratio > threshold else 6
        desc = "국도 혼잡" if congestion_ratio > threshold else "국도 원활"
    else:
        mode = 1 if congestion_ratio > threshold else 2
        desc = "도심 공격적" if congestion_ratio > threshold else "도심 보수적"

    return mode, desc

MODES = {
    1: "도심 공격적",
    2: "도심 보수적",
    3: "고속도로 혼잡",
    4: "고속도로 원활",
    5: "국도 혼잡",
    6: "국도 원활"
}

# -----------------------
# 차량 상태 예시
vehicle_status = {"speed": 60, "location": {"lat": 37.49794, "lon": 127.02758}}

# -----------------------
# 옵션 정의
ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT", "TRAFFIC", "AUTO"]
DIST_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]
MIN_TR_OPTIONS = [str(round(0.6 + i*0.1,1)) for i in range(22)]
GLOBAL_DF_OPTIONS = [str(round(1.0 + i*0.1,1)) for i in range(16)]

params = Params()
pm = messaging.PubMaster(['controlsState'])

def publish_controlsState():
    msg = messaging.new_message('controlsState')
    cs = msg.controlsState
    cs.accelProfile = params.get("AccelControl", encoding="utf8") or "NORMAL"
    cs.dynamicTRMode = params.get("DynamicTRGap", encoding="utf8") or "MEDIUM"
    cs.minTR = float(params.get("minTR", encoding="utf8") or 1.0)
    cs.globalDfMod = float(params.get("globalDfMod", encoding="utf8") or 1.0)
    cs.startMonoTime = int(sec_since_boot() * 1e9)
    pm.send('controlsState', msg)
    print("Published controlsState:", cs)

# -----------------------
@app.route("/")
def index():
    config = {
        "accelProfile": params.get("AccelControl", encoding="utf8") or "NORMAL",
        "distanceProfile": params.get("DynamicTRGap", encoding="utf8") or "MEDIUM",
        "minTR": params.get("minTR", encoding="utf8") or "1.0",
        "globalDfMod": params.get("globalDfMod", encoding="utf8") or "1.0"
    }
    return render_template("index.html",
                           config=config,
                           accel_options=ACCEL_OPTIONS,
                           dist_options=DIST_OPTIONS,
                           minTR_options=MIN_TR_OPTIONS,
                           globalDfMod_options=GLOBAL_DF_OPTIONS)

@app.route("/update", methods=["POST"])
def update():
    data = request.json
    if "accelProfile" in data and data["accelProfile"] in ACCEL_OPTIONS:
        params.put("AccelControl", data["accelProfile"])
    if "distanceProfile" in data and data["distanceProfile"] in DIST_OPTIONS:
        params.put("DynamicTRGap", data["distanceProfile"])
    if "minTR" in data and data["minTR"] in MIN_TR_OPTIONS:
        params.put("minTR", data["minTR"])
    if "globalDfMod" in data and data["globalDfMod"] in GLOBAL_DF_OPTIONS:
        params.put("globalDfMod", data["globalDfMod"])
    publish_controlsState()
    return jsonify({"status":"ok"})

@app.route("/status")
def status():
    tmap_data = fetch_tmap_traffic(vehicle_status["location"]["lat"], vehicle_status["location"]["lon"])
    mode, desc = determine_auto_mode(tmap_data, vehicle_status)
    return jsonify({"mode": MODES.get(mode,"알수없음"), "description": desc})

@app.route("/tmap_sample")
def tmap_sample():
    lat, lon = vehicle_status["location"]["lat"], vehicle_status["location"]["lon"]
    tmap_data = fetch_tmap_traffic(lat, lon)
    return jsonify(tmap_data)

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

def main():
    app.run(host="0.0.0.0", port=8080, debug=False, threaded=True)

if __name__ == "__main__":
    main()
