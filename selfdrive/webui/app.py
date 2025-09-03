from flask import Flask, render_template, request, jsonify
from common.params import Params
import cereal.messaging as messaging
from common.realtime import sec_since_boot
import requests
import os

import sys
sys.path.append("/data/openpilot/selfdrive")  # road_speed_limiter.py가 있는 폴더
from road_speed_limiter import RoadLimitSpeedServer

app = Flask(__name__, template_folder='templates', static_folder='static')

# -----------------------
# Tmap API
TMAP_APP_KEY = os.getenv("TMAP_APP_KEY", "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM")

def fetch_tmap_traffic(lat, lon, traffic_type="AUTO", radius=1, zoom_level=10):
    url = "https://apis.openapi.sk.com/tmap/traffic"
    headers = {"Accept": "application/json", "appKey": TMAP_APP_KEY}
    params = {
        "version": "1",
        "centerLat": lat,
        "centerLon": lon,
        "trafficType": traffic_type,
        "radius": radius,
        "zoomLevel": zoom_level
    }
    try:
        resp = requests.get(url, headers=headers, params=params, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}

# -----------------------
# 자동 모드 결정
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
# 차량 설정 옵션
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
# RoadLimitSpeedServer 초기화 (GPS 수집)
road_server = RoadLimitSpeedServer()

# -----------------------
# 실시간 GPS 데이터
def get_vehicle_status():
    gps_sm = road_server.gps_sm
    gps_sm.update(0)
    if gps_sm.updated['gpsLocationExternal']:
        loc = gps_sm['gpsLocationExternal']
        print({
            "lat": loc.latitude,
            "lon": loc.longitude,
            "speed": loc.speed
        })
        return {"lat": loc.latitude, "lon": loc.longitude, "speed": loc.speed}
    else:
        # GPS 데이터 없으면 None 반환
        print("GPS 데이터 없음")
        return None

# -----------------------
# Flask 라우트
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
    vehicle_status = get_vehicle_status()
    if vehicle_status is None:
        # GPS 데이터 없을 때 에러 반환
        return jsonify({"error": "GPS 데이터 없음"}), 503

    tmap_data = fetch_tmap_traffic(vehicle_status["lat"], vehicle_status["lon"])

    # Tmap 데이터에 오류가 있으면 별도 처리
    if "error" in tmap_data:
        tmap_error = tmap_data.get("error", "Tmap 데이터 오류")
        return jsonify({
            "mode": "알수없음",
            "description": f"Tmap 오류: {tmap_error}",
            "vehicle_status": vehicle_status
        }), 503

    mode, desc = determine_auto_mode(tmap_data, vehicle_status)
    return jsonify({
        "mode": MODES.get(mode, "알수없음"),
        "description": desc,
        "vehicle_status": vehicle_status
    })

@app.route("/tmap_sample")
def tmap_sample():
    vehicle_status = get_vehicle_status()
    if vehicle_status is None:
        return jsonify({"error": "GPS 데이터 없음"}), 503

    tmap_data = fetch_tmap_traffic(vehicle_status["lat"], vehicle_status["lon"])
    return jsonify(tmap_data)

# -----------------------
def main():
    app.run(host="0.0.0.0", port=8080, debug=True, threaded=True)

if __name__ == "__main__":
    main()
