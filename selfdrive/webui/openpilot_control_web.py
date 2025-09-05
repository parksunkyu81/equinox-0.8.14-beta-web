# app.py
from flask import Flask, render_template, request, jsonify, send_from_directory
from common.params import Params
import cereal.messaging as messaging
from common.realtime import sec_since_boot
import socket
import threading

app = Flask(__name__, static_folder='static', template_folder='templates')

# ---------------- 기본 옵션 ----------------
ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT", "TRAFFIC", "AUTO"]
DIST_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]
MIN_TR_OPTIONS = [str(round(0.6 + i*0.1, 1)) for i in range(22)]  # 0.6~2.7
GLOBAL_DF_OPTIONS = [str(round(1.0 + i*0.1, 1)) for i in range(16)]  # 1.0~2.5

params = Params()
sm = messaging.SubMaster(['roadLimitSpeed'])
rs = messaging.SubMaster(['radarState'])
cars = messaging.SubMaster(['carState'])

# ---------------- GPS UDP 수신 ----------------
GPS_IP = "172.30.1.11"
GPS_PORT = 11123
gps_data = {"LAT": 0.0, "LON": 0.0, "ALT": 0.0, "SPEED": 0.0, "HEAD": 0.0}

def udp_gps_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((GPS_IP, GPS_PORT))
    print(f"GPS UDP listener started on {GPS_IP}:{GPS_PORT}")
    while True:
        try:
            data, addr = sock.recvfrom(1024)
            # 예: CSV 문자열 "lat,lon,alt,speed,head"
            try:
                print('GPS : ============ ', parts)
                parts = data.decode().strip().split(",")
                gps_data["LAT"] = float(parts[0])
                gps_data["LON"] = float(parts[1])
                gps_data["ALT"] = float(parts[2])
                gps_data["SPEED"] = float(parts[3])
                gps_data["HEAD"] = float(parts[4])
            except Exception as e:
                print("GPS parse error:", e)
        except Exception as e:
            print("UDP receive error:", e)

# 스레드 시작
threading.Thread(target=udp_gps_listener, daemon=True).start()

# ---------------- controlsState 송신 ----------------
def publish_controlsState():
    pm = messaging.PubMaster(['controlsState'])
    msg = messaging.new_message('controlsState')
    cs = msg.controlsState
    cs.accelProfile = params.get("AccelControl", encoding="utf8") or "NORMAL"
    cs.dynamicTRMode = params.get("DynamicTRGap", encoding="utf8") or "MEDIUM"
    cs.minTR = float(params.get("minTR", encoding="utf8") or 1.0)
    cs.globalDfMod = float(params.get("globalDfMod", encoding="utf8") or 1.0)
    cs.startMonoTime = int(sec_since_boot() * 1e9)
    try:
        pm.send('controlsState', msg)
        print("Published controlsState:", cs)
    except messaging.messaging_pyx.MultiplePublishersError:
        print("PubMaster already publishing 'controlsState', skipping.")

# ---------------- 웹 페이지 ----------------
@app.route("/")
def index():
    config = {
        "accelProfile": params.get("AccelControl", encoding="utf8") or "NORMAL",
        "distanceProfile": params.get("DynamicTRGap", encoding="utf8") or "MEDIUM",
        "minTR": params.get("minTR", encoding="utf8") or "1.0",
        "globalDfMod": params.get("globalDfMod", encoding="utf8") or "1.0"
    }
    return render_template(
        "index.html",
        config=config,
        accel_options=ACCEL_OPTIONS,
        dist_options=DIST_OPTIONS,
        minTR_options=MIN_TR_OPTIONS,
        globalDfMod_options=GLOBAL_DF_OPTIONS
    )

# ---------------- /update ----------------
ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT"]
DIST_OPTIONS = ["SHORT", "MEDIUM", "LONG"]
MIN_TR_MIN, MIN_TR_MAX = 0.6, 2.7
GLOBAL_DF_MIN, GLOBAL_DF_MAX = 1.0, 2.5

@app.route("/update", methods=["POST"])
def update():
    data = request.json
    if "accelProfile" in data and data["accelProfile"] in ACCEL_OPTIONS:
        params.put("AccelControl", data["accelProfile"])
    if "distanceProfile" in data and data["distanceProfile"] in DIST_OPTIONS:
        params.put("DynamicTRGap", data["distanceProfile"])
    if "minTR" in data:
        try:
            minTR = float(data["minTR"])
            minTR = max(MIN_TR_MIN, min(MIN_TR_MAX, minTR))
            params.put("minTR", f"{minTR:.2f}")
            print("minTR updated:", f"{minTR:.2f}")
        except (ValueError, TypeError):
            print("minTR update failed:", data.get("minTR"))
    if "globalDfMod" in data:
        try:
            gdf = float(data["globalDfMod"])
            gdf = max(GLOBAL_DF_MIN, min(GLOBAL_DF_MAX, gdf))
            params.put("globalDfMod", f"{gdf:.2f}")
            print("globalDfMod updated:", f"{gdf:.2f}")
        except (ValueError, TypeError):
            print("globalDfMod update failed:", data.get("globalDfMod"))
    return jsonify({"status": "ok"})

# ---------------- /gps_status ----------------
@app.route("/gps_status")
def gps_status():
    try:
        return jsonify({
            "lat": gps_data["LAT"],
            "lon": gps_data["LON"],
            "alt": gps_data["ALT"],
            "speed": gps_data["SPEED"],
            "head": gps_data["HEAD"]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------- /lead_status ----------------
@app.route("/lead_status")
def lead_status():
    rs.update(0)
    if rs['radarState'].leadOne.status:
        speed = rs['radarState'].leadOne.vLeadK
        tr = rs['radarState'].leadOne.dRel / max(rs['radarState'].leadOne.vLead, 1e-3)
        return jsonify({"speed": speed, "tr": tr})
    else:
        return jsonify({"speed": 0, "tr": 999})

# ---------------- 도로 상태 ----------------
last_road_status = {"active": False, "isHighway": False}

@app.route("/road_status")
def road_status():
    global last_road_status
    sm.update(100)
    if sm.updated['roadLimitSpeed']:
        data = sm['roadLimitSpeed']
        last_road_status = {"active": data.active, "isHighway": data.isHighway}
        return jsonify(last_road_status)
    else:
        return jsonify(last_road_status)

# ---------------- 차량 상태 ----------------
@app.route("/vehicle_status")
def vehicle_status():
    try:
        cars.update(0)
        if 'carState' in cars.updated and cars.updated['carState']:
            data = cars['carState']
            speed_kph = round(float(data.vEgo) * 3.6, 2)
            return jsonify({"speed": speed_kph})
        else:
            return jsonify({"error": "No vehicle data available"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------- static 파일 서빙 ----------------
@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

# ---------------- 엔트리포인트 ----------------
def main():
    app.run(host="0.0.0.0", port=8080, debug=False, threaded=True)

if __name__ == "__main__":
    main()
