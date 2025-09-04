from flask import Flask, render_template, request, jsonify, send_from_directory
from common.params import Params
import cereal.messaging as messaging
from common.realtime import sec_since_boot

app = Flask(__name__, static_folder='static', template_folder='templates')

ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT", "TRAFFIC", "AUTO"]
DIST_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]
MIN_TR_OPTIONS = [str(round(0.6 + i*0.1, 1)) for i in range(22)]
GLOBAL_DF_OPTIONS = [str(round(1.0 + i*0.1, 1)) for i in range(16)]

params = Params()
pm = messaging.PubMaster(['controlsState'])

# 클라이언트 GPS 데이터 저장용
client_gps = {}

# ---------------- 차량 속도 가져오기 ----------------
def get_vehicle_speed():
    sm = messaging.SubMaster(['carState'])
    sm.update(0)
    if sm.updated['carState']:
        vEgo = sm['carState'].vEgo
        return round(vEgo * 3.6, 1)
    return None

# ---------------- GPS 수신 ----------------
@app.route("/gps_client", methods=["POST"])
def gps_client():
    global client_gps
    data = request.json

    vehicle_speed = get_vehicle_speed()

    speed_m_s = data.get("speed")
    speed_kmh = float(speed_m_s) * 3.6 if speed_m_s is not None else None

    client_gps = {
        "latitude": data.get("latitude"),
        "longitude": data.get("longitude"),
        "speed": speed_kmh,
        "accuracy": data.get("accuracy"),
        "vehicle_speed": vehicle_speed
    }
    print("📍 클라이언트 GPS 업데이트:", client_gps)
    return jsonify({"status": "ok"})

@app.route("/gps")
def gps():
    if not client_gps:
        return jsonify({"error": "No GPS data"}), 503
    return jsonify(client_gps)

# ---------------- controlsState 발행 ----------------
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

# ---------------- Flask 라우트 ----------------
@app.route("/")
def index():
    config = {
        "accelProfile": Params().get("AccelControl", encoding="utf8") or "NORMAL",
        "distanceProfile": Params().get("DynamicTRGap", encoding="utf8") or "MEDIUM",
        "minTR": Params().get("minTR", encoding="utf8") or "1.0",
        "globalDfMod": Params().get("globalDfMod", encoding="utf8") or "1.0"
    }
    return render_template(
        "index.html",
        config=config,
        accel_options=ACCEL_OPTIONS,
        dist_options=DIST_OPTIONS,
        minTR_options=MIN_TR_OPTIONS,
        globalDfMod_options=GLOBAL_DF_OPTIONS
    )

@app.route("/update", methods=["POST"])
def update():
    data = request.json
    if "accelProfile" in data and data["accelProfile"] in ACCEL_OPTIONS:
        Params().put("AccelControl", data["accelProfile"])
    if "distanceProfile" in data and data["distanceProfile"] in DIST_OPTIONS:
        Params().put("DynamicTRGap", data["distanceProfile"])
    if "minTR" in data and data["minTR"] in MIN_TR_OPTIONS:
        Params().put("minTR", data["minTR"])
    if "globalDfMod" in data and data["globalDfMod"] in GLOBAL_DF_OPTIONS:
        Params().put("globalDfMod", data["globalDfMod"])

    publish_controlsState()
    return jsonify({"status": "ok"})

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

# ---------------- 엔트리포인트 ----------------
def main():
    # ✅ Android/PC HTTP 테스트 가능
    app.run(host="0.0.0.0", port=8080, debug=False, threaded=True)

if __name__ == "__main__":
    main()
