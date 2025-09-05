# app.py
from flask import Flask, render_template, request, jsonify, send_from_directory
from common.params import Params
import cereal.messaging as messaging
from common.realtime import sec_since_boot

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
    #print("Published controlsState:", cs)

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

# 기존 ACCEL_OPTIONS, DIST_OPTIONS는 그대로 사용
ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT"]
DIST_OPTIONS = ["SHORT", "MEDIUM", "LONG"]
MIN_TR_MIN, MIN_TR_MAX = 0.6, 2.7
GLOBAL_DF_MIN, GLOBAL_DF_MAX = 1.0, 2.5

@app.route("/update", methods=["POST"])
def update():
    data = request.json

    # accelProfile
    if "accelProfile" in data and data["accelProfile"] in ACCEL_OPTIONS:
        params.put("AccelControl", data["accelProfile"])

    # distanceProfile
    if "distanceProfile" in data and data["distanceProfile"] in DIST_OPTIONS:
        params.put("DynamicTRGap", data["distanceProfile"])

    # minTR (자동 모드 float 허용)
    if "minTR" in data:
        try:
            minTR = float(data["minTR"])  # float로 변환
            minTR = max(MIN_TR_MIN, min(MIN_TR_MAX, minTR))
            params.put("minTR", f"{minTR:.2f}")
            print("minTR updated:", f"{minTR:.2f}")
        except (ValueError, TypeError):
            print("minTR update failed:", data.get("minTR"))

    # globalDfMod (자동 모드 float 허용)
    if "globalDfMod" in data:
        try:
            gdf = float(data["globalDfMod"])
            gdf = max(GLOBAL_DF_MIN, min(GLOBAL_DF_MAX, gdf))
            params.put("globalDfMod", f"{gdf:.2f}")
            print("globalDfMod updated:", f"{gdf:.2f}")
        except (ValueError, TypeError):
            print("globalDfMod update failed:", data.get("globalDfMod"))

    return jsonify({"status": "ok"})


@app.route("/lead_status")
def lead_status():
    rs.update(0)
    if rs['radarState'].leadOne.status:
        speed = rs['radarState'].leadOne.vLeadK  # 상대속도
        tr = rs['radarState'].leadOne.dRel / max(rs['radarState'].leadOne.vLead, 1e-3)
        return jsonify({"speed": speed, "tr": tr})
    else:
        return jsonify({"speed": 0, "tr": 999})


# ---------------- 도로 상태 ----------------
last_road_status = {"active": False, "isHighway": False}

@app.route("/road_status")
def road_status():
    global last_road_status
    sm.update(100)  # 100ms 기다려서 데이터 들어올 확률 높임
    if sm.updated['roadLimitSpeed']:
        data = sm['roadLimitSpeed']
        last_road_status = {
            "active": data.active,
            "isHighway": data.isHighway
        }
        return jsonify(last_road_status)
    else:
        # 이전 값이라도 반환 → 503 방지
        print('road_status =========== : 503')
        return jsonify(last_road_status)

# ---------------- 차량 상태 ----------------
@app.route("/vehicle_status")
def vehicle_status():
    try:
        cars.update(0)  # 최신 데이터 갱신
        if 'carState' in cars.updated and cars.updated['carState']:
            data = cars['carState']
            print('carState =========== : ', float(data.vEgo))
            speed_kph = round(float(data.vEgo) * 3.6, 2)  # km/h 변환, 소수점 2자리
            print('speed_kph =========== : ', speed_kph)
            return jsonify({
                "speed": speed_kph
            })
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
