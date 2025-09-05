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
pm = messaging.PubMaster(['controlsState'])
sm = messaging.SubMaster(['roadLimitSpeed'])
rs = messaging.SubMaster(['radarState'])
cars = messaging.SubMaster(['carState'])

# ---------------- controlsState 송신 ----------------
def publish_controlsState():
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

# ---------------- 설정 업데이트 ----------------
@app.route("/update", methods=["POST"])
def update():
    data = request.json

    # accelProfile 업데이트
    if "accelProfile" in data and data["accelProfile"] in ACCEL_OPTIONS:
        params.put("AccelControl", data["accelProfile"])

    # distanceProfile 업데이트
    if "distanceProfile" in data and data["distanceProfile"] in DIST_OPTIONS:
        params.put("DynamicTRGap", data["distanceProfile"])

    # minTR 업데이트
    if "minTR" in data and data["minTR"] in MIN_TR_OPTIONS:
        params.put("minTR", data["minTR"])

    # globalDfMod 업데이트
    if "globalDfMod" in data and data["globalDfMod"] in GLOBAL_DF_OPTIONS:
        params.put("globalDfMod", data["globalDfMod"])

    # 더 이상 Flask에서 직접 publish하지 않음
    # controlsd가 주기적으로 Params를 읽어서 controlsState를 publish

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
@app.route("/road_status")
def road_status():
    sm.update(0)
    if sm.updated['roadLimitSpeed']:
        data = sm['roadLimitSpeed']
        return jsonify({
            "active": data.active,
            #"road_limit_speed": data.roadLimitSpeed,
            "isHighway": data.isHighway,
            #"camType": data.camType,
            #"camLimitSpeedLeftDist": data.camLimitSpeedLeftDist,
            #"camLimitSpeed": data.camLimitSpeed,
            #"sectionLimitSpeed": data.sectionLimitSpeed,
            #"sectionLeftDist": data.sectionLeftDist,
            #"camSpeedFactor": data.camSpeedFactor
        })
    else:
        return jsonify({"error": "No road limit data"}), 503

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
