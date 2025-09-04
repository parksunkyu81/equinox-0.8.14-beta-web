from flask import Flask, render_template, request, jsonify, send_from_directory
from common.params import Params
import cereal.messaging as messaging
from common.realtime import sec_since_boot

from selfdrive.road_speed_limiter import road_speed_limiter_get_max_speed, road_speed_limiter_get_active, \
    get_road_speed_limiter

app = Flask(__name__, static_folder='static', template_folder='templates')

sm = messaging.SubMaster(['roadLimitSpeed'])

ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT", "TRAFFIC", "AUTO"]
DIST_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]
MIN_TR_OPTIONS = [str(round(0.6 + i*0.1, 1)) for i in range(22)]  # 0.6~2.7
GLOBAL_DF_OPTIONS = [str(round(1.0 + i*0.1, 1)) for i in range(16)]  # 1.0~2.5

params = Params()
pm = messaging.PubMaster(['controlsState'])  # controlsState 송신용 PubMaster

def publish_controlsState():
    """Params에 저장된 값으로 controlsState 메시지 생성 및 송신"""
    msg = messaging.new_message('controlsState')
    cs = msg.controlsState
    cs.accelProfile = params.get("AccelControl", encoding="utf8") or "NORMAL"
    cs.dynamicTRMode = params.get("DynamicTRGap", encoding="utf8") or "MEDIUM"
    cs.minTR = float(params.get("minTR", encoding="utf8") or 1.0)
    cs.globalDfMod = float(params.get("globalDfMod", encoding="utf8") or 1.0)
    cs.startMonoTime = int(sec_since_boot() * 1e9)
    pm.send('controlsState', msg)
    print("Published controlsState:", cs)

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
        # 웹에서 업데이트된 값을 바로 controlsState에 반영

    publish_controlsState()

    return jsonify({"status": "ok"})

@app.route("/road_status")
def road_status():
    sm.update(0)  # 최신 값 가져오기
    if sm.updated['roadLimitSpeed']:
        data = sm['roadLimitSpeed']
        return jsonify({
            "active": data.active,
            "road_limit_speed": data.roadLimitSpeed,
            "isHighway": data.isHighway,
            "camType": data.camType,
            "camLimitSpeedLeftDist": data.camLimitSpeedLeftDist,
            "camLimitSpeed": data.camLimitSpeed,
            "sectionLimitSpeed": data.sectionLimitSpeed,
            "sectionLeftDist": data.sectionLeftDist,
            "camSpeedFactor": data.camSpeedFactor
        })
    else:
        return jsonify({"error": "No road limit data"}), 503

# static 폴더에 있는 df_driver_style.json 서빙
@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

# 🚀 manager.py → process.py → launcher() 에서 실행할 엔트리포인트
def main():
    app.run(host="0.0.0.0", port=8080, debug=False, threaded=True)

if __name__ == "__main__":
    main()
