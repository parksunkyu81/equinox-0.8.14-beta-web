from flask import Flask, request, jsonify, render_template
from common.params import Params
import threading
import time
from common.realtime import sec_since_boot
import cereal.messaging as messaging

app = Flask(__name__)
params = Params()

# ==========================
# 웹서버: 값 변경
# ==========================
@app.route("/update", methods=["POST"])
def update_params():
    data = request.get_json()
    if "accelProfile" in data:
        params.put("AccelControl", data["accelProfile"])
    if "distanceProfile" in data:
        params.put("DynamicTRGap", data["distanceProfile"])
    if "minTR" in data:
        params.put("minTR", str(data["minTR"]))
    if "globalDfMod" in data:
        params.put("globalDfMod", str(data["globalDfMod"]))
    return jsonify({"status": "ok"}), 200

# ==========================
# 웹서버: 옵션 렌더
# ==========================
@app.route("/")
def index():
    accel_options = ["eco", "normal", "sport"]
    dist_options = ["short", "medium", "long"]
    minTR_options = ["0.9", "1.0", "1.1", "1.2"]
    globalDfMod_options = ["0.8", "1.0", "1.2"]

    config = {
        "accelProfile": params.get("AccelControl", encoding="utf8"),
        "distanceProfile": params.get("DynamicTRGap", encoding="utf8"),
        "minTR": params.get("minTR", encoding="utf8"),
        "globalDfMod": params.get("globalDfMod", encoding="utf8")
    }

    return render_template("control_web.html",
                           accel_options=accel_options,
                           dist_options=dist_options,
                           minTR_options=minTR_options,
                           globalDfMod_options=globalDfMod_options,
                           config=config)

# ==========================
# 차량 제어 루프
# ==========================
class ControlLoop:
    def __init__(self, sm, pm):
        self.sm = sm
        self.pm = pm
        self.accelProfile = params.get("AccelControl", encoding="utf8")
        self.distanceProfile = params.get("DynamicTRGap", encoding="utf8")
        self.minTR = float(params.get("minTR", encoding="utf8"))
        self.globalDfMod = float(params.get("globalDfMod", encoding="utf8"))

    def update_live_params(self):
        self.accelProfile = params.get("AccelControl", encoding="utf8")
        self.distanceProfile = params.get("DynamicTRGap", encoding="utf8")
        self.minTR = float(params.get("minTR", encoding="utf8"))
        self.globalDfMod = float(params.get("globalDfMod", encoding="utf8"))

    def step(self):
        start_time = sec_since_boot()
        self.update_live_params()  # 웹 변경값 즉시 적용

        controlsState = {
            "accelProfile": self.accelProfile,
            "DynamicTRGap": self.distanceProfile,
            "minTR": self.minTR,
            "globalDfMod": self.globalDfMod
        }
        self.publish_controlsState(controlsState, start_time)

    def publish_controlsState(self, controlsState, start_time):
        msg = messaging.new_message('controlsState')
        cs = msg.controlsState
        cs.accelProfile = controlsState["accelProfile"]
        cs.dynamicTRMode = controlsState["DynamicTRGap"]
        cs.minTR = controlsState["minTR"]
        cs.globalDfMod = controlsState["globalDfMod"]
        cs.startMonoTime = int(start_time * 1e9)
        self.pm.send('controlsState', msg)

# ==========================
# 실행
# ==========================
if __name__ == "__main__":
    sm = messaging.SubMaster(['deviceState'])
    pm = messaging.PubMaster(['controlsState'])
    loop = ControlLoop(sm, pm)

    def run_loop():
        while True:
            loop.step()
            time.sleep(0.05)  # 20Hz

    threading.Thread(target=run_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=8080)
