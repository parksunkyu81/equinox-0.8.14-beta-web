from flask import Flask, render_template, request, jsonify
from common.params import Params
from common.realtime import sec_since_boot
import cereal.messaging as messaging
import threading
import time
import os

app = Flask(__name__)

ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT", "TRAFFIC"]
DIST_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]
MIN_TR_OPTIONS = [str(round(0.6 + i*0.1, 1)) for i in range(22)]  # 0.6~2.7
GLOBAL_DF_OPTIONS = [str(round(1.0 + i*0.1, 1)) for i in range(16)]  # 1.0~2.5

params = Params()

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
    return jsonify({"status": "ok"})

# ==========================
# 차량 제어 루프
# ==========================
class ControlLoop:
    def __init__(self, sm, pm):
        self.sm = sm
        self.pm = pm
        self.accelProfile = params.get("AccelControl", encoding="utf8")
        self.distanceProfile = params.get("DynamicTRGap", encoding="utf8")
        self.minTR = float(params.get("minTR", encoding="utf8") or 1.0)
        self.globalDfMod = float(params.get("globalDfMod", encoding="utf8") or 1.0)

    def update_live_params(self):
        self.accelProfile = params.get("AccelControl", encoding="utf8")
        self.distanceProfile = params.get("DynamicTRGap", encoding="utf8")
        self.minTR = float(params.get("minTR", encoding="utf8") or 1.0)
        self.globalDfMod = float(params.get("globalDfMod", encoding="utf8") or 1.0)

    def step(self):
        start_time = sec_since_boot()
        self.update_live_params()
        controlsState = {
            "accelProfile": self.accelProfile,
            "DynamicTRGap": self.distanceProfile,
            "minTR": self.minTR,
            "globalDfMod": self.globalDfMod
        }
        print("Publishing controlsState:", controlsState)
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

if __name__ == "__main__":
    sm = messaging.SubMaster(['deviceState'])
    pm = messaging.PubMaster(['controlsState'])
    loop = ControlLoop(sm, pm)


    # ControlLoop 20Hz 루프 스레드
    def run_loop():
        while True:
            loop.step()
            time.sleep(0.05)


    threading.Thread(target=run_loop, daemon=True).start()

    # Flask 서버 실행
    app.run(host="0.0.0.0", port=8080, debug=True)
