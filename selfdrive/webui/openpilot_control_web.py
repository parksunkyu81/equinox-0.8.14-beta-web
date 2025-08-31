#!/usr/bin/env python3
import os
from flask import Flask, render_template, request, jsonify
from common.params import Params

app = Flask(__name__)
params = Params()

# 옵션 정의
accel_options = ["ECO", "NORMAL", "SPORT", "TRAFFIC"]
dist_options = ["LONG", "MEDIUM", "SHORT", "AUTO"]
minTR_options = [str(round(x * 0.1, 1)) for x in range(6, 28)]  # 0.6 ~ 2.7
globalDfMod_options = [str(round(x * 0.1, 1)) for x in range(10, 26)]  # 1.0 ~ 2.5

@app.route("/")
def index():
    config = {
        "accelProfile": params.get("AccelControl", encoding="utf8") or "NORMAL",
        "distanceProfile": params.get("DynamicTRGap", encoding="utf8") or "AUTO",
        "minTR": params.get("minTR", encoding="utf8") or "1.2",
        "globalDfMod": params.get("globalDfMod", encoding="utf8") or "1.0",
    }
    return render_template("index.html",
                           accel_options=accel_options,
                           dist_options=dist_options,
                           minTR_options=minTR_options,
                           globalDfMod_options=globalDfMod_options,
                           config=config)

@app.route("/update", methods=["POST"])
def update():
    data = request.json
    if "accelProfile" in data:
        params.put("AccelControl", data["accelProfile"])
    if "distanceProfile" in data:
        params.put("DynamicTRGap", data["distanceProfile"])
    if "minTR" in data:
        params.put("minTR", data["minTR"])
    if "globalDfMod" in data:
        params.put("globalDfMod", data["globalDfMod"])
    return jsonify({"status": "ok"})

def main():
    app.run(host="0.0.0.0", port=8080, debug=False)

if __name__ == "__main__":
    main()