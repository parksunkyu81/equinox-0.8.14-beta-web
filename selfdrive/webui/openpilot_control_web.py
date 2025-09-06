from flask import Flask, request, jsonify, send_from_directory
from common.params import Params

app = Flask(__name__)
params = Params()

ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT", "TRAFFIC", "AUTO"]
DIST_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]
MIN_TR_OPTIONS = [str(round(0.6 + i*0.1,1)) for i in range(22)]
GLOBAL_DF_OPTIONS = [str(round(1.0 + i*0.1,1)) for i in range(16)]

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/get_params")
def get_params():
    return jsonify({
        "AccelControl": params.get("AccelControl") or "NORMAL",
        "DynamicTRGap": params.get("DynamicTRGap") or "MEDIUM",
        "minTR": params.get("minTR") or "1.0",
        "globalDfMod": params.get("globalDfMod") or "1.0"
    })

@app.route("/update", methods=["POST"])
def update():
    data = request.json
    if "accelProfile" in data and data["accelProfile"] in ACCEL_OPTIONS:
        params.put("AccelControl", data["accelProfile"])
    if "distanceProfile" in data and data["distanceProfile"] in DIST_OPTIONS:
        params.put("DynamicTRGap", data["distanceProfile"])
    if "minTR" in data:
        try:
            val = float(data["minTR"])
            val = max(0.6, min(2.7, val))
            params.put("minTR", f"{val:.2f}")
        except: pass
    if "globalDfMod" in data:
        try:
            val = float(data["globalDfMod"])
            val = max(1.0, min(2.5, val))
            params.put("globalDfMod", f"{val:.2f}")
        except: pass
    return jsonify({"status":"ok"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
