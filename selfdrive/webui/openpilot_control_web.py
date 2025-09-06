from flask import Flask, request, jsonify, render_template
from common.params import Params

app = Flask(__name__)
params = Params()

# ---------------- 기본 옵션 ----------------
ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT", "TRAFFIC", "AUTO"]
DIST_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]
MIN_TR_OPTIONS = [str(round(0.6 + i*0.1, 1)) for i in range(22)]  # 0.6~2.7
GLOBAL_DF_OPTIONS = [str(round(1.0 + i*0.1, 1)) for i in range(16)]  # 1.0~2.5

# ---------------- 홈 페이지 ----------------
@app.route("/")
def index():
    return render_template("index.html",
                           dist_options=DIST_OPTIONS,
                           accel_options=ACCEL_OPTIONS,
                           min_tr_options=MIN_TR_OPTIONS,
                           global_df_options=GLOBAL_DF_OPTIONS)

# ---------------- 현재 파라미터 반환 ----------------
@app.route("/get_params", methods=["GET"])
def get_params():
    def decode(v):
        return v.decode() if isinstance(v, bytes) else v

    return jsonify({
        "AccelControl": decode(params.get("AccelControl") or "AUTO"),
        "DynamicTRGap": decode(params.get("DynamicTRGap") or "AUTO"),
        "minTR": decode(params.get("minTR") or "1.0"),
        "globalDfMod": decode(params.get("globalDfMod") or "1.0")
    })

# ---------------- 개별 파라미터 업데이트 ----------------
@app.route("/update_params", methods=["POST"])
def update_params():
    data = request.json

    if "accelProfile" in data and data["accelProfile"] in ACCEL_OPTIONS:
        params.put("AccelControl", data["accelProfile"])

    if "distanceProfile" in data and data["distanceProfile"] in DIST_OPTIONS:
        params.put("DynamicTRGap", data["distanceProfile"])

    if "minTR" in data:
        try:
            minTR = float(data["minTR"])
            minTR = max(0.6, min(2.7, minTR))
            params.put("minTR", f"{minTR:.2f}")
        except:
            pass

    if "globalDfMod" in data:
        try:
            gdf = float(data["globalDfMod"])
            gdf = max(1.0, min(2.5, gdf))
            params.put("globalDfMod", f"{gdf:.2f}")
        except:
            pass

    return jsonify({"status": "ok"})

# ---------------- 전체 JSON 업데이트 ----------------
@app.route("/update_json", methods=["POST"])
def update_json():
    data = request.json
    for key, value in data.items():
        try:
            if isinstance(value, (int, float)):
                params.put(key, str(value))
            else:
                params.put(key, value)
        except:
            pass
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
