from flask import Flask, render_template, request, jsonify
from common.params import Params

app = Flask(__name__)
params = Params()

# ---------------- 기본 옵션 ----------------
ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT", "TRAFFIC", "AUTO"]
DIST_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]
MIN_TR_MIN, MIN_TR_MAX = 0.6, 2.7
GLOBAL_DF_MIN, GLOBAL_DF_MAX = 1.0, 2.5

MIN_TR_OPTIONS = [str(round(0.6 + i*0.1, 1)) for i in range(22)]  # 0.6~2.7
GLOBAL_DF_OPTIONS = [str(round(1.0 + i*0.1, 1)) for i in range(16)]  # 1.0~2.5

@app.route("/")
def index():
    return render_template("index.html",
        accel_options=ACCEL_OPTIONS,
        dist_options=DIST_OPTIONS,
        min_tr_options=MIN_TR_OPTIONS,
        global_df_options=GLOBAL_DF_OPTIONS
    )

@app.route("/get_params")
def get_params():
    try:
        data = {
            "AccelControl": (params.get("AccelControl") or b"NORMAL").decode(),   # bytes -> str
            "DynamicTRGap": (params.get("DynamicTRGap") or b"MEDIUM").decode(),
            "minTR": (params.get("minTR") or b"1.0").decode(),
            "globalDfMod": (params.get("globalDfMod") or b"1.0").decode()
        }
        return jsonify(data)
    except Exception as e:
        print("Error in /get_params:", e)
        return jsonify({"error": str(e)}), 500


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
            print("minTR :", f"{minTR:.2f}")
            params.put("minTR", f"{minTR:.2f}")  # 문자열로 저장
            print("minTR updated:", f"{minTR:.2f}")
        except (ValueError, TypeError):
            pass

    if "globalDfMod" in data:
        try:
            gdf = float(data["globalDfMod"])
            gdf = max(GLOBAL_DF_MIN, min(GLOBAL_DF_MAX, gdf))
            params.put("globalDfMod", f"{gdf:.2f}")  # 문자열로 저장
            print("globalDfMod updated:", f"{gdf:.2f}")
        except (ValueError, TypeError):
            pass

    return jsonify({"status": "ok"})

    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
