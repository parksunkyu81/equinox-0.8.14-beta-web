import json
from flask import Flask, jsonify, request, render_template
from common.params import Params
import os
import cereal.messaging as messaging

app = Flask(__name__)
params = Params()

PARAM_FILE = "/data/params.json"

# 메시지 수신 객체 생성
sm = messaging.SubMaster(['dynamicFollowData'])

def load_params():
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE, "r") as f:
                data = json.load(f)
            return data
        except:
            pass
    return {"AccelControl": "AUTO", "DynamicTRGap": "AUTO", "minTR": "1.0", "globalDfMod": "1.0"}

def save_params(data):
    try:
        with open(PARAM_FILE, "w") as f:
            json.dump(data, f)
    except Exception as e:
        print("Error saving params:", e)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/get_params", methods=["GET"])
def get_params():
    return jsonify(load_params())

@app.route("/update_params", methods=["POST"])
def update_params():
    data = load_params()
    new_data = request.json
    for key in ["AccelControl", "DynamicTRGap", "minTR", "globalDfMod"]:
        if key in new_data:
            val = new_data[key]
            try:
                if key in ["minTR", "globalDfMod"]:
                    val = float(val)
                    data[key] = f"{val:.2f}"
                    params.put(key, str(val))
                else:
                    data[key] = str(val)
                    params.put(key, str(val))
            except Exception as e:
                print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

@app.route("/update_json", methods=["POST"])
def update_json():
    new_data = request.json
    if not new_data:
        return jsonify({"error":"No JSON received"}), 400
    data = load_params()
    param_key_map = {"accelProfile":"AccelControl", "distanceProfile":"DynamicTRGap", "minTR":"minTR", "globalDfMod":"globalDfMod"}
    for key, value in new_data.items():
        if key in param_key_map:
            data[param_key_map[key]] = str(value)
            params.put(param_key_map[key], str(value))
        else:
            data[key] = str(value)
    save_params(data)
    return jsonify({"status":"ok"})

# ---------------- 비동기 TR 값 제공 ----------------
@app.route("/get_tr", methods=["GET"])
def get_tr():
    sm.update(0)  # 비동기 최신 값 읽기
    try:
        tr_value = float(sm['dynamicFollowData'].mpcTR)
    except Exception:
        tr_value = 0.0
    return jsonify({"mpcTR": tr_value})

def main():
    app.run(host="0.0.0.0", port=8080)

if __name__ == "__main__":
    main()
