import json
import threading
import time
from flask import Flask, jsonify, request, render_template
from common.params import Params
import os
import cereal.messaging as messaging

app = Flask(__name__)
params = Params()
PARAM_FILE = "/data/params.json"

# 1️⃣ SubMaster 생성
sm = messaging.SubMaster(['dynamicFollowData'])

# 2️⃣ 최신 mpcTR 값 캐시용 변수
latest_tr = 0.0

# 3️⃣ 백그라운드 스레드에서 주기적으로 SubMaster 갱신
def update_tr_loop():
    global latest_tr
    while True:
        sm.update(100)  # 100ms 대기, 블로킹 최소화
        if sm.alive['dynamicFollowData']:
            try:
                latest_tr = float(sm['dynamicFollowData'].mpcTR)
                print("mpcTR ================= : ",latest_tr)
            except Exception:
                latest_tr = 0.0
        time.sleep(0.05)  # 50ms 주기

# 4️⃣ 백그라운드 스레드 실행
threading.Thread(target=update_tr_loop, daemon=True).start()

# ------------------ 파일 I/O 안전 처리 ------------------
save_lock = threading.Lock()

def load_params():
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"AccelControl": "AUTO", "DynamicTRGap": "AUTO", "minTR": "1.0", "globalDfMod": "1.0"}

def save_params(data):
    with save_lock:
        try:
            with open(PARAM_FILE, "w") as f:
                json.dump(data, f)
        except Exception as e:
            print("Error saving params:", e)

# ------------------ Flask 엔드포인트 ------------------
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
    param_key_map = {
        "accelProfile":"AccelControl",
        "distanceProfile":"DynamicTRGap",
        "minTR":"minTR",
        "globalDfMod":"globalDfMod"
    }
    for key, value in new_data.items():
        try:
            if key in param_key_map:
                data[param_key_map[key]] = str(value)
                params.put(param_key_map[key], str(value))
            else:
                data[key] = str(value)
        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

# 5️⃣ Flask 라우트에서 캐시된 값만 반환
@app.route("/get_tr", methods=["GET"])
def get_tr():
    return jsonify({"mpcTR": latest_tr})

# ------------------ 서버 실행 ------------------
def main():
    app.run(host="0.0.0.0", port=8080, threaded=True)

if __name__ == "__main__":
    main()
