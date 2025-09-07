import json
from flask import Flask, jsonify, request, render_template
from common.params import Params
import os

app = Flask(__name__)
params = Params()

PARAM_FILE = "/data/params.json"  # 원하는 경로로 설정

# JSON 파일에서 읽어오기
def load_params():
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE, "r") as f:
                data = json.load(f)
            return data
        except:
            pass
    # 파일이 없거나 읽기 실패 시 기본값 반환
    return {
        "AccelControl": "AUTO",
        "DynamicTRGap": "AUTO",
        "minTR": "1.0",
        "globalDfMod": "1.0"
    }

# JSON 파일에 저장
def save_params(data):
    try:
        print(f"json data: ======== ", data)
        with open(PARAM_FILE, "w") as f:
            json.dump(data, f)
    except Exception as e:
        print("Error saving params:", e)

@app.route("/")
def index():
    # index.html이 Flask 파일과 같은 폴더에 있어야 함
    return render_template("index.html")  # templates/index.html


# ---------------- 현재 파라미터 반환 ----------------
@app.route("/get_params", methods=["GET"])
def get_params():
    return jsonify(load_params())

# ---------------- 개별 파라미터 업데이트 ----------------
@app.route("/update_params", methods=["POST"])
def update_params():
    data = load_params()
    new_data = request.json

    for key in ["AccelControl", "DynamicTRGap", "minTR", "globalDfMod"]:
        if key in new_data:
            val = new_data[key]
            try:
                if key == "AccelControl":
                    data["AccelControl"] = str(val)
                    params.put("AccelControl", str(val))

                elif key == "DynamicTRGap":
                    data["DynamicTRGap"] = str(val)
                    params.put("DynamicTRGap", str(val))

                elif key == "minTR":
                    minTR = float(val)
                    data["minTR"] = f"{minTR:.2f}"
                    params.put("minTR", str(data["minTR"]))  # ← str 변환 보장

                elif key == "globalDfMod":
                    gdf = float(val)
                    data["globalDfMod"] = f"{gdf:.2f}"
                    params.put("globalDfMod", str(data["globalDfMod"]))  # ← str 변환 보장

            except Exception as e:
                print(f"Error updating {key}: {e}")

    save_params(data)
    return jsonify({"status": "ok"})

# ---------------- 전체 JSON 업데이트 ----------------
@app.route("/update_json", methods=["POST"])
def update_json():
    new_data = request.json
    if not new_data:
        return jsonify({"error": "No JSON received"}), 400

    data = load_params()

    # 매핑 테이블: JSON key → Params key
    param_key_map = {
        "accelProfile": "AccelControl",
        "distanceProfile": "DynamicTRGap",
        "minTR": "minTR",
        "globalDfMod": "globalDfMod",
    }

    for key, value in new_data.items():
        try:
            str_key = str(key)
            str_val = str(value)
            #print(f"str_key : {str_key}")
            #print(f"str_val : {str_val}")

            # currentProfile은 params.put 안 함 (파일에는 저장)
            if str_key == "currentProfile":
                data[str_key] = str_val
                continue

            elif str_key == "distanceProfile":
                data["DynamicTRGap"] = str_val

            elif str_key == "accelProfile":
                data["AccelControl"] = str_val

            else:    # JSON 저장
                data[str_key] = str_val

            # params 저장 (매핑된 키만)
            if str_key in param_key_map:
                params.put(param_key_map[str_key], str_val)

        except Exception as e:
            print(f"Error updating {key} in params: {e}")

    save_params(data)
    return jsonify({"status": "ok"})



def main():
    app.run(host="0.0.0.0", port=8080)

if __name__ == "__main__":
    main()