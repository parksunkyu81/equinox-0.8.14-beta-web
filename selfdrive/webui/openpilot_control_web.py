#!/usr/bin/env python3
import os
import json
from flask import Flask, request, jsonify, render_template_string
from common.params import Params

app = Flask(__name__)
params = Params()
SETTINGS_FILE = "/data/openpilot/selfdrive/accel_dynamic_settings.json"

# 옵션 정의
ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT"]
DISTANCE_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]

# JSON 파일에서 로드
def load_settings():
    if os.path.exists(SETTINGS_FILE):
        with open(SETTINGS_FILE, "r") as f:
            return json.load(f)
    return {"accel_profile": "NORMAL", "distance_profile": "MEDIUM"}

# JSON 파일 저장
def save_settings(data):
    with open(SETTINGS_FILE, "w") as f:
        json.dump(data, f, indent=2)

# API: 현재 설정 불러오기
@app.route("/api/get")
def api_get():
    accel = params.get("AccelControl", encoding="utf8") or load_settings()["accel_profile"]
    dist = params.get("DynamicTRGap", encoding="utf8") or load_settings()["distance_profile"]
    json_data = load_settings()
    return jsonify({
        "accel_profile": accel,
        "distance_profile": dist,
        "accel_options": ACCEL_OPTIONS,
        "distance_options": DISTANCE_OPTIONS,
        "saved_json": json_data
    })

# API: 설정 저장
@app.route("/api/set", methods=["POST"])
def api_set():
    data = request.json
    accel = data.get("accel_profile")
    dist = data.get("distance_profile")
    if accel not in ACCEL_OPTIONS or dist not in DISTANCE_OPTIONS:
        return jsonify({"error": "invalid values"}), 400

    # Params 동적 반영
    params.put("AccelControl", accel)
    params.put("DynamicTRGap", dist)

    # JSON 저장
    save_settings(data)
    return jsonify({"status": "ok", "saved_json": data})

# 간단 HTML UI
HTML = """
<!doctype html>
<html>
<head>
  <title>Openpilot Control Panel</title>
  <style>
    body { font-family: sans-serif; margin: 40px; }
    .card { border: 1px solid #ccc; border-radius: 10px; padding: 20px; margin-bottom: 20px; }
    h2 { margin-top: 0; }
    label { margin-right: 15px; }
    pre { background: #f0f0f0; padding: 10px; }
  </style>
</head>
<body>
  <h1>Openpilot Web Control</h1>
  <div class="card">
    <h2>Accel Control</h2>
    <div id="accel"></div>
  </div>
  <div class="card">
    <h2>Dynamic TR Gap</h2>
    <div id="distance"></div>
  </div>
  <button onclick="save()">Save</button>
  <h2>Saved JSON</h2>
  <pre id="status"></pre>
<script>
let accelOpts = [], distOpts = [], curAccel = "", curDist = "";
function load(){
  fetch('/api/get').then(r=>r.json()).then(d=>{
    accelOpts = d.accel_options;
    distOpts = d.distance_options;
    curAccel = d.accel_profile;
    curDist = d.distance_profile;
    render();
    document.getElementById("status").innerText=JSON.stringify(d.saved_json, null, 2);
  })
}
function render(){
  let ahtml = accelOpts.map(o=> 
    `<label><input type="radio" name="accel" value="${o}" ${o==curAccel?"checked":""}>${o}</label>`
  ).join("");
  document.getElementById("accel").innerHTML = ahtml;

  let dhtml = distOpts.map(o=> 
    `<label><input type="radio" name="dist" value="${o}" ${o==curDist?"checked":""}>${o}</label>`
  ).join("");
  document.getElementById("distance").innerHTML = dhtml;
}
function save(){
  curAccel = document.querySelector('input[name=accel]:checked').value;
  curDist = document.querySelector('input[name=dist]:checked').value;
  fetch('/api/set',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({accel_profile:curAccel,distance_profile:curDist})
  }).then(r=>r.json()).then(d=>{
    document.getElementById("status").innerText=JSON.stringify(d.saved_json,null,2);
  })
}
load();
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

# main 함수
def main():
    app.run(host="0.0.0.0", port=8080, threaded=True)

# 독립 실행 가능
if __name__ == "__main__":
    main()
