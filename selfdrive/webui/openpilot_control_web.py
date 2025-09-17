import json
import threading
import time
import socket
from flask import Flask, jsonify, request, render_template
from common.params import Params
import os
import math
import requests
import cereal.messaging as messaging
import datetime
from datetime import datetime, timezone, timedelta

KST = timezone(timedelta(hours=9))

# ------------------ 전역 변수 ------------------
sm = messaging.SubMaster(['controlsState'])
_latest_is_highway = False  # 항상 boolean

latest_traffic = {"features": []}
last_gps_status = {"lat": None, "lon": None, "speed": 0.0}

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
TRAFFIC_UPDATE_INTERVAL = 120
ZOOM_LEVEL = 14
GPS_PORT = 11123
PARAM_FILE = "/data/params.json"

save_lock = threading.Lock()
app = Flask(__name__)
params = Params()

# ------------------ 기본값 & 유틸 ------------------
DEFAULTS = {
    "AccelControl":  "AUTO",
    "DynamicTRGap":  "AUTO",
    "minTR":         "1.0",
    "globalDfMod":   "1.0",
    "accelBoost":    0,       # 0 / 5 / 10 / 15
    "AgilityBump":         "0.00",  # 0.00 ~ 0.10
    "GlideAggressiveness": "0.50",  # 0.00 ~ 1.00
    "JerkLimit":           "2.50",  # m/s^3, >= 0
}

def _iso_now_kst():
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")

def _fnum(v):
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None

def _clamp_float(val, lo, hi, digits=2):
    try:
        v = float(val)
    except Exception:
        v = float(lo)
    v = max(lo, min(hi, v))
    fmt = "{:." + str(digits) + "f}"
    return fmt.format(v)

def _nonneg_float(val, default="0.00", digits=2, hi=None):
    try:
        v = float(val)
    except Exception:
        v = float(default)
    if v < 0:
        v = 0.0
    if hi is not None:
        v = min(v, float(hi))
    fmt = "{:." + str(digits) + "f}"
    return fmt.format(v)

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlambda = math.radians(lat2-lat1), math.radians(lon2-lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1-a))

def nmea_to_decimal(coord, direction):
    if not coord or coord == "0": return None
    if "." not in coord: return None
    parts = coord.split(".")
    degrees_len = 2 if len(parts[0]) <= 4 else 3
    degrees = float(coord[:degrees_len])
    minutes = float(coord[degrees_len:])
    decimal = degrees + minutes / 60.0
    if direction in ["S", "W"]: decimal = -decimal
    return decimal

def segments_from_coords(coords):
    if not coords: return []
    if isinstance(coords[0], (int, float)): return [[coords]]
    if isinstance(coords[0], (list, tuple)) and isinstance(coords[0][0], (int, float)):
        return [list(coords)]
    segs = []
    for item in coords:
        segs.extend(segments_from_coords(item))
    return segs

def get_current_gps():
    lat, lon = last_gps_status.get("lat"), last_gps_status.get("lon")
    return (lat, lon) if lat is not None and lon is not None else (None, None)

# ------------------ SubMaster ------------------
def sm_updater():
    global _latest_is_highway
    while True:
        try:
            sm.update(0)  # 논블록킹
            if sm.alive.get('controlsState'):
                try:
                    _latest_is_highway = bool(sm['controlsState'].isHighway)
                except Exception:
                    _latest_is_highway = False
        except Exception as e:
            print("[SM Error]", e)
        time.sleep(0.05)  # 20Hz 정도

def get_is_highway():
    # 1순위: SubMaster 최신 값
    if sm.alive.get('controlsState') and sm.updated.get('controlsState'):
        return _latest_is_highway
    # 2순위: TMap 기반 추정
    if latest_traffic.get("features"):
        road_type = latest_traffic["features"][0].get("roadType")
        return road_type in ["001", "002"]
    # 최종 fallback
    return False

# ------------------ GPS Listener ------------------
def gps_listener():
    global last_gps_status
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", GPS_PORT))
    sock.setblocking(False)
    last_received_time = 0
    print(f"[GPS] Listening on UDP port {GPS_PORT}...")

    while True:
        try:
            data, _ = sock.recvfrom(1024)
            line = data.decode("utf-8", errors="ignore").strip()
            if line.startswith("$GPRMC"):
                parts = line.split(",")
                if len(parts) >= 12 and parts[2] == "A":
                    lat = nmea_to_decimal(parts[3], parts[4])
                    lon = nmea_to_decimal(parts[5], parts[6])
                    speed_knots = float(parts[7]) if parts[7] else 0.0
                    speed_kmh = round(speed_knots * 1.852, 2)
                    last_gps_status = {
                        "lat": round(lat,6) if lat is not None else None,
                        "lon": round(lon,6) if lon is not None else None,
                        "speed": speed_kmh
                    }
                    last_received_time = time.time()
        except BlockingIOError:
            pass
        except Exception as e:
            last_gps_status = {"lat": None, "lon": None, "speed": 0.0}
            print(f"[GPS] Error: {e}")

        if time.time() - last_received_time > 3:
            last_gps_status = {"lat": None, "lon": None, "speed": 0.0}

        time.sleep(0.1)

# ------------------ TMap Traffic ------------------
def fetch_traffic(lat, lon):
    url = (f"https://apis.openapi.sk.com/tmap/traffic"
           f"?version=1&centerLat={lat}&centerLon={lon}"
           f"&trafficType=AUTO&radius=4&zoomLevel={ZOOM_LEVEL}")
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=8)
    r.raise_for_status()
    return r.json()

def traffic_updater():
    global latest_traffic
    while True:
        lat, lon = get_current_gps()
        if lat is None or lon is None:
            time.sleep(TRAFFIC_UPDATE_INTERVAL)
            continue

        try:
            data = fetch_traffic(lat, lon)
            features = data.get("features", [])
            if not features:
                latest_traffic = {"features": []}
                time.sleep(TRAFFIC_UPDATE_INTERVAL)
                continue

            weighted_speed_sum = 0
            congestion_counts = {0:0,1:0,2:0,3:0,4:0}
            road_type_counts = {}
            total_weight = 0

            # [추가] 전체 중 최단거리 추적
            global_min_dist = float('inf')

            for f in features:
                props = f.get("properties", {})
                geom = f.get("geometry", {})
                coords_list = segments_from_coords(geom.get("coordinates", []))

                min_dist = float('inf')
                for seg in coords_list:
                    for point in seg:
                        plat, plon = point[1], point[0]
                        dist = haversine(lat, lon, plat, plon)
                        if dist < min_dist:
                            min_dist = dist

                if min_dist <= 1000:
                    # [추가] 전체 최소거리 반영
                    if min_dist < global_min_dist:
                        global_min_dist = min_dist

                    weight = 1/(min_dist+1)
                    total_weight += weight
                    speed = props.get("speed")
                    if speed is not None:
                        weighted_speed_sum += speed * weight
                    congestion = props.get("congestion")
                    if congestion in congestion_counts:
                        congestion_counts[congestion] += weight
                    road_type = props.get("roadType")
                    if road_type:
                        road_type_counts[road_type] = road_type_counts.get(road_type, 0) + weight

            if total_weight > 0:
                avg_speed = round(weighted_speed_sum / total_weight, 2)
                max_congestion = max(congestion_counts.items(), key=lambda x: x[1])[0]
                most_common_road_type = max(road_type_counts.items(), key=lambda x: x[1])[0]

                latest_traffic = {
                    "features": [{
                        "speed": avg_speed,
                        "congestion": max_congestion,
                        "roadType": most_common_road_type,
                        # [변경] KST 기준 업데이트 시각 저장
                        "updateTime": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                        # [변경] 전체 최소거리 사용
                        "distance": None if global_min_dist == float('inf') else round(global_min_dist)
                    }]
                }
                print("latest_traffic ========== : ", latest_traffic)
            else:
                latest_traffic = {"features": []}
        except Exception as e:
            print("[Traffic update error]", e)

        time.sleep(TRAFFIC_UPDATE_INTERVAL)


# ------------------ 교통 기반 권고 ------------------
def decide_params_from_traffic(tr):
    """
    항상 basis를 speed/congestion/roadType/distance/updateTime 5키로 채워서 반환.
    프론트는 j.basis만 읽어도 즉시 '근거' 라인을 만들 수 있음.
    추천값은 프론트 옵션과 1:1 매칭되는 표준값만 사용(ECO/NORMAL/SPORT/TRAFFIC, LONG/MEDIUM/SHORT/AUTO).
    """
    # 1) 최근 트래픽 feature 한 개 추출
    f = (tr.get("features") or [None])[0] if tr else None

    # 원시 값(숫자/코드) 확보
    cong_code = f.get("congestion") if isinstance(f, dict) else None        # 0..4
    road_code = f.get("roadType")  if isinstance(f, dict) else None         # "001" 등
    speed_val = _fnum(f.get("speed")) if isinstance(f, dict) else None
    distance  = f.get("distance")  if isinstance(f, dict) else None
    update_ts = f.get("updateTime") if isinstance(f, dict) else None

    # 2) 보기 좋은 텍스트로 변환(프론트가 그대로 출력)
    cong_text = get_congestion_text(cong_code) if cong_code is not None else "자료없음"
    road_text = get_road_type_text(road_code)   if road_code else "-"

    # 3) 하이웨이 판정 + 속도 폴백
    hw_flag   = bool(get_is_highway())
    speed_eff = speed_val if speed_val is not None else _fnum(last_gps_status.get("speed"))

    # 4) 규칙 기반 추천
    #    - 백엔드에서 globalDfMod는 상한 1.50으로 클램프하므로 1.50 이하만 사용
    if hw_flag:
        if cong_text in ("정체", "지체") or (speed_eff is not None and speed_eff < 40):
            decision = dict(distanceProfile="MEDIUM", accelProfile="ECO",    minTR="1.50", globalDfMod="0.95")
        elif cong_text == "원활" or (speed_eff is not None and speed_eff >= 90):
            decision = dict(distanceProfile="LONG",   accelProfile="SPORT",  minTR="2.00", globalDfMod="1.00")
        else:
            decision = dict(distanceProfile="AUTO",   accelProfile="AUTO",   minTR="1.20", globalDfMod="1.50")
    else:
        if cong_text in ("정체", "지체") or (speed_eff is not None and speed_eff < 20):
            decision = dict(distanceProfile="SHORT",  accelProfile="TRAFFIC", minTR="1.00", globalDfMod="0.90")
        elif cong_text == "원활" or (speed_eff is not None and speed_eff >= 40):
            decision = dict(distanceProfile="MEDIUM", accelProfile="NORMAL",  minTR="1.20", globalDfMod="1.00")
        else:
            decision = dict(distanceProfile="AUTO",   accelProfile="AUTO",    minTR="1.50", globalDfMod="1.50")

    # 5) basis 구성(항상 5키 채움: 업데이트 시각 없으면 지금 시각, 속도 없으면 GPS 속도 0.0 포함)
    basis = {
        "speed":      speed_eff if speed_eff is not None else 0.0,
        "congestion": cong_text,                # 사람이 읽는 한글 텍스트
        "roadType":   road_text,                # 사람이 읽는 한글 텍스트
        "distance":   distance if distance is not None else None,
        "updateTime": update_ts if update_ts else _iso_now_kst(),
    }

    decision["basis"] = basis
    return decision

# ------------------ Flask Endpoints ------------------
def get_congestion_text(congestion):
    return {0:"자료없음",1:"원활",2:"서행",3:"지체",4:"정체"}.get(congestion,"-")

def get_road_type_text(rt):
    return {"001":"고속도로","002":"도시고속도로","004":"주요도로","005":"터널",
            "006":"한강교량","007":"한강주변도로","013":"수도권 주요국도"}.get(rt,"-")

@app.route("/current_road_status")
def current_road_status():
    if not latest_traffic:
        return jsonify({"error":"No traffic data"}), 503

    transformed = []
    for f in latest_traffic.get("features", []):
        transformed.append({
            "speed": f.get("speed"),
            "congestion": get_congestion_text(f.get("congestion")),
            "roadType": get_road_type_text(f.get("roadType")),
            "trafficIndex": f.get("trafficIndex"),
            "distance": f.get("distance"),
            # [추가] 프론트로 그대로 전달
            "updateTime": f.get("updateTime")
        })
    return jsonify({"features": transformed})

@app.route("/traffic_decision")
def traffic_decision():
    # latest_traffic가 비어도 decide_params_from_traffic가 basis 5키를 채워줌
    return jsonify(decide_params_from_traffic(latest_traffic or {"features": []}))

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
        "globalDfMod":"globalDfMod",
        "accelBoost":"accelBoost",
        "AgilityBump":"AgilityBump",
        "GlideAggressiveness":"GlideAggressiveness",
        "JerkLimit":"JerkLimit",
        "currentProfile":"currentProfile",
    }
    for key, value in new_data.items():
        try:
            mapped = param_key_map.get(key, key)

            if mapped in ["AccelControl","DynamicTRGap"]:
                data[mapped] = str(value); params.put(mapped, str(value))

            elif mapped == "minTR":
                norm = _clamp_float(value, 0.50, 3.00, digits=2)
                data[mapped] = norm; params.put(mapped, norm)

            elif mapped == "globalDfMod":
                norm = _clamp_float(value, 0.50, 1.50, digits=2)
                data[mapped] = norm; params.put(mapped, norm)

            elif mapped == "accelBoost":
                try: iv = int(value)
                except Exception: iv = 0
                iv = iv if iv in (0,5,10,15) else 0
                data[mapped] = iv; params.put(mapped, str(iv))

            elif mapped == "AgilityBump":
                norm = _clamp_float(value, 0.00, 0.10, digits=2)
                data[mapped] = norm; params.put(mapped, norm)

            elif mapped == "GlideAggressiveness":
                norm = _clamp_float(value, 0.00, 1.00, digits=2)
                data[mapped] = norm; params.put(mapped, norm)

            elif mapped == "JerkLimit":
                norm = _nonneg_float(value, default=DEFAULTS["JerkLimit"], digits=2, hi=10.0)
                data[mapped] = norm; params.put(mapped, norm)

            else:
                data[mapped] = str(value)

        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

@app.route("/gps_status")
def gps_status():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        response = last_gps_status.copy()
        response["isHighway"] = get_is_highway()
        return jsonify(response)
    return jsonify({"error":"No GPS data"}),503

@app.route("/")
def index(): return render_template("index.html")

@app.route("/get_params",methods=["GET"])
def get_params(): return jsonify(load_params())

@app.route("/update_params",methods=["POST"])
def update_params():
    data = load_params()
    new_data = request.json or {}
    keys = ["AccelControl","DynamicTRGap","minTR","globalDfMod","accelBoost",
            "AgilityBump","GlideAggressiveness","JerkLimit","currentProfile"]
    for key in keys:
        if key not in new_data: continue
        val = new_data[key]
        try:
            if key in ["AccelControl","DynamicTRGap","currentProfile"]:
                data[key] = str(val); params.put(key, str(val))

            elif key == "minTR":
                norm = _clamp_float(val, 0.50, 3.00, digits=2)
                data[key] = norm; params.put(key, norm)

            elif key == "globalDfMod":
                norm = _clamp_float(val, 0.50, 1.50, digits=2)
                data[key] = norm; params.put(key, norm)

            elif key == "accelBoost":
                try: iv = int(val)
                except Exception: iv = 0
                iv = iv if iv in (0,5,10,15) else 0
                data[key] = iv; params.put(key, str(iv))

            elif key == "AgilityBump":
                norm = _clamp_float(val, 0.00, 0.10, digits=2)
                data[key] = norm; params.put(key, norm)

            elif key == "GlideAggressiveness":
                norm = _clamp_float(val, 0.00, 1.00, digits=2)
                data[key] = norm; params.put(key, norm)

            elif key == "JerkLimit":
                norm = _nonneg_float(val, default=DEFAULTS["JerkLimit"], digits=2, hi=10.0)
                data[key] = norm; params.put(key, norm)

        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

def load_params():
    data = {}
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE,"r") as f:
                data = json.load(f) or {}
        except Exception:
            data = {}
    for k, v in DEFAULTS.items():
        if k not in data:
            data[k] = v
    return data

def save_params(data):
    with save_lock:
        try:
            with open(PARAM_FILE,"w") as f:
                json.dump(data,f)
        except Exception as e:
            print("Error saving params:",e)

# ------------------ 서버 실행 ------------------
def main():
    threading.Thread(target=gps_listener, daemon=True).start()
    threading.Thread(target=traffic_updater, daemon=True).start()
    threading.Thread(target=sm_updater, daemon=True).start()
    app.run(host="0.0.0.0", port=8080, threaded=True)

if __name__=="__main__":
    main()
