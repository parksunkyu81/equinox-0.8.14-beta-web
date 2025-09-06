# app.py
from flask import Flask, render_template, request, jsonify, send_from_directory, Response
from common.params import Params
import cereal.messaging as messaging
from common.realtime import sec_since_boot
import socket
import time
import math
import json
import requests
import threading
from concurrent.futures import ThreadPoolExecutor
import asyncio
import sys

app = Flask(__name__, static_folder='static', template_folder='templates')

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"  # 발급 받은 AppKey로 교체
SAMPLE_INTERVAL = 10  # 선분 샘플링 간격(m)
SEARCH_RADIUS = 200   # GPS 주변 탐색 반경(m)

executor = ThreadPoolExecutor(max_workers=2)  # HTTP 요청용 스레드 풀

# ---------------- 기본 옵션 ----------------
ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT", "TRAFFIC", "AUTO"]
DIST_OPTIONS = ["LONG", "MEDIUM", "SHORT", "AUTO"]
MIN_TR_OPTIONS = [str(round(0.6 + i*0.1, 1)) for i in range(22)]  # 0.6~2.7
GLOBAL_DF_OPTIONS = [str(round(1.0 + i*0.1, 1)) for i in range(16)]  # 1.0~2.5

params = Params()
sm = messaging.SubMaster(['roadLimitSpeed'])
rs = messaging.SubMaster(['radarState'])
cars = messaging.SubMaster(['carState'])

# ---------------- GPS 수신 관련 ----------------
GPS_PORT = 11123
last_gps_status = {"lat": None, "lon": None, "speed": 0.0}

def nmea_to_decimal(coord, direction):
    """NMEA 좌표를 소수점 좌표로 변환"""
    if not coord or coord == "0":
        return None
    if "." not in coord:
        return None
    parts = coord.split(".")
    degrees_len = 2 if len(parts[0]) <= 4 else 3
    degrees = float(coord[:degrees_len])
    minutes = float(coord[degrees_len:])
    decimal = degrees + minutes / 60.0
    if direction in ["S", "W"]:
        decimal = -decimal
    return decimal

# ---------------- GPS 상태 가져오기 ----------------
def get_current_gps():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        return last_gps_status["lat"], last_gps_status["lon"]
    return None, None

# ---------------- 거리 계산 ----------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

# ---------------- 선분 샘플링 ----------------
def sample_line(lat1, lon1, lat2, lon2, interval_m=SAMPLE_INTERVAL):
    distance = haversine(lat1, lon1, lat2, lon2)
    n_points = max(1, int(distance / interval_m))
    points = [
        (lat1 + (lat2 - lat1) * i / n_points,
         lon1 + (lon2 - lon1) * i / n_points)
        for i in range(n_points+1)
    ]
    return points

# ---------------- TMap traffic API 호출 (스레드 기반) ----------------
def fetch_traffic_sync(lat, lon, TMAP_APPKEY=None):
    #url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius=1&zoomLevel=10"
    url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat=37.56656541&centerLon=126.98452047&trafficType=AUTO&radius=1&zoomLevel=10"
    headers = {"appKey": TMAP_APPKEY, "Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=5)
    r.raise_for_status()
    return r.json()

async def fetch_traffic(lat, lon):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, fetch_traffic_sync, lat, lon, TMAP_APP_KEY)

# ---------------- GPS 근처 선분 필터 ----------------
# ---------------- GPS 근처 선분 필터 (안전 처리 버전) ----------------
def filter_nearby_segments(lat, lon, features, radius=SEARCH_RADIUS):
    """
    TMap traffic API에서 가져온 features 중
    GPS(lat, lon) 주변에 있는 선분 정보만 추출
    """
    nearby_segments = []

    for f in features:
        coords = f.get("geometry", {}).get("coordinates", [])
        properties = f.get("properties", {})

        if not coords or len(coords) < 2:
            # 좌표 정보가 없거나 한 점만 있는 경우 skip
            continue

        # 선분 단위 샘플링
        for i in range(len(coords)-1):
            start = coords[i]
            end = coords[i+1]

            # 좌표가 [lon, lat] 형식인지 체크
            if (
                isinstance(start, (list, tuple)) and len(start) >= 2
                and isinstance(end, (list, tuple)) and len(end) >= 2
            ):
                lon1, lat1 = start[:2]
                lon2, lat2 = end[:2]

                # 선분 샘플링
                points = sample_line(lat1, lon1, lat2, lon2, interval_m=SAMPLE_INTERVAL)
                for plat, plon in points:
                    if haversine(lat, lon, plat, plon) <= radius:
                        nearby_segments.append(properties)
                        break  # 한 샘플이라도 반경 안에 들어오면 선분 포함
            else:
                # 좌표 형식이 이상하면 skip
                continue

    return nearby_segments


# ---------------- Flask 비동기 라우트 ----------------
@app.route("/traffic_status")
def traffic_status():
    lat, lon = get_current_gps()
    if lat is None or lon is None:
        return jsonify({"error": "No GPS data"}), 503

    try:
        data = fetch_traffic_sync(lat, lon, TMAP_APP_KEY)  # 동기 호출
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    if "features" not in data:
        return jsonify({"error": "No traffic data"}), 500

    nearby = filter_nearby_segments(lat, lon, data["features"])

    # 한글 깨짐 방지
    return Response(json.dumps({"traffic": nearby}, ensure_ascii=False), mimetype="application/json")


def normalize_coords(coords, debug=False):
    """
    Tmap geometry.coordinates 구조를 표준화
    LineString -> [[lon, lat], ...]
    MultiLineString -> [[lon, lat], ...] (첫 번째 라인만)
    Point -> [[lon, lat]]
    """
    if debug:
        print("coords_raw =", json.dumps(coords, ensure_ascii=False), file=sys.stderr)

    if not coords:
        return []

    # coords = [lon, lat] (Point)
    if isinstance(coords[0], (int, float)):
        return [coords]

    # coords = [[lon, lat], [lon, lat], ...] (LineString)
    if isinstance(coords[0], (list, tuple)) and isinstance(coords[0][0], (int, float)):
        return coords

    # coords = [[[lon, lat], [lon, lat], ...]] (MultiLineString)
    if isinstance(coords[0], (list, tuple)) and isinstance(coords[0][0], (list, tuple)):
        return coords[0]

    return []


def get_current_road_status(lat, lon, features, radius=SEARCH_RADIUS):
    nearest = None
    min_dist = float("inf")

    for f in features:
        coords_raw = f.get("geometry", {}).get("coordinates", [])
        props = f.get("properties", {})

        # 🔹 디버깅용: props 전체 출력
        print("props =", json.dumps(props, ensure_ascii=False), file=sys.stderr)

        # 디버깅 로그 추가
        coords = normalize_coords(coords_raw, debug=True)

        if len(coords) < 2:
            continue

        for i in range(len(coords) - 1):
            lon1, lat1 = coords[i][:2]
            lon2, lat2 = coords[i + 1][:2]

            # 선분 샘플링
            points = sample_line(lat1, lon1, lat2, lon2, interval_m=SAMPLE_INTERVAL)
            for plat, plon in points:
                dist = haversine(lat, lon, plat, plon)
                if dist < min_dist and dist <= radius:
                    min_dist = dist
                    nearest = props

    if nearest is None:
        return None

    return {
        "speed": nearest.get("tmap:speed"),
        "congestion": nearest.get("tmap:congestion")
    }

# ---------------- Flask 라우트: 현재 주행 도로 상태 ----------------
@app.route("/current_road_status")
def current_road_status():
    lat, lon = get_current_gps()
    if lat is None or lon is None:
        return jsonify({"error": "No GPS data"}), 503

    try:
        data = fetch_traffic_sync(lat, lon, TMAP_APP_KEY)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    if "features" not in data:
        return jsonify({"error": "No traffic data"}), 500

    road = get_current_road_status(lat, lon, data["features"])
    if road is None:
        return jsonify({"error": "No nearby road found"}), 404

    return jsonify(road)

def gps_listener():
    global last_gps_status
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", GPS_PORT))
    sock.setblocking(False)  # 논블로킹 모드 (데이터 없으면 바로 넘어감, 프로그램 멈추지 않음)
    print(f"[GPS] Listening on UDP port {GPS_PORT}...")

    last_received_time = 0

    while True:
        try:
            data, addr = sock.recvfrom(1024)
            line = data.decode("utf-8", errors="ignore").strip()
            if line.startswith("$GPRMC"):
                parts = line.split(",")
                if len(parts) >= 12 and parts[2] == "A":  # 위치 유효
                    lat = nmea_to_decimal(parts[3], parts[4])
                    lon = nmea_to_decimal(parts[5], parts[6])
                    speed_knots = float(parts[7]) if parts[7] else None
                    speed_kmh = round(speed_knots * 1.852, 2) if speed_knots is not None else None

                    last_gps_status = {
                        "lat": round(lat, 6) if lat is not None else None,
                        "lon": round(lon, 6) if lon is not None else None,
                        "speed": speed_kmh
                    }
                    last_received_time = time.time()
                    print("[GPS] Updated:", last_gps_status)
                else:
                    # GPS 데이터 무효
                    last_gps_status = {"lat": None, "lon": None, "speed": None}
                    print("[GPS] Invalid GPS signal, set to None")
        except BlockingIOError:
            # 데이터 없음
            pass
        except Exception as e:
            # 기타 오류 발생 시 초기화
            last_gps_status = {"lat": None, "lon": None, "speed": None}
            print(f"[GPS] Error: {e}, resetting to None")

        # 마지막 수신 5초 경과 시 초기화
        if time.time() - last_received_time > 3:
            last_gps_status = {"lat": None, "lon": None, "speed": None}

        time.sleep(0.1)  # CPU 부담 줄이기

# ---------------- controlsState 송신 ----------------
def publish_controlsState():
    pm = messaging.PubMaster(['controlsState'])
    msg = messaging.new_message('controlsState')
    cs = msg.controlsState
    cs.accelProfile = params.get("AccelControl", encoding="utf8") or "NORMAL"
    cs.dynamicTRMode = params.get("DynamicTRGap", encoding="utf8") or "MEDIUM"
    cs.minTR = float(params.get("minTR", encoding="utf8") or 1.0)
    cs.globalDfMod = float(params.get("globalDfMod", encoding="utf8") or 1.0)
    cs.startMonoTime = int(sec_since_boot() * 1e9)
    try:
        pm.send('controlsState', msg)
        print("Published controlsState:", cs)
    except messaging.messaging_pyx.MultiplePublishersError:
        print("PubMaster already publishing 'controlsState', skipping.")

# ---------------- 웹 페이지 ----------------
@app.route("/")
def index():
    config = {
        "accelProfile": params.get("AccelControl", encoding="utf8") or "NORMAL",
        "distanceProfile": params.get("DynamicTRGap", encoding="utf8") or "MEDIUM",
        "minTR": params.get("minTR", encoding="utf8") or "1.0",
        "globalDfMod": params.get("globalDfMod", encoding="utf8") or "1.0"
    }
    return render_template(
        "index.html",
        config=config,
        accel_options=ACCEL_OPTIONS,
        dist_options=DIST_OPTIONS,
        minTR_options=MIN_TR_OPTIONS,
        globalDfMod_options=GLOBAL_DF_OPTIONS
    )

# ---------------- 설정 업데이트 ----------------
ACCEL_OPTIONS = ["ECO", "NORMAL", "SPORT"]
DIST_OPTIONS = ["SHORT", "MEDIUM", "LONG"]
MIN_TR_MIN, MIN_TR_MAX = 0.6, 2.7
GLOBAL_DF_MIN, GLOBAL_DF_MAX = 1.0, 2.5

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
            params.put("minTR", f"{minTR:.2f}")
            print("minTR updated:", f"{minTR:.2f}")
        except (ValueError, TypeError):
            pass

    if "globalDfMod" in data:
        try:
            gdf = float(data["globalDfMod"])
            gdf = max(GLOBAL_DF_MIN, min(GLOBAL_DF_MAX, gdf))
            params.put("globalDfMod", f"{gdf:.2f}")
            print("globalDfMod updated:", f"{gdf:.2f}")
        except (ValueError, TypeError):
            pass

    return jsonify({"status": "ok"})

# ---------------- 리드 차량 ----------------
@app.route("/lead_status")
def lead_status():
    rs.update(0)
    if rs['radarState'].leadOne.status:
        speed = rs['radarState'].leadOne.vLeadK
        tr = rs['radarState'].leadOne.dRel / max(rs['radarState'].leadOne.vLead, 1e-3)
        return jsonify({"speed": speed, "tr": tr})
    else:
        return jsonify({"speed": 0, "tr": 999})

# ---------------- 도로 상태 ----------------
last_road_status = {"active": False, "isHighway": False}

@app.route("/road_status")
def road_status():
    global last_road_status
    sm.update(100)
    if sm.updated['roadLimitSpeed']:
        data = sm['roadLimitSpeed']
        last_road_status = {
            "active": data.active,
            "isHighway": data.isHighway
        }
        return jsonify(last_road_status)
    else:
        return jsonify(last_road_status)

# ---------------- 차량 상태 ----------------
@app.route("/vehicle_status")
def vehicle_status():
    try:
        cars.update(0)
        if 'carState' in cars.updated and cars.updated['carState']:
            data = cars['carState']
            speed_kph = round(float(data.vEgo) * 3.6, 2)
            return jsonify({"speed": speed_kph})
        else:
            return jsonify({"error": "No vehicle data available"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------- GPS 상태 ----------------
@app.route("/gps_status")
def gps_status():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        return jsonify(last_gps_status)
    else:
        return jsonify({"error": "No GPS data"}), 503

# ---------------- static 파일 ----------------
@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

# ---------------- 엔트리포인트 ----------------
def main():
    threading.Thread(target=gps_listener, daemon=True).start()
    app.run(host="0.0.0.0", port=8080, debug=False, threaded=True)

if __name__ == "__main__":
    main()
