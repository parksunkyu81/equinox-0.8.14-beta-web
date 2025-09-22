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
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import subprocess
import signal

import logging

# Flask/Werkzeug access log 끄기(200 OK 줄들 제거)
logging.getLogger("werkzeug").setLevel(logging.ERROR)   # 또는 CRITICAL
logging.getLogger("werkzeug").propagate = False

# 혹시 외부 HTTP 클라이언트 로그까지 잠그고 싶으면(대부분 기본은 안 찍힘)
for noisy in ("urllib3", "urllib3.connectionpool", "requests"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger(noisy).propagate = False

# ===================================================================== #
# --- Root 모니터 스크립트 1회 실행 가드 (REBOOT-SAFE) ----
MONITOR_SCRIPT   = "/data/openpilot/selfdrive/webui/webui_root_monitor.sh"
MONITOR_PIDFILE  = "/data/openpilot/selfdrive/webui/.webui_root_monitor.pid"
SHELL_BIN        = "/system/bin/sh" if os.path.exists("/system/bin/sh") else "/bin/sh"

_monitor_started = False
_monitor_lock = threading.Lock()

def _boottime_epoch() -> float:
    # /proc/uptime 첫 번째 값 = 부팅 후 경과초
    try:
        with open("/proc/uptime", "r") as f:
            up = float((f.read().split() or ["0"])[0])
        return time.time() - up
    except Exception:
        # 못 구하면 "지금"을 부팅시각으로 가정(오탐 방지)
        return time.time()

def _pidfile_is_stale(pidfile: str) -> bool:
    # PID 파일 mtime이 부팅시각 이전이면 "지난 부팅에서 남은 것" → stale
    try:
        st = os.stat(pidfile)
        boot = _boottime_epoch()
        return st.st_mtime < (boot - 1)  # 1초 여유
    except Exception:
        return True

def _is_pid_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False

def _is_same_process(pid: int, script_path: str) -> bool:
    """해당 PID의 커맨드라인에 우리 스크립트가 포함되어 있는지 확인"""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().decode("utf-8", "ignore").replace("\x00", " ")
        # Android에선 "/system/bin/sh <script>" 형태가 일반적이므로 경로 포함 매칭
        sp = os.path.realpath(script_path)
        return sp in cmd
    except Exception:
        return False

def _remove_stale_pidfile():
    try:
        if os.path.exists(MONITOR_PIDFILE):
            os.remove(MONITOR_PIDFILE)
    except Exception:
        pass

def start_root_monitor_once():
    """
    재부팅 이후에도 안전:
      - 오래된 PID파일이면 삭제
      - 같은 PID라도 다른 프로세스면 재기동
      - 성공 시 PID 저장
    """
    global _monitor_started
    with _monitor_lock:
        if _monitor_started:
            return
        try:
            if not os.path.isfile(MONITOR_SCRIPT):
                print(f"[MON] script not found: {MONITOR_SCRIPT}")
                _monitor_started = True
                return

            # 실행 권한 보장
            try:
                st = os.stat(MONITOR_SCRIPT)
                if (st.st_mode & 0o111) == 0:
                    os.chmod(MONITOR_SCRIPT, 0o755)
            except Exception as e:
                print("[MON] chmod warn:", e)

            # PID 파일 검증
            if os.path.isfile(MONITOR_PIDFILE):
                # 1) 부팅 이전 파일이면 바로 폐기
                if _pidfile_is_stale(MONITOR_PIDFILE):
                    _remove_stale_pidfile()
                else:
                    # 2) 같은 부팅에서 만들어진 파일 → PID/커맨드라인 확인
                    try:
                        with open(MONITOR_PIDFILE, "r") as f:
                            oldpid = int((f.read() or "0").strip())
                    except Exception:
                        oldpid = 0
                    if oldpid > 1 and _is_pid_running(oldpid) and _is_same_process(oldpid, MONITOR_SCRIPT):
                        print(f"[MON] already running (pid={oldpid}), skip")
                        _monitor_started = True
                        return
                    else:
                        _remove_stale_pidfile()

            # 실제 실행
            proc = subprocess.Popen(
                [SHELL_BIN, MONITOR_SCRIPT],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                close_fds=True,
                cwd="/" if os.path.isdir("/") else None,
                preexec_fn=os.setsid,  # 새 세션
                env=dict(os.environ, LANG="C", LC_ALL="C"),
            )

            with open(MONITOR_PIDFILE, "w") as f:
                f.write(str(proc.pid))

            print(f"[MON] started: {MONITOR_SCRIPT} (pid={proc.pid})")
            _monitor_started = True
        except Exception as e:
            print("[MON] start error:", e)
            # 다음 틱에 다시 시도할 수 있도록 False로 유지(자체 재시도 스레드가 있을 때 유용)
            _monitor_started = False

def _monitor_autostart_worker():
    """선택 사항: 부팅 직후 파일시스템/SELinux 지연 등을 고려해 몇 번 재시도"""
    # 필요 없으면 이 함수/쓰레드 삭제해도 됩니다.
    tries = 0
    while tries < 6 and not _monitor_started:
        start_root_monitor_once()
        if _monitor_started:
            break
        tries += 1
        time.sleep(10)  # 10초 간격 재시도
# ===================================================================== #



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
    "currentProfile":      "custom"
}

# 파일 최상단 부근에 추가
HEARTBEAT_FILE = "/data/openpilot/webui_heartbeat"

def _heartbeat_writer():
    os.makedirs(os.path.dirname(HEARTBEAT_FILE), exist_ok=True)
    while True:
        try:
            with open(HEARTBEAT_FILE, "w") as f:
                f.write(str(time.time()))
            os.utime(HEARTBEAT_FILE, None)
        except Exception as e:
            print("[HB] write error:", e)
        time.sleep(3)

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
# 전역 세션 하나 생성
_http = requests.Session()
_retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
_adapter = HTTPAdapter(max_retries=_retry, pool_connections=10, pool_maxsize=10)
_http.mount("http://", _adapter)
_http.mount("https://", _adapter)

def fetch_traffic(lat, lon):
    url = (f"https://apis.openapi.sk.com/tmap/traffic"
           f"?version=1&centerLat={lat}&centerLon={lon}"
           f"&trafficType=AUTO&radius=4&zoomLevel={ZOOM_LEVEL}")
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    # (연결 3초, 응답 8초)로 분리 타임아웃
    r = _http.get(url, headers=headers, timeout=(3, 8))
    r.raise_for_status()
    return r.json()

def traffic_updater():
    global latest_traffic
    while True:

        lat, lon = get_current_gps()

        #lat = 37.554678
        #lon = 126.970606
        #print("lat : ", lat)
        #print("lon : ", lon)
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


# ------------------ 교통 기반 권고 (get_is_highway() 고정 사용) ------------------
def decide_params_from_traffic(tr):
    """
    반환 형식:
      - minTR: "0.50" ~ "3.00"
      - globalDfMod: "1.00" ~ "2.50"   # ← 범위 갱신
      - accelProfile ∈ {"ECO","NORMAL","SPORT","TRAFFIC"}
      - distanceProfile ∈ {"LONG","MEDIUM","SHORT"}
      - basis: 근거 (사람이 읽기 쉬운 텍스트 + 원시 값)
      - applyEnabled: 근거가 정상일 때 True → 프론트에서 버튼 활성화 용
    """
    def _to_congestion_code(v):
        mapping = {"자료없음":0, "원활":1, "서행":2, "지체":3, "정체":4}
        if isinstance(v, (int, float)):
            try: return int(v)
            except Exception: return 0
        if isinstance(v, str):
            s = v.strip()
            if s.isdigit():
                return int(s)
            return mapping.get(s, 0)
        return 0

    # ★ 혼잡도 → globalDfMod 매핑 (요청 사양)
    def _df_from_congestion(code: int) -> float:
        return {
            4: 2.5,  # 정체
            3: 2.2,  # 지체
            2: 1.8,  # 서행
            1: 1.5,  # 원활
        }.get(int(code), 1.0)  # 디폴트 1.0

    def _secs_since_update(ts_str):
        if not ts_str: return None
        try:
            dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST)
            return max(0, int((datetime.now(KST) - dt).total_seconds()))
        except Exception:
            return None

    def _neutral(basis):
        out = {
            "minTR": "1.30",
            "globalDfMod": "1.00",
            "accelProfile": "NORMAL",
            "distanceProfile": "MEDIUM",
            "basis": basis,
            "applyEnabled": False
        }
        return out

    if not tr or not tr.get("features"):
        return _neutral({"reason": "no_traffic_data"})

    f = tr["features"][0]
    cong_raw = f.get("congestion", 0)
    cong = _to_congestion_code(cong_raw)            # 0~4
    spd = f.get("speed", None)
    dist = f.get("distance", None)
    rtyp = f.get("roadType", None)
    ts = f.get("updateTime", None)

    try:
        gps_speed = float(last_gps_status.get("speed") or 0.0)
    except Exception:
        gps_speed = 0.0
    speed_ok = isinstance(spd, (int, float))
    speed = spd if speed_ok else gps_speed

    age_s = _secs_since_update(ts)
    close_ok = (dist is None) or (isinstance(dist, (int, float)) and dist <= 250)
    fresh_ok = (age_s is None) or (age_s <= 300)  # 5분
    speed_ok = (isinstance(speed, (int, float)) and speed >= 0)
    conf_score = int(bool(close_ok)) + int(bool(fresh_ok)) + int(bool(speed_ok))
    confidence = "high" if conf_score == 3 else ("mid" if conf_score == 2 else "low")

    is_hw = bool(get_is_highway())

    # ---- 기본값
    minTR = 1.30
    dprof = "MEDIUM"
    aprof = "NORMAL"

    # ---- 상황별 TR/프로파일
    if cong == 1:  # 원활
        if is_hw:
            dprof = "LONG"
            if speed >= 110:
                minTR = 1.90; aprof = "SPORT"
            elif speed >= 90:
                minTR = 1.70; aprof = "NORMAL"
            else:
                minTR = 1.50; aprof = "NORMAL"
        else:
            dprof = "MEDIUM"
            if speed <= 35:
                minTR = 1.35
            elif speed >= 60:
                minTR = 1.40
            else:
                minTR = 1.30

    elif cong == 2:  # 서행
        dprof = "LONG"; aprof = "TRAFFIC"
        minTR = 1.50 if is_hw else 1.40
        if speed <= 25:
            minTR = max(minTR, 1.60)

    elif cong == 3:  # 지체
        dprof = "LONG"; aprof = "TRAFFIC"
        minTR = 1.80
        if is_hw and speed >= 70:
            minTR = 1.70  # 과보수 방지

    elif cong == 4:  # 정체
        dprof = "LONG"; aprof = "ECO"
        minTR = 2.00

    else:  # 0/불명
        minTR = 1.30; dprof = "MEDIUM"; aprof = "NORMAL"

    # ---- 속도 미세 보정
    if speed_ok:
        if speed <= 20:
            minTR = max(minTR, 2.00)
            dprof = "LONG"
            if cong <= 1:
                aprof = "TRAFFIC"
        elif 20 < speed <= 35 and cong <= 1 and not is_hw:
            minTR = max(minTR, 1.35)
            dprof = "MEDIUM"
        elif speed >= 100 and is_hw and cong <= 1:
            minTR = max(minTR, 1.80)
            dprof = "LONG"
            aprof = "SPORT"

    # ---- 신뢰도 낮으면 과한 보정 억제(원활일 땐 중립 복귀)
    if confidence == "low" and cong <= 1:
        return _neutral({
            "congestion": get_congestion_text(cong),
            "speed": float(speed) if speed_ok else None,
            "roadType": get_road_type_text(rtyp),
            "distance": dist,
            "updateTime": ts,
            "isHighway": is_hw,
            "confidence": confidence
        })

    # ---- 혼잡도 → globalDfMod(요청 매핑) 적용
    df = _df_from_congestion(cong)

    # ---- 서버 클램프
    try:
        minTR = max(0.50, min(3.00, float(minTR)))
        df = max(1.00, min(2.50, float(df)))   # ← 1.00~2.50
    except Exception:
        minTR, df = 1.30, 1.00

    basis = {
        "congestion": get_congestion_text(cong),
        "speed": float(speed) if speed_ok else None,
        "roadType": get_road_type_text(rtyp),
        "distance": dist,
        "updateTime": ts,
        "isHighway": is_hw,
        "confidence": confidence
    }

    # 버튼 활성화 조건: 근거 1개 이상 + 신뢰도 mid/high
    good_cong = basis["congestion"] in ("원활","서행","지체","정체")
    good_speed = isinstance(basis["speed"], (int, float))
    good_road = basis["roadType"] and basis["roadType"] != "-"
    good_dist = basis["distance"] is not None
    apply_enabled = (good_cong or good_speed or good_road or good_dist) and (confidence in ("mid","high"))

    return {
        "minTR": f"{minTR:.2f}",
        "globalDfMod": f"{df:.2f}",     # ← 혼잡도 매핑 결과
        "accelProfile": aprof,
        "distanceProfile": dprof,
        "basis": basis,
        "applyEnabled": apply_enabled,
        "profile": "tmap"
    }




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
    return jsonify(decide_params_from_traffic(latest_traffic))

@app.route("/apply_traffic_decision", methods=["POST"])
def apply_traffic_decision():
    dec = decide_params_from_traffic(latest_traffic)
    if not dec.get("applyEnabled", False):
        return jsonify({
            "status": "blocked",
            "reason": "basis_not_ready",
            "decision": dec
        }), 409

    # 저장 값 구성
    acc = dec["accelProfile"]
    dist = dec["distanceProfile"]
    mintr = _clamp_float(dec["minTR"], 0.50, 3.00, digits=2)
    gdf   = _clamp_float(dec["globalDfMod"], 0.50, 1.50, digits=2)

    data = load_params()
    data["AccelControl"]  = str(acc);  params.put("AccelControl", str(acc))
    data["DynamicTRGap"]  = str(dist); params.put("DynamicTRGap", str(dist))
    data["minTR"]         = mintr;     params.put("minTR", mintr)
    data["globalDfMod"]   = gdf;       params.put("globalDfMod", gdf)
    data["currentProfile"]= "tmap"     # 파일에만 저장 (Params.put 금지)
    save_params(data)

    return jsonify({
        "status": "ok",
        "applied": {
            "AccelControl": acc,
            "DynamicTRGap": dist,
            "minTR": mintr,
            "globalDfMod": gdf,
            "currentProfile": "tmap"
        },
        "decision": dec
    })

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

            elif mapped == "currentProfile":
                # UI 전용: 파일에만 저장, Params.put 호출 금지
                data[mapped] = str(value)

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


            elif mapped == "currentProfile":
                data[mapped] = str(value);
                params.put("currentProfile", str(value))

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

@app.route("/healthz")
def healthz():
    return jsonify({"status":"ok","ts": datetime.now(KST).isoformat()})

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
                # 기존: 0.50 ~ 1.50  ->  수정: 0.50 ~ 2.50  (소수 2자리)
                norm = _clamp_float(val, 0.50, 2.50, digits=2)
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
    # 부팅 직후 /data 마운트 지연 등 대비(선택): 백그라운드 재시도
    threading.Thread(target=_monitor_autostart_worker, daemon=True).start()
    # 즉시 1회 시도
    start_root_monitor_once()
    threading.Thread(target=gps_listener, daemon=True).start()
    threading.Thread(target=traffic_updater, daemon=True).start()
    threading.Thread(target=sm_updater, daemon=True).start()
    threading.Thread(target=_heartbeat_writer, daemon=True).start()   # ★ 추가

    # Flask 개발서버는 reloader 끄고 쓰세요(중복 프로세스 방지)
    app.run(host="0.0.0.0", port=8080, debug=False, use_reloader=False, threaded=True)


if __name__=="__main__":
    main()
