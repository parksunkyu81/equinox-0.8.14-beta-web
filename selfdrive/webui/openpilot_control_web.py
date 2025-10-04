import json
import threading
import time
import socket
from flask import Flask, jsonify, request, render_template, stream_with_context, Response
from common.params import Params
import os
import math
import requests, queue
import cereal.messaging as messaging
import datetime
from datetime import datetime, timezone, timedelta
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from functools import lru_cache  # ★ 추가
from collections import deque     # ★ 추가
from typing import Optional
# ★ 추가: 누수 방지/하우스키핑 유틸
import gc
import logging
import subprocess

# ---- 유틸 (환경에 없으면 대체) ----------------------------------------
try:
  from common.numpy_fast import clip
except Exception:
  def clip(x, lo, hi): return max(lo, min(hi, x))

try:
  from common.realtime import sec_since_boot
except Exception:
  sec_since_boot = None

# ====== KST를 최상단에서 정의(부팅 직후 엔드포인트 호출 대비) ======
KST = timezone(timedelta(hours=9))

# Flask/Werkzeug access log 끄기(200 OK 줄들 제거)
logging.getLogger("werkzeug").setLevel(logging.ERROR)   # 또는 CRITICAL
logging.getLogger("werkzeug").propagate = False

# 혹시 외부 HTTP 클라이언트 로그까지 잠그고 싶으면(대부분 기본은 안 찍힘)
for noisy in ("urllib3", "urllib3.connectionpool", "requests"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger(noisy).propagate = False

# ===================================================================== #
# --- Healthcheck (once-per-boot) runner ---------------------------------

MONITOR_SCRIPT   = "/data/openpilot/selfdrive/webui/webui_root_monitor.sh"
HEALTH_MARKER    = "/data/openpilot/selfdrive/webui/.healthcheck.boot"
SHELL_BIN        = "/system/bin/sh" if os.path.exists("/system/bin/sh") else "/bin/sh"

# === Safety guardrails ===
APPLY_RATE_LIMIT_S = 45         # 연속 적용 차단(과적용 방지)
STALL_GUARD_WINDOW_S = 12       # 적용 후 n초 안에 차가 못 나가면 롤백
STALL_GUARD_SPEED_KMH = 3.0     # "나가기"로 인정하는 속도
ROLLBACK_FILE = "/data/openpilot/selfdrive/webui/last_apply.json"

_last_apply_ts = 0.0            # 최근 적용 시각
_last_apply_thread = None       # 스톨가드 쓰레드 핸들

# 캐시/하우스키핑 정책
DONG_CACHE_SOFT_MAX = 2048          # _dong_cache 소프트 상한
NAME_CACHE_SOFT_MAX = 2048          # _name_cache 소프트 상한 (현재 미사용이어도 정리)
MEM_HOUSEKEEPING_INTERVAL_S = 60    # 주기적 소프트 클리어
LRU_FORCE_CLEAR_INTERVAL_S = 1800   # 강제 lru_cache 비우기 주기(30분)

_last_housekeep_ts = 0.0
_last_lru_clear_ts = 0.0

# =========================[ 튜닝 파라미터 - 반드시 상단에 ]=========================
CANDIDATE_TOPK          = 120      # 후보 축소 K (3741 → 120)
CANDIDATE_RADIUS_M      = 1800     # 후보 반경(대표점 기준)
STRIDE_NEAR_M           = 8
STRIDE_MID_M            = 18
STRIDE_FAR_M            = 35
MAX_POINTS_PER_SEG      = 64
MIN_MOVE_M              = 40
REUSE_WINDOW_S          = 8
CPU_BUDGET_MS           = 45
NAME_BUDGET_MS          = 25
ADAPT_MIN_INTERVAL_S    = 1.5
ADAPT_MAX_INTERVAL_S    = 4.0
SPEED_FAST_THRESHOLD    = 18.0   # m/s ~= 65km/h
SPEED_SLOW_THRESHOLD    = 5.0    # m/s ~= 18km/h

# ==== Reverse Geocoding accuracy knobs (★ 신규) ====
RG_ROUND_DIGITS_URBAN = 6   # 도심은 정밀도↑ (≈ 0.11 m)
RG_ROUND_DIGITS_HW    = 5   # 고속은 캐시 효율 우선
RG_AHEAD_M            = 20  # 진행방향 앞쪽 샘플 거리(m)
RG_MAJ_DIST           = (40, 100, 200)  # 다수결 샘플 지점들(±m)

# === Distance Advance (TR/DF 전역 보정) ===
# NOTE: 실제 적용은 Params의 DistanceAdvanceRatio(-20~+20, %)로 제어합니다.
DISTANCE_ADVANCE_RATIO = 1.00  # (구버전 상수; 현재는 사용하지 않음)

# 절대 상한/하한 (프로젝트 전역 상수 대체 가능)
ABS_MINTR_MAX = 3.00
ABS_GDF_MAX   = 2.50
ABS_MINTR_MIN = 0.50
ABS_GDF_MIN   = 1.00

# 베이스라인 (도심/고속 기본 minTR 기저값)
URBAN_MINTR_BASE = 1.20
HW_MINTR_BASE    = 1.50

# === Driver Personality (0.0 ~ 1.0) ===
DRIVER_PROFILE = {
    "brake_sens": 0.50,  # 0=둔감, 1=예민 (이르면 좋음/부드럽게)
    "accel_sens": 0.50,  # 0=차분, 1=스포티
}

# === 브레이크 빈도 추정 (최근 5분/감속 이벤트 수) ===
BRAKE_METRICS = {
    "events_5m": deque(),   # timestamps
    "freq_per_min": 0.0,    # 5분 창기준 환산
    "score": 0.0,           # 0~1 정규화 (≈ 분당 1회 이상이면 1.0에 수렴)
}

# ===============================================================================#

def _read_meminfo_kb():
    """현재 프로세스 메모리 사용량(kB) 요약."""
    rss = vms = None
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):  # Resident Set Size
                    rss = int(line.split()[1])
                elif line.startswith("VmSize:"):  # Address space
                    vms = int(line.split()[1])
    except Exception:
        pass
    return {"VmRSS_kb": rss, "VmSize_kb": vms}

def _trim_dict_cache(d: dict, keep: int):
    """삽입 순서 보존(dict는 3.7+에서 보존). 앞쪽(오래된 것) 제거."""
    if not isinstance(d, dict):
        return
    n = len(d)
    if n <= keep:
        return
    drop = n - keep
    for k in list(d.keys())[:drop]:
        d.pop(k, None)

def _soft_housekeeping(force=False):
    """전역/캐시/GC 주기적 정리."""
    global _last_housekeep_ts, _last_lru_clear_ts, _dong_cache, _name_cache
    now = time.time()
    if not force and (now - _last_housekeep_ts) < MEM_HOUSEKEEPING_INTERVAL_S:
        return

    # 소프트 트림: dict 기반 캐시
    try:
        _trim_dict_cache(_dong_cache, keep=min(DONG_CACHE_SOFT_MAX, 1024))
    except Exception:
        pass
    try:
        _trim_dict_cache(_name_cache, keep=min(NAME_CACHE_SOFT_MAX, 1024))
    except Exception:
        pass

    # 주기적으로 LRU 캐시 완전 비우기
    if force or (now - _last_lru_clear_ts) >= LRU_FORCE_CLEAR_INTERVAL_S:
        try: _reverse_geocode_cached.cache_clear()
        except Exception: pass
        try: _reverse_geocode_info_cached.cache_clear()
        except Exception: pass
        _last_lru_clear_ts = now

    # 가비지 컬렉션
    try: gc.collect()
    except Exception: pass

    _last_housekeep_ts = now

# ✅ currentProfile 읽기 & 티맵 트래픽 사용 여부
def _get_current_profile() -> str:
    try:
        v = params.get("currentProfile", encoding="utf8")
        if v is not None:
            return str(v).strip()
    except Exception:
        pass
    try:
        return str(load_params().get("currentProfile", "")).strip()
    except Exception:
        return ""

def is_tmap_traffic_profile() -> bool:
    s = _get_current_profile().lower()
    # 'tmap', 't-map', '티맵' 포함시 티맵 트래픽 사용
    return ("tmap" in s) or ("t-map" in s) or ("티맵" in s)


def _prefilter_features_for_queue(features, lat, lon,
                                  topk=CANDIDATE_TOPK*2,
                                  radius_m=int(CANDIDATE_RADIUS_M*1.5)):
    """
    fetcher 단계에서 아주 가벼운 '대표점 거리'로 1차 필터링.
    processor가 다룰 feature 수/메모리를 줄여 CPU/메모리 부담을 완화.
    """
    if not features:
        return []
    cand = []
    for f in features:
        props = f.get("properties", {}) or {}
        geom  = f.get("geometry", {}) or {}
        coords_list = segments_from_coords(geom.get("coordinates", []))
        if not coords_list:
            continue
        rep = _segment_representative(coords_list[0])
        if not rep:
            continue
        d = _approx_dist_m(lat, lon, rep[0], rep[1])
        if d <= radius_m:
            cand.append((d, f))
    if not cand:
        return []
    cand.sort(key=lambda x: x[0])
    # 메모리 줄이기: 꼭 필요한 키만 유지(불필요한 메타 제거)
    trimmed = []
    for _, f in cand[:topk]:
        props = f.get("properties", {}) or {}
        geom  = f.get("geometry", {}) or {}
        trimmed.append({
            "properties": {
                # processor에서 사용하는 키들만 보존
                "speed": props.get("speed"),
                "congestion": props.get("congestion"),
                "roadType": props.get("roadType"),
                "startNodeName": props.get("startNodeName") or props.get("fromNodeName"),
                "endNodeName":   props.get("endNodeName")   or props.get("toNodeName"),
            },
            "geometry": {
                "type": geom.get("type"),
                "coordinates": geom.get("coordinates", []),
            }
        })
    return trimmed

def _read_boot_id() -> str:
    # 리눅스/안드로이드 공통: 부팅마다 바뀌는 식별자
    p = "/proc/sys/kernel/random/boot_id"
    try:
        with open(p, "r") as f:
            return f.read().strip()
    except Exception:
        # fallback: /proc/uptime 기반 (충분히 부팅마다 달라짐)
        try:
            with open("/proc/uptime", "r") as f:
                up = float((f.read().split() or ["0"])[0])
            # 현재시각 - 업타임을 정수로 → 부팅시각계 근사치
            return f"upt_{int(time.time() - up)}"
        except Exception:
            return f"now_{int(time.time())}"

def _ensure_dir(p):
    d = os.path.dirname(p)
    try: os.makedirs(d, exist_ok=True)
    except Exception: pass

def _already_ran_this_boot() -> bool:
    cur = _read_boot_id()
    try:
        with open(HEALTH_MARKER, "r") as f:
            saved = f.read().strip().splitlines()[0]
        return saved == cur
    except Exception:
        return False

def _scale_01(x, lo, hi):
    """[lo, hi] 구간을 0~1로 정규화"""
    try:
        v = float(x)
    except Exception:
        return 0.0
    if hi == lo:
        return 0.0
    t = (v - lo) / (hi - lo)
    return max(0.0, min(1.0, t))

def _pct01(x):
    return int(round(100 * max(0.0, min(1.0, float(x)))))

def _compute_driver_feel():
    """
    현재 Params + DRIVER_PROFILE + 최근 브레이크 빈도를 종합해
    운전자 체감을 간단 라벨/점수로 요약.
    반환:
      {
        "label": "스포티|균형형|차분/안전형",
        "tagline": "...짧은 한 줄 설명...",
        "scores": { "accel":0-100, "brake":0-100, "smoothness":0-100, "distance":0-100 },
        "basis": {...원천 값들...}
      }
    """
    p = load_params()

    # ---- Params(문자열 섞여 있으니 안전 파싱) ----
    accel_mode = str(p.get("AccelControl", "NORMAL")).upper()
    try: accel_boost = int(str(p.get("accelBoost", 0)))
    except Exception: accel_boost = 0
    try:
        accel_boost_pct = _get_user_boost_pct()
    except:
        accel_boost_pct = 0
    try: glide = float(p.get("GlideAggressiveness", 0.5))
    except Exception: glide = 0.5
    try: agility = float(p.get("AgilityBump", 0.02))
    except Exception: agility = 0.02
    try: jerk = float(p.get("JerkLimit", 2.5))
    except Exception: jerk = 2.5
    try: mintr = float(p.get("minTR", 1.3))
    except Exception: mintr = 1.3
    try: gdf = float(p.get("globalDfMod", 1.0))
    except Exception: gdf = 1.0
    dyn_gap = str(p.get("DynamicTRGap", "AUTO")).upper()

    # ---- 운전자 프로필 & 실제 브레이크 빈도 ----
    aS = _clamp01(DRIVER_PROFILE.get("accel_sens", 0.5))
    bS = _clamp01(DRIVER_PROFILE.get("brake_sens", 0.5))
    brake_score = _clamp01(BRAKE_METRICS.get("score", 0.0))

    # ---- 지표 구성 (0~1) ----
    accel_from_mode  = {"ECO":0.25, "NORMAL":0.50, "SPORT":0.80, "TRAFFIC":0.40}.get(accel_mode, 0.50)
    accel_from_boost = _scale_01(accel_boost_pct, -15, +15)
    accel_index = (0.40 * aS + 0.40 * accel_from_mode + 0.20 * accel_from_boost)

    brake_from_gdf   = _scale_01(gdf, 1.00, ABS_GDF_MAX)        # 강한 제동 성향
    brake_from_mintr = _scale_01(mintr, 1.00, ABS_MINTR_MAX)    # 넉넉한 차간 성향
    brake_index = (0.35*bS + 0.35*brake_from_gdf + 0.20*brake_from_mintr + 0.10*brake_score)

    smooth_from_glide = max(0.0, min(1.0, glide))                # 클수록 더 부드러움
    smooth_from_jerk  = 1.0 - _scale_01(jerk, 1.20, 4.00)        # 작을수록 부드러움
    smooth_index = 0.60*smooth_from_glide + 0.40*smooth_from_jerk

    dist_from_profile = {"SHORT":0.20, "MEDIUM":0.50, "LONG":0.80, "AUTO":0.60}.get(dyn_gap, 0.60)
    dist_from_mintr   = brake_from_mintr
    distance_index    = 0.60*dist_from_mintr + 0.40*dist_from_profile

    # ---- 라벨/태그라인 ----
    if accel_index >= 0.70 and brake_index <= 0.40:
        label = "스포티"
        tagline = "가속은 빠르고 제동/차간은 덜 보수적인 성향"
    elif accel_index <= 0.35 and brake_index >= 0.60:
        label = "차분/안전형"
        tagline = "가속은 부드럽고 제동·차간은 보수적으로 유지"
    else:
        label = "균형형"
        tagline = "가속·제동·차간 유지가 균형적인 설정"

    # 실제 브레이크 개입이 잦으면 코멘트 보강
    if brake_score >= 0.70 and "보수" not in tagline:
        tagline += " (실주행에서 제동 개입이 잦아 보수적 튜닝 권장)"

    return {
        "label": label,
        "tagline": tagline,
        "scores": {
            "accel":      _pct01(accel_index),
            "brake":      _pct01(brake_index),
            "smoothness": _pct01(smooth_index),
            "distance":   _pct01(distance_index),
        },
        "basis": {
            "accel_mode": accel_mode,
            "accel_boost": accel_boost,
            "glide": glide,
            "agility": agility,
            "jerk": jerk,
            "minTR": mintr,
            "globalDfMod": gdf,
            "dyn_gap": dyn_gap,
            "profile": dict(DRIVER_PROFILE),
            "brake_freq_score": brake_score,
        }
    }

def _atomic_write_json(path, obj):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(obj, f)
        os.replace(tmp, path)
    except Exception as e:
        print("[SAFE] atomic write fail:", e)

def _snapshot_params_for(keys):
    cur = load_params()
    snap = {k: cur.get(k) for k in keys}
    snap["_ts"] = time.time()
    return snap

def _restore_params(snap):
    if not isinstance(snap, dict):
        return False
    data = load_params()
    for k, v in snap.items():
        if k.startswith("_"):
            continue
        # 파일+Params 동시 반영(가능한 키만)
        data[k] = v
        try:
            put_param_safe(k, v)  # ★ 변경: bytes/미지원키 안전 put
        except Exception:
            pass
    save_params(data)
    return True

def _get_speed_kmh():
    try:
        return float(get_last_gps_copy().get("speed") or 0.0)
    except Exception:
        return 0.0

def _boost_when_stopped(ped: dict) -> dict:
    out = dict(ped or {})
    # 단계 강제 삭제. 출발성은 저크/민첩으로만 보장
    try:
        j = float(out.get("JerkLimit", 2.5))
    except Exception:
        j = 2.5
    if j < 1.80:
        out["JerkLimit"] = "1.80"
    return out

def _stall_guard_after_apply(start_ts, snapshot_keys):
    """적용 후 일정 시간 내 속도가 안 오르면 자동 롤백."""
    deadline = start_ts + STALL_GUARD_WINDOW_S
    ever_moved = False
    while time.time() < deadline:
        v = _get_speed_kmh()
        if v >= STALL_GUARD_SPEED_KMH:
            ever_moved = True
            break
        time.sleep(0.5)

    if ever_moved:
        print("[SAFE] stall-guard: ok (vehicle moved)")
        return

    # 스톨로 간주 → 롤백
    try:
        with open(ROLLBACK_FILE, "r") as f:
            snap = json.load(f)
    except Exception:
        snap = None

    if snap:
        print("[SAFE] stall-guard: rolling back to previous params")
        _restore_params(snap)
        try:
            # 루프 방지: 프로파일을 custom으로 돌려놓기
            put_param_safe("currentProfile", "custom")
        except Exception:
            pass
    else:
        print("[SAFE] stall-guard: snapshot not found; nothing to rollback")

def _write_marker():
    _ensure_dir(HEALTH_MARKER)
    try:
        with open(HEALTH_MARKER, "w") as f:
            f.write(_read_boot_id() + "\n")
            # ↓ 여기만 교체(현지 시간대 ISO)
            f.write(datetime.now(KST).isoformat() + "\n")
    except Exception as e:
        print("[HC] marker write error:", e)

# ========================== 부팅 레포트 =========================== #
BOOT_REPORT_DIR = "/data/openpilot/boot_reports"   # ← 추가

# ( _read_boot_id(), _atomic_write_json() 가 정의된 *뒤쪽*에 이 함수 전체를 붙여 넣기)
def collect_boot_report():
    os.makedirs(BOOT_REPORT_DIR, exist_ok=True)
    boot_id = _read_boot_id()
    now = datetime.now(KST).strftime("%Y%m%d-%H%M%S")
    rep = {
        "ts": datetime.now(KST).isoformat(),
        "boot_id": boot_id,
        "bootreason": None,
        "uptime_s": None,
        "heartbeat_age_s": None,
        "battery": {},
        "thermal": [],
        "pstore_head": {},
    }
    def _read(path):
        try:
            with open(path) as f: return f.read().strip()
        except Exception:
            return None

    # bootreason (있을 때만)
    try:
        import subprocess, shlex
        def _sh(cmd):
            return subprocess.check_output(shlex.split(cmd), timeout=2).decode("utf-8","ignore").strip()
        rep["bootreason_all"] = {}
        for k in ("ro.boot.bootreason","sys.boot.reason","sys.boot.reason.last"):
            try: rep["bootreason_all"][k] = _sh(f"getprop {k}")
            except Exception: pass
        rep["bootreason"] = rep.get("bootreason_all", {}).get("ro.boot.bootreason")
    except Exception:
        pass

    # uptime
    try:
        with open("/proc/uptime") as f:
            rep["uptime_s"] = float((f.read().split() or ["0"])[0])
    except Exception:
        pass

    # 마지막 하트비트 파일 시각과의 간격
    try:
        st = os.stat(HEARTBEAT_FILE)
        rep["heartbeat_age_s"] = max(0, time.time() - st.st_mtime)
    except Exception:
        rep["heartbeat_age_s"] = None

    # 배터리/전원
    rep["battery"] = {
        "voltage_now": _read("/sys/class/power_supply/battery/voltage_now"),
        "current_now": _read("/sys/class/power_supply/battery/current_now"),
        "temp":        _read("/sys/class/power_supply/battery/temp"),
        "status":      _read("/sys/class/power_supply/battery/status"),
    }

    # thermal zones
    try:
        tz_root = "/sys/class/thermal"
        for z in sorted([p for p in os.listdir(tz_root) if p.startswith("thermal_zone")]):
            rep["thermal"].append({
                "zone": z,
                "type": _read(f"{tz_root}/{z}/type"),
                "temp": _read(f"{tz_root}/{z}/temp"),
            })
    except Exception:
        pass

    # pstore 헤드
    try:
        pstore = "/sys/fs/pstore"
        if os.path.isdir(pstore):
            for f in os.listdir(pstore):
                full = os.path.join(pstore, f)
                try:
                    with open(full, "rb") as fd:
                        rep.setdefault("pstore_head", {})[f] = fd.read(4096).decode("utf-8","ignore")
                except Exception:
                    pass
    except Exception:
        pass

    # 저장
    path = os.path.join(BOOT_REPORT_DIR, f"{now}_{boot_id}.json")
    _atomic_write_json(path, rep)
    return path
# ================================================================ #
def _start_monitor_bg() -> int:
    if not os.path.isfile(MONITOR_SCRIPT):
        raise FileNotFoundError(MONITOR_SCRIPT)
    try:
        st = os.stat(MONITOR_SCRIPT)
        if (st.st_mode & 0o111) == 0:
            os.chmod(MONITOR_SCRIPT, 0.755)
    except Exception as e:
        print("[HC] chmod warn:", e)

    # 백그라운드 분리 실행 (표준입출력 닫기)
    proc = subprocess.Popen(
        [SHELL_BIN, MONITOR_SCRIPT],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        close_fds=True,
        cwd="/" if os.path.isdir("/") else None,
        preexec_fn=os.setsid,
        env=dict(os.environ, LANG="C", LC_ALL="C"),
    )
    return proc.pid

# ------------------ 전역 변수 ------------------
sm = messaging.SubMaster(['controlsState'])
_latest_is_highway = False  # 항상 boolean
_latest_is_engineBrake = False

latest_traffic = {"features": []}
# --- GPS 공유 상태 + 락 ---
GPS_LOCK = threading.RLock()
last_gps_status = {"lat": None, "lon": None, "speed": 0.0, "ts": 0.0, "heading": None}  # ★ heading 추가

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
TMAP_RG_URL  = "https://apis.openapi.sk.com/tmap/geo/reversegeocoding"  # ★ 추가: 역지오코딩
TRAFFIC_UPDATE_INTERVAL_MS = 60_000    # 2분주기 교통 정보 가져온다.
ZOOM_LEVEL = 14
GPS_PORT = 11123
PARAM_FILE = "/data/params.json"

# ★★★ GPS 수신 타임아웃(초) — 이 시간 동안 새 NMEA가 없으면 모든 GPS 값을 null 로 리셋
GPS_NO_SIGNAL_TIMEOUT_S = 3

save_lock = threading.Lock()
app = Flask(__name__)
params = Params()

# ---- Params.put 호환 래퍼 (bytes 인코딩 + 키 화이트리스트) ----
PARAMS_WHITELIST = {
    "AccelControl","DynamicTRGap","minTR","globalDfMod","accelBoost",
    "AgilityBump","GlideAggressiveness","JerkLimit","currentProfile",
    "DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban",
    "EngineBrakeLevel","DistanceAdvanceRatio", "AccelBoost",
}

def put_param_safe(key: str, value) -> bool:
    # 빌드에 따라 미지원 키일 수 있음 → 파일 저장만 하고 조용히 리턴
    if key not in PARAMS_WHITELIST:
        return False
    try:
        # 많은 빌드에서 bytes 요구
        params.put(key, str(value).encode("utf-8"))
        return True
    except Exception as e:
        try:
            if isinstance(e, (bytes, bytearray)) and e.decode("utf-8", "ignore") == key:
                return False
        except Exception:
            pass
        print("[Params.put warn]", key, e)
        return False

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
    "currentProfile":      "custom",

    # ★ DynTR/게이트/게인/ΔTR 캡 (다른 모듈이 소비할 수 있도록 Params에 저장)
    "DynTR_TTCGateS":      "3.50",
    "DynTR_THWGain":       "1.00",
    "DynTR_TTCGain":       "1.00",
    "DynTR_MaxDeltaHW":    "1.20",
    "DynTR_MaxDeltaUrban": "0.80",

    "EngineBrakeLevel": 0,  # 0~3, 기본 0
    "DistanceAdvanceRatio": 0, # ▼ -20 ~ +20 (기본 0 = 변화 없음) [단위: %포인트]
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

# ✅ 추가: 현재 GPS 신호가 살아있는지 확인(최근값/타임스탬프 기준)
def has_gps_signal(max_age_s=GPS_NO_SIGNAL_TIMEOUT_S):
    with GPS_LOCK:
        lat = last_gps_status.get("lat")
        lon = last_gps_status.get("lon")
        ts  = last_gps_status.get("ts") or 0.0
    if lat is None or lon is None:
        return False
    # ts가 있고, 너무 오래됐다면 신호 없음으로 간주
    return (time.time() - ts) <= float(max_age_s)

def _clamp_float(val, lo, hi, digits=2):
    try:
        v = float(val)
    except Exception:
        v = float(lo)
    v = max(lo, min(hi, v))
    fmt = "{:." + str(digits) + "f}"
    return fmt.format(v)

def _clamp01(x):
    try:
        x = float(x)
    except Exception:
        return 0.0
    if x < 0.0: return 0.0
    if x > 1.0: return 1.0
    return x

def _lerp(a, b, t): return a + (b - a) * _clamp01(t)

def _get_user_boost_pct():
    """항상 퍼센트(–20~+20)로 반환. 이제 accelBoost를 부호 허용으로 직독."""
    p = load_params()
    try:
        v = int(float(p.get("accelBoost", 0)))
    except Exception:
        v = 0
    return max(-20, min(20, v))


def set_last_gps(lat, lon, speed, heading=None):  # ★ heading 인자 추가
    """딕셔너리 '재할당' 대신 '키 갱신'만 수행(스레드 안전)."""
    with GPS_LOCK:
        last_gps_status["lat"] = lat
        last_gps_status["lon"] = lon
        last_gps_status["speed"] = speed
        last_gps_status["ts"] = time.time()
        if heading is not None:  # ★ 전달됐을 때만 갱신
            try:
                last_gps_status["heading"] = float(heading) % 360.0
            except Exception:
                last_gps_status["heading"] = None

def get_last_gps_copy():
    with GPS_LOCK:
        return dict(last_gps_status)

# ★ 추가: 세그먼트의 idx에서 국부 진행방위(0~360°, 북=0)
def _seg_bearing_for_idx(seg, idx):
    if not seg or idx is None or len(seg) < 2:
        return None
    if idx < len(seg) - 1:
        a, b = seg[idx], seg[idx+1]
    else:
        a, b = seg[idx-1], seg[idx]
    # seg의 좌표는 [lon, lat]
    return bearing_between(a[1], a[0], b[1], b[0])

# --- Dong label tuning ---
LOCAL_NAMING_RANGE_M = 120  # 앞/뒤로 이 거리만큼 따라가 이름 산출 (경계 흔들림 완화)

DONG_OVERRIDE_FILE = "/data/openpilot/selfdrive/webui/dong_overrides.json"
_DONG_OVERRIDES = None

def _load_dong_overrides():
    global _DONG_OVERRIDES
    if _DONG_OVERRIDES is not None:
        return _DONG_OVERRIDES
    try:
        with open(DONG_OVERRIDE_FILE, "r") as f:
            _DONG_OVERRIDES = json.load(f) or []
    except Exception:
        _DONG_OVERRIDES = []
    return _DONG_OVERRIDES

def _override_name(lon, lat):
    """bbox 매칭시 name 강제 반환. 없으면 None"""
    try:
        for o in _load_dong_overrides():
            bbox = o.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            minlon, minlat, maxlon, maxlat = map(float, bbox)
            if minlon <= lon <= maxlon and minlat <= lat <= maxlat:
                nm = (o.get("name") or "").strip()
                if nm:
                    return nm
    except Exception:
        pass
    return None

# ★ 추가: 폴리라인을 따라 앞/뒤로 limit_m까지 "걷기"
def _walk_along_polyline(seg, start_idx, step, limit_m=250):
    """
    seg: [[lon,lat], ...]
    start_idx: 시작 정점 인덱스
    step: +1(정방향), -1(역방향)
    limit_m: 목표 거리 (m)
    return: (마지막 인덱스, [lon,lat])
    """
    if not seg or start_idx is None:
        return start_idx, None
    i = max(0, min(len(seg)-1, int(start_idx)))
    cur = seg[i]
    acc = 0.0
    while True:
        j = i + step
        if j < 0 or j >= len(seg):
            return i, cur
        nxt = seg[j]
        d = haversine(cur[1], cur[0], nxt[1], nxt[0])  # haversine(lat1,lon1,lat2,lon2)
        acc += d
        i = j
        cur = nxt
        if acc >= float(limit_m):
            return i, cur

# ★ 신규: 세그먼트 위의 점(앞쪽 ahead_m)으로 스냅

def _snap_on_segment(seg, idx, forward_step, ahead_m=0):
    """
    세그먼트의 idx 지점(또는 그 앞 ahead_m 지점)으로 스냅한 (lon, lat)을 반환.
    """
    if not seg or idx is None:
        return None, None
    i = max(0, min(len(seg)-1, int(idx)))
    lon, lat = seg[i][0], seg[i][1]
    if ahead_m and ahead_m > 0:
        _, f = _walk_along_polyline(seg, i, forward_step, ahead_m)
        if f:
            lon, lat = f[0], f[1]
    return lon, lat


def meters_between(lat1, lon1, lat2, lon2):
    """짧은 구간 근사. 위경도 없으면 0m 반환(불필요한 전송 방지)."""
    if None in (lat1, lon1, lat2, lon2):
        return 0.0
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians((lat1 + lat2) / 2.0))
    dx = (lon2 - lon1) * m_per_deg_lon
    dy = (lat2 - lat1) * m_per_deg_lat
    return math.hypot(dx, dy)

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

def bearing_between(lat1, lon1, lat2, lon2):  # ★ 추가: 방위 계산(0~360)
    if None in (lat1, lon1, lat2, lon2): return None
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    λ1, λ2 = math.radians(lon1), math.radians(lon2)
    y = math.sin(λ2-λ1) * math.cos(φ2)
    x = math.cos(φ1)*math.sin(φ2) - math.sin(φ1)*math.cos(φ2)*math.cos(λ2-λ1)
    θ = math.degrees(math.atan2(y, x))
    return (θ + 360.0) % 360.0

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
    if lat is not None and lon is not None:
        return lat, lon
    # ★ 부팅 직후/예외 상황 폴백: 마지막 성공 결과의 좌표 사용
    if _last_result.get("lat") is not None and _last_result.get("lon") is not None:
        return _last_result["lat"], _last_result["lon"]
    return (None, None)

# ------------------ SubMaster ------------------
def sm_updater():
    global _latest_is_highway
    global _latest_is_engineBrake
    while True:
        try:
            sm.update(0)  # 논블록킹
            if sm.updated.get('controlsState'):
                try:
                    _latest_is_highway = bool(getattr(sm['controlsState'], 'isHighway', False))
                    _latest_is_engineBrake = bool(getattr(sm['controlsState'], 'engineBrake', False))
                except Exception:
                    _latest_is_highway = False
                    _latest_is_engineBrake = False
        except Exception as e:
            print("[SM Error]", e)
        time.sleep(0.05)  # 20Hz 정도

def get_is_highway():
    # ★ 캐시 우선(업데이트 플래그에 묶여 잘못 False 되는 문제 방지)
    try:
        return bool(_latest_is_highway)
    except Exception:
        return False

def get_is_engineBrake():
    # 최신 업데이트 여부와 무관하게 캐시된 값을 우선 돌려주자
    try:
        return bool(_latest_is_engineBrake)
    except Exception:
        return False

# ------------------ GPS Listener ------------------
def gps_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", GPS_PORT))
    sock.setblocking(False)
    last_received_time = 0
    print(f"[GPS] Listening on UDP port {GPS_PORT}...")

    prev_lat, prev_lon = None, None  # ★ 이전 좌표(heading 추정용)
    prev_speed = None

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

                    # ★ heading: NMEA 코스(부분 8) 우선, 없으면 이동벡터로 추정
                    heading = None
                    try:
                        if parts[8]:
                            heading = float(parts[8]) % 360.0
                    except Exception:
                        heading = None
                    if heading is None and prev_lat is not None and prev_lon is not None and lat and lon:
                        if meters_between(prev_lat, prev_lon, lat, lon) >= 2.0:
                            heading = bearing_between(prev_lat, prev_lon, lat, lon)

                    set_last_gps(
                        round(lat, 6) if lat is not None else None,
                        round(lon, 6) if lon is not None else None,
                        speed_kmh,
                        heading  # ★
                    )
                    prev_lat, prev_lon = lat, lon
                    last_received_time = time.time()
                    prev_speed = speed_kmh
        except BlockingIOError:
            pass
        except Exception as e:
            # ★ 수신 실패: 모든 GPS 필드를 null 로 초기화
            set_last_gps(None, None, None, None)
            print(f"[GPS] Error: {e}")

        # ★ 타임아웃: NMEA가 일정 시간 없으면 모두 null 로 리셋
        if time.time() - last_received_time > GPS_NO_SIGNAL_TIMEOUT_S:
            set_last_gps(None, None, None, None)

        time.sleep(0.05)  # 20Hz

# ------------------ 주행 메트릭(브레이크 빈도) ------------------
def driving_metrics_updater():
    """
    GPS 속도 기반으로 급감속 이벤트(≈ 운전자 브레이크 개입 추정)를 탐지.
    - a_thresh = -1.8 m/s^2 이하를 급감속으로 간주
    - 쿨다운 1.5 s
    - 5분 윈도우에서 분당 빈도 환산
    """
    last_v = None
    last_t = None
    cooldown_until = 0.0
    A_THRESH = -1.8  # m/s^2
    COOLDOWN = 1.5   # s
    WINDOW_S = 300.0 # 5 min

    while True:
        cur = get_last_gps_copy()
        v_ms = float(cur.get("speed") or 0.0) / 3.6
        now  = time.time()

        if last_v is not None and last_t is not None:
            dt = max(0.05, now - last_t)
            a  = (v_ms - last_v) / dt
            if (a <= A_THRESH) and (now >= cooldown_until) and v_ms > 0.5:
                BRAKE_METRICS["events_5m"].append(now)
                cooldown_until = now + COOLDOWN

        # purge old
        while BRAKE_METRICS["events_5m"] and (now - BRAKE_METRICS["events_5m"][0] > WINDOW_S):
            BRAKE_METRICS["events_5m"].popleft()

        # 빈도(분당)
        freq_per_min = (len(BRAKE_METRICS["events_5m"]) / (WINDOW_S / 60.0))
        BRAKE_METRICS["freq_per_min"] = round(freq_per_min, 3)
        # 스코어 정규화: 분당 1회 이상이면 1.0에 수렴
        BRAKE_METRICS["score"] = max(0.0, min(1.0, freq_per_min / 1.0))

        last_v = v_ms
        last_t = now
        time.sleep(0.10)  # 10Hz

# ------------------ TMap Traffic ------------------
# 전역 세션 하나 생성, 스레드세이프 보장
_thread_local = threading.local()

def http_session():
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429,500,502,503,504])
        adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
        s.mount("http://", adapter); s.mount("https://", adapter)
        _thread_local.session = s
    return s

def fetch_traffic(lat, lon):
    url = (f"https://apis.openapi.sk.com/tmap/traffic"
           f"?version=1&centerLat={lat}&centerLon={lon}"
           f"&trafficType=AUTO&radius=4&zoomLevel={ZOOM_LEVEL}")
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    # (연결 3초, 응답 8초)로 분리 타임아웃
    r = http_session().get(url, headers=headers, timeout=(3, 8))
    r.raise_for_status()
    return r.json()

# ★ 추가: 응답 properties에서 노드명 뽑기 (폭넓은 키 지원)
def _pick_node_names_from_props(props):
    def first_non_empty(*vals):
        for v in vals:
            if v is None:
                continue
            s = str(v).strip()
            if s:
                return s
        return None
    startNodeName = first_non_empty(
        props.get("startNodeName"), props.get("start_node_name"), props.get("start_name"), props.get("startNm"),
        props.get("fromNodeName"),  props.get("from_node_name"),  props.get("from_name"), props.get("fromName"),
        (props.get("startNode") or {}).get("name"), (props.get("fromNode") or {}).get("name"),
        props.get("s_name"), props.get("sName")
    )
    endNodeName = first_non_empty(
        props.get("endNodeName"), props.get("end_node_name"), props.get("end_name"), props.get("endNm"),
        props.get("toNodeName"),  props.get("to_node_name"),  props.get("to_name"), props.get("toName"),
        (props.get("endNode") or {}).get("name"), (props.get("toNode") or {}).get("name"),
        props.get("e_name"), props.get("eName")
    )
    return startNodeName, endNodeName

# 기존: 간단 이름 캐시
@lru_cache(maxsize=512)
def _reverse_geocode_cached(lon_r, lat_r):
    # ✅ 추가: GPS 신호 없으면 T맵 호출 금지
    if not has_gps_signal():
        return None

    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    params = {
        "coordType": "WGS84GEO",
        "addressType": "A10",
        "lon": lon_r,
        "lat": lat_r,
    }
    for _ in range(2):  # 가벼운 재시도 2회
        try:
            r = http_session().get(TMAP_RG_URL, headers=headers, params=params, timeout=(3, 3))
            r.raise_for_status()
            j = r.json() or {}
            info = j.get("addressInfo") or {}
            # 선호 순서 + 추가 폴백
            name = (
                info.get("adminDong") or
                info.get("legalDong") or
                info.get("dong") or
                info.get("roadName") or
                info.get("fullAddress")
            )
            if name and str(name).strip():
                return str(name).strip()
        except Exception:
            pass
    return None


# === 변경: 라운딩 정밀도 동적 적용 ===
def reverse_geocode_name(lon, lat, round_digits=None):
    if lon is None or lat is None:
        return None
    if round_digits is None:
        round_digits = RG_ROUND_DIGITS_HW if get_is_highway() else RG_ROUND_DIGITS_URBAN
    return _reverse_geocode_cached(round(float(lon), round_digits), round(float(lat), round_digits))

# ★ 통합: 역지오코딩 '풀정보' 캐시 + 동 추출/다수결 유틸
@lru_cache(maxsize=4096)
def _reverse_geocode_info_cached(lon_r, lat_r):
    # ✅ 추가: GPS 신호 없으면 T맵 호출 금지
    if not has_gps_signal():
        return {}

    try:
        headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
        params = {
            "coordType": "WGS84GEO",
            "addressType": "A10",
            "lon": lon_r,
            "lat": lat_r,
        }
        r = http_session().get(TMAP_RG_URL, headers=headers, params=params, timeout=(3, 3))
        r.raise_for_status()
        j = r.json() or {}
        info = j.get("addressInfo") or {}
        return {
            "legalDong": info.get("legalDong"),
            "adminDong": info.get("adminDong") or info.get("dong"),
            "roadName":  info.get("roadName"),
            "fullAddress": info.get("fullAddress"),
        }
    except Exception:
        return {}

def reverse_geocode_info(lon, lat, round_digits=None):
    if lon is None or lat is None:
        return {}
    if round_digits is None:
        round_digits = RG_ROUND_DIGITS_HW if get_is_highway() else RG_ROUND_DIGITS_URBAN
    return _reverse_geocode_info_cached(round(float(lon), round_digits),
                                        round(float(lat), round_digits))

def _pick_best_dong(info_dict):
    # ★ 행정동 우선(그다음 법정동)
    a = (info_dict or {}).get("adminDong")
    l = (info_dict or {}).get("legalDong")
    for v in (a, l):
        if v and isinstance(v, str) and v.strip():
            return v.strip()
    return None

def _dong_at(lon, lat):
    """오버라이드 우선 적용 뒤 역지오코딩."""
    if lon is None or lat is None:
        return None
    ov = _override_name(float(lon), float(lat))
    if ov:
        return ov
    info = reverse_geocode_info(lon, lat)
    return _pick_best_dong(info)

def _dong_majority_along(seg, base_idx, forward_step, base_lon, base_lat):
    """
    폴리라인을 따라 ±지점들의 '동'을 수집해 다수결.
    (변경) 샘플 거리: ±40/100/200m
    """
    # 0m는 현위치
    coords = [(base_lon, base_lat)]

    # ±40/100/200 m (경계 튐 완화)
    for d in RG_MAJ_DIST:
        # 앞쪽
        _, f = _walk_along_polyline(seg, base_idx,  forward_step,  d)
        # 뒤쪽
        _, b = _walk_along_polyline(seg, base_idx, -forward_step,  d)
        if b: coords.append((b[0], b[1]))
        if f: coords.append((f[0], f[1]))

    votes = []
    for lo, la in coords:
        nm = _dong_at(lo, la)
        if nm: votes.append(nm)

    if not votes:
        return None

    # 다수결
    best, cnt = None, 0
    for v in set(votes):
        c = votes.count(v)
        if c > cnt:
            best, cnt = v, c

    # 동률이면 현위치 동 우선
    here = _dong_at(base_lon, base_lat)
    if here and votes.count(here) == cnt:
        return here
    return best

def _dominant_dong(*dongs):
    cand = [d for d in dongs if d]
    if not cand:
        return None
    best, cnt = None, 0
    for d in set(cand):
        c = cand.count(d)
        if c > cnt:
            best, cnt = d, c
    return best or cand[0]

# --- CPU usage helpers (lightweight) -----------------------------------
def _read_proc_stat():
    """Returns (idle_all, total) from /proc/stat or None if not available."""
    try:
        with open("/proc/stat", "r") as f:
            line = f.readline()
        parts = line.split()
        if not parts or parts[0] != "cpu":
            return None
        nums = list(map(int, parts[1:]))
        # user nice system idle iowait irq softirq steal guest guest_nice ...
        user=nums[0] if len(nums)>0 else 0
        nice=nums[1] if len(nums)>1 else 0
        system=nums[2] if len(nums)>2 else 0
        idle=nums[3] if len(nums)>3 else 0
        iowait=nums[4] if len(nums)>4 else 0
        irq=nums[5] if len(nums)>5 else 0
        softirq=nums[6] if len(nums)>6 else 0
        steal=nums[7] if len(nums)>7 else 0
        idle_all = idle + iowait
        non_idle = user + nice + system + irq + softirq + steal
        total = idle_all + non_idle
        return (idle_all, total)
    except Exception:
        return None

def _cpu_metrics(proc_t0, wall_t0, sys0):
    """
    Returns (proc_core_pct, proc_total_pct, sys_pct).
    - proc_core_pct: 한 코어=100% 기준 프로세스 사용률
    - proc_total_pct: 모든 코어 합산=100% 기준 프로세스 사용률
    - sys_pct: 시스템 전체 CPU 사용률
    """
    wall_dt = max(1e-6, time.perf_counter() - wall_t0)
    proc_dt = max(0.0, time.process_time() - proc_t0)
    ncpu = os.cpu_count() or 1

    # 한 코어 100% 기준(리눅스 top의 per-process %CPU와 유사; 멀티스레드면 100%↑ 가능)
    proc_core_pct = (proc_dt / wall_dt) * 100.0
    # 모든 코어 총합 100% 기준(멀티코어에서도 최대 100)
    proc_total_pct = (proc_dt / wall_dt) * 100.0 / ncpu
    if proc_total_pct > 100.0: proc_total_pct = 100.0

    # 시스템 전체 CPU: /proc/stat 델타
    sys_pct = None
    try:
        sys1 = _read_proc_stat()
        if sys0 and sys1:
            idle0, tot0 = sys0; idle1, tot1 = sys1
            d_idle = max(0, idle1 - idle0); d_tot = max(1, tot1 - tot0)
            sys_pct = (1.0 - (d_idle / d_tot)) * 100.0
    except Exception:
        sys_pct = None

    return round(proc_core_pct, 1), round(proc_total_pct, 1), (round(sys_pct, 1) if sys_pct is not None else None)

# ----- 내부 상태 캐시 -----
_last_result = {"ts": 0.0, "lat": None, "lon": None, "payload": None}
_dong_cache = {}          # (lon,lat)->dong 문자열 캐시(라운딩 키)
_name_cache = {}          # (poly_id, idx, fwd)->(start,end,dominant) 캐시(선택)

# ----- 도우미: 근사 거리(소구면 equirectangular) -----
def _approx_dist_m(lat1, lon1, lat2, lon2):
    # 위경도 (deg) → 근사 m; 소구간에서 하버사인보다 빠름
    DEG2RAD = math.pi/180.0
    x = (lon2 - lon1) * DEG2RAD * math.cos((lat1 + lat2) * 0.5 * DEG2RAD)
    y = (lat2 - lat1) * DEG2RAD
    return 6371000.0 * math.sqrt(x*x + y*y)

def _round_key(x, nd=4):  # 캐시 키 간단 라운딩
    return None if x is None else round(float(x), nd)

def _segment_representative(seg):
    # 대표점: 빠르게 first/last 평균(centroid보다 저렴)
    if not seg: return None
    a = seg[0]; b = seg[-1]
    # seg의 point는 [lon,lat] 또는 [x,y] 가정
    lon = (a[0]+b[0]) * 0.5
    lat = (a[1]+b[1]) * 0.5
    return (lat, lon)

def _decide_stride(dist_m):
    if dist_m <= 300: return STRIDE_NEAR_M
    if dist_m <= 900: return STRIDE_MID_M
    return STRIDE_FAR_M

def _segment_min_dist_strided(seg, lat, lon, stride_m, max_pts=MAX_POINTS_PER_SEG):
    # 폴리라인 점들 간격을 stride_m 근사로 샘플링하여 최소 거리 계산
    # seg: [[lon,lat], ...]
    if not seg: return float('inf'), None, None
    n = len(seg)
    if n == 1:
        p = seg[0]
        return _approx_dist_m(lat, lon, p[1], p[0]), 0, p

    # 누적거리 기반 샘플링
    sampled = []
    last = seg[0]
    sampled.append((0, last))
    walked = 0.0
    for i in range(1, n):
        cur = seg[i]
        d = _approx_dist_m(last[1], last[0], cur[1], cur[0])
        walked += d
        if walked >= stride_m:
            sampled.append((i, cur))
            walked = 0.0
            if len(sampled) >= max_pts: break
        last = cur
    if sampled[-1][0] != n-1:
        sampled.append((n-1, seg[-1]))

    best = float('inf'); best_idx = None; best_pt = None
    for idx, p in sampled:
        d = _approx_dist_m(lat, lon, p[1], p[0])
        if d < best:
            best = d; best_idx = idx; best_pt = p
        # 조기 중단: 매우 근접하면 더 볼 필요 없음
        if best <= 6.0: break
    return best, best_idx, best_pt

def _select_candidates(features, lat, lon, topk=CANDIDATE_TOPK, radius_m=CANDIDATE_RADIUS_M):
    # 각 feature에서 간단 대표점 하나만 추려 coarse distance 계산 → 상위 K만 반환
    # geometry->coordinates 는 segments_from_coords 로 분해 가정
    cand = []
    for f in features:
        props = f.get("properties", {}) or {}
        geom  = f.get("geometry", {}) or {}
        coords_list = segments_from_coords(geom.get("coordinates", []))
        if not coords_list: continue
        # 여러 세그 중 대표점 하나만 빠르게
        rep = _segment_representative(coords_list[0])
        if not rep: continue
        d = _approx_dist_m(lat, lon, rep[0], rep[1])
        if d <= radius_m:
            cand.append((d, f, coords_list))
    if not cand: return []
    cand.sort(key=lambda x: x[0])
    return cand[:topk]

def _maybe_reuse_result(lat, lon):
    now = time.time()
    lr  = _last_result
    if lr["payload"] is None: return None
    if (now - lr["ts"]) > REUSE_WINDOW_S: return None
    if lr["lat"] is None or lr["lon"] is None: return None
    if _approx_dist_m(lat, lon, lr["lat"], lr["lon"]) > MIN_MOVE_M: return None
    return lr["payload"]

def _store_last(lat, lon, payload):
    _last_result["ts"]  = time.time()
    _last_result["lat"] = lat
    _last_result["lon"] = lon
    _last_result["payload"] = payload

def _adaptive_interval(veh_speed_mps):
    if veh_speed_mps is None: return ADAPT_MAX_INTERVAL_S
    if veh_speed_mps >= SPEED_FAST_THRESHOLD: return ADAPT_MIN_INTERVAL_S
    if veh_speed_mps <= SPEED_SLOW_THRESHOLD: return ADAPT_MAX_INTERVAL_S
    # 선형 보간
    r = (veh_speed_mps - SPEED_SLOW_THRESHOLD) / (SPEED_FAST_THRESHOLD - SPEED_SLOW_THRESHOLD)
    return ADAPT_MAX_INTERVAL_S + (ADAPT_MIN_INTERVAL_S - ADAPT_MAX_INTERVAL_S) * max(0.0, min(1.0, r))

# ----------------------- Producer / Consumer ------------------------
_fetch_q   = queue.Queue(maxsize=1)   # 최신만 유지 (덮어쓰기)
_result_q  = queue.Queue(maxsize=1)

def traffic_fetcher(stop_evt):
    """HTTP fetch 전담(저우선). 간격은 '밀리초'로만 해석한다."""
    try:
        os.nice(10)
    except Exception:
        pass

    # === 설정: 밀리초 단위 (기본 120000ms = 2분) ===
    STRICT_MS = True  # True면 값은 반드시 ms로만 해석(120000=120초). 실수로 120 같은 초 입력을 막음.
    _interval_cfg = globals().get("TRAFFIC_UPDATE_INTERVAL_MS", 120_000)
    try:
        interval_ms = int(float(_interval_cfg))
    except Exception:
        interval_ms = 120_000
    if not STRICT_MS and interval_ms < 1_000:
        interval_ms *= 1_000  # (옵션) 초→ms 보정. STRICT_MS=True면 미사용.

    # 이동 트리거를 쓰고 싶으면 True로(기본은 '정확히 간격'만)
    USE_MOVE_TRIGGER = False
    MOVE_THRESH_M = 20.0

    # 시간을 ms로 다룬다
    tmono_ms = lambda: time.monotonic_ns() // 1_000_000

    last_latlon = (None, None)
    last_fetch_ms = tmono_ms() - interval_ms  # 시작 직후 1회 바로 수행되도록
    prev_fetch_ms = None

    while not stop_evt.is_set():

        # ✅ 추가: 신호 없으면 대기/스킵 (get_current_gps() 폴백 좌표도 쓰지 않음)
        if not has_gps_signal():
            if stop_evt.wait(1.0):
                break
            continue

        # ✅ 추가: 프로파일이 티맵이 아니면 통신 금지
        if not is_tmap_traffic_profile():
            if stop_evt.wait(1.0):
                break
            continue

        lat, lon = get_current_gps()
        if lat is None or lon is None:
            if stop_evt.wait(1.0):
                break
            continue

        now_ms = tmono_ms()

        moved_enough = False
        if USE_MOVE_TRIGGER:
            moved_enough = (
                last_latlon[0] is None
                or _approx_dist_m(lat, lon, last_latlon[0], last_latlon[1]) >= MOVE_THRESH_M
            )

        aged_out = (now_ms - last_fetch_ms) >= interval_ms

        if not (moved_enough or aged_out):
            # 남은 시간(ms)을 계산해 최대 1000ms까지만 쪼개어 대기
            wait_left_ms = (last_fetch_ms + interval_ms) - now_ms
            wait_for_s = max(0.0, min(1.0, wait_left_ms / 1000.0))
            if stop_evt.wait(wait_for_s):
                break
            continue

        # === Fetch ===
        t0 = time.perf_counter()
        try:
            data = fetch_traffic(lat, lon)
            fetch_ms = int((time.perf_counter() - t0) * 1000)
            reason = "interval" if aged_out else "move"
        except Exception as e:
            fetch_ms = int((time.perf_counter() - t0) * 1000)
            data = {"features": [], "error": str(e)}
            reason = "error"

        # feature 슬림화(안전하게)
        try:
            feats = (data or {}).get("features", []) or []
            data = {"features": _prefilter_features_for_queue(feats, lat, lon)} if feats else {"features": []}
        except Exception:
            data = {"features": []}

        # 최신만 유지
        while not _fetch_q.empty():
            try:
                _fetch_q.get_nowait()
            except queue.Empty:
                break

        # 로그/메타용 시간 계산 (모두 ms)
        prev_ms = last_fetch_ms
        last_fetch_ms = now_ms  # 성공/실패 모두 같은 주기로: 정확히 interval_ms 뒤에 재시도
        since_last_ms = 0 if prev_ms is None else max(0, now_ms - prev_ms)
        next_left_ms = max(0, (last_fetch_ms + interval_ms) - tmono_ms())

        feats_len = len(data.get("features", []) or [])

        print(
            "[TrafficFetch] ts={ts} reason={reason} lat={lat:.6f} lon={lon:.6f} "
            "fetchMs={fetch}ms intervalMs={ival}ms (~{ival_s:.2f}s) "
            "sinceLast={since}ms (~{since_s:.2f}s) nextIn={next}ms (~{next_s:.2f}s) "
            "features={feats}".format(
                ts=datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                reason=reason, lat=lat, lon=lon, fetch=fetch_ms,
                ival=interval_ms, ival_s=interval_ms/1000.0,
                since=since_last_ms, since_s=since_last_ms/1000.0,
                next=next_left_ms, next_s=next_left_ms/1000.0,
                feats=feats_len
            )
        )

        _fetch_q.put({
            "lat": lat, "lon": lon, "data": data, "fetchMs": fetch_ms,
            "ts": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
            "reason": reason,
            "intervalMs": interval_ms,
            "sinceLastMs": since_last_ms,
            # ★ 패킷 신선도 계산을 위한 monotonic 타임스탬프 추가
            "mono": time.monotonic(),
        })

        last_latlon = (lat, lon)
        _soft_housekeeping(force=False)

        # 루프 폴링(가벼운 휴식). 중단 신호 시 즉시 탈출
        if stop_evt.wait(0.5):
            break

def traffic_processor(stop_evt):
    """CPU 연산 전담(저우선/예산 가드) + 객체 정리/하우스키핑 통합."""
    import gc

    GC_HEAVY_PROC_MS = 200
    GC_HEAVY_FEATURES = 1500

    try:
        os.nice(10)
    except Exception:
        pass

    global latest_traffic
    while not stop_evt.is_set():
        loop_t0 = time.perf_counter()
        proc_t0 = time.process_time()
        sys0    = _read_proc_stat()
        wall_t0 = time.perf_counter()

        try:
            _soft_housekeeping(force=False)
        except Exception:
            pass

        # 최신 fetch 수신(없으면 잠깐 대기)
        try:
            pkt = _fetch_q.get(timeout=0.5)
        except queue.Empty:
            try:
                _soft_housekeeping(force=False)
            except Exception:
                pass
            time.sleep(0.2)
            continue

        # ==== ★ 여기부터는 반드시 패킷 좌표 사용! ====
        lat = pkt.get("lat")
        lon = pkt.get("lon")
        if lat is None or lon is None:
            # 패킷 이상 → 스킵
            time.sleep(0.2)
            continue

        fetch_mono = pkt.get("mono")
        fetch_reason = pkt.get("reason", "-")
        fetch_ms = int(pkt.get("fetchMs", 0))

        data     = pkt.get("data", {}) or {}
        features = data.get("features", []) or []
        pkt = None  # 참조 해제

        # (옵션) 스테일 패킷/위치 이탈 방지
        try:
            now_mono = time.monotonic()
            pkt_age_ms = None if fetch_mono is None else int((now_mono - fetch_mono) * 1000)
        except Exception:
            pkt_age_ms = None

        # 현재 GPS와 너무 멀어졌으면(100m↑) 패킷 폐기
        try:
            cur_lat, cur_lon = get_current_gps()
            far_away = (cur_lat is not None and cur_lon is not None and
                        _approx_dist_m(lat, lon, cur_lat, cur_lon) > 100.0)
        except Exception:
            far_away = False

        if pkt_age_ms is not None and pkt_age_ms > 3000:
            # 3초 넘게 지난 패킷은 버림(주행 중 좌표 불일치 방지)
            continue
        if far_away:
            # 현재 위치와 100m↑ 벌어지면 버림
            continue

        # 후보 축소(패킷 좌표 기준)
        t_proc0 = time.perf_counter()
        cand = _select_candidates(features, lat, lon,
                                  topk=CANDIDATE_TOPK,
                                  radius_m=CANDIDATE_RADIUS_M)

        if not cand:
            proc_ms = int((time.perf_counter() - t_proc0) * 1000)
            total_ms = int((time.perf_counter() - loop_t0) * 1000)
            p_core, p_tot, s_pct = _cpu_metrics(proc_t0, loop_t0, sys0)

            payload = {
                "features": [{
                    "speed": None,
                    "nearestSpeed": None,
                    "congestion": 0,
                    "roadType": None,
                    "updateTime": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                    "distance": None,
                    "startNodeName": "-",
                    "endNodeName": "-",
                    "localDong": "-",
                    "execMs": total_ms,
                    "fetchMs": fetch_ms,
                    "procMs": proc_ms,
                }],
                "meta": {
                    "reason": "no_candidates",
                    "fetchReason": fetch_reason,
                    "pktAgeMs": pkt_age_ms,
                    "startedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                    "fetchMs": fetch_ms, "procMs": proc_ms, "totalMs": total_ms,
                    "featuresCount": len(features),
                    "cpu": {"procCorePct": p_core, "procTotalPct": p_tot, "sysPct": s_pct}
                }
            }
            payload = _ensure_location_fields(payload, lat, lon,
                         prev_payload = latest_traffic if isinstance(latest_traffic, dict) else None)
            latest_traffic = payload
            _store_last(lat, lon, payload)

            try:
                if (total_ms > GC_HEAVY_PROC_MS) or (len(features) > GC_HEAVY_FEATURES):
                    gc.collect()
                features = None
                cand = None
                _soft_housekeeping(force=False)
            except Exception:
                pass

            # 속도 기반 적응형 슬립
            try:
                v_mps = float(last_gps_status.get("speed") or 0.0) / 3.6
            except Exception:
                v_mps = 0.0
            time.sleep(_adaptive_interval(v_mps))
            continue

        # 통계 계산
        weighted_speed_sum = 0.0
        congestion_counts = {0:0.0,1:0.0,2:0.0,3:0.0,4:0.0}
        road_type_counts = {}
        total_weight = 0.0

        global_min_dist = float('inf')
        best_props = None
        best_seg = None
        best_idx = None

        for d_coarse, f, coords_list in cand:
            props = f.get("properties", {}) or {}
            seg = coords_list[0]
            stride = _decide_stride(d_coarse)
            dmin, idx, _pt = _segment_min_dist_strided(seg, lat, lon, stride_m=stride)

            if dmin <= 1000.0:
                w = 1.0 / (dmin + 1.0)
                total_weight += w
                sp = props.get("speed")
                if sp is not None:
                    try: weighted_speed_sum += float(sp)*w
                    except: pass
                cg = props.get("congestion")
                if cg in congestion_counts: congestion_counts[cg] += w
                rt = props.get("roadType")
                if rt: road_type_counts[rt] = road_type_counts.get(rt, 0.0) + w

                if dmin < global_min_dist:
                    global_min_dist = dmin
                    best_props = props; best_seg = seg; best_idx = idx

            if int((time.perf_counter() - t_proc0)*1000) > CPU_BUDGET_MS:
                break

        avg_speed = None; max_congestion = None; most_common_road_type = None
        if total_weight > 0.0:
            avg_speed = round(weighted_speed_sum / total_weight, 2)
            max_congestion = max(congestion_counts.items(), key=lambda x: x[1])[0]
            if road_type_counts:
                most_common_road_type = max(road_type_counts.items(), key=lambda x: x[1])[0]

        # 지명화(★ 변경: 스냅 + 진행방향 앞쪽 점을 역지오 기준으로 사용)
        start_name = None; end_name = None; local_dong = None
        name_t0 = time.perf_counter()
        if best_seg is not None and best_idx is not None and int((time.perf_counter()-t_proc0)*1000) <= CPU_BUDGET_MS:
            try:
                gps_heading = last_gps_status.get("heading")
            except Exception:
                gps_heading = None
            seg_brg = _seg_bearing_for_idx(best_seg, best_idx)
            forward_step = +1
            if gps_heading is not None and seg_brg is not None:
                diff = abs(seg_brg - float(gps_heading)) % 360.0
                diff = diff if diff <= 180.0 else 360.0 - diff
                forward_step = +1 if diff <= 90.0 else -1

            # 스냅 좌표 (앞쪽 RG_AHEAD_M m)
            snap_lon, snap_lat = _snap_on_segment(best_seg, best_idx, forward_step, ahead_m=RG_AHEAD_M)
            if snap_lon is None or snap_lat is None:
                snap_lon, snap_lat = (lon, lat)

            rk = (_round_key(snap_lon, 4), _round_key(snap_lat, 4))
            if rk in _dong_cache:
                local_dong = _dong_cache[rk]
            else:
                local_dong = _dong_at(snap_lon, snap_lat)
                _dong_cache[rk] = local_dong

            prop_s, prop_e = (None, None)
            if best_props and int((time.perf_counter() - name_t0)*1000) <= NAME_BUDGET_MS:
                prop_s, prop_e = _pick_node_names_from_props(best_props)

            dominant = None
            if int((time.perf_counter() - name_t0)*1000) <= NAME_BUDGET_MS:
                dominant = _dong_majority_along(best_seg, best_idx, forward_step, snap_lon, snap_lat)

            start_name = (local_dong or prop_s or dominant)
            end_name   = (prop_e or dominant or local_dong)

        if local_dong is None:
            if int((time.perf_counter()-t_proc0)*1000) <= (CPU_BUDGET_MS + NAME_BUDGET_MS):
                local_dong = reverse_geocode_name(lon, lat)

        proc_ms  = int((time.perf_counter() - t_proc0)*1000)
        total_ms = int((time.perf_counter() - loop_t0)*1000)
        p_core, p_tot, s_pct = _cpu_metrics(proc_t0, loop_t0, sys0)

        min_dist_log = "-" if global_min_dist == float('inf') else str(round(global_min_dist))
        best_spd_log = best_props.get("speed") if best_props else None

        payload = {
            "features": [{
                "speed": avg_speed,
                "nearestSpeed": best_spd_log,
                "congestion": max_congestion,
                "roadType": most_common_road_type,
                "updateTime": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                "distance": None if global_min_dist == float('inf') else round(global_min_dist),
                "startNodeName": start_name or "-",
                "endNodeName": end_name or (local_dong or "-"),
                "localDong": local_dong or "-",
                "execMs": total_ms,
                "fetchMs": fetch_ms,
                "procMs": proc_ms,
            }],
            "meta": {
                "reason": "ok",
                "fetchReason": fetch_reason,
                "pktAgeMs": pkt_age_ms,
                "startedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
                "fetchMs": fetch_ms, "procMs": proc_ms, "totalMs": total_ms,
                "featuresCount": len(features),
                "cpu": {"procCorePct": p_core, "procTotalPct": p_tot, "sysPct": s_pct}
            }
        }

        prev_payload = latest_traffic if isinstance(latest_traffic, dict) else None
        # ★ 변경: ensure 시 현 GPS 우선(패킷 지연 보정)
        payload = _ensure_location_fields(payload,
                                          cur_lat if cur_lat is not None else lat,
                                          cur_lon if cur_lon is not None else lon,
                                          prev_payload=prev_payload)

        latest_traffic = payload
        _store_last(lat, lon, payload)

        print(f"[Traffic] {datetime.now(KST).strftime('%H:%M:%S')} OK "
              f"fetchMs={fetch_ms}ms procMs={proc_ms}ms totalMs={total_ms}ms "
              f"cpu(procCore%={p_core} procTot%={p_tot} sys%={s_pct}) "
              f"feats={len(features)} cand={len(cand)} "
              f"avgSpeed={avg_speed} nearestSpeed={best_spd_log} minDist={min_dist_log}m "
              f"pktAgeMs={pkt_age_ms} reason={fetch_reason}")

        # 정리
        try:
            feats_cnt = len(features)
        except Exception:
            feats_cnt = 0
        features = None; cand = None; best_seg = None; best_props = None
        road_type_counts = None; congestion_counts = None

        try:
            if (total_ms > GC_HEAVY_PROC_MS) or (feats_cnt > GC_HEAVY_FEATURES):
                gc.collect()
            _soft_housekeeping(force=False)
        except Exception:
            pass

        # 속도 기반 적응형 주기
        try:
            v_mps = float(last_gps_status.get("speed") or 0.0) / 3.6
        except Exception:
            v_mps = 0.0
        time.sleep(_adaptive_interval(v_mps))

# ----------------------- 통합 업데이터(시동/종료용) -----------------------
def start_traffic_pipeline():
    stop_evt = threading.Event()
    t1 = threading.Thread(target=traffic_fetcher,   args=(stop_evt,), daemon=True)
    t2 = threading.Thread(target=traffic_processor, args=(stop_evt,), daemon=True)
    t1.start(); t2.start()
    return stop_evt, (t1, t2)


# ------------------ 교통 기반 권고 (get_is_highway() 고정 사용) ------------------
def decide_params_from_traffic(self, tr: dict,
                               actuators=None,
                               is_highway: Optional[bool] = None,
                               dt: float = 0.02):
  """
  T맵 기반 minTR/globalDf(6:4) 산출 + (선택) EB/런치/리드-서지 가속 제어까지 적용.

  사용법:
    # 파라미터만 필요할 때(기존 호환):
    result = decide_params_from_traffic(self, tr)

    # 가속 제어까지 적용할 때:
    result = decide_params_from_traffic(self, tr, actuators=actuators, is_highway=is_hw, dt=0.02)

  반환(dict):
    - minTR, globalDfMod, accelProfile, distanceProfile
    - pedal, dyntr, basis, applyEnabled
    - eb (상태 디버깅)
  """

  # ---------------------------- 안전 래퍼 ----------------------------
  def _to_float(x, default=0.0):
    try: return float(x)
    except Exception: return float(default)

  def _maybe(fn, fallback=None, *a, **k):
    try: return fn(*a, **k)
    except Exception: return fallback

  # 클래스 보조 메서드 안전 호출
  speed_gain  = lambda lvl, vkph: _maybe(self._speed_scaled_pedal_gain, 1.0, lvl, vkph)
  eb_strength = lambda lvl, vkph: _maybe(self._eb_strength_scale, 1.0, lvl, vkph)
  level_caps  = lambda lvl, hw, vkph: _maybe(self._level_caps, (1.5, 3.0), lvl, hw, vkph)  # (a_max, jerk_max)
  slew_limit  = lambda cur, prev, jerk, dt_: _maybe(self._slew_limit, cur, cur, prev, jerk, dt_)

  # ---------------------------- 상수 ----------------------------
  ABS_MINTR_MIN, ABS_MINTR_MAX = 0.50, 3.00
  ABS_GDF_MIN,   ABS_GDF_MAX   = 1.00, 2.50
  URBAN_MINTR_BASE, HW_MINTR_BASE = 1.20, 1.45

  # ---------------------------- 상태변수 (제어 시에만 필요) ----------------------------
  def _init_attr(name, val):
    if not hasattr(self, name): setattr(self, name, val)

  # ---------------------------- 시간 ----------------------------
  now_s = None
  if callable(sec_since_boot):
    now_s = _to_float(sec_since_boot(), None)
  if now_s is None:
    import time as _t
    now_s = _to_float(_t.monotonic(), 0.0)

  # ---------------------------- 파라미터 로더 ----------------------------
  def load_params():
    # 실환경에 맞게 바꾸세요(Params 등)
    return {
      "TmapMixWtr": 0.60, "TmapMixWdf": 0.40,         # ★ 6:4
      "TmapGdfGain": 1.20, "TmapMinTRShift": -0.30,
      "TmapAggrBias": 2, "DistanceAdvanceRatio": 0,
      "UserAccelBoostPct": 0, "TmapAgileGain": 1.10,
      "IsHighway": bool(is_highway) if is_highway is not None else False,
    }

  # ---------------------------- 도로/혼잡 보조 ----------------------------
  def _secs_since_update(ts_str):
    if not ts_str: return None
    try:
      dt_ = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST)
      return max(0, int((datetime.now(KST) - dt_).total_seconds()))
    except Exception:
      return None

  def _to_congestion_code(v):
    mapping = {"자료없음":0, "원활":1, "서행":2, "지체":3, "정체":4}
    if isinstance(v, (int, float)):
      try: return int(v)
      except Exception: return 0
    if isinstance(v, str):
      s = v.strip()
      if s.isdigit(): return int(s)
      return mapping.get(s, 0)
    return 0

  def _speed_congestion(speed_kph: float, is_hw: bool) -> int:
    if speed_kph is None: return 0
    v = max(0.0, float(speed_kph))
    if is_hw:
      return 1 if v>=90 else 2 if v>=60 else 3 if v>=30 else 4
    else:
      return 1 if v>=40 else 2 if v>=25 else 3 if v>=15 else 4

  def _distance_weight(m):
    if m is None: return 1.00
    try: d = float(m)
    except Exception: return 1.00
    return 0.60 if d<150 else 0.80 if d<400 else 1.00 if d<1000 else 1.10

  # ---------------------------- 공격성 매핑 ----------------------------
  def _aggr_from_mintr(mintr: float) -> float:
    return clip((2.2 - float(mintr)) / 1.2, 0.0, 1.0)  # 낮을수록 공격↑

  def _aggr_from_df(df: float) -> float:
    return clip((float(df) - 1.0) / 0.8, 0.0, 1.0)      # 높을수록 공격↑

  def _mintr_from_aggr(a: float) -> float:
    return clip(2.2 - 1.2 * clip(a, 0.0, 1.0), ABS_MINTR_MIN, ABS_MINTR_MAX)

  def _df_from_aggr(a: float) -> float:
    return clip(1.0 + 0.8 * clip(a, 0.0, 1.0), ABS_GDF_MIN, ABS_GDF_MAX)

  def _agile_scale(x: float) -> float:
    g = clip(load_params().get("TmapAgileGain", 1.10), 0.8, 1.3)
    return 1.0 + g*(float(x)-1.0)

  # ---------------------------- 6:4 재가중 ----------------------------
  def _rebalance_mintr_df(minTR, df, w_tr=0.6, w_df=0.4):
    s = float(w_tr) + float(w_df)
    w_tr, w_df = (0.6, 0.4) if s<=0 else (w_tr/s, w_df/s)
    A_tr, A_df = _aggr_from_mintr(minTR), _aggr_from_df(df)
    A = 0.5*(A_tr + A_df)  # 총 공격성 보존
    denom = max(1e-6, (w_tr**2 + w_df**2)**0.5)
    T = clip(A * w_tr / denom, 0.0, 1.0)
    D = clip(A * w_df / denom, 0.0, 1.0)
    return _mintr_from_aggr(T), _df_from_aggr(D)

  # ---------------------------- T맵 파라미터 계산 ----------------------------
  def _compute_tmap(tr: dict):
    if not tr or not tr.get("features"):
      # 기본값
      ped = {"GlideAggressiveness":"0.50","JerkLimit":"3.00","AgilityBump":"0.02",
             "boostSuggestedPct":0,"boostUserPct":0,"boostEffectivePct":0}
      dyn = {"DynTRCap":"off"}
      basis = {"reason":"no_traffic_data"}
      return 1.3, 1.0, "NORMAL", "MEDIUM", ped, dyn, basis, False

    f        = tr["features"][0]
    cong_raw = f.get("congestion", 0)
    spd      = f.get("nearestSpeed", None) or f.get("speed", None)
    dist     = f.get("distance", None)
    rtyp     = f.get("roadType", None)
    ts       = f.get("updateTime", None)
    sname    = f.get("startNodeName"); ename = f.get("endNodeName")

    try:
      gps_speed = float((getattr(self, "last_gps_status", lambda:{"speed":0.0})() or {"speed":0.0}).get("speed", 0.0))
    except Exception:
      gps_speed = 0.0

    is_hw = bool(load_params().get("IsHighway", False))
    has_tmap_speed = isinstance(spd, (int,float))
    speed   = float(spd) if has_tmap_speed else gps_speed
    speed_ok = isinstance(speed, (int,float))

    age_s    = _secs_since_update(ts)
    close_ok = (dist is None) or (isinstance(dist,(int,float)) and dist<=250)
    fresh_ok = (age_s is None) or (age_s<=300)
    confidence = "high" if (close_ok and fresh_ok and speed_ok) else ("mid" if (int(close_ok)+int(fresh_ok)+int(speed_ok) >= 2) else "low")

    URBAN_TABLE = {
      1: dict(d="MEDIUM", a="SPORT",   min=1.20, min_cap=1.40, df=1.22, df_cap=1.32),
      2: dict(d="MEDIUM", a="NORMAL",  min=1.40, min_cap=1.60, df=1.38, df_cap=1.52),
      3: dict(d="MEDIUM", a="TRAFFIC", min=1.55, min_cap=1.75, df=1.55, df_cap=1.70),
      4: dict(d="LONG",   a="TRAFFIC", min=1.70, min_cap=1.85, df=1.68, df_cap=1.85),
    }
    HW_TABLE = {
      1: dict(d="LONG", a="SPORT",   min=1.45, min_cap=1.65, df=1.38, df_cap=1.50),
      2: dict(d="LONG", a="NORMAL",  min=1.65, min_cap=1.85, df=1.58, df_cap=1.70),
      3: dict(d="LONG", a="TRAFFIC", min=1.85, min_cap=2.00, df=1.78, df_cap=1.95),
      4: dict(d="LONG", a="TRAFFIC", min=2.05, min_cap=2.20, df=1.95, df_cap=2.15),
    }

    cong_api   = _to_congestion_code(cong_raw)
    cong_speed = _speed_congestion(speed if speed_ok else None, is_hw)
    cong = max(1, cong_speed) if ((cong_api>=3 and cong_speed<=2) and ((age_s is None) or age_s>60 or not close_ok)) else max(cong_api, cong_speed)

    choice = (HW_TABLE if is_hw else URBAN_TABLE).get(
      cong, dict(d="LONG" if is_hw else "MEDIUM",
                 a="NORMAL", min=HW_MINTR_BASE if is_hw else URBAN_MINTR_BASE,
                 min_cap=1.85 if is_hw else 1.60,
                 df=1.45 if is_hw else 1.30, df_cap=1.50 if is_hw else 1.40))
    base_min = HW_MINTR_BASE if is_hw else URBAN_MINTR_BASE

    minTR   = float(choice["min"])
    dprof   = choice["d"]
    aprof   = choice["a"]
    df_base = float(choice["df"])
    df_cap_base = float(choice["df_cap"])

    minTR = min(minTR, float(choice["min_cap"]))

    df_base     = _agile_scale(df_base)
    df_cap_base = _agile_scale(df_cap_base)
    df = min(df_base, df_cap_base)

    w_dist = _distance_weight(dist)
    w_time = 1.0 if (age_s is None or age_s<=60) else max(0.0, min(1.0, (120 - age_s)/120.0))
    w = w_dist * w_time

    minTR = base_min + (minTR - base_min) * w
    df    = 1.00    + (df    - 1.00)     * w

    ped = {"GlideAggressiveness":"0.50","JerkLimit":"3.00","AgilityBump":"0.02",
           "boostSuggestedPct":0,
           "boostUserPct": int(clip(load_params().get("UserAccelBoostPct", 0), -20, 20)),
           "boostEffectivePct":0}
    base_suggest = 0

    if speed_ok and speed < 25.0:
      if speed < 8.0:
        minTR = min(minTR, 1.30 if not is_hw else 1.50)
        df    = max(df, _agile_scale(1.25))
        dprof = "SHORT"
        if aprof in ("ECO","TRAFFIC"):
          aprof = "NORMAL"
        base_suggest = max(base_suggest, 20)
        ped["GlideAggressiveness"]=f"{min(float(ped['GlideAggressiveness']),0.35):.2f}"
        ped["JerkLimit"]=f"{max(float(ped['JerkLimit']),2.80):.2f}"
        ped["AgilityBump"]=f"{max(float(ped['AgilityBump']),0.12):.2f}"
      else:
        minTR = min(minTR, 1.50 if not is_hw else 1.60)
        df    = max(df, _agile_scale(1.35))
        if dprof=="LONG": dprof="MEDIUM"
        if aprof=="ECO":  aprof="TRAFFIC"
        base_suggest = max(base_suggest, 16)
        ped["GlideAggressiveness"]=f"{min(float(ped['GlideAggressiveness']),0.45):.2f}"
        ped["JerkLimit"]=f"{max(float(ped['JerkLimit']),2.60):.2f}"
        ped["AgilityBump"]=f"{max(float(ped['AgilityBump']),0.10):.2f}"

    eff_boost_pct = int(clip(base_suggest + ped["boostUserPct"], -20, 20))
    ped["boostSuggestedPct"]=int(base_suggest)
    ped["boostEffectivePct"]=eff_boost_pct

    if eff_boost_pct < 0:
      neg = abs(eff_boost_pct)/20.0
      minTR *= (1.0 + 0.06*neg)
      df_soft_cap = _agile_scale(1.48)
      df = min(max(df, _agile_scale(1.18)), df_soft_cap + (0.06*(1.0-neg)))
      if aprof in ("SPORT","NORMAL"):
        aprof = "ECO" if neg>=0.7 else "NORMAL"
      if dprof == "SHORT" and neg>=0.7:
        dprof="MEDIUM"
      elif dprof=="MEDIUM" and neg>=0.9:
        dprof="LONG"
      g = float(ped["GlideAggressiveness"]); j=float(ped["JerkLimit"]); a=float(ped["AgilityBump"])
      ped["GlideAggressiveness"]=f"{min(0.80, max(g, 0.50+0.28*neg)):.2f}"
      ped["JerkLimit"]=f"{max(1.80, min(j, 3.00-1.10*neg)):.2f}"
      ped["AgilityBump"]=f"{min(a, max(0.01,0.03*(1.0-neg))):.2f}"

    if is_hw and speed_ok and speed>=110 and cong<=1:
      minTR = max(minTR, 1.70)
      dprof="LONG"; aprof="SPORT"
      df = min(df, _agile_scale(1.65))

    # 거리 선행(%) -20~+20
    adv_pct = int(clip(load_params().get("DistanceAdvanceRatio",0), -20, 20))
    adv_factor = 1.0 + (adv_pct/100.0)
    try:
      if adv_factor>=1.0:
        minTR = minTR*(1.0-0.20*(adv_factor-1.0))
        df = 1.0 + (df-1.0)*(1.0+0.35*(adv_factor-1.0))
      else:
        minTR = minTR*(1.0-0.10*(adv_factor-1.0))
        df = 1.0 + (df-1.0)*(1.0+0.15*(adv_factor-1.0))
    except Exception:
      pass

    minTR += clip(load_params().get("TmapMinTRShift",-0.30), -0.40, 0.40)
    gdf_gain = clip(load_params().get("TmapGdfGain",1.20), 0.80, 1.30)
    df = 1.0 + (df-1.0)*gdf_gain

    ag = int(clip(load_params().get("TmapAggrBias",2), -2, 2))
    if ag != 0:
      k = 0.04*ag
      minTR *= (1.0 - k)
      df = 1.0 + (df-1.0)*(1.0 + 0.15*ag)

    # ★ 6:4 비율 재가중
    wtr = float(load_params().get("TmapMixWtr",0.60))
    wdf = float(load_params().get("TmapMixWdf",0.40))
    minTR, df = _rebalance_mintr_df(minTR, df, w_tr=wtr, w_df=wdf)

    # 안전 클램프
    minTR = clip(minTR, ABS_MINTR_MIN, ABS_MINTR_MAX)
    df    = clip(df,    ABS_GDF_MIN,   ABS_GDF_MAX)

    basis = {
      "congestion": max(_to_congestion_code(cong_raw), _speed_congestion(speed if speed_ok else None, is_hw)),
      "speed": float(speed) if speed_ok else None,
      "isHighway": bool(is_hw),
      "distance": dist,
      "ageSeconds": _secs_since_update(ts),
      "mixWeights": {"wTR": round(wtr,3), "wDF": round(wdf,3)},
      "debug": {"minTR_final": round(float(minTR),3), "df_final": round(float(df),3)}
    }
    apply_enabled = basis["speed"] is not None or basis["distance"] is not None

    dyn = {"DynTRCap": "auto" if is_hw else "city_bias"}

    return minTR, df, aprof, dprof, ped, dyn, basis, apply_enabled

  # ===== (1) T맵 파라미터 산출 =====
  minTR, globalDf, accelProfile, distanceProfile, pedalHints, dyntrHints, basis, apply_enabled = _compute_tmap(tr)

  # ===== (2) 제어 적용이 필요 없으면 여기서 종료 =====
  if actuators is None:
    return {
      "minTR": f"{minTR:.1f}",
      "globalDfMod": f"{globalDf:.1f}",
      "accelProfile": accelProfile,
      "distanceProfile": distanceProfile,
      "pedal": pedalHints,
      "dyntr": dyntrHints,
      "basis": basis,
      "applyEnabled": apply_enabled,
      "eb": {}
    }

  # ---------------------------- 차량 속도 ----------------------------
  try:
    v_mps = _to_float(getattr(self.car_state, "vEgo", getattr(self, "v_ego", 0.0)), 0.0)
  except Exception:
    v_mps = _to_float(getattr(self, "v_ego", 0.0), 0.0)
  v_kph = v_mps * 3.6

  # ---------------------------- EB 입력 ----------------------------
  try:
    engine_brake_on = bool(self.sm['dynamicFollowData'].engineBrake)
  except Exception:
    engine_brake_on = False

  try:
    from common.params import Params
    eb_level = int(Params().get("EngineBrakeLevel", encoding="utf8"))
  except Exception:
    eb_level = 2
  eb_level = max(0, min(3, eb_level))
  if eb_level == 0:
    engine_brake_on = False
    eb_level = 0

  # ---------------------------- 상태 초기화 ----------------------------
  _init_attr("_eb_last_state", False)
  _init_attr("_eb_release_t", -1.0)
  _init_attr("_accel_prev", _to_float(getattr(actuators, "accel", 0.0), 0.0))

  _init_attr("_tr_guard_active", False)
  _init_attr("_tr_guard_release_t", -1.0)
  _init_attr("_had_lead_prev", False)

  _init_attr("_lead_loss_active", False)
  _init_attr("_lead_loss_t0", -1.0)

  _init_attr("_launch_active", False)
  _init_attr("_launch_t0", -1.0)
  _init_attr("_launch_end_t", -1.0)

  _init_attr("_lead_surge_active", False)
  _init_attr("_lead_surge_t0", -1.0)

  # ---------------------------- 크루즈 목표속도 ----------------------------
  def _get_target_speed_kph() -> Optional[float]:
    for name in ("v_cruise_kph","vCruise_kph","set_speed_kph","cruise_set_speed_kph"):
      if hasattr(self, name):
        try: return float(getattr(self, name))
        except Exception: pass
    try:
      cs = self.sm.get('controlsState', None)
      if cs is not None:
        for key in ('vCruiseKph','v_cruise_kph','vCruise','v_cruise'):
          if hasattr(cs,key): return float(getattr(cs,key))
          if isinstance(cs,dict) and key in cs: return float(cs[key])
    except Exception: pass
    return None

  v_target_kph = _get_target_speed_kph()
  speed_err = (v_target_kph - v_kph) if (v_target_kph is not None) else None

  # ---------------------------- 기본 게인 ----------------------------
  raw_accel_in = _to_float(getattr(actuators, "accel", 0.0), 0.0)
  base_gain = 1.0 if eb_level==0 else speed_gain(eb_level, v_kph)

  eb_gain, soft_gain = 1.0, 1.0
  if engine_brake_on:
    eb_gain = 1.0 if eb_level==0 else 0.85
  else:
    if self._eb_last_state and (not engine_brake_on): self._eb_release_t = now_s
    if self._eb_release_t>=0.0 and (now_s - self._eb_release_t) <= 0.80: soft_gain = 0.95

  if (speed_err is not None) and (speed_err > 1.0) and (raw_accel_in > 0.0):
    eb_gain, soft_gain, base_gain = 1.0, 1.0, max(1.0, base_gain)

  final_gain = base_gain * eb_gain * soft_gain

  ACCEL_POS_NEUTRAL_THRESH = 0.03
  if engine_brake_on and (raw_accel_in > 0.0):
    needs_accel = ((speed_err is not None and speed_err > 0.5) or (raw_accel_in >= ACCEL_POS_NEUTRAL_THRESH))
    final_gain = 1.0 if needs_accel else min(final_gain, 1.0)

  if engine_brake_on and (raw_accel_in <= 0.0) and (1 <= eb_level <= 3):
    final_gain *= eb_strength(eb_level, v_kph) * 0.88 * 1.15

  if (speed_err is not None) and (speed_err > 1.0) and (raw_accel_in > 0.0):
    final_gain = max(1.0, final_gain)

  final_gain = clip(final_gain, 0.70, 1.25)

  # caps
  a_max, jerk_max = level_caps(max(1, eb_level), bool(is_highway), v_kph)

  scaled_accel = raw_accel_in * final_gain
  try:
    self.comma_pedal = _to_float(getattr(self, "comma_pedal", 0.0), 0.0) * final_gain
  except Exception:
    pass

  # ---------------------------- 리드/TR 정보 ----------------------------
  def _read_tr_info_extended():
    lead_present, tr_s, v_lead, a_lead, d_rel = False, None, None, None, None
    try:
      dfd = self.sm.get('dynamicFollowData', None)
      if dfd is not None:
        for k in ('currentTR','desiredTR','tr','thw','thwRef'):
          if isinstance(dfd,dict) and dfd.get(k) is not None: tr_s=float(dfd[k]); break
          if hasattr(dfd,k): tr_s=float(getattr(dfd,k)); break
        for k_src, ref in (('vLead','v_lead'), ('aLead','a_lead')):
          try:
            val = getattr(dfd, k_src) if hasattr(dfd,k_src) else (dfd.get(k_src) if isinstance(dfd,dict) else None)
            if val is not None:
              if ref=='v_lead': v_lead = float(val)
              else: a_lead = float(val)
          except Exception: pass
    except Exception: pass
    try:
      rs = self.sm.get('radarState', None)
      if rs is not None:
        lead = rs.leadOne if hasattr(rs,'leadOne') else (rs.get('leadOne') if isinstance(rs,dict) else None)
        if lead is not None:
          def _get(obj, name): return getattr(obj,name) if hasattr(obj,name) else (obj.get(name) if isinstance(obj,dict) else None)
          try: d_rel = float(_get(lead,'dRel'))
          except Exception: pass
          try: v_rel = float(_get(lead,'vRel'))
          except Exception: v_rel = None
          try:
            a_lead = float(_get(lead,'aLeadK')) if a_lead is None else a_lead
          except Exception: pass
          if v_rel is not None:
            try: v_lead = v_rel + v_mps if v_lead is None else v_lead
            except Exception: pass
          if (tr_s is None) and d_rel is not None and v_mps>0.3:
            tr_s = max(0.0, d_rel/max(1e-3, v_mps))
          lead_present = True
    except Exception: pass
    try:
      if not lead_present:
        lp = self.sm.get('longitudinalPlan', None)
        if lp is not None:
          for k in ('hasLead','hasLead1','hasLead2'):
            if (hasattr(lp,k) and bool(getattr(lp,k))) or (isinstance(lp,dict) and bool(lp.get(k,False))):
              lead_present=True; break
      if not lead_present:
        dfd = self.sm.get('dynamicFollowData', None)
        if dfd is not None:
          for k in ('hasLead','leadDetected','leadValid'):
            if (hasattr(dfd,k) and bool(getattr(dfd,k))) or (isinstance(dfd,dict) and bool(dfd.get(k,False))):
              lead_present=True; break
    except Exception: pass
    return lead_present, tr_s, v_lead, a_lead, d_rel

  lead_present, tr_s, v_lead, a_lead, d_rel = _read_tr_info_extended()

  had_lead_prev   = bool(getattr(self, "_had_lead_prev", False))
  just_lost_lead  = (had_lead_prev and not lead_present)

  # ---------------------------- TR-Guard ----------------------------
  CITY_TR_FACTOR = 0.80 if not is_highway else 1.00
  TR_ON, TR_OFF = 1.20*CITY_TR_FACTOR, 1.60*CITY_TR_FACTOR
  TR_MIN = 0.50*CITY_TR_FACTOR

  if lead_present and (tr_s is not None) and (tr_s <= TR_ON):
    self._tr_guard_active = True; self._tr_guard_release_t = -1.0
  else:
    if getattr(self, "_tr_guard_active", False) and ((not lead_present) or (tr_s is None) or (tr_s >= TR_OFF)):
      self._tr_guard_active = False; self._tr_guard_release_t = now_s

  tr_gain, jerk_pos_scale = 1.0, 1.0
  if getattr(self, "_tr_guard_active", False) and (tr_s is not None):
    tr_norm = clip((tr_s - TR_MIN)/max(1e-3,(TR_ON-TR_MIN)), 0.0, 1.0)
    tr_gain = 0.40 + 0.60*tr_norm
    jerk_pos_scale = 0.50 + 0.50*tr_norm
  else:
    if getattr(self, "_tr_guard_release_t", -1.0) >= 0.0:
      t_rel = now_s - self._tr_guard_release_t
      w = clip(t_rel/0.50, 0.0, 1.0)
      tr_gain = 1.0*w + 0.85*(1.0-w)
      jerk_pos_scale = 1.0*w + 0.85*(1.0-w)

  # ---------------------------- 리드-로스 가드 ----------------------------
  LEAD_LOSS_HOLD_S, ACCEL_FLOOR_LOSS = 1.20, 0.06
  lead_floor_on = False
  if just_lost_lead and ((speed_err is None) or (speed_err > 0.5) or (v_kph < 40.0)):
    self._lead_loss_active = True; self._lead_loss_t0 = now_s

  if getattr(self, "_lead_loss_active", False):
    if (now_s - self._lead_loss_t0) <= LEAD_LOSS_HOLD_S:
      tr_gain = 1.0; jerk_pos_scale = max(1.0, jerk_pos_scale); final_gain = max(1.0, final_gain)
      lead_floor_on = True
    else:
      self._lead_loss_active = False

  # ---------------------------- 런치 어시스트 ----------------------------
  LAUNCH_MAX_S, LAUNCH_ACCEL_FLOOR, LAUNCH_V_EXIT_KPH = 1.50, 0.08, 12.0
  launch_trigger = (v_kph < 1.0) and (((lead_present) and (speed_err is None or speed_err>0.3)) or ((speed_err is not None) and speed_err>1.0))
  if launch_trigger and (not getattr(self, "_launch_active", False)):
    self._launch_active = True; self._launch_t0 = now_s; self._launch_end_t = -1.0

  if getattr(self, "_launch_active", False):
    dur = now_s - self._launch_t0
    if (dur <= LAUNCH_MAX_S) and (v_kph <= LAUNCH_V_EXIT_KPH):
      w = clip(dur/1.0, 0.0, 1.0)
      final_gain = max(final_gain, 1.08 + 0.06*(1.0-w))
      jerk_pos_scale = max(jerk_pos_scale, 1.10)
      lead_floor_on = True
    else:
      self._launch_active = False; self._launch_end_t = now_s

  # ---------------------------- Lead Surge Catch-up ----------------------------
  SURGE_VREL_THRESH, SURGE_ALEAD_THRESH = 1.5, 0.5  # m/s, m/s^2
  SURGE_HOLD_S, SURGE_ACCEL_FLOOR, SURGE_JERK_BOOST, SURGE_MAX_SPEED = 1.20, 0.07, 1.15, 110.0

  vrel = None
  try:
    if v_lead is not None: vrel = float(v_lead - v_mps)  # 양수면 리드가 더 빠름
  except Exception: pass

  surge_trigger = False
  if lead_present and (v_kph < SURGE_MAX_SPEED):
    conds = []
    if vrel  is not None: conds.append(vrel  >= SURGE_VREL_THRESH)
    if a_lead is not None: conds.append(a_lead>= SURGE_ALEAD_THRESH)
    surge_trigger = any(conds)

  if surge_trigger and not getattr(self, "_lead_surge_active", False):
    self._lead_surge_active = True; self._lead_surge_t0 = now_s

  if getattr(self, "_lead_surge_active", False):
    if (now_s - self._lead_surge_t0) <= SURGE_HOLD_S:
      tr_gain = 1.0; jerk_pos_scale = max(jerk_pos_scale, SURGE_JERK_BOOST); final_gain = max(1.0, final_gain)
      lead_floor_on = True
    else:
      self._lead_surge_active = False

  # ---------------------------- TR 반영/바닥가속/슬루 ----------------------------
  jerk_pos_eff    = max(0.5, float(jerk_max) * float(jerk_pos_scale))
  scaled_accel_tr = scaled_accel * (tr_gain if scaled_accel>0.0 else 1.0)

  if (getattr(self, "_lead_surge_active", False) or lead_floor_on) and (scaled_accel_tr > 0.0):
    floor = 0.0
    if getattr(self, "_lead_surge_active", False): floor = max(floor, SURGE_ACCEL_FLOOR)
    if getattr(self, "_launch_active", False):     floor = max(floor, LAUNCH_ACCEL_FLOOR)
    else:                                          floor = max(floor, ACCEL_FLOOR_LOSS)
    scaled_accel_tr = max(scaled_accel_tr, floor)

  prev = _to_float(getattr(self, "_accel_prev", 0.0), 0.0)
  accel_slewed = slew_limit(scaled_accel_tr, prev, jerk_pos_eff if scaled_accel_tr>=prev else jerk_max, dt)

  # ---------------------------- a_max 비대칭 (+런치 EB무시 & 블렌딩) ----------------------------
  launch_phase = bool(getattr(self, "_launch_active", False) or lead_floor_on)
  LAUNCH_BLEND_S = 0.6  # 런치 종료 후 EB 스케일로 복귀 보간 시간

  if engine_brake_on:
    # EB 스케일
    pos_scale = [1.00, 0.90, 0.80, 0.70]
    eb_pos_scaled = a_max * pos_scale[eb_level]

    # 감속 상한(EB 강화)
    neg_scale = [1.00, 1.00, 1.05, 1.10]
    eb_neg_factor = 1.15 if (1<=eb_level<=3) else 1.0
    a_neg_max = a_max * neg_scale[eb_level] * eb_neg_factor

    if launch_phase:
      # ★ 정지→출발/리드-로스/서지: EB 영향 없음 (요구사항 2)
      a_pos_max = a_max  # a_pos_max = a_max × 1.00
    else:
      # 런치 종료 후 부드럽게 EB 상한으로 복귀
      if getattr(self, "_launch_end_t", -1.0) > 0.0:
        dt_end = now_s - self._launch_end_t
        if dt_end < LAUNCH_BLEND_S:
          b = clip(dt_end/LAUNCH_BLEND_S, 0.0, 1.0)
          a_pos_max = (1.0 - b) * a_max + b * eb_pos_scaled
        else:
          a_pos_max = eb_pos_scaled
      else:
        a_pos_max = eb_pos_scaled
  else:
    # EB OFF: 대칭
    a_pos_max = a_max
    a_neg_max = a_max

  # ---------------------------- 최종 적용/업데이트 ----------------------------
  accel_capped = min(a_pos_max, max(-a_neg_max, accel_slewed))
  actuators.accel = accel_capped

  self._accel_prev    = _to_float(actuators.accel, accel_capped)
  self._eb_last_state = bool(engine_brake_on)
  self._had_lead_prev = bool(lead_present)

  try:
    if scaled_accel > 0.0:
      self.comma_pedal *= tr_gain
  except Exception:
    pass

  # ---------------------------- 결과 반환 ----------------------------
  return {
    "minTR": f"{minTR:.1f}",
    "globalDfMod": f"{globalDf:.1f}",
    "accelProfile": accelProfile,
    "distanceProfile": distanceProfile,
    "pedal": pedalHints,
    "dyntr": dyntrHints,
    "basis": basis,
    "applyEnabled": apply_enabled,
    "eb": {
      "engineBrakeOn": bool(engine_brake_on),
      "level": int(eb_level),
      "launchActive": bool(getattr(self, "_launch_active", False)),
      "leadSurgeActive": bool(getattr(self, "_lead_surge_active", False)),
      "leadLossActive": bool(getattr(self, "_lead_loss_active", False)),
      "trGain": float(tr_gain),
      "jerkPosScale": float(jerk_pos_scale),
    }
  }

# ------------------ 교통 기반 권고 종료 -----------------------------------------


def _rate_limit_seconds():
    v = _get_speed_kmh()
    cong = 0
    try:
        if latest_traffic.get("features"):
            cong = int(latest_traffic["features"][0].get("congestion") or 0)
    except Exception:
        cong = 0

    # 지체/정체 또는 저속이면 짧게, 그 외는 길게
    if v < 10.0 or cong >= 4:   # 정체
        return 15
    if v < 25.0 or cong == 3:   # 지체
        return 20
    if cong == 2:               # 서행
        return 35
    return 45

# 위치 문자열 생성 폴백
def _fmt_coord(lat, lon, nd=5):
    try:
        return f"{round(lat, nd)},{round(lon, nd)}"
    except:
        return "-"

def _ensure_location_fields(payload, lat, lon, prev_payload=None):
    """
    payload["features"][0] 내의 localDong/startNodeName/endNodeName을
    항상 채우도록 보정합니다.
    """
    if not payload or not payload.get("features"):
        return payload

    f0 = payload["features"][0]
    # 1차: 현재 값
    local_dong = f0.get("localDong")
    sname      = f0.get("startNodeName")
    ename      = f0.get("endNodeName")

    # 2차: 이전 결과(재사용 불가 상황에서도 값만 폴백으로 가져옴)
    if (not local_dong or local_dong == "-") and prev_payload and prev_payload.get("features"):
        local_dong = prev_payload["features"][0].get("localDong") or local_dong
    if (not sname or sname == "-") and prev_payload and prev_payload.get("features"):
        sname = prev_payload["features"][0].get("startNodeName") or sname
    if (not ename or ename == "-") and prev_payload and prev_payload.get("features"):
        ename = prev_payload["features"][0].get("endNodeName") or ename

    # 3차: 역지오/동 찾기 시도(가벼운 쪽 먼저)
    if (not local_dong or local_dong == "-") and has_gps_signal():
        try:
            local_dong = _dong_at(lon, lat) or local_dong
        except:
            pass
    if (not local_dong or local_dong == "-") and has_gps_signal() and callable(
            globals().get("reverse_geocode_name", None)):
        try:
            local_dong = reverse_geocode_name(lon, lat) or local_dong
        except:
            pass

    # 4차: 그래도 비면 좌표 문자열로 보장
    if not local_dong or local_dong == "-":
        local_dong = _fmt_coord(lat, lon)

    # start/end도 최소 보장
    if not sname or sname == "-":
        sname = local_dong
    if not ename or ename == "-":
        ename = local_dong

    f0["localDong"]     = local_dong
    f0["startNodeName"] = sname
    f0["endNodeName"]   = ename
    return payload

# --------- 운전자 성향 → 콤마페달/제동 파라미터 매핑 ---------
def _compute_pedal_overrides():
    bs = _clamp01(DRIVER_PROFILE.get("brake_sens", 0.5))
    aS = _clamp01(DRIVER_PROFILE.get("accel_sens", 0.5))

    # 가속 모드
    accel_mode = "SPORT" if aS >= 0.75 else ("ECO" if aS <= 0.25 else "NORMAL")

    # 퍼센트 추천(–20~+20): aS=0→–20, aS=0.5→0, aS=1→+20
    boost_suggest_pct = int(round((aS - 0.5) * 40.0))
    boost_suggest_pct = max(-20, min(20, boost_suggest_pct))

    # 기타 파라미터는 동일
    glide   = round(_lerp(0.30, 0.80, 1.0 - aS), 2)
    agility = round(_lerp(0.02, 0.10, aS), 2)
    jerk    = 1.2 + 2.8 * (0.65 * aS - 0.35 * bs)
    jerk    = float(_clamp_float(jerk, 1.20, 4.00, digits=2))

    df_bias    = round(0.10 * bs, 2)
    mintr_bias = round(0.10 * bs, 2)

    return {
        "AccelControl": accel_mode,
        "GlideAggressiveness": f"{glide:.2f}",
        "AgilityBump": f"{agility:.2f}",
        "JerkLimit": f"{jerk:.2f}",
        "df_bias": df_bias,
        "mintr_bias": mintr_bias,

        # ★ 새 추천 필드(단계 없음)
        "boostSuggestedPct": boost_suggest_pct,
    }

def _accel_scale_from_pct(pct: int) -> float:
    """
    –20..+20 -> 0.75..1.25 (±25%) 선형 매핑.
    이 값을 컨트롤러에서 가속 명령에 곱해 사용.
    """
    try:
        p = int(pct)
    except Exception:
        p = 0
    p = max(-20, min(20, p))
    return 1.0 + (p / 20.0) * 0.25


def _apply_user_boost_to_pedal(ped: dict, user_boost_pct: int) -> dict:
    """
    사용자 부스트(–15..+15)를 Glide/Jerk/Agility 및 AccelScale에 반영.
    - 음수: Glide ↑, Jerk ↓, Agility ↓, AccelScale < 1.0
    - 양수: Glide ↓, Jerk ↑, Agility ↑, AccelScale > 1.0
    """
    out = dict(ped or {})
    t = max(-20, min(20, int(user_boost_pct))) / 20.0  # –1..+1

    # 현재 값
    try: base_glide = float(out.get("GlideAggressiveness", 0.50))
    except Exception: base_glide = 0.50
    try: base_jerk = float(out.get("JerkLimit", 2.50))
    except Exception: base_jerk = 2.50
    try: base_ag = float(out.get("AgilityBump", 0.02))
    except Exception: base_ag = 0.02

    # 튜닝 델타
    glide_new = max(0.00, min(1.00, base_glide - 0.25 * t))  # t<0 => +, t>0 => -
    jerk_new  = max(1.20, min(4.00,  base_jerk  + 0.80 * t))
    ag_new    = max(0.00, min(0.10,  base_ag    + 0.06 * t))

    out["GlideAggressiveness"] = f"{glide_new:.2f}"
    out["JerkLimit"]           = f"{jerk_new:.2f}"
    out["AgilityBump"]         = f"{ag_new:.2f}"

    # 가속 스케일 (컨트롤러가 곱해 쓰는 값)
    acc_scale = _accel_scale_from_pct(int(user_boost_pct))
    out["AccelScale"]    = f"{acc_scale:.3f}"
    out["AccelScalePct"] = int(round((acc_scale - 1.0) * 100))  # 보기용
    return out

# --------- 운전자 성향 + 브레이크 빈도 → DynTR/TTC/THW/ΔTR 캡 ---------
def _compute_dyntr_overrides(is_hw: bool):
    bs = _clamp01(DRIVER_PROFILE.get("brake_sens", 0.5))
    brake_freq_score = _clamp01(BRAKE_METRICS["score"])
    eff = max(bs, brake_freq_score)  # 더 보수적으로

    # 사용자가 요청한 권장 범위에 맞춤
    # - 고속도로 ΔTR 캡: 1.2~1.4
    # - 도심 ΔTR 캡: 0.8~1.0
    max_delta_hw    = _lerp(1.20, 1.40, eff)
    max_delta_urban = _lerp(0.80, 1.00, eff)

    # 브레이크 자주 밟음 → TTC 게이트/게인 상향
    ttc_gate_s = _lerp(3.50, 4.00, eff)          # 3.5 ~ 4.0
    thw_gain   = 1.00 + _lerp(0.10, 0.20, eff)   # +0.10 ~ +0.20
    ttc_gain   = 1.00 + _lerp(0.10, 0.20, eff)   # +0.10 ~ +0.20

    return {
        "TTCGateS": round(ttc_gate_s, 2),
        "THWGain":  round(thw_gain, 2),
        "TTCGain":  round(ttc_gain, 2),
        "MaxDeltaHW": round(max_delta_hw, 2),
        "MaxDeltaUrban": round(max_delta_urban, 2),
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
            "updateTime": f.get("updateTime"),
            "startNodeName": f.get("startNodeName"),
            "endNodeName": f.get("endNodeName"),
            "localDong": f.get("localDong"),  # ★ 응답에 현위치 동 포함
        })
    return jsonify({"features": transformed})

def traffic_params_only(tr):
    return decide_params_from_traffic(None, tr)

@app.route("/traffic_decision")
def traffic_decision():
    return jsonify(traffic_params_only(latest_traffic))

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

        # ★ 신규 키들도 외부에서 직접 세팅 가능하게
        "DynTR_TTCGateS":"DynTR_TTCGateS",
        "DynTR_THWGain":"DynTR_THWGain",
        "DynTR_TTCGain":"DynTR_TTCGain",
        "DynTR_MaxDeltaHW":"DynTR_MaxDeltaHW",
        "DynTR_MaxDeltaUrban":"DynTR_MaxDeltaUrban",

        "EngineBrakeLevel": "EngineBrakeLevel",
        "DistanceAdvanceRatio": "DistanceAdvanceRatio",

        "accelBoostPct": "accelBoost",  # 과거 호환 → 부호 허용값으로 저장
        "BoostUserPct": "accelBoost",  # 과거 호환 → 부호 허용값으로 저장

    }
    for key, value in new_data.items():
        try:
            mapped = param_key_map.get(key, key)

            if mapped in ["AccelControl","DynamicTRGap","currentProfile"]:
                data[mapped] = str(value); put_param_safe(mapped, value)

            elif mapped == "minTR":
                norm = _clamp_float(value, 0.50, ABS_MINTR_MAX, digits=2)
                data[mapped] = norm; put_param_safe(mapped, norm)

            elif mapped == "globalDfMod":
                norm = _clamp_float(value, 1.00, ABS_GDF_MAX, digits=2)
                data[mapped] = norm; put_param_safe(mapped, norm)

            elif mapped == "accelBoost":
                try:
                  iv = int(round(float(value)))
                except Exception:
                  iv = 0
                iv = -20 if iv < -20 else (20 if iv > 20 else iv)
                data["accelBoost"] = iv
                put_param_safe("AccelBoost", iv)

            elif mapped == "AgilityBump":
                norm = _clamp_float(value, 0.00, 0.10, digits=2)
                data[mapped] = norm; put_param_safe(mapped, norm)

            elif mapped == "GlideAggressiveness":
                norm = _clamp_float(value, 0.00, 1.00, digits=2)
                data[mapped] = norm; put_param_safe(mapped, norm)

            elif mapped == "JerkLimit":
                norm = _nonneg_float(value, default=DEFAULTS["JerkLimit"], digits=2, hi=10.0)
                data[mapped] = norm; put_param_safe(mapped, norm)

            elif mapped in ["DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban"]:
                # 간단 범위 방어
                if mapped == "DynTR_TTCGateS":
                    norm = _clamp_float(value, 2.0, 5.0, digits=2)
                elif mapped in ["DynTR_THWGain","DynTR_TTCGain"]:
                    norm = _clamp_float(value, 0.50, 2.50, digits=2)
                elif mapped == "DynTR_MaxDeltaHW":
                    norm = _clamp_float(value, 1.00, 2.00, digits=2)
                elif mapped == "DynTR_MaxDeltaUrban":
                    norm = _clamp_float(value, 0.50, 1.50, digits=2)
                else:
                    norm = str(value)
                data[mapped] = norm; put_param_safe(mapped, norm)

            # ▼ 여기 추가: 0~3 정수로 저장 + Params.put
            elif mapped == "EngineBrakeLevel":
                try:
                    iv = int(value)
                except Exception:
                    iv = 0
                iv = max(0, min(3, iv))
                data[mapped] = str(iv)
                put_param_safe(mapped, iv)  # ★ 반드시 put

            # ▼ 추가: DistanceAdvanceRatio -20~+20
            elif mapped == "DistanceAdvanceRatio":
                try:
                    iv = int(float(value))
                except Exception:
                    iv = 0
                iv = -20 if iv < -20 else (20 if iv > 20 else iv)
                data[mapped] = iv
                put_param_safe(mapped, iv)

            else:
                data[mapped] = str(value)

        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

@app.get('/api/params/EngineBrakeLevel')
def get_engine_brake_level():
    # 1) Params 에 있으면 우선
    try:
        v = params.get("EngineBrakeLevel", encoding="utf8")
        if v is not None:
            return jsonify({"value": str(int(v))})
    except Exception:
        pass

    # 2) 파일(load_params)에서 폴백
    try:
        v = load_params().get("EngineBrakeLevel", 0)
        return jsonify({"value": str(int(v))})
    except Exception:
        return jsonify({"value": "0"})

@app.post('/api/params/EngineBrakeLevel')
def set_engine_brake_level():
    j = request.get_json(silent=True) or {}
    raw = j.get("value", 0)
    try:
        iv = int(raw)
    except Exception:
        iv = 0
    # 1~3으로 클램프
    iv = 0 if iv < 0 else (3 if iv > 3 else iv)

    # 파일 저장
    data = load_params()
    data["EngineBrakeLevel"] = iv
    save_params(data)

    # Params.put (문자열로)
    try:
        put_param_safe("EngineBrakeLevel", iv)
    except Exception as e:
        print("[Params.put error] EngineBrakeLevel:", e)

    return jsonify({"ok": True, "value": str(iv)})

@app.get('/api/params/AccelBoostPct')
def get_accel_boost_pct():
    # 호환용: 이제 accelBoost(–20~+20)를 그대로 반환
    try:
        v = params.get("accelBoost", encoding="utf8")
        if v is None:
            v = load_params().get("accelBoost", 0)
        vv = int(round(float(v)))
        vv = -20 if vv < -20 else (20 if vv > 20 else vv)
        return jsonify({"value": str(vv)})
    except Exception:
        return jsonify({"value": "0"})


@app.route("/gps_stream")
def gps_stream():
    # 튜닝 파라미터
    THRESH_SPEED_KMH = 0.2     # 속도 변화 임계
    THRESH_MOVE_M    = 5.0     # 위치 변화 임계
    FORCE_INTERVAL_S = 0.25    # 강제 전송 주기 상한
    LOOP_SLEEP_S     = 0.10    # 10Hz

    def event_stream():
        prev = None
        last_sent_t = 0.0
        hb_t0 = time.time()

        while True:
            cur = get_last_gps_copy()
            out = {
                "lat": round(cur["lat"], 6) if cur["lat"] is not None else None,
                "lon": round(cur["lon"], 6) if cur["lon"] is not None else None,
                "speed": round(float(cur["speed"] or 0.0), 2),
                "isHighway": bool(get_is_highway()),
                "isEngineBrake": bool(get_is_engineBrake()),
                "ts": cur.get("ts"),
            }

            need_send = False
            now = time.time()

            if prev is None:
                need_send = True
            else:
                d_spd = abs((out["speed"] or 0.0) - (prev["speed"] or 0.0))
                d_m = meters_between(prev["lat"], prev["lon"], out["lat"], out["lon"])

                # ★ 방금 GPS가 끊긴 전이(값 → null)면 즉시 전송
                if (prev.get("lat") is not None or prev.get("lon") is not None) and \
                   (out.get("lat") is None or out.get("lon") is None):
                    need_send = True

                if d_spd >= THRESH_SPEED_KMH or d_m >= THRESH_MOVE_M:
                    need_send = True
                elif (now - last_sent_t) >= FORCE_INTERVAL_S:
                    need_send = True

            if need_send:
                yield f"data: {json.dumps(out, ensure_ascii=False)}\n\n"
                prev = out
                last_sent_t = now

            # 15초마다 하트비트(중간 프록시 타임아웃 방지)
            if now - hb_t0 >= 15:
                yield ": ping\n\n"
                hb_t0 = now

            time.sleep(LOOP_SLEEP_S)

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return Response(stream_with_context(event_stream()),
                    mimetype="text/event-stream", headers=headers)

@app.route("/gps_status")
def gps_status():
    if last_gps_status["lat"] is not None and last_gps_status["lon"] is not None:
        response = last_gps_status.copy()
        response["isHighway"] = get_is_highway()
        response["isEngineBrake"] = get_is_engineBrake()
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
            "AgilityBump","GlideAggressiveness","JerkLimit","currentProfile",
            # ★ 신규 키
            "DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban",
            "EngineBrakeLevel","DistanceAdvanceRatio"]
    for key in keys:
        if key not in new_data: continue
        val = new_data[key]
        try:
            if key in ["AccelControl","DynamicTRGap","currentProfile"]:
                data[key] = str(val); put_param_safe(key, val)

            elif key == "minTR":
                norm = _clamp_float(val, 0.50, ABS_MINTR_MAX, digits=2)
                data[key] = norm; put_param_safe(key, norm)

            elif key == "globalDfMod":
                norm = _clamp_float(val, 1.00, ABS_GDF_MAX, digits=2)
                data[key] = norm; put_param_safe(key, norm)

            elif key == "accelBoost":
                try:
                   iv = int(round(float(val)))
                except Exception:
                   iv = 0
                   iv = -20 if iv < -20 else (20 if iv > 20 else iv)
                   data["accelBoost"] = iv
                   put_param_safe("AccelBoost", iv)

            elif key == "AgilityBump":
                norm = _clamp_float(val, 0.00, 0.10, digits=2)
                data[key] = norm; put_param_safe(key, norm)

            elif key == "GlideAggressiveness":
                norm = _clamp_float(val, 0.00, 1.00, digits=2)
                data[key] = norm; put_param_safe(key, norm)

            elif key == "JerkLimit":
                norm = _nonneg_float(val, default=DEFAULTS["JerkLimit"], digits=2, hi=10.0)
                data[key] = norm; put_param_safe(key, norm)

            elif key in ["DynTR_TTCGateS","DynTR_THWGain","DynTR_TTCGain","DynTR_MaxDeltaHW","DynTR_MaxDeltaUrban"]:
                if key == "DynTR_TTCGateS":
                    norm = _clamp_float(val, 2.0, 5.0, digits=2)
                elif key in ["DynTR_THWGain","DynTR_TTCGain"]:
                    norm = _clamp_float(val, 0.50, 2.50, digits=2)
                elif key == "DynTR_MaxDeltaHW":
                    norm = _clamp_float(val, 1.00, 2.00, digits=2)
                elif key == "DynTR_MaxDeltaUrban":
                    norm = _clamp_float(val, 0.50, 1.50, digits=2)
                else:
                    norm = str(val)
                data[key] = norm; put_param_safe(key, norm)

            elif key == "EngineBrakeLevel":
                try:
                    iv = int(val)
                except Exception:
                    iv = 0
                iv = max(0, min(3, iv))  # 0~3으로 클램프
                data[key] = str(iv)
                put_param_safe("EngineBrakeLevel", iv)  # ★ 컨트롤러가 읽는 저장소에 기록

            elif key == "DistanceAdvanceRatio":
                try:
                    iv = int(float(val))
                except Exception:
                    iv = 0
                iv = -20 if iv < -20 else (20 if iv > 20 else iv)  # -20~+20
                data[key] = iv
                put_param_safe("DistanceAdvanceRatio", iv)

        except Exception as e:
            print(f"Error updating {key}: {e}")
    save_params(data)
    return jsonify({"status":"ok"})

@app.route("/healthcheck_status", methods=["GET"])
def healthcheck_status():
    ran = _already_ran_this_boot()
    mtime = None
    try:
        st = os.stat(HEALTH_MARKER); mtime = int(st.st_mtime)
    except Exception:
        pass
    return jsonify({
        "ran_this_boot": ran,
        "boot_id": _read_boot_id(),
        "marker_mtime": mtime,
        "script_exists": os.path.isfile(MONITOR_SCRIPT),
    })

@app.route("/healthcheck_run", methods=["POST"])
def healthcheck_run():
    if _already_ran_this_boot():
        return jsonify({"status":"already_ran_this_boot"}), 409
    try:
        pid = _start_monitor_bg()
        _write_marker()
        return jsonify({"status":"ok", "pid": pid})
    except FileNotFoundError:
        return jsonify({"status":"error", "error":"script_not_found"}), 404
    except PermissionError:
        return jsonify({"status":"error", "error":"permission_denied"}), 403
    except Exception as e:
        return jsonify({"status":"error", "error": str(e)}), 500

# === Driver personality API ===
@app.route("/driver_personality", methods=["GET","POST"])
def driver_personality():
    if request.method == "GET":
        return jsonify({
            "brake_sens": DRIVER_PROFILE["brake_sens"],
            "accel_sens": DRIVER_PROFILE["accel_sens"],
        })
    j = request.json or {}
    if "brake_sens" in j: DRIVER_PROFILE["brake_sens"] = _clamp01(j["brake_sens"])
    if "accel_sens" in j: DRIVER_PROFILE["accel_sens"] = _clamp01(j["accel_sens"])
    return jsonify({"status":"ok", "profile": DRIVER_PROFILE})

# === Driving metrics API (브레이크 빈도 확인용) ===
@app.route("/driving_metrics", methods=["GET"])
def driving_metrics():
    return jsonify({
        "events_last_5m": len(BRAKE_METRICS["events_5m"]),
        "freq_per_min": BRAKE_METRICS["freq_per_min"],
        "score": BRAKE_METRICS["score"],
    })

@app.route("/driver_feel", methods=["GET"])
def driver_feel():
    return jsonify(_compute_driver_feel())

@app.route("/debug/meminfo", methods=["GET"])
def debug_meminfo():
    return jsonify({"mem": _read_meminfo_kb(),
                    "dong_cache": len(_dong_cache),
                    "name_cache": len(_name_cache)})

@app.route("/debug/cleanup", methods=["POST"])
def debug_cleanup():
    before = _read_meminfo_kb()
    _soft_housekeeping(force=True)
    after = _read_meminfo_kb()
    return jsonify({"status": "ok", "before": before, "after": after,
                    "dong_cache": len(_dong_cache),
                    "name_cache": len(_name_cache)})

def load_params():
    """런타임 파라미터 로더 스텁(dict 반환). 실제 환경에서는 Params() 등으로 교체."""
    return {
        # 6:4 비율(합은 아래에서 자동 정규화됨)
        "TmapMixWtr": 0.60,
        "TmapMixWdf": 0.40,
        # 민첩 전역 게인(>1 크면 df 쪽 증폭) / minTR 전역 시프트
        "TmapGdfGain": 1.20,
        "TmapMinTRShift": -0.30,
        # 공격성 바이어스(-2~+2)
        "TmapAggrBias": 2,
        # 거리 선행(%) -20~+20
        "DistanceAdvanceRatio": 0,
        # 사용자 부스트(%) -20~+20 (페달 추천과 df/minTR 보정에 활용)
        "UserAccelBoostPct": 0,
        # 민첩 곡선 게인(기본 1.10=+10%) — df를 조금 더 ‘민첩’하게 스케일
        "TmapAgileGain": 1.10,
    }

def save_params(data):
    with save_lock:
        try:
            with open(PARAM_FILE,"w") as f:
                json.dump(data,f)
        except Exception as e:
            print("Error saving params:",e)

# ------------------ 서버 실행 ------------------
def main():
    collect_boot_report()  # ← 추가: 가장 먼저 호출
    # 앱/서비스 초기화 시점에 한 번만
    stop_evt, threads = start_traffic_pipeline()

    threading.Thread(target=gps_listener, daemon=True).start()
    threading.Thread(target=sm_updater, daemon=True).start()
    threading.Thread(target=_heartbeat_writer, daemon=True).start()   # ★ 추가
    threading.Thread(target=driving_metrics_updater, daemon=True).start()  # ★ 추가

    # Flask 개발서버는 reloader 끄고 쓰세요(중복 프로세스 방지)
    app.run(host="0.0.0.0", port=8080, debug=False, use_reloader=False, threaded=True)

if __name__=="__main__":
    main()
