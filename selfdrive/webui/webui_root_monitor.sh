#!/system/bin/sh
# Root: Flask 웹UI 하트비트 감시 & 자동 재시작 (OpenPilot 0.8.14 / OnePlus)
# 앱이 3초마다 /data/openpilot/webui_heartbeat 를 갱신한다고 가정(_heartbeat_writer 사용)

APP_DIR="/data/openpilot/selfdrive/webui"
APP_MAIN="openpilot_control_web.py"
PYTHON_BIN="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || echo python)"
HEARTBEAT_FILE="/data/openpilot/webui_heartbeat"

# 하트비트는 3s 주기 → 15s 이상 멈추면 비정상 판단
STALE_SEC=15

LOG="$APP_DIR/webui_monitor.log"
PIDFILE="$APP_DIR/webui_web.pid"

# 필수 환경 (common, cereal 등 상대 import가 실패하지 않도록)
export PYTHONPATH="/data/openpilot:${PYTHONPATH}"
export PYTHONUNBUFFERED=1

# 리소스 제한 완화(있으면 적용)
ulimit -n 16384 2>/dev/null
ulimit -s 8192  2>/dev/null

log(){ echo "[$(date '+%F %T')] $*" >>"$LOG"; }

rotate_logs(){
  [ -f "$LOG" ] || return
  # 2MB 넘으면 롤테이트
  size=$(wc -c < "$LOG" 2>/dev/null)
  [ -z "$size" ] && return
  if [ "$size" -gt 2097152 ]; then
    mv "$LOG" "$LOG.$(date +%Y%m%d_%H%M%S)" 2>/dev/null
  fi
}

is_running(){
  # PIDFILE 우선 확인
  if [ -f "$PIDFILE" ]; then
    pid="$(cat "$PIDFILE" 2>/dev/null)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  # 패턴으로도 보조 확인
  pgrep -f "$APP_MAIN" >/dev/null 2>&1
}

start_app(){
  if is_running; then
    log "app already running"
    return
  fi
  cd "$APP_DIR" || { log "cd fail: $APP_DIR"; return; }
  rotate_logs
  log "starting app: $PYTHON_BIN $APP_MAIN"
  # 백그라운드 실행
  nohup "$PYTHON_BIN" "$APP_MAIN" >>"$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  log "started app pid $(cat "$PIDFILE" 2>/dev/null)"
}

stop_app(){
  [ -f "$PIDFILE" ] && pid="$(cat "$PIDFILE" 2>/dev/null)" || pid=""
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    log "stopping app pid $pid"
    kill "$pid" 2>/dev/null
    sleep 2
  fi
  # 혹시 남아있으면 패턴으로 정리
  pkill -f "$APP_MAIN" 2>/dev/null
  rm -f "$PIDFILE"
}

hb_age(){
  # 하트비트 파일이 epoch(초) 문자열을 담고 있다는 가정
  [ -f "$HEARTBEAT_FILE" ] || { echo 99999; return; }
  now=$(date +%s)
  hb_raw="$(cut -d. -f1 "$HEARTBEAT_FILE" 2>/dev/null)"
  case "$hb_raw" in
    ''|*[!0-9]*) echo 99999 ;;
    *) echo $((now - hb_raw)) ;;
  esac
}

# (선택) 디바이스 절전/도즈 완화: root면 시스템 명령 사용 가능
# 너무 공격적인 절전이면 아래 주석 해제
# cmd deviceidle disable        2>/dev/null
# settings put global stay_on_while_plugged_in 3 2>/dev/null

log "==== webui_root_monitor start ===="
start_app

# 메인 루프
while :; do
  age="$(hb_age)"

  # 하트비트 오래 멈추면 재시작
  if [ "$age" -ge "$STALE_SEC" ]; then
    log "heartbeat stale (${age}s >= ${STALE_SEC}s) -> restart"
    stop_app
    start_app
    sleep 3
  fi

  # 프로세스가 없으면 재기동
  if ! is_running; then
    log "process not found -> start"
    start_app
  fi

  sleep 5
done
