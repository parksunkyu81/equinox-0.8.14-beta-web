#!/system/bin/sh
# Root 전용: Flask 웹UI 하트비트 감시 & 자동 재시작

APP_DIR="/data/openpilot/selfdrive/webui"
APP_MAIN="openpilot_control_web.py"
HEARTBEAT_FILE="/data/openpilot/webui_heartbeat"

# 하트비트는 3s마다 쓰이므로 15s 이상 멈추면 비정상으로 판단
STALE_SEC=15

# 로그 & PID 파일
LOG="/data/openpilot/webui_monitor.log"
PIDFILE="/data/openpilot/webui_web.pid"      # 웹 프로세스 PID
MONPID="/data/openpilot/webui_monitor.pid"   # 모니터 PID

# python 바이너리 탐색 (python3 > python)
PYTHON_BIN="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || echo python)"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

start_app() {
  if pgrep -f "$APP_MAIN" >/dev/null 2>&1; then
    log "app already running"
    return
  fi
  cd "$APP_DIR" || { log "cd fail: $APP_DIR"; return; }
  log "starting app: $PYTHON_BIN $APP_MAIN"
  # 버퍼링 방지
  export PYTHONUNBUFFERED=1
  nohup "$PYTHON_BIN" "$APP_MAIN" >>"$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  log "started app pid $(cat "$PIDFILE" 2>/dev/null)"
}

stop_app() {
  if [ -f "$PIDFILE" ]; then
    pid="$(cat "$PIDFILE" 2>/dev/null)"
  fi
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    log "stopping app pid $pid"
    kill "$pid" 2>/dev/null
    # 최대 5초 대기 후 강제 종료
    for i in 1 2 3 4 5; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    kill -9 "$pid" 2>/dev/null
  else
    # pidfile이 없거나 안 맞을 때 패턴으로 정리
    pkill -f "$APP_MAIN" 2>/dev/null
  fi
  rm -f "$PIDFILE"
}

get_hb_age() {
  now="$(date +%s)"
  if [ -f "$HEARTBEAT_FILE" ]; then
    # 파일 내용이 epoch(float)라면 그것을 사용(가장 이식성 좋음)
    hb="$(cat "$HEARTBEAT_FILE" 2>/dev/null | tr -d '\r' | cut -d. -f1)"
    case "$hb" in
      ''|*[!0-9]*) echo 99999 ;;
      *) echo $((now - hb)) ;;
    esac
  else
    echo 99999
  fi
}

# 단일 인스턴스 가드
if [ -f "$MONPID" ]; then
  old="$(cat "$MONPID" 2>/dev/null)"
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    log "monitor already running as PID $old"
    exit 0
  fi
fi
echo $$ > "$MONPID"
trap 'log "monitor stopping"; rm -f "$MONPID"; exit 0' INT TERM

# 부팅 직후 1회 기동 보장
start_app

# 메인 루프
while true; do
  age="$(get_hb_age)"

  # 하트비트가 오래되었으면 재시작
  if [ "$age" -ge "$STALE_SEC" ]; then
    log "heartbeat stale (age=${age}s >= ${STALE_SEC}s) → restart app"
    stop_app
    start_app
    sleep 3   # 재시작 폭주 방지
  fi

  # 프로세스가 아예 없으면 기동
  if ! pgrep -f "$APP_MAIN" >/dev/null 2>&1; then
    log "process not found → start"
    start_app
  fi

  sleep 5
done
