#!/bin/bash
# Flask 웹 서버 실행 스크립트
# openpilot_control_web.py를 백그라운드에서 실행

# Python3 경로 확인 (OpenPilot 기본 Python3 사용)
PYTHON=$(which python3)

# Flask 서버 경로
WEB_APP="/data/openpilot/selfdrive/webui/openpilot_control_web.py"

# 서버 실행 (백그라운드)
$PYTHON $WEB_APP &