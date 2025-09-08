#!/usr/bin/bash

export PASSIVE="0"
exec ./launch_chffrplus.sh
nohup python3 /data/openpilot/selfdrive/webui/openpilot_control_web.py > /data/openpilot/selfdrive/webui/openpilot_control_web.log 2>&1 &

