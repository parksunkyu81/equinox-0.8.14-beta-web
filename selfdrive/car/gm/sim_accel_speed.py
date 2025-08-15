import numpy as np
import matplotlib.pyplot as plt
from common.numpy_fast import clip

DT_CTRL = 0.01  # 제어 주기 10ms

# ------------------------------
# 상수값
# ------------------------------
ACCEL_MIN = -4.5
ACCEL_MAX = 2.0
ACCEL_RISE_RATE_LOW = 2.5   # 1~30 km/h 빠른 가속
ACCEL_RISE_RATE_HIGH = 0.5  # 30+ km/h 안정적 가속
ACCEL_FALL_RATE = 3.0

# ------------------------------
# Dummy 차량/환경 파라미터
# ------------------------------
class DummyCP:
    class longitudinalTuning:
        kpV = [
            1.10,  # 0 km/h   (민첩성 유지)
            1.05,  # 5 km/h
            1.00,  # 10 km/h
            0.92,  # 20 km/h
            0.85,  # 30 km/h
            0.60,  # 50 km/h
            0.55,  # 60 km/h
            0.48,  # 80 km/h
            0.40  # 130 km/h
        ]
        kiV = [
            0.20,  # 0 km/h (기존보다 올려 출발/저속에서 잔여오차 보정)
            0.12,  # 25 km/h
            0.06  # 130 km/h
        ]
        kf = 0.0
    vEgoStopping = 0.5
    vEgoStarting = 0.5
    longitudinalActuatorDelayLowerBound = 0.04
    longitudinalActuatorDelayUpperBound = 0.10
    stoppingControl = False
    stopAccel = -1.2
    stoppingDecelRate = 0.8

class DummyCS:
    def __init__(self):
        self.vEgo = 0.0
        self.brakePressed = False
        self.gasPressed = False
        self.cruiseState = type('cruise', (), {'standstill': False})

# ------------------------------
# PID Controller
# ------------------------------
class PIDController:
    def __init__(self, kp, ki, k_f=0.0):
        self.kpV = kp[0] if isinstance(kp, (list, tuple)) else kp
        self.kiV = ki[0] if isinstance(ki, (list, tuple)) else ki
        self.kf = k_f
        self.integrator = 0.0
        self.pos_limit = ACCEL_MAX
        self.neg_limit = ACCEL_MIN

    def reset(self):
        self.integrator = 0.0

    def update(self, error, feedforward=0.0, freeze_integrator=False):
        if not freeze_integrator:
            self.integrator += error * DT_CTRL
        val = self.kpV * error + self.kiV * self.integrator + self.kf * feedforward
        return clip(val, self.neg_limit, self.pos_limit)

# ------------------------------
# LongControl
# ------------------------------
class LongControl:
    def __init__(self, CP):
        self.CP = CP
        self.cfg = {
            "ACCEL_MIN": ACCEL_MIN,
            "ACCEL_MAX": ACCEL_MAX,
            "ACCEL_RISE_RATE_LOW": ACCEL_RISE_RATE_LOW,
            "ACCEL_RISE_RATE_HIGH": ACCEL_RISE_RATE_HIGH,
            "ACCEL_FALL_RATE": ACCEL_FALL_RATE,
        }
        self.pid = PIDController(CP.longitudinalTuning.kpV, CP.longitudinalTuning.kiV)
        self.v_pid = 0.0
        self.last_output_accel = 0.0
        self._last_cmd_accel = 0.0
        self._last_v_target = 0.0

    def reset(self, v_pid):
        self.pid.reset()
        self.v_pid = v_pid
        self._last_cmd_accel = 0.0
        self._last_v_target = v_pid

    def _rate_limit(self, desired, last, v_ego):
        kph = v_ego * 3.6
        rise_rate = self.cfg["ACCEL_RISE_RATE_LOW"] if kph <= 30 else self.cfg["ACCEL_RISE_RATE_HIGH"]
        dv_max_up = rise_rate * DT_CTRL
        dv_max_dn = self.cfg["ACCEL_FALL_RATE"] * DT_CTRL
        if desired > last:
            return min(desired, last + dv_max_up)
        else:
            return max(desired, last - dv_max_dn)

    def update(self, v_target, CS):
        error = v_target - CS.vEgo
        cmd = self.pid.update(error)
        cmd = self._rate_limit(cmd, self._last_cmd_accel, CS.vEgo)
        self._last_cmd_accel = cmd
        self.last_output_accel = cmd
        CS.vEgo += cmd * DT_CTRL
        return CS.vEgo, cmd

# ------------------------------
# 시뮬레이션
# ------------------------------
CP = DummyCP()
CS = DummyCS()
lc = LongControl(CP)

v_target_end = 145 / 3.6  # m/s
time_history = []
speed_history = []
accel_history = []

zone_times = {}  # 속도 구간별 시간
zones = [(1,30),(30,70),(70,145)]
zone_flags = {z: False for z in zones}

t = 0.0
while CS.vEgo < v_target_end:
    v, a = lc.update(v_target_end, CS)
    speed_history.append(v*3.6)  # km/h
    accel_history.append(a)
    time_history.append(t)

    # 속도 구간 체크
    for z in zones:
        if not zone_flags[z]:
            if CS.vEgo*3.6 >= z[1]:
                zone_times[z] = t
                zone_flags[z] = True

    t += DT_CTRL

# ------------------------------
# 그래프 그리기 및 저장
# ------------------------------
plt.figure(figsize=(10,6))
plt.plot(time_history, speed_history, label='Speed (km/h)')
plt.plot(time_history, accel_history, label='Accel (m/s²)')
plt.xlabel('Time (s)')
plt.ylabel('Speed (km/h) / Accel (m/s²)')
plt.title('Equinox Diesel 0-145 km/h Acceleration Simulation')

# 속도 구간별 시간 표시
text_y = max(speed_history)*0.9
for i, z in enumerate(zones):
    t_taken = zone_times[z] if z in zone_times else np.nan
    plt.text(time_history[-1]*0.02, text_y - i*10, f"{z[0]}~{z[1]} km/h: {t_taken:.2f} s", fontsize=10, color='red')

plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig('D:/sim_accel_speed_full_zones.png')
