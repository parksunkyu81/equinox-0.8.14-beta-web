import matplotlib.pyplot as plt
from itertools import accumulate

# ------------------------------
# KP/KI 데이터
# ------------------------------
kpBP_baseline = [0., 5., 10., 20., 30., 50., 60., 80., 130.]
kpV_baseline = [0.82, 0.76, 0.68, 0.63, 0.58, 0.53, 0.48, 0.43, 0.39]
kiBP_baseline = [0., 25., 130.]
kiV_baseline = [0.16, 0.12, 0.08]

kpBP_proposed = [0., 5., 10., 20., 30., 50., 60., 80., 130.]
kpV_proposed = [0.78, 0.74, 0.68, 0.64, 0.60, 0.56, 0.52, 0.48, 0.45]
kiBP_proposed = [0., 25., 130.]
kiV_proposed = [0.18, 0.13, 0.09]

# ------------------------------
# Speed 데이터
# ------------------------------
speed_data = list(range(0, 140, 10))  # 0~130 km/h

# ------------------------------
# 단순 보간 함수
# ------------------------------
def linear_interpolate(x_points, y_points, x):
    if x <= x_points[0]:
        return y_points[0]
    elif x >= x_points[-1]:
        return y_points[-1]
    for i in range(1, len(x_points)):
        if x_points[i-1] <= x <= x_points[i]:
            x0, x1 = x_points[i-1], x_points[i]
            y0, y1 = y_points[i-1], y_points[i]
            return y0 + (y1 - y0) * (x - x0)/(x1 - x0)
    return y_points[-1]

# ------------------------------
# Accel Command 계산
# ------------------------------
def compute_accel_cmd(kpBP, kpV, kiBP, kiV, speed_data, target_speed=130):
    accel_cmd = []
    ki_values = [linear_interpolate(kiBP, kiV, s) for s in speed_data]
    kp_values = [linear_interpolate(kpBP, kpV, s) for s in speed_data]
    # 속도 오차
    speed_error = [target_speed - s for s in speed_data]
    # 누적 KI (적분 효과)
    ki_integral = list(accumulate([ke*0.1 for ke in ki_values]))  # 단순 누적
    for i in range(len(speed_data)):
        cmd = kp_values[i]*speed_error[i] + ki_integral[i]
        accel_cmd.append(cmd)
    return accel_cmd

# 계산
accel_baseline = compute_accel_cmd(kpBP_baseline, kpV_baseline, kiBP_baseline, kiV_baseline, speed_data)
accel_proposed = compute_accel_cmd(kpBP_proposed, kpV_proposed, kiBP_proposed, kiV_proposed, speed_data)

# ------------------------------
# 그래프 출력
# ------------------------------
plt.figure(figsize=(15, 5))

# KP 곡선
plt.subplot(1, 3, 1)
plt.plot(kpBP_baseline, kpV_baseline, 'o-', label='Baseline kpV', color='blue')
plt.plot(kpBP_proposed, kpV_proposed, 's-', label='Proposed kpV', color='red')
plt.title('KP Speed Curve (Acceleration Response)')
plt.xlabel('Speed (km/h)')
plt.ylabel('KP Value')
plt.grid(True)
plt.legend()

# KI 곡선
plt.subplot(1, 3, 2)
plt.plot(kiBP_baseline, kiV_baseline, 'o-', label='Baseline kiV', color='blue')
plt.plot(kiBP_proposed, kiV_proposed, 's-', label='Proposed kiV', color='red')
plt.title('KI Speed Curve (Error Compensation)')
plt.xlabel('Speed (km/h)')
plt.ylabel('KI Value')
plt.grid(True)
plt.legend()

# Accel Command 비교
plt.subplot(1, 3, 3)
plt.plot(speed_data, accel_baseline, 'o-', label='Baseline AccelCmd', color='blue')
plt.plot(speed_data, accel_proposed, 's-', label='Proposed AccelCmd', color='red')
plt.title('Accel Command Comparison')
plt.xlabel('Speed (km/h)')
plt.ylabel('Accel Command')
plt.grid(True)
plt.legend()

plt.suptitle('OpenPilot Longitudinal Tuning Comparison - Equinox 2020 Diesel')
plt.tight_layout()
plt.savefig("accel_compare_auto.png", dpi=300)
print("그래프를 accel_compare_auto.png 파일로 저장했습니다.")
