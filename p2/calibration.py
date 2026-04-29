import numpy as np
from scipy.spatial.transform import Rotation as Rot

data_num = 1
imu   = np.load(f'imu/imuBiased{data_num}.npy',   allow_pickle=True).item()
vicon = np.load(f'vicon/viconRot{data_num}.npy', allow_pickle=True).item()

accel    = imu['accel']
gyro     = imu['gyro']
ts_imu   = np.squeeze(imu['ts'])
ts_vicon = np.squeeze(vicon['ts'])
rotm     = vicon['rots']

# ── Helper ────────────────────────────────────────────────────────────────────
def get_R(rotm, k):
    if rotm.ndim == 3 and rotm.shape[0] == 3 and rotm.shape[1] == 3:
        return rotm[:, :, k]
    return rotm[k]

def n_frames(rotm):
    if rotm.ndim == 3 and rotm.shape[0] == 3 and rotm.shape[1] == 3:
        return rotm.shape[2]
    return rotm.shape[0]

# ── 1. ACCEL BIAS ─────────────────────────────────────────────────────────────
# Strategy: when the IMU is at rest, the only force is gravity.
# In the body frame, gravity should look like R_body^T @ [0,0,9.81].
# At the very start of the recording the platform is typically still.
# We use the Vicon rotation at t=0 to predict what accel SHOULD read,
# then bias = expected - raw.

N_still = 50   # number of samples to average over (tune if needed)

# Predicted accel in body frame from Vicon orientation
accel_expected = []
for k in range(min(N_still, n_frames(rotm))):
    # Interpolate Vicon rotation to nearest IMU timestamp
    R_k = get_R(rotm, 0)    # use first Vicon frame (assumed same start)
    g_world = np.array([0.0, 0.0, 9.81])
    accel_expected.append(R_k.T @ g_world)

accel_expected = np.mean(accel_expected, axis=0)
accel_raw_mean = np.mean(accel[:N_still], axis=0)
beta_acc = accel_expected - accel_raw_mean

print("=== ACCELEROMETER ===")
print(f"  raw mean (first {N_still} samples): {accel_raw_mean}")
print(f"  expected at rest:                   {accel_expected}")
print(f"  beta_acc  =  {beta_acc}")

# ── 2. GYRO BIAS ──────────────────────────────────────────────────────────────
# Strategy: differentiate Vicon orientation to get true angular velocity,
# interpolate onto IMU timestamps, then bias = mean(gyro_raw - omega_true).

T_vicon = n_frames(rotm)
omega_vicon = []
ts_v_mid    = []

for k in range(T_vicon - 1):
    R1 = get_R(rotm, k)
    R2 = get_R(rotm, k + 1)
    dt = ts_vicon[k + 1] - ts_vicon[k]
    if dt <= 0:
        continue
    R_rel = R1.T @ R2
    rotvec = Rot.from_matrix(R_rel).as_rotvec()   # axis-angle in body frame
    omega_vicon.append(rotvec / dt)
    ts_v_mid.append((ts_vicon[k] + ts_vicon[k + 1]) / 2.0)

omega_vicon = np.array(omega_vicon)
ts_v_mid    = np.array(ts_v_mid)

# Interpolate Vicon omega onto IMU grid (exclude last IMU sample to match length)
omega_interp = np.column_stack([
    np.interp(ts_imu[:-1], ts_v_mid, omega_vicon[:, i]) for i in range(3)
])

residual  = gyro[:-1] - omega_interp
beta_gyro = np.mean(residual, axis=0)

print("\n=== GYROSCOPE ===")
print(f"  beta_gyro = {beta_gyro}")
print(f"  |beta_gyro| = {np.linalg.norm(beta_gyro):.4f} rad/s")

print("\n=== COPY THESE INTO estimate_rot.py ===")
print(f"beta_acc  = np.array({list(np.round(beta_acc,  8))})")
print(f"beta_gyro = np.array({list(np.round(beta_gyro, 8))})")