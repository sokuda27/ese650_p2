import numpy as np
from quaternion import Quaternion
from scipy.spatial.transform import Rotation as Rot
from scipy.linalg import sqrtm

# ── Load data ─────────────────────────────────────────────────────────────────
data_num = 1
imu   = np.load(f'imu/imuBiased{data_num}.npy',   allow_pickle=True).item()
vicon = np.load(f'vicon/viconRot{data_num}.npy', allow_pickle=True).item()

accel    = imu['accel']
gyro     = imu['gyro']
ts       = np.squeeze(imu['ts'])

beta_acc  = np.array([47.78555813,  45.60324748, -45.66755857])
beta_gyro = np.array([ 6.01221515,   6.26522881,   5.06581312])

accel_cal = accel - beta_acc
gyro_cal  = gyro  - beta_gyro

# ── Test 1: Is accel_cal reasonable? ─────────────────────────────────────────
print("=== TEST 1: Calibrated accel at rest (first 5 samples) ===")
print("Should be close to [0, 0, 9.81] if IMU is flat and stationary")
for i in range(5):
    print(f"  accel_cal[{i}] = {accel_cal[i]}")

print("\n=== TEST 2: Calibrated gyro at rest (first 5 samples) ===")
print("Should be close to [0, 0, 0]")
for i in range(5):
    print(f"  gyro_cal[{i}] = {gyro_cal[i]}")

# ── Test 2: Is the measurement model correct? ─────────────────────────────────
print("\n=== TEST 3: Measurement model at identity quaternion ===")
print("With q=identity, g' = q^{-1}*g*q should equal g_world = [0,0,9.81]")

q_id = Quaternion()  # identity
g_world = np.array([0.0, 0.0, 9.81])
g_q = Quaternion(0, g_world)
g_body_q = q_id.inv() * g_q * q_id
print(f"  g_body via quaternion sandwich: {g_body_q.vec()}")
print(f"  Expected:                       {g_world}")

# Also test with rotation matrix
def quat_to_rotm(q):
    w, x, y, z = q.q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)  ],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)  ],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]
    ])

R_id = quat_to_rotm(q_id)
g_body_R = R_id.T @ g_world
print(f"  g_body via R.T @ g:             {g_body_R}")

# ── Test 3: Do consecutive measurement model calls flip sign? ─────────────────
print("\n=== TEST 4: measurement_model on first few sigma points ===")
print("Checking if accel prediction flips between sigma points")

ax0, ay0, az0 = accel_cal[0]
roll0  = np.arctan2(ay0, az0)
pitch0 = np.arctan2(-ax0, np.sqrt(ay0**2 + az0**2))
q0 = Quaternion()
R0 = Rot.from_euler('xyz', [roll0, pitch0, 0.0]).as_matrix()
q0.from_rotm(R0)
q0.normalize()

print(f"  Initial q0 = {q0.q}")

# Generate a few sigma points and check measurement predictions
P = np.diag([0.1, 0.1, 0.1, 0.5, 0.5, 0.5])
n = 6
S = np.real(sqrtm(P)) * np.sqrt(n)
w0 = gyro_cal[0].copy()

print("\n  Sigma point accel predictions (should all be near [0,0,9.81]):")
for i in range(min(6, n)):
    dx = S[:, i]
    dtheta = dx[:3]
    dq = Quaternion()
    dq.from_axis_angle(dtheta)
    q_s = q0 * dq
    q_s.normalize()

    # measurement model
    g_q = Quaternion(0, g_world)
    g_b = q_s.inv() * g_q * q_s
    print(f"  sigma[+{i}]: accel={np.round(g_b.vec(),3)}, q_scalar={q_s.q[0]:.4f}")

    dq_neg = Quaternion()
    dq_neg.from_axis_angle(-dtheta)
    q_s2 = q0 * dq_neg
    q_s2.normalize()
    g_b2 = q_s2.inv() * g_q * q_s2
    print(f"  sigma[-{i}]: accel={np.round(g_b2.vec(),3)}, q_scalar={q_s2.q[0]:.4f}")

# ── Test 4: dt sanity check ────────────────────────────────────────────────────
print("\n=== TEST 5: dt values ===")
dts = np.diff(ts[:20])
print(f"  First 10 dt values: {np.round(dts[:10], 6)}")
print(f"  Mean dt: {np.mean(dts):.6f} s  ({1/np.mean(dts):.1f} Hz)")
print(f"  Any negative dt? {np.any(dts <= 0)}")
print(f"  Any huge dt? {np.any(dts > 1.0)}")

# ── Test 5: Gyro magnitude check ──────────────────────────────────────────────
print("\n=== TEST 6: Gyro magnitude after calibration ===")
gyro_mag = np.linalg.norm(gyro_cal, axis=1)
print(f"  Mean |gyro_cal|: {np.mean(gyro_mag):.4f} rad/s")
print(f"  Max  |gyro_cal|: {np.max(gyro_mag):.4f} rad/s")
print(f"  This * mean_dt * T = total rotation = {np.mean(gyro_mag)*np.mean(np.diff(ts))*len(ts):.1f} rad")
print(f"  (should be small if bias is corrected, large if still biased)")