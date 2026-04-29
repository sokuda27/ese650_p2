import math
import numpy as np
from quaternion import Quaternion
from scipy.linalg import sqrtm
from scipy.spatial.transform import Rotation as Rot
import matplotlib.pyplot as plt

def quat_to_rotm(q):
    w, x, y, z = q.q
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),       1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),       2*(y*z + x*w),     1 - 2*(x*x + y*y)]
    ])

def generate_sigma_points(q_mean, w_mean, P):
    n = 6
    S = np.real(sqrtm(P))
    S = np.sqrt(n) * S
    sigma_points = []

    for i in range(n):
        for j in [1, -1]:
            dx = j * S[:, i]
            dtheta = dx[:3]
            dw = dx[3:]

            dq = Quaternion()
            dq.from_axis_angle(dtheta)

            q_sigma = q_mean * dq
            q_sigma.normalize()

            w_sigma = w_mean + dw
            sigma_points.append((q_sigma, w_sigma))
    return sigma_points


def propagate_quaternion(q, w, dt):
    dtheta = w * dt
    dq = Quaternion()
    dq.from_axis_angle(dtheta)
    q_next = q * dq
    q_next.normalize()
    return q_next


def propagate_sigma_points(sigma_points, dt):
    out = []
    for q, w in sigma_points:
        q_next = propagate_quaternion(q, w, dt)
        w_next = w.copy()
        out.append((q_next, w_next))
    return out


def quaternion_average(q_list, q_init, max_iters=100, tol=1e-6):
    q_bar = Quaternion()
    q_bar.q = q_init.q.copy()
    q_bar.normalize()

    for _ in range(max_iters):
        E = []
        for q_i in q_list:
            q_err = q_i * q_bar.inv()
            q_err.normalize()
            q_err.q[0] = np.clip(q_err.q[0], -1.0, 1.0)
            e_i = q_err.axis_angle()
            E.append(e_i)

        E = np.array(E)
        e_mean = np.mean(E, axis=0)

        if np.linalg.norm(e_mean) < tol:
            break

        dq = Quaternion()
        dq.from_axis_angle(e_mean)
        q_bar = dq * q_bar
        q_bar.normalize()

    return q_bar


def compute_state_mean_and_covariance(X_pred, q_init):
    q_list = [q for q, w in X_pred]
    w_stack = np.array([w for q, w in X_pred])

    q_pred = quaternion_average(q_list, q_init)
    w_pred = np.mean(w_stack, axis=0)

    n_sigma = len(X_pred)
    P_pred = np.zeros((6, 6))

    for q_i, w_i in X_pred:
        q_err = q_i * q_pred.inv()
        q_err.normalize()
        q_err.q[0] = np.clip(q_err.q[0], -1.0, 1.0)
        dtheta = q_err.axis_angle()
        dw = w_i - w_pred

        dx = np.hstack((dtheta, dw))
        P_pred += np.outer(dx, dx)

    P_pred /= n_sigma
    return q_pred, w_pred, P_pred


def measurement_model(q, w):

    g_world = np.array([0.0, 0.0, 9.81])

    g_q = Quaternion(0, g_world)
    g_body_q = q.inv() * g_q * q
    accel_pred = g_body_q.vec()

    gyro_pred = w.copy()
    return np.hstack((accel_pred, gyro_pred))


def compute_measurement_stats(X_pred, q_pred, w_pred, Q_meas):
    Z = np.array([measurement_model(q, w) for q, w in X_pred])
    z_hat = np.mean(Z, axis=0)

    n_sigma = len(X_pred)
    P_yy = np.zeros((6, 6))
    P_xy = np.zeros((6, 6))

    for i, (q_i, w_i) in enumerate(X_pred):
        dz = Z[i] - z_hat

        q_err = q_i * q_pred.inv()
        q_err.normalize()
        q_err.q[0] = np.clip(q_err.q[0], -1.0, 1.0)
        dtheta = q_err.axis_angle()
        dw = w_i - w_pred
        dx = np.hstack((dtheta, dw))

        P_yy += np.outer(dz, dz)
        P_xy += np.outer(dx, dz)

    P_yy /= n_sigma
    P_xy /= n_sigma
    P_yy += Q_meas
    return z_hat, P_yy, P_xy


def ukf_step(q_mean, w_mean, P, accel_meas, gyro_meas, dt, R_proc, Q_meas):

    P_aug = P + R_proc * dt

    X = generate_sigma_points(q_mean, w_mean, P_aug)

    X_pred = propagate_sigma_points(X, dt)

    q_pred, w_pred, P_pred = compute_state_mean_and_covariance(X_pred, q_mean)

    z_hat, P_yy, P_xy = compute_measurement_stats(X_pred, q_pred, w_pred, Q_meas)

    z_meas = np.hstack((accel_meas, gyro_meas))
    innovation = z_meas - z_hat

    K = P_xy @ np.linalg.inv(P_yy)

    dx = K @ innovation
    dtheta = dx[:3]
    dw = dx[3:]

    dq = Quaternion()
    dq.from_axis_angle(dtheta)

    q_upd = q_pred * dq
    q_upd.normalize()

    w_upd = w_pred + dw

    P_upd = P_pred - K @ P_yy @ K.T

    P_upd = (P_upd + P_upd.T) / 2

    return q_upd, w_upd, P_upd


def estimate_rot(data_num=1):
    imu = np.load(f"imu/imuBiased{data_num}.npy", allow_pickle=True).item()
    vicon = np.load(f"vicon/viconRot{data_num}.npy", allow_pickle=True).item()

    rotm = vicon['rots']
    accel = imu['accel']
    gyro = imu['gyro']
    ts_imu = np.squeeze(imu['ts'])
    ts_vicon = np.squeeze(vicon['ts'])

    T = len(ts_imu)

    beta_acc  = np.array([47.78555813, 45.60324748, -45.66755857])
    beta_gyro = np.array([ 6.01221515,  6.26522881,   5.06581312])

    accel_cal = accel + beta_acc
    gyro_cal = gyro + beta_gyro

    ax0, ay0, az0 = accel_cal[0]
    roll0 = np.arctan2(ay0, az0)
    pitch0 = np.arctan2(-ax0, np.sqrt(ay0**2 + az0**2))
    yaw0 = 0.0

    q0 = Quaternion()
    R0 = Rot.from_euler('xyz', [roll0, pitch0, yaw0], degrees=False).as_matrix()
    q0.from_rotm(R0)
    q0.normalize()

    w0 = gyro_cal[0].copy()

    P = np.diag([0.1, 0.1, 0.1, 0.5, 0.5, 0.5])
    R = np.diag([1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2])
    Q = np.diag([0.5, 0.5, 0.5, 0.05, 0.05, 0.05])

    q_mean = q0
    w_mean = w0

    roll = np.zeros(T)
    pitch = np.zeros(T)
    yaw = np.zeros(T)

    # histories for part (e)
    q_hist = np.zeros((T, 4))
    w_hist = np.zeros((T, 3))
    P_hist = np.zeros((T, 6, 6))

    r0, p0, y0 = q_mean.euler_angles()
    roll[0], pitch[0], yaw[0] = r0, p0, y0
    q_hist[0] = q_mean.q.copy()
    w_hist[0] = w_mean.copy()
    P_hist[0] = P.copy()

    for k in range(T - 1):
        dt = ts_imu[k + 1] - ts_imu[k]

        q_mean, w_mean, P = ukf_step(
            q_mean=q_mean,
            w_mean=w_mean,
            P=P,
            accel_meas=accel_cal[k + 1],
            gyro_meas=gyro_cal[k + 1],
            dt=dt,
            R_proc=R,
            Q_meas=Q
        )

        r, p, y = q_mean.euler_angles()
        roll[k + 1] = r
        pitch[k + 1] = p
        yaw[k + 1] = y

        q_hist[k + 1] = q_mean.q.copy()
        w_hist[k + 1] = w_mean.copy()
        P_hist[k + 1] = P.copy()

    return {
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
        "q_hist": q_hist,
        "w_hist": w_hist,
        "P_hist": P_hist,
        "gyro_cal": gyro_cal,
        "ts_imu": ts_imu,
        "ts_vicon": ts_vicon,
        "rotm": rotm
    }

def get_R(rotm, k):
    if rotm.shape[0] == 3 and rotm.shape[1] == 3:
        return rotm[:, :, k]
    else:
        return rotm[k]

def get_vicon_quaternions(rotm):
    if rotm.shape[0] == 3 and rotm.shape[1] == 3:
        T_vicon = rotm.shape[2]
    else:
        T_vicon = rotm.shape[0]

    q_vicon = np.zeros((T_vicon, 4))

    for k in range(T_vicon):
        R = get_R(rotm, k)
        q = Quaternion()
        q.from_rotm(R)
        q.normalize()

        # keep quaternion sign continuous for plotting
        if k > 0 and np.dot(q_vicon[k - 1], q.q) < 0:
            q.q *= -1

        q_vicon[k] = q.q.copy()

    return q_vicon

def plot_part_e(results):
    q_hist = results["q_hist"]
    w_hist = results["w_hist"]
    P_hist = results["P_hist"]
    gyro_cal = results["gyro_cal"]
    ts_imu = np.squeeze(results["ts_imu"])
    ts_vicon = np.squeeze(results["ts_vicon"])
    rotm = results["rotm"]

    # shift time so plots start at 0
    ts_imu = ts_imu - ts_imu[0]
    ts_vicon = ts_vicon - ts_vicon[0]

    # Vicon quaternion
    q_vicon = get_vicon_quaternions(rotm)

    # interpolate Vicon quaternion onto IMU timestamps
    q_vicon_interp = np.zeros((len(ts_imu), 4))
    for i in range(4):
        q_vicon_interp[:, i] = np.interp(ts_imu, ts_vicon, q_vicon[:, i])

    # enforce sign continuity after interpolation
    for k in range(1, len(ts_imu)):
        if np.dot(q_vicon_interp[k - 1], q_vicon_interp[k]) < 0:
            q_vicon_interp[k] *= -1

    # diagonal covariance terms
    P_diag = np.zeros((len(ts_imu), 6))
    for k in range(len(ts_imu)):
        P_diag[k] = np.diag(P_hist[k])

    # -----------------------------
    # 1) Quaternion mean vs Vicon quaternion
    # -----------------------------
    fig, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    labels_q = ['q0', 'q1', 'q2', 'q3']

    for i in range(4):
        axs[i].plot(ts_imu, q_hist[:, i], label=f'UKF {labels_q[i]}')
        axs[i].plot(ts_imu, q_vicon_interp[:, i], label=f'Vicon {labels_q[i]}', alpha=0.8)
        axs[i].set_ylabel(labels_q[i])
        axs[i].grid(True)
        axs[i].legend()

    axs[-1].set_xlabel('time [s]')
    fig.suptitle('Quaternion mean vs Vicon quaternion')
    plt.tight_layout()
    plt.show()

    # -----------------------------
    # 2) Diagonal covariance of quaternion error and angular velocity
    # -----------------------------
    fig, axs = plt.subplots(6, 1, figsize=(10, 12), sharex=True)
    labels_P = ['P_theta_x', 'P_theta_y', 'P_theta_z', 'P_wx', 'P_wy', 'P_wz']

    for i in range(6):
        axs[i].plot(ts_imu, P_diag[:, i], label=labels_P[i])
        axs[i].set_ylabel(labels_P[i])
        axs[i].grid(True)
        axs[i].legend()

    axs[-1].set_xlabel('time [s]')
    fig.suptitle('Diagonal of covariance matrix')
    plt.tight_layout()
    plt.show()

    # -----------------------------
    # 3) Angular velocity mean vs gyro readings
    # -----------------------------
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    labels_w = ['wx', 'wy', 'wz']

    for i in range(3):
        axs[i].plot(ts_imu, w_hist[:, i], label=f'UKF {labels_w[i]}')
        axs[i].plot(ts_imu, gyro_cal[:, i], label=f'Gyro {labels_w[i]}', alpha=0.8)
        axs[i].set_ylabel(labels_w[i] + ' [rad/s]')
        axs[i].grid(True)
        axs[i].legend()

    axs[-1].set_xlabel('time [s]')
    fig.suptitle('Angular velocity mean vs gyroscope readings')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    results = estimate_rot(data_num=1)

    print("done")
    print("roll shape:", results["roll"].shape)
    print("pitch shape:", results["pitch"].shape)
    print("yaw shape:", results["yaw"].shape)
    print("q_hist shape:", results["q_hist"].shape)
    print("w_hist shape:", results["w_hist"].shape)
    print("P_hist shape:", results["P_hist"].shape)

    plot_part_e(results)