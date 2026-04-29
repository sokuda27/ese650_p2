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
    ts = np.squeeze(imu['ts'])
    T = ts.shape[0]
    ts_imu_var = ts.copy()
    ts_vicon_var = np.squeeze(vicon['ts'])

    beta_acc  = np.array([47.78555813, 45.60324748, -45.66755857])
    beta_gyro = np.array([ 6.01221515,  6.26522881,   5.06581312])

    accel_cal = accel + beta_acc
    gyro_cal  = gyro  - beta_gyro

    ax0, ay0, az0 = accel_cal[0]
    roll0  = np.arctan2(ay0, az0)
    pitch0 = np.arctan2(-ax0, np.sqrt(ay0**2 + az0**2))
    yaw0   = 0.0

    q0 = Quaternion()
    R_init = Rot.from_euler('xyz', [roll0, pitch0, yaw0]).as_matrix()
    q0.from_rotm(R_init)
    q0.normalize()

    w0 = gyro_cal[0].copy()

    P_init = np.diag([0.1,  0.1,  0.05,  0.5,   0.5,   0.5])
    R_proc = np.diag([1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3])
    Q_meas = np.diag([0.5,  0.5,  0.5,  0.01, 0.01, 0.01])

    q_mean = q0
    w_mean = w0
    P = P_init.copy()

    roll  = np.zeros(T)
    pitch = np.zeros(T)
    yaw   = np.zeros(T)

    r0, p0, y0 = q_mean.euler_angles()
    roll[0], pitch[0], yaw[0] = r0, p0, y0

    for k in range(T - 1):
        dt = float(ts[k + 1] - ts[k])

        q_mean, w_mean, P = ukf_step(
            q_mean=q_mean,
            w_mean=w_mean,
            P=P,
            accel_meas=accel_cal[k + 1],
            gyro_meas=gyro_cal[k + 1],
            dt=dt,
            R_proc=R_proc,
            Q_meas=Q_meas,
        )

        r, p, y = q_mean.euler_angles()
        roll[k + 1]  = r
        pitch[k + 1] = p
        yaw[k + 1]   = y

    return roll, pitch, yaw, ts_imu_var, ts_vicon_var, rotm
    # return roll, pitch, yaw

def get_R(rotm, k):
    if rotm.ndim == 3 and rotm.shape[0] == 3 and rotm.shape[1] == 3:
        return rotm[:, :, k]
    return rotm[k]


def get_vicon_euler(rotm):
    if rotm.ndim == 3 and rotm.shape[0] == 3 and rotm.shape[1] == 3:
        T_v = rotm.shape[2]
    else:
        T_v = rotm.shape[0]

    rv, pv, yv = np.zeros(T_v), np.zeros(T_v), np.zeros(T_v)
    for k in range(T_v):
        R = get_R(rotm, k)
        q = Quaternion()
        q.from_rotm(R)
        rv[k], pv[k], yv[k] = q.euler_angles()

    return np.unwrap(rv), np.unwrap(pv), np.unwrap(yv)


def plot_vicon_vs_pred(ts_imu, roll_pred, pitch_pred, yaw_pred, ts_vicon, rotm):
    roll_v, pitch_v, yaw_v = get_vicon_euler(rotm)

    ts_imu   = np.squeeze(ts_imu)
    ts_vicon = np.squeeze(ts_vicon)

    roll_vi  = np.interp(ts_imu, ts_vicon, roll_v)
    pitch_vi = np.interp(ts_imu, ts_vicon, pitch_v)
    yaw_vi   = np.interp(ts_imu, ts_vicon, yaw_v)

    roll_pred  = np.unwrap(roll_pred)
    pitch_pred = np.unwrap(pitch_pred)
    yaw_pred   = np.unwrap(yaw_pred)

    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, pred, vicon, label in zip(
            axs,
            [roll_pred, pitch_pred, yaw_pred],
            [roll_vi,   pitch_vi,   yaw_vi  ],
            ['roll', 'pitch', 'yaw']):
        ax.plot(ts_imu, pred,  label=f'predicted {label}')
        ax.plot(ts_imu, vicon, label=f'vicon {label}')
        ax.set_ylabel(f'{label} [rad]')
        ax.legend(); ax.grid(True)
    axs[2].set_xlabel('time [s]')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    roll, pitch, yaw, ts_imu, ts_vicon, rotm = estimate_rot(data_num=3)
    # roll, pitch, yaw = estimate_rot(data_num=1)
    print("done", roll.shape, pitch.shape, yaw.shape)
    plot_vicon_vs_pred(ts_imu, roll, pitch, yaw, ts_vicon, rotm)