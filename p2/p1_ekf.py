import numpy as np
import matplotlib.pyplot as plt

def simulate(T=100, a_true=-1.0, x0_mean=1.0, x0_var=2.0,
                    process_var=1.0, meas_var=0.5, seed=0):

    rng = np.random.default_rng(seed)

    x = np.zeros(T + 1)
    y = np.zeros(T)

    x[0] = rng.normal(x0_mean, np.sqrt(x0_var))

    for k in range(T):
        nu_k = rng.normal(0.0, np.sqrt(meas_var))
        y[k] = np.sqrt(x[k]**2 + 1.0) + nu_k

        eps_k = rng.normal(0.0, np.sqrt(process_var))
        x[k + 1] = a_true * x[k] + eps_k

    return x, y


def ekf_estimate_a(y, x0_mean=1.0, x0_var=2.0,
                   a0_mean=0.0, a0_var=10.0,
                   process_var=1.0, meas_var=0.5,
                   qa=1e-4):
    T = len(y)
    z_hat = np.array([x0_mean, a0_mean], dtype=float)
    P = np.array([[x0_var, 0.0],
                  [0.0,    a0_var]], dtype=float)

    Q = np.array([[process_var, 0.0],
                  [0.0,         qa]], dtype=float)
    R = meas_var

    mu_hist = np.zeros(T)
    sigma_hist = np.zeros(T)
    z_filt_hist = np.zeros((T, 2))
    P_filt_hist = np.zeros((T, 2, 2))

    for k in range(T):

        xhat, ahat = z_hat

        y_pred = np.sqrt(xhat**2 + 1.0)

        dh_dx = xhat / np.sqrt(xhat**2 + 1.0)
        H = np.array([[dh_dx, 0.0]])   # shape (1,2)

        innov = y[k] - y_pred

        S = H @ P @ H.T + R   # shape (1,1)

        K = P @ H.T @ np.linalg.inv(S)   # shape (2,1)

        z_hat = z_hat + (K.flatten() * innov)

        I = np.eye(2)
        P = (I - K @ H) @ P

        mu_hist[k] = z_hat[1]
        sigma_hist[k] = np.sqrt(max(P[1, 1], 0.0))
        z_filt_hist[k] = z_hat
        P_filt_hist[k] = P

        if k < T - 1:
            xhat, ahat = z_hat

            z_pred = np.array([
                ahat * xhat,
                ahat
            ])

            F = np.array([
                [ahat, xhat],
                [0.0,  1.0]
            ])

            P = F @ P @ F.T + Q
            z_hat = z_pred

    return mu_hist, sigma_hist, z_filt_hist, P_filt_hist


def main():
    T = 100
    a_true = -1.0
    x0_mean = 1.0
    x0_var = 2.0
    process_var = 1.0
    meas_var = 0.5

    x_true, y = simulate(T=T, a_true=a_true, x0_mean=x0_mean, x0_var=x0_var, process_var=process_var, meas_var=meas_var, seed=10)

    a0_mean = 0.5
    a0_var = 10.0
    qa = 1e-4

    mu_hist, sigma_hist, z_filt_hist, P_filt_hist = ekf_estimate_a(y,x0_mean=x0_mean,x0_var=x0_var,a0_mean=a0_mean, a0_var=a0_var, process_var=process_var,meas_var=meas_var,qa=qa)

    print(f"Final estimate of a: {mu_hist[-1]:.4f}")
    print(f"Final std of a:      {sigma_hist[-1]:.4f}")

    k_vals = np.arange(T)

    plt.figure(figsize=(8, 5))
    plt.plot(k_vals, mu_hist, label=r'$\mu_k$ (EKF estimate of $a$)')
    plt.plot(k_vals, a_true * np.ones(T), '--', label=r'true $a=-1$')
    plt.fill_between(
        k_vals,
        mu_hist - sigma_hist,
        mu_hist + sigma_hist,
        alpha=0.3,
        label=r'$\mu_k \pm \sigma_k$'
    )
    plt.xlabel('time step k')
    plt.ylabel('a estimate')
    plt.title('EKF estimation of unknown parameter a')
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(k_vals, y, '.', label='measurements $y_k$')
    plt.plot(k_vals, np.sqrt(x_true[:T]**2 + 1.0), label=r'true noiseless $\sqrt{x_k^2+1}$')
    plt.xlabel('time step k')
    plt.ylabel('measurement')
    plt.title('Measurements')
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()