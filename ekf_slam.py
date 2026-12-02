"""EKF-SLAM in 2D: a simulated robot estimates its own pose and a landmark map at the same time.

Robot: unicycle model (v, omega) with noisy odometry.
Sensor: range-bearing measurements to landmarks within a maximum range (known data association).
Filter: Extended Kalman Filter over the joint state [x, y, theta, l1x, l1y, ..., lNx, lNy].
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(42)

# --- Simulation parameters ---
DT, STEPS = 0.1, 650          # 65 s, slightly more than one loop
V_CMD, W_CMD = 1.0, 0.1       # forward speed [m/s], turn rate [rad/s] -> circle with radius 10 m
SIG_V, SIG_W = 0.15, 0.05     # odometry noise
W_BIAS = 0.015                # small gyro bias (unknown to the filter) -> drift
SIG_R, SIG_B = 0.20, 0.03     # sensor noise: range [m], bearing [rad]
MAX_RANGE = 6.0               # sensor range [m]

# 12 landmarks around the circular path (centre (0, 10)), alternating inside/outside
angles = np.deg2rad(np.arange(0, 360, 30))
radii = np.where(np.arange(12) % 2 == 0, 7.0, 13.0)
LANDMARKS = np.column_stack([radii * np.cos(angles), 10 + radii * np.sin(angles)])
N_LM = len(LANDMARKS)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def move(pose, v, w):
    x, y, th = pose
    return np.array([x + v * DT * np.cos(th), y + v * DT * np.sin(th), wrap(th + w * DT)])


def sense(true_pose):
    """Returns noisy (range, bearing, landmark_id) for all landmarks within range."""
    obs = []
    for i, (lx, ly) in enumerate(LANDMARKS):
        dx, dy = lx - true_pose[0], ly - true_pose[1]
        r = np.hypot(dx, dy)
        if r <= MAX_RANGE:
            b = wrap(np.arctan2(dy, dx) - true_pose[2])
            obs.append((r + rng.normal(0, SIG_R), wrap(b + rng.normal(0, SIG_B)), i))
    return obs


class EKFSLAM:
    def __init__(self):
        n = 3 + 2 * N_LM
        self.mu = np.zeros(n)
        self.Sigma = np.zeros((n, n))
        self.Sigma[3:, 3:] = np.eye(2 * N_LM) * 1e6   # landmarks unknown at start
        self.seen = np.zeros(N_LM, dtype=bool)
        self.Q = np.diag([SIG_R**2, SIG_B**2])

    def predict(self, v, w):
        th = self.mu[2]
        self.mu[:3] = move(self.mu[:3], v, w)
        G = np.eye(len(self.mu))
        G[0, 2] = -v * DT * np.sin(th)
        G[1, 2] = v * DT * np.cos(th)
        Vj = np.array([[DT * np.cos(th), 0], [DT * np.sin(th), 0], [0, DT]])
        R = Vj @ np.diag([SIG_V**2, (SIG_W + W_BIAS)**2]) @ Vj.T
        self.Sigma = G @ self.Sigma @ G.T
        self.Sigma[:3, :3] += R

    def update(self, r, b, i):
        j = 3 + 2 * i
        x, y, th = self.mu[:3]
        if not self.seen[i]:  # initialise landmark from first measurement
            self.mu[j:j + 2] = [x + r * np.cos(b + th), y + r * np.sin(b + th)]
            self.seen[i] = True
        dx, dy = self.mu[j] - x, self.mu[j + 1] - y
        q = dx**2 + dy**2
        sq = np.sqrt(q)
        z_hat = np.array([sq, wrap(np.arctan2(dy, dx) - th)])
        H = np.zeros((2, len(self.mu)))
        H[:, :3] = [[-dx / sq, -dy / sq, 0], [dy / q, -dx / q, -1]]
        H[:, j:j + 2] = [[dx / sq, dy / sq], [-dy / q, dx / q]]
        S = H @ self.Sigma @ H.T + self.Q
        K = self.Sigma @ H.T @ np.linalg.inv(S)
        innov = np.array([r, b]) - z_hat
        innov[1] = wrap(innov[1])
        self.mu += K @ innov
        self.mu[2] = wrap(self.mu[2])
        self.Sigma = (np.eye(len(self.mu)) - K @ H) @ self.Sigma


def cov_ellipse(mean, cov, n_std=2.0):
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 60)
    circle = np.stack([np.cos(t), np.sin(t)])
    return (vecs @ np.diag(n_std * np.sqrt(np.maximum(vals, 0))) @ circle).T + mean


def main():
    os.makedirs("results", exist_ok=True)
    true_pose = np.zeros(3)
    dr_pose = np.zeros(3)          # dead reckoning: odometry only
    ekf = EKFSLAM()
    hist_true, hist_dr, hist_ekf = [true_pose.copy()], [dr_pose.copy()], [ekf.mu[:3].copy()]

    for _ in range(STEPS):
        true_pose = move(true_pose, V_CMD, W_CMD)
        v_odo = V_CMD + rng.normal(0, SIG_V)   # noisy odometry
        w_odo = W_CMD + W_BIAS + rng.normal(0, SIG_W)
        dr_pose = move(dr_pose, v_odo, w_odo)
        ekf.predict(v_odo, w_odo)
        for r, b, i in sense(true_pose):
            ekf.update(r, b, i)
        hist_true.append(true_pose.copy())
        hist_dr.append(dr_pose.copy())
        hist_ekf.append(ekf.mu[:3].copy())

    T, D, E = map(np.array, (hist_true, hist_dr, hist_ekf))
    err_dr = np.hypot(*(D[:, :2] - T[:, :2]).T)
    err_ekf = np.hypot(*(E[:, :2] - T[:, :2]).T)
    est_lm = ekf.mu[3:].reshape(-1, 2)
    lm_err = np.hypot(*(est_lm[ekf.seen] - LANDMARKS[ekf.seen]).T)

    lines = [
        f"Steps: {STEPS} ({STEPS * DT:.0f} s), landmarks seen: {ekf.seen.sum()}/{N_LM}",
        f"Position RMSE  dead reckoning: {np.sqrt(np.mean(err_dr**2)):.2f} m   EKF-SLAM: {np.sqrt(np.mean(err_ekf**2)):.2f} m",
        f"Final position error  dead reckoning: {err_dr[-1]:.2f} m   EKF-SLAM: {err_ekf[-1]:.2f} m",
        f"Mean landmark error: {lm_err.mean():.2f} m (max {lm_err.max():.2f} m)",
    ]
    print("\n".join(lines))
    with open("results/metrics.txt", "w") as f:
        f.write("\n".join(lines) + "\n")

    # Map plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(T[:, 0], T[:, 1], "k-", lw=2, label="true path")
    ax.plot(D[:, 0], D[:, 1], "r--", label="odometry only (dead reckoning)")
    ax.plot(E[:, 0], E[:, 1], "b-", label="EKF-SLAM estimate")
    ax.scatter(*LANDMARKS.T, marker="*", s=180, c="gold", edgecolors="k", label="true landmarks", zorder=3)
    ax.scatter(*est_lm[ekf.seen].T, marker="+", s=120, c="b", label="estimated landmarks", zorder=4)
    for i in np.where(ekf.seen)[0]:
        j = 3 + 2 * i
        ell = cov_ellipse(ekf.mu[j:j + 2], ekf.Sigma[j:j + 2, j:j + 2])
        ax.plot(ell[:, 0], ell[:, 1], "b:", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("EKF-SLAM: robot path and landmark map (2σ ellipses)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig("results/ekf_slam_map.png", dpi=150, bbox_inches="tight")

    # Error plot
    fig, ax = plt.subplots(figsize=(9, 4))
    t = np.arange(len(T)) * DT
    ax.plot(t, err_dr, "r--", label="odometry only")
    ax.plot(t, err_ekf, "b-", label="EKF-SLAM")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [m]")
    ax.set_title("Position error over time")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig("results/position_error.png", dpi=150, bbox_inches="tight")
    print("Saved results/ekf_slam_map.png and results/position_error.png")


if __name__ == "__main__":
    main()
