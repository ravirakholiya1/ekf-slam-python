"""Unit tests and regression tests for ekf_slam.py."""
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ekf_slam  # noqa: E402


# ---------- unit tests ----------
def test_wrap_keeps_angle_in_range():
    for a in [0.0, math.pi, -math.pi, 3 * math.pi, -7.5, 10.0]:
        w = ekf_slam.wrap(a)
        assert -math.pi <= w < math.pi


def test_move_straight_line():
    pose = ekf_slam.move(np.array([0.0, 0.0, 0.0]), v=1.0, w=0.0)
    assert np.allclose(pose, [ekf_slam.DT, 0.0, 0.0])


def test_landmark_gets_initialised_on_first_measurement():
    ekf = ekf_slam.EKFSLAM()
    ekf.update(r=5.0, b=0.0, i=0)          # landmark 0 seen 5 m straight ahead
    assert ekf.seen[0]
    assert np.allclose(ekf.mu[3:5], [5.0, 0.0], atol=1e-6)


# ---------- regression test ----------
def run_simulation():
    subprocess.run([sys.executable, "ekf_slam.py"], cwd=ROOT, check=True)
    text = (ROOT / "results" / "metrics.txt").read_text()
    nums = lambda pattern: [float(x) for x in re.search(pattern, text).groups()]
    rmse_dr, rmse_ekf = nums(r"RMSE\s+dead reckoning: ([\d.]+) m\s+EKF-SLAM: ([\d.]+) m")
    final_dr, final_ekf = nums(r"Final position error\s+dead reckoning: ([\d.]+) m\s+EKF-SLAM: ([\d.]+) m")
    (lm_mean,) = nums(r"Mean landmark error: ([\d.]+) m")
    return rmse_dr, rmse_ekf, final_dr, final_ekf, lm_mean


def test_regression_accuracy_does_not_get_worse():
    rmse_dr, rmse_ekf, final_dr, final_ekf, lm_mean = run_simulation()
    # EKF-SLAM must clearly beat odometry only
    assert rmse_ekf < rmse_dr
    # Reference values (seed 42): RMSE 0.86 m, final error 0.01 m, landmark error 0.26 m
    assert rmse_ekf < 1.2
    assert final_ekf < 0.3
    assert lm_mean < 0.4
