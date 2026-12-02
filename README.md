# EKF-SLAM in Python (2D simulation)

A simulated robot drives a loop through 12 landmarks. Its odometry is noisy and has a small gyro bias, so dead reckoning drifts. An **Extended Kalman Filter** estimates the **robot pose and the landmark map at the same time** from range-bearing measurements (Simultaneous Localization and Mapping).

## Results
| Metric | Dead reckoning | EKF-SLAM |
|---|---|---|
| Position RMSE | 5.47 m | 0.86 m |
| Final position error | 7.83 m | 0.01 m |
| Mean landmark error | – | 0.26 m |

![Map](results/ekf_slam_map.png)
![Position error](results/position_error.png)

The small jump of the EKF path near the end of the loop is the **loop closure**: re-observing the first landmarks corrects the accumulated drift.

## Method
- State: `[x, y, θ, l1x, l1y, …, l12x, l12y]` with full joint covariance
- Prediction: unicycle motion model, Jacobians for pose and control noise
- Update: range-bearing measurement model with Jacobians, Kalman gain, joint correction of pose and map
- New landmarks initialised from their first measurement

## Assumptions / limitations
- Simulation only, known data association (landmark IDs)
- Point landmarks, 2D, constant-velocity circular path

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python ekf_slam.py
```

**Tools:** Python, NumPy, Matplotlib
