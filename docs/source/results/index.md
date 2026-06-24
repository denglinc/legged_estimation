# Benchmarks & Results

This section reports hardware evaluation metrics for all four estimators (`bloesch_ekf`, `hartley_inekf`, `bloesch_mhe`, `hartley_inmhe`), all four MHE solver backends, and the `JAX` noise covariance calibration pipeline across two legged platforms:

- **Unitree B1 (`12-DoF` Quadruped, `200 Hz`)**: A `216 s` hardware recording (`datasets/b1/`, tracked via Git LFS) covering stationary standing, body posture motions, and a `158 s` continuous trot with motion-capture ground truth.
- **Unitree G1 (`29-DoF` & `23-DoF` Humanoid, `500 Hz`)**: 48 [BeyondMimic](https://beyondmimic.github.io/) hardware logs comprising 42 OptiTrack motion-capture takes (27 training / 15 held-out; 33 non-fallen takes bundled in `datasets/g1_*/` via Git LFS) and 6 truth-free dynamic logs (`walk`, `run`, `side_flip`, `double_high_kick`, `tkd_clip1`, `merge2`).

## Summary Metrics

Step latencies were measured on a single Intel i7-14700K core (`Python 3.12` and `GCC 13 -O3` `C++17`):

| Estimator | B1 Trot Vel RMSE | G1 Held-Out Skill RMSE | Python Online p50 (B1 / G1) | `C++17` `online_core` G1 p50 / p99 | Steady-State Heap Allocs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`hartley_inekf`** *(default)* | 4.05 cm/s | 22.3 cm/s | 0.59 / 0.47 ms | 0.022 / 0.024 ms | 0 |
| **`hartley_inmhe`** (`cpp/`, `p3`) | 4.05 cm/s | 22.3 cm/s | 0.59 / 0.40 ms | 0.59 / 0.88 ms | 0 |
| **`bloesch_ekf`** | 4.04 cm/s | 23.3 cm/s | 0.40 / 0.35 ms | 0.020 / 0.022 ms | 0 |
| **`bloesch_mhe`** (`cpp/`, `p3`) | 4.07 cm/s | 23.4 cm/s | 0.83 / 0.53 ms | 0.53 / 0.68 ms | 0 |

## Summary of Observations

1. **Estimator accuracy and step times**: `hartley_inekf` and `hartley_inmhe` achieve `4.05 cm/s` trot velocity RMSE on Unitree B1 (within `0.01 cm/s` of `bloesch_ekf`) and `22.3 cm/s` median held-out skill velocity RMSE on Unitree G1 (`4.6–5.1%` lower than `bloesch_ekf` and `bloesch_mhe`), executing within B1's `5 ms` and G1's `2 ms` control periods.
2. **Cross-solver numerical parity**: Across all B1 and G1 runs, the `C++17` `Eigen` kernel, `NumPy` `reference_gn`, `Fatrop`, and `acados` match to three significant digits (within $10^{-3}\sigma$ per window), and the bounded `p3` policy (2–4 iterations) reproduces `converged` to every printed table digit.
3. **Noise covariance calibration**: Trust-region Levenberg–Marquardt converges from the degraded `trust_imu` initialization on B1 (`152.6 -> 4.59 cm/s` held-out velocity RMSE, compared to `4.71 cm/s` for the `hand_tuned` baseline), reduces held-out G1 skill velocity RMSE by `30%` (Hartley) and `60%` (Bloesch) relative to B1's noise parameters, and brings G1 held-out velocity NEES from `97–133` to `1.6–1.8`.
4. **Load-share contact thresholds**: Parameterizing GMO force thresholds as dimensionless shares of the startup standing load eliminates the `22 / 48` startup refusals observed with fixed `100 N` thresholds at G1's toe contact point.

## Result Pages

- {doc}`b1`: `216 s` Unitree B1 hardware trot, 22-run estimator/solver/tuning table, step-time measurements, and trajectory, error, and NEES plots.
- {doc}`g1`: 18-configuration contact-point, GMO threshold, and IMU-mounting sweep, `29-DoF` vs. `23-DoF` parity across 42 OptiTrack takes, and truth-free walk/run height-drift slopes.
- {doc}`calibration`: Convergence from `pretuning` and `trust_imu` on B1, EKF AD vs. MHE IFT gradient cosine similarity, L-BFGS-B comparison, and G1 multi-take calibration.

```{toctree}
:hidden:
:maxdepth: 2

b1
g1
calibration
```
