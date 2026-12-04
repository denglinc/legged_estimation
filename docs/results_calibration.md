# Calibration: B1's noise from two bad starts

The noise densities of each model are calibrated on B1 against the motion capture (`scripts/train.py`,
[calibration](calibration.md)): the loss is the scored velocity and tilt errors over the training part of the trot,
[17.405, 100) s, and the rest of the trot, [100, 176) s, is held out. Each model is calibrated twice, through its EKF
and through its MHE, each by its JAX twin (the MHE's Jacobian by the implicit function theorem at each window's
solution), from two bad starts:

- **pretuning**: the noise before the hand tuning: the IMU's densities at rest, the encoder and the gyro bias's walk as
  before the tuning, the slip and the kinematic model at ten times the tuned values; the training part's velocity
  error is 11.3 cm/s.
- **trust_imu**: a tuning that trusts the IMU and not the legs: the IMU's densities and the biases' walks far below the
  tuned values, the slip, the encoder and the kinematic model far above; 97.2 cm/s.

A route is kept if it reaches the reference calibration (LM on the EKF from pretuning) from both starts: the held-out
velocity within 2% of the reference's. LM is kept, on the EKF and on the MHE; L-BFGS-B is not, and is deleted.

![losses](figures/results_calibration/losses.png)

## The fits

| model | route | start | steps | evaluations | loss | training velocity, cm/s |
| --- | --- | --- | --- | --- | --- | --- |
| Hartley | EKF, LM | pretuning | 17 | 19 | 28.87 → 5.17961 | 11.26 → 3.489 |
| Hartley | EKF, LM | trust_imu | 29 | 31 | 1933.3 → 5.17968 | 97.25 → 3.488 |
| Bloesch | EKF, LM | pretuning | 17 | 18 | 28.86 → 5.13173 | 11.26 → 3.449 |
| Bloesch | EKF, LM | trust_imu | 40 | 43 | 1932.8 → 5.13507 | 97.24 → 3.448 |
| Hartley | EKF, L-BFGS-B | pretuning | 47 | 54 | 28.87 → 5.22267 | 11.26 → 3.524 |
| Hartley | EKF, L-BFGS-B | trust_imu | 17 | 21 | 1933.3 → 7.25977 | 97.25 → 4.125 |
| Bloesch | EKF, L-BFGS-B | pretuning | 71 | 79 | 28.86 → 5.13144 | 11.26 → 3.450 |
| Bloesch | EKF, L-BFGS-B | trust_imu | 2 | 3 | 1932.8 → 1253.48 | 97.24 → 78.22 |
| Hartley | MHE, LM | pretuning | 17 | 19 | 28.87 → 5.17969 | 11.26 → 3.489 |
| Hartley | MHE, LM | trust_imu | 29 | 31 | 1933.5 → 5.17992 | 97.25 → 3.488 |
| Bloesch | MHE, LM | pretuning | 18 | 20 | 28.86 → 5.15008 | 11.26 → 3.461 |
| Bloesch | MHE, LM | trust_imu | 37 | 39 | 1914.0 → 5.15946 | 97.24 → 3.455 |

The EKF's fits take 1 to 11 min on five workers. The MHE's take 2.8 to 6.0 h on one worker: a Jacobian over the
training part's 19,410 samples, every coordinate's tangent at once, takes 6.4 to 7.5 min for Bloesch's model and 11.5
to 12.3 min for Hartley's at the median, on a machine shared with other jobs, and no window of any evaluation stopped
short of its fixed point. Central differences of the MHE's own runs on the custom kernel, 2q + 1 runs at once, took
14 to 45 min a fit and retraced these iterates at every digit printed here.

## The noise found, held out

| noise | estimator | training velocity, cm/s | held-out velocity, cm/s |
| --- | --- | --- | --- |
| hand-tuned | Hartley InEKF / InMHE | 3.587 / 3.587 | 4.706 / 4.706 |
| hand-tuned | Bloesch EKF / MHE | 3.586 / 3.586 | 4.705 / 4.705 |
| Hartley, LM from pretuning (the reference) | InEKF / InMHE | 3.490 / 3.490 | 4.590 / 4.589 |
| Hartley, LM from trust_imu | InEKF / InMHE | 3.489 / 3.488 | 4.586 / 4.586 |
| Bloesch, LM from pretuning (the reference) | EKF / MHE | 3.449 / 3.472 | 4.603 / 4.637 |
| Bloesch, LM from trust_imu | EKF / MHE | 3.448 / 3.472 | 4.589 / 4.623 |
| Hartley, L-BFGS-B from pretuning | InEKF / InMHE | 3.525 / 3.525 | 4.617 / 4.616 (no window converges) |
| Hartley, L-BFGS-B from trust_imu | InEKF / InMHE | 4.124 / – | 5.147 / – (stops at the first window) |
| Hartley's MHE, LM from pretuning | InEKF / InMHE | 3.490 / 3.489 | 4.589 / 4.589 |
| Hartley's MHE, LM from trust_imu | InEKF / InMHE | 3.488 / 3.488 | 4.586 / 4.586 |
| Bloesch's MHE, LM from pretuning | EKF / MHE | 3.461 / 3.469 | 4.630 / 4.643 |
| Bloesch's MHE, LM from trust_imu | EKF / MHE | 3.455 / 3.467 | 4.610 / 4.629 |
| Bloesch, L-BFGS-B from pretuning | EKF / MHE | 3.450 / 3.473 | 4.607 / 4.640 |
| Bloesch, L-BFGS-B from trust_imu | EKF / MHE | 93.78 / 91.69 | 127.4 / 129.5 |

The reference calibrations hold out better than the hand tuning, 4.590 against 4.706 cm/s (Hartley) and 4.603 against
4.705 (Bloesch), and are B1's noise (`robots/b1/estimation.yaml`).

## The EKF's gradient and the MHE's

The gradient of the loss through each model's EKF twin (reverse mode) and through its MHE twin ($\mathbf J^\top
\mathbf r/m$ from its implicit Jacobian), in the trained log-variances' own directions; Richardson's central
differences of the kernel's runs gave every digit printed:

| model | at | loss, EKF / MHE | cosine | largest difference / EKF's largest entry |
| --- | --- | --- | --- | --- |
| Hartley | pretuning | 28.875 / 28.873 | 0.99999998 | 1.2e-4 |
| Hartley | trust_imu | 1933.30 / 1933.46 | 0.99999999 | 4.0e-4 |
| Hartley | the EKF's calibration | 5.17961 / 5.17999 | 0.9987 | 4.5e-2 |
| Hartley | the MHE's calibration | 5.17941 / 5.17969 | 0.9990 | 3.4e-2 |
| Bloesch | pretuning | 28.862 / 28.859 | 0.9999998 | 5.5e-4 |
| Bloesch | trust_imu | 1932.83 / 1913.96 | 0.996 | 0.16 |
| Bloesch | the EKF's calibration | 5.13173 / 5.16116 | -0.15 | 3.9 |
| Bloesch | the MHE's calibration | 5.14226 / 5.15008 | 0.69 | 0.82 |

Hartley's two losses are one function of the noise: their gradients agree to 4e-4 of the largest entry at the starts
and to a cosine of 0.999 at the minimum, where both are nearly zero. Bloesch's agree where the calibration starts,
which decides its path, but their minima lie apart (0.2% in loss): near them each gradient points to its own minimum.
Bloesch's MHE relinearizes its non-invariant model over the window, where its EKF keeps the first estimate's
linearization; Hartley's invariant error is nearly linear, and the window changes little.

## Why L-BFGS-B is not kept

From trust_imu, scipy's L-BFGS-B (its reverse-mode gradient, no bound in the training's coordinates) leaves the
region where the filter runs. Bloesch's first line search moves the log-variances by 5 and then 21, and its second
quasi-Newton step tries 227, where the twin's loss is not finite. Hartley's iterates go 60 from the start, along the
directions the loss hardly sees (LM's optimum lies 31 from it), and its 23rd evaluation tries 93, where the loss is
1.1e6 and its gradient not finite. Each time the line search falls back, and scipy stops by its relative-reduction
test, at 1253 (Bloesch) and 7.26 (Hartley).

From pretuning it reaches the loss, but Hartley's noise it finds holds the directions the loss hardly sees at absurd
values (the kinematic model's x variance 3e-31 m², the encoder's 4e-19 rad², the gyro bias's walk 6e-21), with
which the MHE's windows no longer converge (20 iterations, the limit, at 42 598 of its 42 600 samples). LM's trust
region, at most 2 in the log-variances per step, keeps every trial where the filter runs.

## The G1: the mocap takes

The G1's noise is calibrated on its 27 training takes at once, from B1's calibrated noise, the biases' walks held there,
each take's residuals over their rms at the start ([calibration](calibration.md)), and scored on every take and on the
walk and the run, which have no truth:

| noise | model | training skill, cm/s | held-out skill | held-out stance | held-out skill NEES | walk / run height drift, cm/s |
| --- | --- | --- | --- | --- | --- | --- |
| B1's calibration | Hartley | 36.39 | 31.65 | 0.149 | 97 | -0.75 / -1.10 |
| the takes' fit | Hartley | 26.80 | 22.27 | 0.249 | 1.6 | -0.73 / -0.94 |
| B1's calibration | Bloesch | 58.39 | 58.58 | 0.138 | 133 | -3.66 / -10.17 |
| the takes' fit | Bloesch | 25.79 | 23.29 | 0.238 | 1.8 | -0.80 / -1.16 |

Velocities are the medians over each split's takes of the filter's velocity RMSE (cm/s), the drift the height's slope.
The fit lowers the held-out skill's error by 30% (Hartley) and 60% (Bloesch), makes the velocity's covariance consistent
(a NEES near 2 against 100 and more) and the height drift no worse, but the stance's error rises by 0.1 cm/s, from 1.5
to 2.5 mm/s: the takes' truth, 0.76 mm/s rms while the robot stands, resolves it. The rule the calibration was to follow
asked for a stance no worse; the user adopted the fit over it, for both models and for the 23-DoF G1, which reads the
29-DoF's noise. The fit is far from B1's: Hartley's moves the accelerometer's z density to 0.36 m²/s³ and the slip to
4.3e-3 m²/s, and splits the kinematic model's axes, y at 8.1e-3 m², z at 2.8e-12 m² (robots/g1_29dof/estimation.yaml).
