# B1: the whole log against the motion capture

The Unitree B1 log (datasets/b1): 216 s at 200 Hz, standing, a posture phase and a trot from 17.4 s to 176 s, with a
motion capture's truth throughout. Every run starts at the end of its still window, 3 s in (samples 200 to 600), in its
own frame, and is mapped to the truth's by its start's pose; the noise is the calibration's ([calibration
results](results_calibration.md)), the contacts the front end's ([contact](contact.md)).

**On the robot: Hartley's invariant EKF** (`OnlineEstimator("b1")`, robots/b1/robot.yaml `online`). Every estimator
here runs a step, the front end included, well within B1's 5 ms cycle; among them the invariant EKF scores best or
within 0.3% of the best on B1's truth and on the G1's held-out takes, and its moving horizon estimator, on any solver,
scores the same to three digits. Bloesch's EKF and MHE and Hartley's InMHE are the alternatives.

| online step, the front end included | median, ms | 99th percentile, ms | largest, ms |
| --- | --- | --- | --- |
| Hartley InEKF | 0.59 | 0.96 | 21.7 |
| Bloesch EKF | 0.40 | 0.65 | 9.6 |
| Hartley InMHE, kernel, converged | 0.96 | 1.75 | 13.3 |
| Hartley InMHE, kernel, p3 | 0.59 | 0.88 | 1.9 |
| Bloesch MHE, kernel, converged | 1.24 | 2.09 | 6.4 |
| Bloesch MHE, kernel, p3 | 0.83 | 1.19 | 2.3 |

`OnlineEstimator.step` over the whole log, 42 600 steps, on one core of an i7-14700K (Python 3.12); the largest are
single steps, the first ones and the interpreter's pauses.

## Every run

<!-- report: b1_runs -->
| run | vel all / trot, cm/s | tilt trot, deg | NEES vel | drift, % of distance | yaw, deg | z end, cm | solver ms p50 / p99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bloesch_ekf | 3.71 / 4.04 | 0.50 / 0.57 | 5.03 | 0.42 | 7.9 | -16.0 | - |
| hartley_inekf | 3.70 / 4.05 | 0.49 / 0.57 | 4.43 | 0.54 | 4.1 | -57.6 | - |
| bloesch_mhe_gn | 3.74 / 4.07 | 0.50 / 0.57 | 5.03 | 0.42 | 7.7 | -81.7 | 0.99 / 2.38 |
| hartley_inmhe_gn | 3.70 / 4.05 | 0.49 / 0.57 | 4.43 | 0.54 | 4.1 | -57.6 | 1.25 / 2.29 |
| bloesch_mhe_gn_p3 | 3.74 / 4.07 | 0.50 / 0.57 | 5.03 | 0.42 | 7.7 | -81.7 | 0.81 / 1.23 |
| hartley_inmhe_gn_p3 | 3.70 / 4.05 | 0.49 / 0.57 | 4.43 | 0.54 | 4.1 | -57.6 | 0.40 / 0.88 |
| bloesch_mhe_fatrop | 3.74 / 4.07 | 0.50 / 0.57 | 5.03 | 0.42 | 7.7 | -81.7 | 10.94 / 48.25 |
| hartley_inmhe_fatrop | 3.70 / 4.05 | 0.49 / 0.57 | 4.43 | 0.54 | 4.1 | -57.6 | 52.00 / 196.07 |
| bloesch_mhe_acados | 3.74 / 4.07 | 0.50 / 0.57 | 5.03 | 0.42 | 7.7 | -81.7 | 2.79 / 6.14 |
| hartley_inmhe_acados | 3.70 / 4.05 | 0.49 / 0.57 | 4.43 | 0.54 | 4.1 | -57.6 | 15.78 / 56.20 |
| bloesch_mhe_reference_gn | 3.74 / 4.07 | 0.50 / 0.57 | 5.03 | 0.42 | 7.7 | -81.7 | 15.20 / 53.16 |
| hartley_inmhe_reference_gn | 3.70 / 4.05 | 0.49 / 0.57 | 4.43 | 0.54 | 4.1 | -57.6 | 14.24 / 52.95 |
| bloesch_mhe_reference_gn_n0 | 3.73 / 4.06 | 0.50 / 0.57 | 5.03 | 0.42 | 7.8 | -68.2 | 0.63 / 1.24 |
| hartley_inmhe_reference_gn_n0 | 3.70 / 4.05 | 0.49 / 0.57 | 4.43 | 0.54 | 4.1 | -57.6 | 0.67 / 1.28 |
| bloesch_ekf_hand_tuned | 3.78 / 4.16 | 0.52 / 0.60 | 2.48 | 0.36 | 3.5 | -58.6 | - |
| hartley_inekf_hand_tuned | 3.78 / 4.16 | 0.52 / 0.60 | 2.48 | 0.36 | 3.5 | -58.6 | - |
| bloesch_mhe_gn_hand_tuned | 3.78 / 4.16 | 0.52 / 0.60 | 2.48 | 0.36 | 3.5 | -58.4 | 0.80 / 1.66 |
| hartley_inmhe_gn_hand_tuned | 3.78 / 4.16 | 0.52 / 0.60 | 2.48 | 0.36 | 3.5 | -58.5 | 0.55 / 1.00 |
| bloesch_ekf_still15 | 3.82 / 4.04 | 0.50 / 0.58 | 5.02 | 0.43 | 11.2 | -15.9 | - |
| hartley_inekf_still15 | 3.81 / 4.05 | 0.50 / 0.58 | 4.43 | 0.55 | 7.8 | -57.5 | - |
| bloesch_mhe_gn_still15 | 3.85 / 4.07 | 0.50 / 0.58 | 5.01 | 0.43 | 11.0 | -81.8 | 1.01 / 1.43 |
| hartley_inmhe_gn_still15 | 3.81 / 4.05 | 0.50 / 0.58 | 4.43 | 0.55 | 7.8 | -57.5 | 0.69 / 2.13 |
<!-- /report -->

Velocity is the body velocity's RMSE in the truth's band, over the whole run and over the trot; tilt the RMSE of roll
and pitch less the first second's offset; NEES the velocity's over the trot, 3 for a consistent covariance; the drift
the horizontal drift's median over 10 s windows as a share of the distance walked; yaw the change of the yaw error over
the run; z the height's error at the end. The solver's time is per window, on one core, while the matrix's other runs
shared the machine.

Every solver of a model reaches the same estimate: Fatrop, acados, the kernel and the reference Gauss-Newton print the
same numbers, as each holds its windows within 1e-3 of a standard deviation of the reference's ([solvers](solvers.md)),
and p3 stops where converged does. The calibrated noise lowers the velocity's error from the hand tuning's (4.05 against
4.16 cm/s over the trot), but the horizontal drift rises from 0.36% to 0.54% of the distance with Hartley's (0.42% with
Bloesch's): the calibration scores the velocity in the truth's band, not its drift. The still window of 15 s in place of
the start-up's 2 s changes the trot's numbers by less than 0.3%. Every run loses about 58 cm of height over the 216 s
(Bloesch's EKF 16 cm, its MHE 82 cm), with the hand tuning as with the calibration: the height rests on the feet, and
the feet's slip along the vertical adds up.

## Over the log

![trajectory](figures/results_b1/trajectory.png)

![over the log](figures/results_b1/over_the_log.png)
