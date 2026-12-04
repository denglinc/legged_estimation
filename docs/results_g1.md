# G1: the 29-DoF and 23-DoF descriptions on BeyondMimic's logs


The G1's logs are BeyondMimic's, all of one 29-DoF unit: a walk, a run, four acrobatic clips, and the 42 motion-capture
takes of its ablation (configs/g1_takes.yaml), 27 of them for training and 15 held out, one bag of each of the
ablation's families. The takes alone have a truth, the OptiTrack body's pose and twist in the IMU's own axes; the other
logs show the estimates only. The robot's own odometry (/odom) is never read.

**On the robot: Hartley's invariant EKF**, for the 29-DoF and the 23-DoF descriptions alike (`OnlineEstimator`'s
default, robots/g1_*/robot.yaml `online`): on the 15 held-out takes its median skill error is 22.3 cm/s, the lowest of
the four models' filters and windows, and a step takes 0.47 ms at the median and 0.53 ms at the 99th percentile, within
half of the 2 ms cycle. Its moving horizon estimator scores the same, on every solver; Bloesch's EKF and MHE score
4.6% and 5.1% above it.

| online step on g1_walk, the front end included | median, ms | 99th percentile, ms | largest, ms |
| --- | --- | --- | --- |
| Hartley InEKF | 0.47 | 0.53 | 2.6 |
| Bloesch EKF | 0.35 | 0.37 | 2.5 |
| Hartley InMHE, kernel, converged | 0.58 | 0.84 | 5.6 |
| Hartley InMHE, kernel, p3 | 0.40 | 0.49 | 2.5 |
| Bloesch MHE, kernel, converged | 0.64 | 0.77 | 2.9 |
| Bloesch MHE, kernel, p3 | 0.53 | 0.56 | 1.1 |

`OnlineEstimator.step` over the walk, 110 953 steps, on one core of an i7-14700K (Python 3.12).

## The contact point, the front end's forces and the IMU's mounting

One setting per robot is chosen on the training takes (`scripts/frontend.py sweep`), with B1's calibrated noise:

- the contact point of each foot: below the ankle (0, 0, -0.037) in the ankle-roll link; the robot's own sole frame
  LL_FOOT (0.04, 0, -0.037); the toe (0.12, 0, -0.037);
- the front end's forces: in newtons, entry, exit and the probability's centre, or B1's own forces as shares of the load
  each foot carries over the still window, which every run measures at its start;
- the IMU's mounting: the 2.02 deg this unit's IMU sits from the description's frame, measured on g1_walk, or none.

A setting must start on every log: both feet in stance at the end of the still window, as the online estimator requires
(`data/preprocessing.py startup_refusal`). Among those, the setting with the lowest median skill velocity RMSE of the
invariant EKF over the training takes is chosen.

| point | forces | mounting | refused starts | InEKF skill | EKF skill | InEKF stance | walk / run height drift (InEKF) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| toe | B1's shares | measured | 0 of 48 | 36.4 | 58.4 | 0.131 | -0.75 / -1.10 |
| toe | B1's shares | nominal | 0 of 48 | 37.2 | 60.6 | 0.131 | -0.94 / -3.83 |
| sole frame | B1's shares | measured | 0 of 48 | 38.3 | 63.3 | 0.125 | -1.26 / -9.27 |
| sole frame | B1's shares | nominal | 0 of 48 | 39.1 | 64.9 | 0.125 | -1.42 / -11.84 |
| below the ankle | B1's shares | measured | 0 of 48 | 40.5 | 76.3 | 0.130 | -0.03 / -8.40 |
| sole frame | 100 / 50 / 100 N | nominal | 0 of 48 | 41.7 | 71.2 | 0.120 | -1.46 / -13.12 |
| sole frame | 100 / 50 / 100 N | measured | 0 of 48 | 41.8 | 68.6 | 0.120 | -1.29 / -10.58 |
| below the ankle | B1's shares | nominal | 0 of 48 | 44.7 | 76.8 | 0.130 | -0.16 / -10.95 |
| below the ankle | 80 / 40 / 80 N | measured | 0 of 48 | 45.7 | 80.2 | 0.121 | +0.03 / -11.64 |
| below the ankle | 80 / 40 / 80 N | nominal | 0 of 48 | 48.3 | 79.4 | 0.121 | -0.14 / -14.10 |
| sole frame | 80 / 40 / 80 N | measured | 0 of 48 | 48.3 | 74.6 | 0.120 | -1.19 / -10.82 |
| sole frame | 80 / 40 / 80 N | nominal | 0 of 48 | 51.2 | 77.1 | 0.120 | -1.38 / -13.36 |
| toe | 100 / 50 / 100 N | measured | 22 of 48 | 34.4 | 60.3 | 0.132 | -0.95 / -1.45 |
| toe | 100 / 50 / 100 N | nominal | 22 of 48 | 34.6 | 64.7 | 0.132 | -1.15 / -4.20 |
| toe | 80 / 40 / 80 N | measured | 4 of 48 | 35.4 | 64.4 | 0.132 | -0.83 / -1.38 |
| toe | 80 / 40 / 80 N | nominal | 4 of 48 | 37.3 | 66.3 | 0.132 | -1.02 / -4.11 |
| below the ankle | 100 / 50 / 100 N | measured | 8 of 48 | 41.8 | 72.8 | 0.124 | -0.08 / -10.45 |
| below the ankle | 100 / 50 / 100 N | nominal | 8 of 48 | 44.6 | 75.9 | 0.124 | -0.23 / -12.92 |

Velocities are RMSE in cm/s, medians over the 27 training takes; the drifts are the height's least-squares slope over
each log's results segment, cm/s, where no truth exists. The toe with B1's shares and the measured mounting is chosen
for both descriptions: the lowest skill error of the settings that start everywhere, for the EKF as for the invariant
EKF, and the smallest height drift. The point decides most: a foot that rolls onto its front through a skill pivots near
the toe, and the walk and the run lose least height there. The forces in newtons fail at the toe because the load
estimated there reads low while the robot stands flat-footed (89 N on g1_walk's left foot, against 177 N at the sole
frame, where the two feet carry the robot's 35.8 kg), so that 100 N is not reached; as shares of the load the thresholds
follow it, and B1's own (its 100, 50, 150 and 15 N over its 167.9 N) serve the G1 with no change: the front end is the
same on every robot here, but for the armature. The measured mounting is better in every pairing.

## Every estimator on every log

<!-- report: g1_summary -->
| estimator | training skill, cm/s | held-out skill | held-out stance | held-out skill NEES | failed |
| --- | --- | --- | --- | --- | --- |
| Bloesch EKF | 25.79 | 23.29 | 0.238 | 1.8 | 0 |
| Bloesch EKF, 23-DoF | 25.79 | 23.29 | 0.238 | 1.8 | 0 |
| Hartley InEKF | 26.80 | 22.27 | 0.249 | 1.6 | 0 |
| Hartley InEKF, 23-DoF | 26.80 | 22.27 | 0.249 | 1.6 | 0 |
| Bloesch MHE | 26.01 | 23.39 | 0.238 | 1.8 | 0 |
| Bloesch MHE, p3 | 26.01 | 23.39 | 0.238 | 1.8 | 0 |
| Bloesch MHE, 23-DoF | 26.01 | 23.39 | 0.238 | 1.8 | 0 |
| Hartley InMHE | 26.80 | 22.30 | 0.249 | 1.6 | 0 |
| Hartley InMHE, p3 | 26.80 | 22.30 | 0.249 | 1.6 | 0 |
| Hartley InMHE, 23-DoF | 26.80 | 22.30 | 0.249 | 1.6 | 0 |
| Bloesch MHE, fatrop | 26.01 | 23.39 | 0.238 | 1.8 | 0 |
| Bloesch MHE, acados | 26.01 | 23.39 | 0.238 | 1.8 | 0 |
| Hartley InMHE, fatrop | 26.80 | 22.30 | 0.249 | 1.6 | 0 |
| Hartley InMHE, acados | 26.80 | 22.30 | 0.249 | 1.6 | 0 |
<!-- /report -->

Medians over the takes of each split of the skill's velocity RMSE (cm/s), the held-out stance's and the skill's
velocity NEES; a failed run would be counted, and drawn to its last step: none failed. The noise is the G1's own,
calibrated on the training takes ([calibration results](results_calibration.md)). The 23-DoF description reads the
29-DoF's logs to the same estimates: its legs are the 29-DoF's joint for joint, a leg's contact force comes from its own
joints' rows, which the upper body's joints do not enter, and the two share the noise. Every solver of a model reaches
the same estimate, and p3 stops where converged does.

### Each take's skill

<!-- report: g1_takes -->
| take | split | Bloesch EKF | Hartley InEKF | Bloesch MHE | Hartley InMHE |
| --- | --- | --- | --- | --- | --- |
| arma0_take1 | training | 25.20 | 29.22 | 25.19 | 29.19 |
| arma0_take2 | training | 28.00 | 30.08 | 28.12 | 30.08 |
| arma0_take3 | training | 26.52 | 31.98 | 26.52 | 31.93 |
| arma0p1_take1 | training | 23.34 | 21.94 | 23.31 | 21.97 |
| arma0p1_take2 | training | 28.42 | 27.05 | 28.55 | 27.08 |
| arma0p1_take3 | training | 24.08 | 23.54 | 24.10 | 23.46 |
| wn5_take1 | training | 25.79 | 24.91 | 26.01 | 24.94 |
| wn5_take2 | training | 26.43 | 25.80 | 26.36 | 25.82 |
| wn5_take3 | training | 21.19 | 21.01 | 21.35 | 21.03 |
| asap_take1 | training | 25.20 | 23.43 | 25.20 | 23.50 |
| asap_take2 | training | 36.00 | 33.51 | 35.91 | 33.58 |
| asap_take3 | training | 34.88 | 31.44 | 34.83 | 31.49 |
| axisangle_take1 | training | 20.89 | 20.60 | 20.88 | 20.60 |
| axisangle_take2 | training | 45.41 | 49.15 | 45.44 | 49.14 |
| axisangle_take3 | training | 22.03 | 22.74 | 22.06 | 22.76 |
| delay10_take1 | training | 99.24 | 123.06 | 100.48 | 123.09 |
| delay10_take2 | training | 31.97 | 32.70 | 32.09 | 32.69 |
| delay10_take3 | training | 38.05 | 37.02 | 37.88 | 37.00 |
| delay2_take1 | training | 18.50 | 17.89 | 18.45 | 17.91 |
| delay2_take2 | training | 18.94 | 19.19 | 18.90 | 19.19 |
| delay2_take3 | training | 16.00 | 15.10 | 15.98 | 15.12 |
| hist4_take1 | training | 25.67 | 26.80 | 25.69 | 26.80 |
| hist4_take2 | training | 18.08 | 18.90 | 18.07 | 18.90 |
| hist4_take3 | training | 24.61 | 25.39 | 24.60 | 25.39 |
| hist25_take1 | training | 117.13 | 103.44 | 117.34 | 103.69 |
| hist25_take2 | training | 86.62 | 83.73 | 86.24 | 83.78 |
| hist25_take3 | training | 76.29 | 75.06 | 77.20 | 75.08 |
| arma10_take1 | held out | 21.40 | 18.95 | 21.36 | 18.94 |
| arma10_take2 | held out | 17.40 | 14.06 | 17.39 | 14.08 |
| arma10_take3 | held out | 20.14 | 17.63 | 20.11 | 17.63 |
| wn25_take1 | held out | 31.77 | 28.21 | 31.84 | 28.25 |
| wn25_take2 | held out | 23.29 | 22.40 | 23.39 | 22.41 |
| wn25_take3 | held out | 39.56 | 35.27 | 39.66 | 35.31 |
| quat_take1 | held out | 20.22 | 20.37 | 20.20 | 20.33 |
| quat_take2 | held out | 20.48 | 20.38 | 20.60 | 20.39 |
| quat_take3 | held out | 23.30 | 22.27 | 23.39 | 22.30 |
| delay5_take1 | held out | 16.96 | 16.69 | 17.00 | 16.70 |
| delay5_take2 | held out | 21.02 | 21.91 | 21.09 | 21.93 |
| delay5_take3 | held out | 119.71 | 155.49 | 119.04 | 156.27 |
| hist8_take1 | held out | 81.75 | 84.84 | 81.92 | 84.92 |
| hist8_take2 | held out | 29.41 | 29.46 | 29.34 | 29.47 |
| hist8_take3 | held out | 23.44 | 22.97 | 23.45 | 23.00 |
<!-- /report -->

### The logs without a truth

The height's least-squares slope over each log's results segment, cm/s. On the walk and the run, on flat ground, it
is a drift: over the walk's 180 s the estimated height sinks by 1.3 m (Hartley's) to 1.45 m (Bloesch's), with a step of
0.3 m near 100 s. The acrobatic clips last a few seconds and move the robot up and down, so their slope is no drift.
After the walk the robot is lifted or falls (240 to 277 s), where no foot is down and every estimate dead-reckons; the
figures and the slopes stop at the walk's end.

<!-- report: g1_logs -->
| log | Bloesch EKF | Hartley InEKF | Bloesch MHE | Hartley InMHE |
| --- | --- | --- | --- | --- |
| walk | -0.80 | -0.73 | -0.80 | -0.74 |
| run | -1.16 | -0.94 | -1.10 | -0.95 |
| tkd_clip1 | -2.18 | -1.59 | -1.96 | -1.63 |
| side_flip | 9.87 | 8.53 | 10.04 | 8.50 |
| double_high_kick | -4.82 | -2.74 | -4.70 | -2.82 |
| merge2 | 12.17 | 12.62 | 12.03 | 12.59 |
<!-- /report -->

![walk](figures/results_g1/walk.png)

![run](figures/results_g1/run.png)
