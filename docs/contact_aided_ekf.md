# Contact-aided (invariant) EKF

This page derives the two Kalman filters of the repository: the extended Kalman filter (EKF) of Bloesch's model, with
an observability-constrained linearization, and the invariant extended Kalman filter (InEKF) of Hartley's model. Both
estimate the pose and velocity of a legged robot's base, the world positions of its feet in contact and the two IMU
biases, from an IMU, the joint encoders and, per foot, a contact flag and a probability of contact that a front end
derives from the joint torques and the IMU. No camera, LiDAR, terrain model or foot-force sensor is used.

The two filters share everything but the inference. The robot is the same: the body frame is the IMU's, and each foot
is a point whose position relative to the body the joint encoders give through forward kinematics. The sensors and
their noise models are the same and are read the same way. The physics is the same: the IMU drives the base between
two samples, a foot in contact stays put up to a slip noise, and the biases are random walks. The contact flags and
probabilities come from one front end and are read over each interval by one rule. The filters differ in four
choices.

- **State.** Bloesch's state holds every foot of the robot at all times, in swing too, and contact enters only through
  the slip noise of each interval. Hartley's state holds the base and the feet in contact as one element of the matrix
  Lie group $SE_{2+m}(3)$; a foot enters it at touchdown and leaves it at lift-off.
- **Error.** Bloesch's error adds the vector parts and perturbs the attitude on the right, in the body frame. Hartley's
  error is the logarithm of the right-invariant error $\hat{\mathbf X}\mathbf X^{-1}$, in the world frame.
- **Linearization.** Bloesch's Jacobians depend on the estimate. A standard EKF evaluates them at two different
  estimates in one step and so gains information on the yaw, which no sensor observes; Bloesch's filter here
  evaluates them at first estimates instead, the observability-constrained linearization. In Hartley's coordinates the
  measurement Jacobian is constant, and so is the transition of every block but the biases', which keeps the
  unobservable directions unobservable with no repair.
- **Discretization.** Bloesch's model integrates position and velocity with the attitude held at its value at the
  start of the step; Hartley's integrates the held IMU reading exactly.

The moving horizon estimators of the same two models, the windowed counterparts of these filters, are on the page
[Contact-aided (invariant) MHE](contact_aided_mhe.md). The contact front end that gives both filters their flags and
probabilities has a page of its own, [Contact](contact.md). The noise densities are each robot's and each model's,
calibrated against motion capture ([Calibration](calibration.md)), and the filters' results on the two robots of the
repository, the quadruped B1 and the humanoid G1, are on [B1 results](results_b1.md) and [G1 results](results_g1.md).
Where the repository departs from the papers, this page says so at the place where the departure enters, with its
reason.

Sections [1](#sec-1), [2](#sec-2) and [3](#sec-3) hold what the two filters share: notation, the sensor models, and the
process model with the contact rules. [Section 4](#sec-4) derives Bloesch's EKF and [Section 5](#sec-5) Hartley's InEKF.
[Section 6](#sec-6) initializes both. [Section 7](#sec-7) explains which directions no sensor observes and how each
filter keeps from gaining information along them. [Section 8](#sec-8) gives one step of each filter as an algorithm,
[Section 9](#sec-9) collects the numerical choices and [Section 10](#sec-10) the correspondence with the papers.

<a id="sec-1"></a>

## 1. Frames and notation

The filters use two frames. The **world frame** $\mathcal W$ is fixed to the ground, with $z$ pointing up. The **body
frame** $\mathcal B$ is the IMU frame: its origin is the accelerometer's measuring point and its axes are the IMU axes;
no reading is ever rotated into another frame. $\mathcal B_k$ denotes the body frame at time $t_k$. A left superscript
names the frame a vector is written in, so ${}^{\mathcal B}\mathbf a$ is a vector in body coordinates. Without a
superscript, positions and velocities ($\mathbf p_b$, $\mathbf v_b$, $\mathbf p_{c_i}$, $\mathbf r_{b,c_i}$,
$\mathbf g$) are in $\mathcal W$, and the biases and the kinematic measurements in $\mathcal B$. Bloesch's attitude
error is in $\mathcal B$, Hartley's error in $\mathcal W$. A tilde marks a measurement, a hat an estimate (and
$\hat{\mathbf g}$ the unit gravity direction, ${}^{\mathcal B}\hat{\mathbf a}$ and
${}^{\mathcal B}\hat{\boldsymbol\omega}$ the bias-corrected readings), the superscripts $-$ and $+$ the prior and the
posterior at a step, and a star a linearization point of Bloesch's filter (Section 4.9).

A rotation matrix carries two frames. ${}^{\mathcal W}\mathbf R_{\mathcal B}$ maps body coordinates to world
coordinates:

$$
{}^{\mathcal W}\mathbf v = {}^{\mathcal W}\mathbf R_{\mathcal B}\,{}^{\mathcal B}\mathbf v, \qquad {}^{\mathcal B}\mathbf R_{\mathcal W} = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top .
$$

A bold $\mathbf R$ whose index names no frame, such as $\mathbf R_{i,k}$ or $\mathbf R_{\mathbf y,k}$, is a
measurement-noise covariance, never a rotation; a bold $\mathbf R$ with no index at all is the rotation of a generic
element of $SE_{2+m}(3)$ (Section 5.1). Bold $\mathbf q$ is always the vector of all joint angles. The robot has
$n_c$ point contacts, its feet, indexed by $i$; Hartley's state holds $m \le n_c$ of them at a time.

| symbol | meaning |
| --- | --- |
| $\mathcal W$, $\mathcal B$, $\mathcal B_k$ | world frame (z up), body = IMU frame, body frame at $t_k$ |
| ${}^{\mathcal W}\mathbf R_{\mathcal B} \in SO(3)$ | base attitude: maps body to world coordinates |
| $\mathbf p_b$, $\mathbf v_b$ | position and velocity of the IMU point, in $\mathcal W$ |
| $n_c$; $\mathbf p_{c_i}$ | number of point contacts of the robot (the four feet of a quadruped); contact point of foot $i \in \lbrace 1, \dots, n_c\rbrace$, in $\mathcal W$ |
| $\mathbf r_{b,c_i} = \mathbf p_{c_i} - \mathbf p_b$ | foot $i$ relative to the base, in $\mathcal W$; ${}^{\mathcal B}\mathbf r_{b,c_i}$ in $\mathcal B$ |
| $\mathbf b_a$, $\mathbf b_\omega$; $\mathbf b$ | accelerometer and gyroscope biases, in $\mathcal B$; Hartley's bias vector $\mathbf b = (\mathbf b_\omega, \mathbf b_a)$, gyroscope first |
| ${}^{\mathcal B}\tilde{\mathbf a}_k$, ${}^{\mathcal B}\tilde{\boldsymbol\omega}_k$ | specific force and angular rate held over the interval $[t_k, t_{k+1})$ (Section 2.1) |
| ${}^{\mathcal B}\hat{\mathbf a}_k$, ${}^{\mathcal B}\hat{\boldsymbol\omega}_k$ | bias-corrected readings, ${}^{\mathcal B}\tilde{\mathbf a}_k - \hat{\mathbf b}_{a,k}$ and ${}^{\mathcal B}\tilde{\boldsymbol\omega}_k - \hat{\mathbf b}_{\omega,k}$ |
| $\mathbf g$; $\hat{\mathbf g}$; $\mathbf e_z$ | gravity in $\mathcal W$, $[0, 0, -9.81]^\top\,\mathrm{m/s^2}$; $\hat{\mathbf g} = \mathbf g / \lVert\mathbf g\rVert$, pointing down; $\mathbf e_z = -\hat{\mathbf g}$, pointing up |
| $\mathbf q$, $\tilde{\mathbf q}_k$ | joint angles of the whole robot; their measurement at $t_k$ |
| $\mathbf y_{i,k}$, $\mathbf J_{i,k}$ | contact point $i$ in $\mathcal B$ from the kinematics at $\tilde{\mathbf q}_k$; its Jacobian $\partial\mathbf y_i/\partial\mathbf q$ over every joint |
| $\mathbf R_{i,k}$, $\mathbf R_{\mathbf y,k}$ | covariance of $\mathbf y_{i,k}$; covariance of the stacked measurements a step uses (Section 2.2) |
| $\mathcal C_k$ | set of feet the contact front end flags in contact at $t_k$ (Section 3.2) |
| $p_{i,k}$, $s_{i,k}$ | the front end's probability that foot $i$ is in contact at $t_k$; the scale of its stance slip density over $[t_k, t_{k+1})$ (Section 3.2) |
| $\mathrm{stale}_k$, $\mathrm{fresh}_k$ | the joint sample of $t_k$ repeats the previous one exactly; $\mathrm{fresh}_k = \neg\,\mathrm{stale}_k$ |
| $\mathrm{use}_{i,k}$ | Bloesch: $\mathbf y_{i,k}$ enters the update (Section 2.2) |
| $\mathcal C'_k$, $m$ | Hartley: feet in the state after the step at $t_k$ (Section 3.4); their number |
| $\delta t$ | IMU interval $t_{k+1} - t_k$ |
| $[\cdot]_\times$, $(\cdot)^\vee$ | skew matrix, $[\mathbf a]_\times \mathbf b = \mathbf a \times \mathbf b$; its inverse |
| $\operatorname{Exp}$, $\operatorname{Log}$; $\mathbf J_l$, $\mathbf J_r$ | exponential and logarithm of $SO(3)$, and of $SE_{2+m}(3)$ for a vector of $9 + 3m$; left and right Jacobians |
| $\boldsymbol\Gamma_n$ | integrated rotation matrices |
| $\mathbf x$, $\delta\mathbf x$, $\boxplus$ | Bloesch's state, its error in $\mathbb R^{15+3n_c}$, the composition of the two (Section 4.1) |
| $\mathbf X$, $\boldsymbol\xi$, $\boldsymbol\zeta$ | Hartley's state in $SE_{2+m}(3)$, the logarithm of its invariant error, the bias error (Section 5.2) |
| $\boldsymbol\zeta_{c_i}$, $\mathbf D$, $\mathbf P^{\mathrm r}$ | Hartley: foot error relative to the base, $\boldsymbol\xi_{c_i} - \boldsymbol\xi_p$; the map to these coordinates; the covariance held in them (Section 5.7) |
| $\hat{\mathbf x}_k^\pm$, $\hat{\mathbf X}_k^\pm$, $\mathbf P_k^\pm$ | prior ($-$) and posterior ($+$) estimates and error covariances at $t_k$ |
| $\mathbf F_k$, $\boldsymbol\Phi_k$; $\mathbf Q_k$ | error transition from $t_k$ to $t_{k+1}$ of Bloesch's and of Hartley's filter; the discrete process noise of each |
| $\boldsymbol\nu_k$, $\mathbf z_k$; $\mathbf H_k$, $\mathbf S_k$, $\mathbf K_k$ | innovation of Bloesch's filter (in $\mathcal B$) and of Hartley's (in $\mathcal W$); measurement Jacobian, innovation covariance, gain |
| $\boldsymbol\Sigma_a$; $\sigma_\omega^2$, $\sigma_{b_a}^2$, $\sigma_{b_\omega}^2$ | continuous-time noise densities: accelerometer, diagonal in $\mathcal B$, in $\mathrm{m^2/s^3}$; gyroscope, accelerometer bias and gyroscope bias, isotropic, in $\mathrm{rad^2/s}$, $\mathrm{m^2/s^5}$, $\mathrm{rad^2/s^3}$ |
| $\boldsymbol\Sigma_c^{\mathrm{st}}$, $\boldsymbol\Sigma_c^{\mathrm{sw}}$; $\sigma_c^2$ | Bloesch: foot-slip density in stance and in swing, diagonal in $\mathcal B$; Hartley: foot-slip density in stance, isotropic; in $\mathrm{m^2/s}$, the stance densities before the scale $s_{i,k}$ |
| $\sigma_{\mathbf q}^2$, $\boldsymbol\Sigma_{\mathrm{kin}}$ | encoder variance of every joint ($\mathrm{rad^2}$); kinematic-model covariance, diagonal in $\mathcal B$ ($\mathrm{m^2}$); both per sample |
| $\mathbf U$ | the four directions no sensor observes (Section 7.1) |

With $\theta = \lVert\boldsymbol\phi\rVert$, the exponential of $SO(3)$ is Rodrigues' formula, and its right and left
Jacobians say how a small change of the rotation vector moves the rotation, on the right or on the left:

$$
\begin{aligned}
\operatorname{Exp}(\boldsymbol\phi) &= \mathbb I + \frac{\sin\theta}{\theta}[\boldsymbol\phi]_\times + \frac{1 - \cos\theta}{\theta^2}[\boldsymbol\phi]_\times^2,
& \operatorname{Exp}(\boldsymbol\phi + \boldsymbol\epsilon) &\approx \operatorname{Exp}(\boldsymbol\phi)\operatorname{Exp}(\mathbf J_r(\boldsymbol\phi)\boldsymbol\epsilon)
\approx \operatorname{Exp}(\mathbf J_l(\boldsymbol\phi)\boldsymbol\epsilon)\operatorname{Exp}(\boldsymbol\phi), \\
\mathbf J_r(\boldsymbol\phi) &= \mathbb I - \frac{1 - \cos\theta}{\theta^2}[\boldsymbol\phi]_\times + \frac{\theta - \sin\theta}{\theta^3}[\boldsymbol\phi]_\times^2,
& \mathbf J_r^{-1}(\boldsymbol\phi) &= \mathbb I + \tfrac12[\boldsymbol\phi]_\times + \Big(\frac{1}{\theta^2} - \frac{1 + \cos\theta}{2\theta\sin\theta}\Big)[\boldsymbol\phi]_\times^2,
\end{aligned}
$$

with $\mathbf J_l(\boldsymbol\phi) = \mathbf J_r(-\boldsymbol\phi) = \mathbf J_r(\boldsymbol\phi)^\top$ and
$\mathbf J_l^{-1}(\boldsymbol\phi) = \mathbf J_r^{-1}(-\boldsymbol\phi)$. The logarithm returns the rotation vector with
angle $\theta \in [0, \pi)$, the angle read with atan2 from the skew part and the trace together:

$$
\operatorname{Log}(\mathbf R) = \frac{\theta}{2\sin\theta}\big(\mathbf R - \mathbf R^\top\big)^\vee,
\qquad
\theta = \operatorname{atan2}\Big(\tfrac12\big\lVert(\mathbf R - \mathbf R^\top)^\vee\big\rVert,\ \tfrac12(\operatorname{tr}\mathbf R - 1)\Big).
$$

Every fraction above is $0/0$ at $\theta = 0$, which is the normal case; Section 9 gives the branches the maps take at
small angles and near $\pi$.

The **integrated rotation matrices** are the series of the matrix exponential with shifted factorials,

$$
\boldsymbol\Gamma_n(\boldsymbol\omega, \delta t) = \sum_{j=0}^{\infty} \frac{\delta t^{\,j+n}}{(j+n)!}\,[\boldsymbol\omega]_\times^j ,
\qquad \boldsymbol\Gamma_0 = \operatorname{Exp}(\boldsymbol\omega\,\delta t), \quad \boldsymbol\Gamma_1 = \delta t\,\mathbf J_l(\boldsymbol\omega\,\delta t),
\qquad \boldsymbol\Gamma_{n+1}(\boldsymbol\omega, \delta t) = \int_0^{\delta t}\boldsymbol\Gamma_n(\boldsymbol\omega, s)\,\mathrm ds ,
$$

so $\boldsymbol\Gamma_1$, $\boldsymbol\Gamma_2$ and $\boldsymbol\Gamma_3$ integrate the rotation over one step once,
twice and three times. $\boldsymbol\omega$ is a rate and $\delta t$ a step length, never a rotation increment. With
$\theta = \lVert\boldsymbol\omega\rVert\,\delta t$ and $\mathbf u = \boldsymbol\omega / \lVert\boldsymbol\omega\rVert$
they have closed forms:

$$
\begin{aligned}
\boldsymbol\Gamma_0 &= \mathbb I + \sin\theta\,[\mathbf u]_\times + (1 - \cos\theta)\,[\mathbf u]_\times^2, \\
\boldsymbol\Gamma_1 &= \delta t\Big(\mathbb I + \frac{1 - \cos\theta}{\theta}[\mathbf u]_\times + \frac{\theta - \sin\theta}{\theta}[\mathbf u]_\times^2\Big), \\
\boldsymbol\Gamma_2 &= \delta t^2\Big(\tfrac12\mathbb I + \frac{\theta - \sin\theta}{\theta^2}[\mathbf u]_\times + \frac{\tfrac12\theta^2 + \cos\theta - 1}{\theta^2}[\mathbf u]_\times^2\Big), \\
\boldsymbol\Gamma_3 &= \delta t^3\Big(\tfrac16\mathbb I + \frac{\tfrac12\theta^2 + \cos\theta - 1}{\theta^3}[\mathbf u]_\times + \frac{\tfrac16\theta^3 - \theta + \sin\theta}{\theta^3}[\mathbf u]_\times^2\Big).
\end{aligned}
$$

The fractions cancel catastrophically for small $\theta$, and small $\theta$ is the normal case: at 200 Hz and 1 rad/s,
$\theta = 5 \times 10^{-3}$. Below $\theta = 0.1$ the four matrices are therefore summed to ten terms of the series,
exact to rounding there, and above it they come from the closed forms (Section 9).

<a id="sec-2"></a>

## 2. Sensor models

### 2.1 IMU

The accelerometer measures **specific force**, the acceleration minus gravity in body coordinates; the gyroscope
measures the body's angular rate. Both add a slowly drifting bias and white noise, and the biases are random walks:

$$
{}^{\mathcal B}\tilde{\mathbf a} = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top(\dot{\mathbf v}_b - \mathbf g) + \mathbf b_a + \mathbf n_a, \qquad
{}^{\mathcal B}\tilde{\boldsymbol\omega} = {}^{\mathcal B}\boldsymbol\omega + \mathbf b_\omega + \mathbf n_\omega, \qquad
\dot{\mathbf b}_a = \mathbf n_{b_a}, \quad \dot{\mathbf b}_\omega = \mathbf n_{b_\omega},
$$

where ${}^{\mathcal B}\boldsymbol\omega$ is the true angular rate of $\mathcal B$ relative to $\mathcal W$, in body
coordinates, and $\mathbf n_a$, $\mathbf n_\omega$, $\mathbf n_{b_a}$, $\mathbf n_{b_\omega}$ are white Gaussian noises
with the densities $\boldsymbol\Sigma_a$, $\sigma_\omega^2\mathbb I_3$, $\sigma_{b_a}^2\mathbb I_3$ and
$\sigma_{b_\omega}^2\mathbb I_3$. At rest the accelerometer reads
$-({}^{\mathcal W}\mathbf R_{\mathcal B})^\top\mathbf g$, which points up. The model holds at the accelerometer's
measuring point, which is therefore the origin of $\mathcal B$: an IMU at an offset $\boldsymbol\ell$ from it would
read an extra
$([{}^{\mathcal B}\dot{\boldsymbol\omega}]_\times + [{}^{\mathcal B}\boldsymbol\omega]_\times^2)\boldsymbol\ell$.

The accelerometer density is a diagonal matrix in $\mathcal B$, where Bloesch's paper assumes an isotropic one and
Hartley's papers allow any: the calibration finds the body axes far apart on every robot here. The other three
densities are isotropic; Bloesch's closed-form process noise needs the gyroscope ones so (Section 4.5). Every density
is positive and finite, since a zero density would be a hard constraint and an infinite one no information; the
biases are therefore always estimated. The values of these densities, and of every noise below, are each robot's and
each model's (`robots/<robot>/estimation.yaml`), calibrated against motion capture ([Calibration](calibration.md)).

**The reading an interval holds.** Both filters hold one IMU reading constant over each interval $[t_k, t_{k+1})$
between two samples of the joint clock (a zero-order hold). The papers hold the reading taken at $t_k$. Here the
interval holds the raw IMU sample nearest its middle once the IMU's lag behind the joint clock is removed: raw sample
$k + j$ with $j = \operatorname{round}(\mathrm{lag}/\delta t + \tfrac12)$, which must be 0 or 1. On B1 the IMU lags by
2.35 ms at $\delta t = 5$ ms, about 0.47 samples, so $j = 1$ and the held sample was taken near
$t_k + 0.53\,\delta t$; it needs no interpolation, so its noise stays white, and it has arrived by $t_{k+1}$, when the
filter propagates over the interval. A lag within 0.05 samples of a whole number leaves no sample nearest the middle
and is refused. A synchronized IMU, read with the joints in one cycle (lag 0), takes the papers' rule itself, the
reading of $t_k$ (`imu.hold: interval_start`; the G1 logs).

**The scale of the specific force.** Every specific-force reading is multiplied by
$s_a = \lVert\mathbf g\rVert / \lVert\bar{\mathbf a}\rVert$, with $\bar{\mathbf a}$ the mean raw specific force over
the still window that precedes the run (Section 6.1), where the papers take it as read. At rest the B1 accelerometer
reads about 1.5 % below $\lVert\mathbf g\rVert$, a calibration property of the sensor.

**Repeated samples.** An IMU sample that repeats the previous one exactly in all six channels (422 on B1) is held as
read: the interval holds the previous reading again, never one interpolated towards the next sample, which an online
filter does not have yet. The repeated reading is then one sample old, and its noise is the previous interval's, a
correlation the process noise does not model. From here on, ${}^{\mathcal B}\tilde{\mathbf a}_k$ and
${}^{\mathcal B}\tilde{\boldsymbol\omega}_k$ denote the reading the interval $[t_k, t_{k+1})$ holds, scaled.

### 2.2 Leg kinematics

Joint encoders give the joint angles, and forward kinematics turns them into the position of each contact point
relative to the IMU frame, in body coordinates: the **kinematic measurement** of contact $i$ at $t_k$ is
$\mathbf y_{i,k} = \mathrm{fk}_i(\tilde{\mathbf q}_k) \in \mathbb R^3$. It is computed from the angles of the whole
robot, so that the chain from the IMU frame to the contact may pass through joints of the trunk; on a quadruped with
the IMU on the trunk, only a leg's own joints move its foot. The state predicts the same vector as the world offset
between foot and base, rotated into the body frame:

$$
\mathbf y_{i,k} = {}^{\mathcal B}\mathbf r_{b,c_i} + \mathbf n_{y_i}
= ({}^{\mathcal W}\mathbf R_{\mathcal B_k})^\top\big(\mathbf p_{c_i,k} - \mathbf p_{b,k}\big) + \mathbf n_{y_i}.
$$

Two error sources enter the noise: encoder noise, mapped through the Jacobian
$\mathbf J_{i,k} = \partial\mathrm{fk}_i/\partial\mathbf q$ at the measured angles, and errors of the kinematic model
itself (link lengths, foot radius). The measurements of the contacts a step uses are stacked in leg order into
$\mathbf y_k$, and their noise is one covariance, where the papers give each foot a covariance of its own and take the
feet independent:

$$
\mathbf R_{\mathbf y,k} = \sigma_{\mathbf q}^2\,\mathbf J_k\mathbf J_k^\top + \operatorname{blockDiag}(\boldsymbol\Sigma_{\mathrm{kin}}, \dots, \boldsymbol\Sigma_{\mathrm{kin}}),
\qquad
\mathbf J_k = \begin{bmatrix} \mathbf J_{i_1,k} \\ \mathbf J_{i_2,k} \\ \vdots \end{bmatrix},
$$

where

- **$\mathbf J_{i,k}$** is taken over every joint of the robot, and its columns of the joints off the chain from the
  IMU frame to contact $i$ are zero;
- **$\sigma_{\mathbf q}^2$** is one encoder variance for every joint;
- **$\boldsymbol\Sigma_{\mathrm{kin}}$** is the covariance of the kinematic-model error, diagonal in $\mathcal B$.

The off-diagonal blocks $\sigma_{\mathbf q}^2\mathbf J_{i,k}\mathbf J_{j,k}^\top$ couple two contacts whose chains share
a joint, as a humanoid's waist under a torso IMU would. On a quadruped with the IMU on the trunk the chains are
disjoint, these blocks are exactly zero, and $\mathbf R_{\mathbf y,k}$ is block diagonal with the blocks
$\mathbf R_{i,k} = \sigma_{\mathbf q}^2\,\mathbf J_{i,k}\mathbf J_{i,k}^\top + \boldsymbol\Sigma_{\mathrm{kin}}$.
Hartley's papers have no kinematic-model term; here it enters both models, so that both read the kinematics through
one noise model, and Hartley's filter runs the papers' model with this term added. The formula assumes the two errors
independent and white in time, and linearizes $\mathrm{fk}_i$ at the measured angles; $\mathbf R_{\mathbf y,k}$
therefore depends on the measurement only, never on the filter state. It is a per-sample covariance, not multiplied by
$\delta t$.

**A repeated joint sample.** A joint sample that repeats the previous one exactly in every joint, written
$\mathrm{stale}_k$ (425 on B1), is not a new measurement: using it would count one measurement twice. Bloesch's filter
drops it for every foot flagged in contact at it and keeps it for every other foot, which is in swing over both
intervals next to it (Section 3.2) and is a state of its own (Section 4.8). The measurement $\mathbf y_{i,k}$ enters the
update when

$$
\mathrm{use}_{i,k} = \neg\big(\mathrm{stale}_k \wedge i \in \mathcal C_k\big).
$$

The rule reads the flags of $t_k$ alone, so an online filter updates as each sample arrives. Hartley's filter skips the
correction of a foot at a repeated sample and defers a touchdown flagged at one to the next fresh sample
(Section 3.4). Both rules depart from the papers, which take a fresh measurement at every sample.

<a id="sec-3"></a>

## 3. Process model and contacts

### 3.1 Continuous-time model

Solving the IMU model for the motion gives the stochastic differential equations of the state. The base is driven by
the corrected IMU readings, each foot by a slip noise, and each bias by its random walk:

$$
\begin{aligned}
\dot{\mathbf p}_b &= \mathbf v_b, &
\dot{\mathbf v}_b &= {}^{\mathcal W}\mathbf R_{\mathcal B}\big({}^{\mathcal B}\tilde{\mathbf a} - \mathbf b_a - \mathbf n_a\big) + \mathbf g, &
{}^{\mathcal W}\dot{\mathbf R}_{\mathcal B} &= {}^{\mathcal W}\mathbf R_{\mathcal B}\,\big[{}^{\mathcal B}\tilde{\boldsymbol\omega} - \mathbf b_\omega - \mathbf n_\omega\big]_\times, \\
\dot{\mathbf p}_{c_i} &= {}^{\mathcal W}\mathbf R_{\mathcal B}\,\mathbf n_{c_i}, &
\dot{\mathbf b}_a &= \mathbf n_{b_a}, &
\dot{\mathbf b}_\omega &= \mathbf n_{b_\omega} ,
\end{aligned}
$$

where $\mathbf n_{c_i}$ is the slip velocity of foot $i$, white with a density $\boldsymbol\Sigma_{c_i}$ in body
coordinates. Defining the slip in $\mathcal B$ lets one body axis slip more than another, which a world-frame density
could not express as the robot turns. The two models apply the foot equation to different feet:

- **Bloesch's model** applies it to every foot at every time, with a diagonal density that switches between stance
  and swing from one interval to the next (Section 3.3);
- **Hartley's model** applies it to the feet in its state only, with the isotropic density
  $s_{i,k}\sigma_c^2\mathbb I_3$ over the interval $[t_k, t_{k+1})$ (Section 3.2), which the foot blocks of its process
  noise require (Section 5.6). The papers write the slip in the frame of the contact and with the opposite sign; for an
  isotropic density neither matters.

Neither model has a zero-velocity constraint, a ground plane or a contact force: the front end's force reaches them
only through the flags and the scale $s_{i,k}$ of Section 3.2.

### 3.2 Contact flags and stance intervals

One contact front end gives every estimator of the repository its contacts ([Contact](contact.md)). From the joints'
angles, velocities and torques and the IMU, sample by sample and causally, a momentum observer on the joint torques
estimates each contact's normal force, and a hysteresis on that force gives each foot a flag $C_{i,k}$ at each sample;
$\mathcal C_k$ is the set of the feet flagged in contact at $t_k$. Contact starts once the force has stayed at or above
an entry threshold for two samples and ends at the first sample below a lower exit threshold. The flag therefore
starts late at touchdown and ends early at lift-off: missing a planted foot only loses information, while keeping a
lifting foot in stance would pull the base along. The thresholds are shares of the load each contact carries over the
still window that starts the run (Section 6.1), so that they follow the weight the robot stands with; the shares are
B1's 100 and 50 N over the 167.9 N each of its feet carries standing, and serve every robot. No estimate and no truth
enters the front end: its flags are data, the same for every estimator.

A flag belongs to a sample, a slip density to an interval. A foot touched the ground during all of
$[t_k, t_{k+1}]$ only if it did at both ends, so both models read an interval with the **AND rule**: foot $i$ is in
stance over $[t_k, t_{k+1}]$ when $i \in \mathcal C_k \cap \mathcal C_{k+1}$. The flag at the start of the interval
alone would tie the foot to its old foothold during the step in which it lifts off, and the flag at the end alone would
do the same during the step in which it lands; either pushes about one sample of foot motion into the base estimate at
every step of the gait.

**The probability of contact.** The front end also gives each foot a probability of contact $p_{i,k}$, a logistic
function of its normal force, and scales the stance slip density of each interval by

$$
s_{i,k} = \frac{1}{\min(p_{i,k}, p_{i,k+1}) + \epsilon}, \qquad \epsilon = 10^{-3} .
$$

The inverse of the scaled density is, within a relative $\epsilon$, the expected precision of a slip that has the
stance density with probability $p$ and a density $1/\epsilon$ times larger otherwise ([Contact](contact.md)), and the
minimum over the two ends is the AND rule's counterpart for probabilities. A foot loaded firmly at both ends has
$p \approx 1$ and keeps the stance density; a lightly loaded one may slip more. With $s_{i,k} = 1$ both models are the
published ones.

### 3.3 Stance and swing in Bloesch's model

In Bloesch's model contact enters only through the slip density. A foot in stance gets the small density
$s_{i,k}\boldsymbol\Sigma_c^{\mathrm{st}}$: it stays where it is, up to slip. A foot in swing gets
$\boldsymbol\Sigma_c^{\mathrm{sw}}$, which the paper sets to infinity or to a very large value: its old foothold then
carries no information, and when the foot lands again the kinematics relocate it. Over each interval,

$$
\boldsymbol\Sigma_{c_i,k} =
\begin{cases}
s_{i,k}\,\boldsymbol\Sigma_c^{\mathrm{st}}, & i \in \mathcal C_k \cap \mathcal C_{k+1}, \\
\boldsymbol\Sigma_c^{\mathrm{sw}}, & \text{otherwise.}
\end{cases}
$$

Here the swing density is finite, many orders of magnitude above the stance density, and a swing foot is measured at
every sample. Section 4.8 shows what a swing foot then does to the filter and how large the density must be. A swing
interval takes the swing density whatever $s_{i,k}$ says there: the scaled stance density is at most $1/\epsilon$ times
the stance density, which need not meet the bound of Section 4.8, and a swinging foot held too tightly would drag the
base.

### 3.4 Which feet are in Hartley's state

Hartley's state holds a foot only while it is in contact, so the flags decide which columns the state has. With a
fresh joint sample at every step the rule is the papers': a foot in contact at $t_{k-1}$ and at $t_k$ is corrected with
$\mathbf y_{i,k}$, a foot in contact at $t_{k-1}$ only is removed, and a foot in contact at $t_k$ only is added, placed
by $\mathbf y_{i,k}$. A repeated joint sample is not a new measurement (Section 2.2), so the rule is read with
$\mathcal C'_k$, the feet in the state after the step at $t_k$, in place of $\mathcal C_k$, where the papers take a
fresh measurement at every sample. Reading each set as a flag per foot, with no foot in the state before the first
step,

$$
\mathcal C'_k = \mathcal C_k \wedge \big(\mathcal C'_{k-1} \vee \mathrm{fresh}_k\big),
$$

and at $t_k$ each foot falls in one of six cases:

| in the state, $\mathcal C'_{k-1}$ | in contact, $\mathcal C_k$ | $\mathrm{fresh}_k$ | action at $t_k$ |
| --- | --- | --- | --- |
| yes | yes | yes | correct the state with $\mathbf y_{i,k}$ |
| yes | yes | no | keep the foot, with no correction |
| yes | no | either | remove the foot; $\mathbf y_{i,k}$ is not used |
| no | yes | yes | add the foot, placed by $\mathbf y_{i,k}$ |
| no | yes | no | defer the addition to the next fresh sample, if the foot is still in contact then |
| no | no | either | nothing |

Within one step the correction comes first, then the removals, then the additions (Section 8.2). The interval
$[t_k, t_{k+1}]$ is propagated with the feet in $\mathcal C'_k$, each slipping with the density
$s_{i,k}\sigma_c^2\mathbb I_3$, so a foot ties the base to a fixed foothold over it only if it is in $\mathcal C'_k$
and in $\mathcal C_{k+1}$. With fresh samples this is the AND rule of Bloesch's model; the two differ only from a
touchdown at a repeated joint sample to the next fresh one.

To first order, adding and removing feet is Bloesch's model with an infinite swing density. A removed foot was
propagated with the stance noise, but no other state depends on it, so removing it leaves exactly what a filter without
it would have; an added foot is placed by its own measurement and carries no information on the other states yet
(Section 5.10). The difference is of second order and comes from where the touchdown measurement is linearized.

> **Where contact enters.**
>
> In both filters contact enters only through the front end's flags and probabilities: in Bloesch's model through the
> slip density of each interval, in Hartley's through which feet the state holds and the density each of them slips
> with. Neither model holds a contact force: the front end's normal force sets the flags and the probabilities, and
> reaches the filters through nothing else.

<a id="sec-4"></a>

## 4. Bloesch's EKF

### 4.1 State and error state

The state collects the base, every foot of the robot and the two biases:

$$
\mathbf x_k = \big(\mathbf p_b,\ \mathbf v_b,\ {}^{\mathcal W}\mathbf R_{\mathcal B},\ \mathbf p_{c_1}, \dots, \mathbf p_{c_{n_c}},\ \mathbf b_a,\ \mathbf b_\omega\big)\big|_{t_k}.
$$

Footholds are world positions, not body-relative ones. This is the key design choice: a foot in stance then has the
simplest possible dynamics (it does not move), and the joint encoders become a relative measurement between two state
variables. Every foot stays in the state through its swing. The attitude has three degrees of freedom but nine
numbers, so the filter keeps its uncertainty in a 3-vector. The **error state** is

$$
\delta\mathbf x = \big(\delta\mathbf p_b,\ \delta\mathbf v_b,\ \delta\boldsymbol\theta,\ \delta\mathbf p_{c_1}, \dots, \delta\mathbf p_{c_{n_c}},\ \delta\mathbf b_a,\ \delta\mathbf b_\omega\big) \in \mathbb R^{15+3n_c},
$$

27 coordinates for a quadruped, and every covariance of this section is a $(15+3n_c) \times (15+3n_c)$ matrix in this
block order. The vector parts of the error are plain differences, truth minus estimate,
$\mathbf p_b = \hat{\mathbf p}_b + \delta\mathbf p_b$. The attitude error is a rotation applied on the **right**, so
$\delta\boldsymbol\theta$ is expressed in the body frame:
${}^{\mathcal W}\mathbf R_{\mathcal B} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\operatorname{Exp}(\delta\boldsymbol\theta)$.
We write $\mathbf x = \hat{\mathbf x} \boxplus \delta\mathbf x$ for "add the vector parts, right-multiply the attitude
by $\operatorname{Exp}(\delta\boldsymbol\theta)$", and $\delta\mathbf x = \mathbf x \boxminus \hat{\mathbf x}$ for its
inverse, whose attitude part is
$\operatorname{Log}\big(({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top\,{}^{\mathcal W}\mathbf R_{\mathcal B}\big)$.
Every Jacobian of this section is written in these coordinates; a left (world-frame) attitude error would change all of
them.

> **Note: this is also the paper's error.**
>
> The paper stores the attitude as a unit quaternion of ${}^{\mathcal B}\mathbf R_{\mathcal W}$ in the JPL convention
> (scalar last, products compose like the rotation matrices they represent), and defines its error by left-multiplying
> that quaternion. A left error on
> ${}^{\mathcal B}\mathbf R_{\mathcal W} = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top$ is exactly a right error on
> ${}^{\mathcal W}\mathbf R_{\mathcal B}$: the paper's $\delta\boldsymbol\phi$ is this page's
> $\delta\boldsymbol\theta$, with the same sign, and its covariance can be used as is.

### 4.2 Mean propagation

Between two samples the IMU reading is held (Section 2.1). The paper also neglects how the attitude changes within one
step when it integrates position and velocity: both, and the foot-slip noise, use the attitude at the start of the
step. With the bias-corrected readings
${}^{\mathcal B}\hat{\mathbf a}_k = {}^{\mathcal B}\tilde{\mathbf a}_k - \hat{\mathbf b}_{a,k}^+$ and
${}^{\mathcal B}\hat{\boldsymbol\omega}_k = {}^{\mathcal B}\tilde{\boldsymbol\omega}_k - \hat{\mathbf b}_{\omega,k}^+$,
the prior at $t_{k+1}$ is

$$
\begin{aligned}
\hat{\mathbf p}_{b,k+1}^- &= \hat{\mathbf p}_{b,k}^+ + \delta t\,\hat{\mathbf v}_{b,k}^+ + \tfrac12\delta t^2\big({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,{}^{\mathcal B}\hat{\mathbf a}_k + \mathbf g\big), \\
\hat{\mathbf v}_{b,k+1}^- &= \hat{\mathbf v}_{b,k}^+ + \delta t\,\big({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,{}^{\mathcal B}\hat{\mathbf a}_k + \mathbf g\big), \\
{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_{k+1}}^- &= {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,\operatorname{Exp}\big({}^{\mathcal B}\hat{\boldsymbol\omega}_k\,\delta t\big), \\
\hat{\mathbf p}_{c_i,k+1}^- &= \hat{\mathbf p}_{c_i,k}^+, \qquad \hat{\mathbf b}_{a,k+1}^- = \hat{\mathbf b}_{a,k}^+, \qquad \hat{\mathbf b}_{\omega,k+1}^- = \hat{\mathbf b}_{\omega,k}^+ .
\end{aligned}
$$

The rotation $\operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_k\,\delta t)$ is the estimated
${}^{\mathcal B_k}\mathbf R_{\mathcal B_{k+1}}$, the rotation of the body during one step; it multiplies on the right
because the gyroscope measures in the body frame. We call this map $\mathbf f$, so that
$\hat{\mathbf x}_{k+1}^- = \mathbf f(\hat{\mathbf x}_k^+)$ for the given readings. It is part of the model, not just a
numerical scheme: $\mathbf F_k$ and $\mathbf Q_k$ below are exact for it (the attitude rows of $\mathbf Q_k$ to first
order in the noise). Letting the attitude turn within the step, as Hartley's propagation does (Section 5.3), moves the
velocity by about
$\tfrac12\delta t^2\,{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}[{}^{\mathcal B}\hat{\boldsymbol\omega}_k]_\times{}^{\mathcal B}\hat{\mathbf a}_k$
per step and defines a different model, for which $\mathbf F_k$ and $\mathbf Q_k$ would have to be derived again.

### 4.3 Error dynamics

To propagate the covariance we need how a small error evolves. Substituting
$\mathbf x = \hat{\mathbf x} \boxplus \delta\mathbf x$ into the continuous model of Section 3.1 and keeping first-order
terms gives

$$
\begin{aligned}
\delta\dot{\mathbf p}_b &= \delta\mathbf v_b, \\
\delta\dot{\mathbf v}_b &= -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,[{}^{\mathcal B}\hat{\mathbf a}]_\times\,\delta\boldsymbol\theta - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\mathbf b_a - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\mathbf n_a, \\
\delta\dot{\boldsymbol\theta} &= -[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times\,\delta\boldsymbol\theta - \delta\mathbf b_\omega - \mathbf n_\omega, \\
\delta\dot{\mathbf p}_{c_i} &= {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\mathbf n_{c_i}, \qquad \delta\dot{\mathbf b}_a = \mathbf n_{b_a}, \qquad \delta\dot{\mathbf b}_\omega = \mathbf n_{b_\omega},
\end{aligned}
$$

which with the stacked noise
$\mathbf n = (\mathbf n_a, \mathbf n_\omega, \mathbf n_{c_1}, \dots, \mathbf n_{c_{n_c}}, \mathbf n_{b_a}, \mathbf n_{b_\omega})$
reads $\delta\dot{\mathbf x} = \mathbf A\,\delta\mathbf x + \mathbf G\,\mathbf n$, with $\mathbf A$ and $\mathbf G$
the coefficients above and the noise density

$$
\mathbf Q_c = \operatorname{blockDiag}\big(\boldsymbol\Sigma_a,\ \sigma_\omega^2\mathbb I_3,\ \boldsymbol\Sigma_{c_1}, \dots, \boldsymbol\Sigma_{c_{n_c}},\ \sigma_{b_a}^2\mathbb I_3,\ \sigma_{b_\omega}^2\mathbb I_3\big).
$$

<details>
<summary>Derivation of the velocity and attitude rows</summary>

**Velocity.** With the first-order attitude
${}^{\mathcal W}\mathbf R_{\mathcal B} \approx {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}(\mathbb I + [\delta\boldsymbol\theta]_\times)$
and $\mathbf b_a = \hat{\mathbf b}_a + \delta\mathbf b_a$,

$$
\dot{\mathbf v}_b \approx {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,{}^{\mathcal B}\hat{\mathbf a} + \mathbf g + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}[\delta\boldsymbol\theta]_\times{}^{\mathcal B}\hat{\mathbf a} - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\mathbf b_a - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\mathbf n_a ,
$$

and $[\delta\boldsymbol\theta]_\times\hat{\mathbf a} = -[\hat{\mathbf a}]_\times\delta\boldsymbol\theta$. Subtracting
the nominal $\dot{\hat{\mathbf v}}_b$ leaves the second row.

**Attitude.** Let
$\mathbf E = \operatorname{Exp}(\delta\boldsymbol\theta) = ({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top{}^{\mathcal W}\mathbf R_{\mathcal B}$,
${}^{\mathcal B}\boldsymbol\omega = {}^{\mathcal B}\tilde{\boldsymbol\omega} - \mathbf b_\omega - \mathbf n_\omega$ the
true rate and ${}^{\mathcal B}\hat{\boldsymbol\omega}$ the nominal one. Differentiating,
$\dot{\mathbf E} = \mathbf E[{}^{\mathcal B}\boldsymbol\omega]_\times - [{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times\mathbf E$.
With $\mathbf E \approx \mathbb I + [\delta\boldsymbol\theta]_\times$ and
$[\mathbf a]_\times[\mathbf b]_\times - [\mathbf b]_\times[\mathbf a]_\times = [\mathbf a \times \mathbf b]_\times$, the
first-order part is

$$
[\delta\dot{\boldsymbol\theta}]_\times = [{}^{\mathcal B}\boldsymbol\omega - {}^{\mathcal B}\hat{\boldsymbol\omega}]_\times + [\delta\boldsymbol\theta \times {}^{\mathcal B}\hat{\boldsymbol\omega}]_\times ,
$$

which is the third row, since the true rate minus the nominal one is $-\delta\mathbf b_\omega - \mathbf n_\omega$.

</details>

### 4.4 The discrete transition $\mathbf F_k$

The covariance is propagated with the Jacobian of the discrete mean propagation $\mathbf f$. This section writes it at
the posterior $\hat{\mathbf x}_k^+$ with the measured readings, where a standard EKF takes it; the filter evaluates the
same matrix at other points and with other inputs (Section 4.9). With the blocks ordered as in $\delta\mathbf x$ and
$\mathbf p_c$ stacking the feet,

$$
\mathbf F_k =
\begin{bmatrix}
\mathbb I_3 & \delta t\,\mathbb I_3 & -\tfrac12\delta t^2\,{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}[{}^{\mathcal B}\hat{\mathbf a}_k]_\times & \mathbf 0 & -\tfrac12\delta t^2\,{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k} & \mathbf 0 \\
\mathbf 0 & \mathbb I_3 & -\delta t\,{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}[{}^{\mathcal B}\hat{\mathbf a}_k]_\times & \mathbf 0 & -\delta t\,{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k} & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \boldsymbol\Gamma_0^\top & \mathbf 0 & \mathbf 0 & -\boldsymbol\Gamma_1^\top \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_{3n_c} & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_3 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_3
\end{bmatrix},
$$

where ${}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}$ is the posterior attitude and $\boldsymbol\Gamma_n$ is evaluated
at $({}^{\mathcal B}\hat{\boldsymbol\omega}_k, \delta t)$, so
$\boldsymbol\Gamma_0^\top = \operatorname{Exp}(-{}^{\mathcal B}\hat{\boldsymbol\omega}_k\delta t)$ and
$\boldsymbol\Gamma_1^\top = \delta t\,\mathbf J_r({}^{\mathcal B}\hat{\boldsymbol\omega}_k\delta t)$. This is the
paper's Eq. (44), the exact Jacobian of $\mathbf f$; it is not $e^{\mathbf A\delta t}$, which would have
$-{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}[{}^{\mathcal B}\hat{\mathbf a}_k]_\times\boldsymbol\Gamma_1^\top$ in the
velocity row and non-zero velocity-to-gyro-bias blocks, because it lets the attitude error rotate during the step.

<details>
<summary>Derivation of the rows of the transition</summary>

**Attitude.** Perturb the start attitude and the gyroscope bias in the attitude propagation. With
$\boldsymbol\phi = {}^{\mathcal B}\hat{\boldsymbol\omega}\delta t$,

$$
\begin{aligned}
{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\operatorname{Exp}(\delta\boldsymbol\theta)\operatorname{Exp}(\boldsymbol\phi - \delta t\,\delta\mathbf b_\omega)
&\approx {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\operatorname{Exp}(\boldsymbol\phi)\,
\operatorname{Exp}\big(\operatorname{Exp}(-\boldsymbol\phi)\,\delta\boldsymbol\theta\big)
\operatorname{Exp}\big(-\delta t\,\mathbf J_r(\boldsymbol\phi)\,\delta\mathbf b_\omega\big),
\end{aligned}
$$

using
$\operatorname{Exp}(\delta\boldsymbol\theta)\operatorname{Exp}(\boldsymbol\phi) = \operatorname{Exp}(\boldsymbol\phi)\operatorname{Exp}(\operatorname{Exp}(-\boldsymbol\phi)\delta\boldsymbol\theta)$
and the right Jacobian. The new right error is therefore
$\delta\boldsymbol\theta_{k+1} = \boldsymbol\Gamma_0^\top\delta\boldsymbol\theta_k - \boldsymbol\Gamma_1^\top\delta\mathbf b_\omega$.

**Position and velocity.** To first order the term both lines share is

$$
{}^{\mathcal W}\mathbf R_{\mathcal B}\big({}^{\mathcal B}\tilde{\mathbf a} - \mathbf b_a\big)
\approx {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,{}^{\mathcal B}\hat{\mathbf a} - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}[{}^{\mathcal B}\hat{\mathbf a}]_\times\delta\boldsymbol\theta - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\mathbf b_a ,
$$

which the velocity line multiplies by $\delta t$ and the position line by $\tfrac12\delta t^2$; the position line adds
$\delta t\,\delta\mathbf v_b$. The feet and the biases are carried over unchanged.

</details>

### 4.5 The process noise $\mathbf Q_k$ and the covariance propagation

The noise that enters during one step is Gaussian. Its covariance is built in the body frame $\mathcal B_k$ at the
start of the step, where it does not depend on the attitude. The table lists the upper-triangular blocks of the
symmetric $\mathbf Q_{\mathcal B,k}$; every block not listed is zero.

| block | value |
| --- | --- |
| $\mathbf p_b\,\mathbf p_b$ | $\tfrac13\delta t^3\boldsymbol\Sigma_a + \tfrac1{20}\delta t^5\sigma_{b_a}^2\,\mathbb I_3$ |
| $\mathbf p_b\,\mathbf v_b$ | $\tfrac12\delta t^2\boldsymbol\Sigma_a + \tfrac18\delta t^4\sigma_{b_a}^2\,\mathbb I_3$ |
| $\mathbf v_b\,\mathbf v_b$ | $\delta t\,\boldsymbol\Sigma_a + \tfrac13\delta t^3\sigma_{b_a}^2\,\mathbb I_3$ |
| $\mathbf p_b\,\mathbf b_a$ | $-\tfrac16\delta t^3\sigma_{b_a}^2\,\mathbb I_3$ |
| $\mathbf v_b\,\mathbf b_a$ | $-\tfrac12\delta t^2\sigma_{b_a}^2\,\mathbb I_3$ |
| $\boldsymbol\theta\,\boldsymbol\theta$ | $\delta t\,\sigma_\omega^2\,\mathbb I_3 + \sigma_{b_\omega}^2\big(\boldsymbol\Gamma_3 + \boldsymbol\Gamma_3^\top\big)$ |
| $\boldsymbol\theta\,\mathbf b_\omega$ | $-\sigma_{b_\omega}^2\,\boldsymbol\Gamma_2^\top$ |
| $\mathbf p_{c_i}\mathbf p_{c_i}$ | $\delta t\,\boldsymbol\Sigma_{c_i,k}$ |
| $\mathbf b_a\,\mathbf b_a$ | $\delta t\,\sigma_{b_a}^2\,\mathbb I_3$ |
| $\mathbf b_\omega\,\mathbf b_\omega$ | $\delta t\,\sigma_{b_\omega}^2\,\mathbb I_3$ |

$\boldsymbol\Gamma_n$ is evaluated at $({}^{\mathcal B}\hat{\boldsymbol\omega}_k, \delta t)$, with the posterior
gyroscope bias, and $\boldsymbol\Sigma_{c_i,k}$ follows the stance-swing rule of Section 3.3. The filter rotates the
position, velocity and foot rows and columns into $\mathcal W$ with the posterior attitude
$\hat{\mathbf R} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+$, and propagates the covariance:

$$
\mathbf Q_k = \boldsymbol\Pi_k\,\mathbf Q_{\mathcal B,k}\,\boldsymbol\Pi_k^\top, \qquad
\boldsymbol\Pi_k = \operatorname{blockDiag}\big(\hat{\mathbf R},\ \hat{\mathbf R},\ \mathbb I_3,\ \hat{\mathbf R}, \dots, \hat{\mathbf R},\ \mathbb I_3,\ \mathbb I_3\big),
\qquad
\mathbf P_{k+1}^- = \mathbf F_k\,\mathbf P_k^+\,\mathbf F_k^\top + \mathbf Q_k .
$$

The prediction is not symmetrized. For an isotropic $\boldsymbol\Sigma_a = \sigma_a^2\mathbb I_3$ the rotation drops
out of the first three blocks, and $\mathbf Q_k$ is the matrix printed under the paper's Eq. (44). Each entry is the
variance that white noise accumulates through integrators over one step: accelerometer noise integrated once is
velocity noise, twice position noise, with a correlation coefficient of $\sqrt3/2$ between the two on every axis, which
independent weights would lose. Each block is a sum of fixed matrices, each times one density, so $\mathbf Q_k$ is
linear in the variances for fixed readings, bias and attitude.

<details>
<summary>Derivation of the blocks</summary>

**Position, velocity and accelerometer bias.** Over the step the position and velocity lines use the attitude at its
start, so in the coordinates of $\mathcal B_k$ the noise the step adds is, with $\tau$ measured from $t_k$,

$$
\begin{aligned}
\mathbf w_v &= -\int_0^{\delta t}\mathbf n_a(\tau)\,\mathrm d\tau - \int_0^{\delta t}(\delta t - \tau)\,\mathbf n_{b_a}(\tau)\,\mathrm d\tau, \\
\mathbf w_p &= -\int_0^{\delta t}(\delta t - \tau)\,\mathbf n_a(\tau)\,\mathrm d\tau - \tfrac12\int_0^{\delta t}(\delta t - \tau)^2\,\mathbf n_{b_a}(\tau)\,\mathrm d\tau, \\
\mathbf w_{b_a} &= \int_0^{\delta t}\mathbf n_{b_a}(\tau)\,\mathrm d\tau :
\end{aligned}
$$

the accelerometer noise integrated once and twice, and the bias's random walk, which the velocity integrates once
more; the initial bias error is not noise and enters through the bias columns of $\mathbf F_k$. A white noise has
$\mathrm E[\mathbf n(\tau)\mathbf n(\tau')^\top] = \boldsymbol\Sigma\,\delta(\tau - \tau')$, so each covariance is the
integral of the product of two weights. For example

$$
\mathrm{Cov}(\mathbf w_p, \mathbf w_v) = \int_0^{\delta t}(\delta t - \tau)\,\mathrm d\tau\ \boldsymbol\Sigma_a + \tfrac12\int_0^{\delta t}(\delta t - \tau)^3\,\mathrm d\tau\ \sigma_{b_a}^2\mathbb I_3
= \tfrac12\delta t^2\boldsymbol\Sigma_a + \tfrac18\delta t^4\sigma_{b_a}^2\mathbb I_3 ,
\qquad
\mathrm{Cov}(\mathbf w_p, \mathbf w_{b_a}) = -\tfrac16\delta t^3\sigma_{b_a}^2\mathbb I_3 .
$$

The diagonal $\boldsymbol\Sigma_a$ passes through every integral unchanged, because the attitude that maps the noise
into $\mathcal W$ is fixed over the step; that is why the closed form holds for it.

**Attitude and gyroscope bias.** Write $\boldsymbol\Gamma_n(u)$ for
$\boldsymbol\Gamma_n({}^{\mathcal B}\hat{\boldsymbol\omega}, u)$. The attitude error obeys
$\delta\dot{\boldsymbol\theta} = -[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times\delta\boldsymbol\theta - \delta\mathbf b_\omega - \mathbf n_\omega$,
with $\delta\mathbf b_\omega(\tau) = \delta\mathbf b_\omega(0) + \int_0^\tau\mathbf n_{b_\omega}$. Since
$e^{-[\hat{\boldsymbol\omega}]_\times u} = \boldsymbol\Gamma_0(u)^\top$ and its integral from 0 to $u$ is
$\boldsymbol\Gamma_1(u)^\top$, solving gives the noise part

$$
\mathbf w_\theta = -\int_0^{\delta t}\boldsymbol\Gamma_0(\delta t - \tau)^\top\,\mathbf n_\omega(\tau)\,\mathrm d\tau - \int_0^{\delta t}\boldsymbol\Gamma_1(\delta t - \tau)^\top\,\mathbf n_{b_\omega}(\tau)\,\mathrm d\tau .
$$

The first term gives $\delta t\,\sigma_\omega^2\mathbb I_3$, since $\boldsymbol\Gamma_0$ is a rotation and the density
is isotropic. The second gives $\sigma_{b_\omega}^2$ times the integral of
$\boldsymbol\Gamma_1(u)^\top\boldsymbol\Gamma_1(u)$ over $[0, \delta t]$. Because
$e^{-[\hat{\boldsymbol\omega}]_\times u}\,\boldsymbol\Gamma_1(u) = \boldsymbol\Gamma_1(u)^\top$, that product has the
derivative $\boldsymbol\Gamma_1(u)^\top + \boldsymbol\Gamma_1(u)$, so it equals
$\boldsymbol\Gamma_2(u)^\top + \boldsymbol\Gamma_2(u)$, whose integral is
$\boldsymbol\Gamma_3 + \boldsymbol\Gamma_3^\top$.
The cross block with $\mathbf w_{b_\omega} = \int_0^{\delta t}\mathbf n_{b_\omega}$ is $-\sigma_{b_\omega}^2$ times the
integral of $\boldsymbol\Gamma_1(u)^\top$, that is $-\sigma_{b_\omega}^2\boldsymbol\Gamma_2^\top$. Both steps use the
isotropy of the gyroscope densities, which $\boldsymbol\Gamma_0$ would otherwise turn inside the integrals. The attitude
noise does not reach position and velocity, which see the attitude error frozen at the start of the step, so their
cross blocks are zero.

**Feet.** $\dot{\mathbf p}_{c_i} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}\mathbf n_{c_i}$ adds
$\delta t\,\boldsymbol\Sigma_{c_i,k}$ in $\mathcal B_k$. Taken together, $\mathbf Q_{\mathcal B,k}$ is the exact noise
covariance of a linear time-invariant system, so a Van Loan exponential of that system reproduces it block by block.

</details>

> **Use this matrix as printed.**
>
> $\mathbf F_k$ and $\mathbf Q_k$ form an exact pair for the model that $\mathbf f$ defines: position and velocity see
> the attitude error frozen at the start of the step, the accelerometer and slip noises are mapped to $\mathcal W$ with
> the start-of-step attitude, and the attitude and the biases evolve continuously. The general formula
> $\int_0^{\delta t} e^{\mathbf A\tau}\mathbf G\,\mathbf Q_c\,\mathbf G^\top e^{\mathbf A^\top\tau}\,\mathrm d\tau$ with
> the full continuous error dynamics gives a different matrix, in which gyroscope noise leaks into position and
> velocity, for example a velocity-attitude block of about
> $-\tfrac12\delta t^2\sigma_\omega^2\hat{\mathbf R}[{}^{\mathcal B}\hat{\mathbf a}_k]_\times$.
> The difference is small, but it is not the paper's model. The closed forms hold for the diagonal
> $\boldsymbol\Sigma_a$; the two gyroscope densities must be isotropic.

### 4.6 Innovation and Jacobian

At $t_k$ the filter stacks the kinematic measurements of the feet with $\mathrm{use}_{i,k}$, in leg order: every foot,
swing feet included, except at a repeated joint sample, where only the feet not flagged in contact at it remain
(Section 2.2). A sample that uses no foot makes no update. The **innovation** is the part of the measurements that the
prior does not explain:

$$
\boldsymbol\nu_k = \mathbf y_k - \mathbf h(\hat{\mathbf x}_k^-), \qquad
\mathbf h_i(\mathbf x) = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top(\mathbf p_{c_i} - \mathbf p_b).
$$

To first order, an error in the state changes the predicted measurement by

$$
\delta\mathbf h_i \approx -({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top\delta\mathbf p_b + \big[{}^{\mathcal B}\hat{\mathbf r}_{b,c_i}\big]_\times\delta\boldsymbol\theta + ({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top\delta\mathbf p_{c_i},
\qquad {}^{\mathcal B}\hat{\mathbf r}_{b,c_i} = ({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top(\hat{\mathbf p}_{c_i} - \hat{\mathbf p}_b),
$$

so the rows of foot $i$ of the measurement Jacobian, evaluated at the prior $\hat{\mathbf x}_k^-$, are

$$
\mathbf H_{i,k} = \Big[\,-({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-)^\top \quad \mathbf 0 \quad \big[{}^{\mathcal B}\hat{\mathbf r}_{b,c_i}\big]_\times \quad \cdots \ ({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-)^\top \text{ in the block of } \mathbf p_{c_i} \cdots \quad \mathbf 0 \quad \mathbf 0\,\Big],
$$

and $\mathbf H_k$ stacks the rows of the feet used. Their noise covariance is $\mathbf R_{\mathbf y,k}$ of Section 2.2.
The filter keeps this point's attitude and base position and moves each foot in stance to a first estimate of its
foothold (Section 4.9).

<details>
<summary>Derivation of the measurement Jacobian</summary>

With the first-order attitude
$({}^{\mathcal W}\mathbf R_{\mathcal B})^\top \approx (\mathbb I - [\delta\boldsymbol\theta]_\times)({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top$,

$$
\begin{aligned}
\mathbf h_i &\approx (\mathbb I - [\delta\boldsymbol\theta]_\times)({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top(\hat{\mathbf p}_{c_i} + \delta\mathbf p_{c_i} - \hat{\mathbf p}_b - \delta\mathbf p_b) \\
&\approx {}^{\mathcal B}\hat{\mathbf r}_{b,c_i} + ({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top(\delta\mathbf p_{c_i} - \delta\mathbf p_b) - [\delta\boldsymbol\theta]_\times{}^{\mathcal B}\hat{\mathbf r}_{b,c_i},
\end{aligned}
$$

and $-[\delta\boldsymbol\theta]_\times\hat{\mathbf r} = [\hat{\mathbf r}]_\times\delta\boldsymbol\theta$ for
$\hat{\mathbf r} = {}^{\mathcal B}\hat{\mathbf r}_{b,c_i}$.

</details>

### 4.7 Gain, correction and covariance update

The Kalman gain weighs the innovation by how uncertain the prior is relative to the measurement, and the correction
is injected with the same right error, the vector parts added and the attitude right-multiplied:

$$
\mathbf S_k = \mathbf H_k\mathbf P_k^-\mathbf H_k^\top + \mathbf R_{\mathbf y,k}, \qquad
\mathbf K_k = \mathbf P_k^-\mathbf H_k^\top\mathbf S_k^{-1}, \qquad
\hat{\mathbf x}_k^+ = \hat{\mathbf x}_k^- \boxplus \mathbf K_k\boldsymbol\nu_k, \qquad
{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+ = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-\operatorname{Exp}(\delta\hat{\boldsymbol\theta}_k),
$$

with $\delta\hat{\mathbf x}_k = \mathbf K_k\boldsymbol\nu_k$ and $\delta\hat{\boldsymbol\theta}_k$ its attitude part.
$\mathbf S_k$ is checked by a Cholesky factorization and the gain is solved rather than formed with an inverse
(Section 9). The posterior covariance is computed in the Joseph form and symmetrized:

$$
\mathbf P_k^+ = (\mathbb I - \mathbf K_k\mathbf H_k)\,\mathbf P_k^-\,(\mathbb I - \mathbf K_k\mathbf H_k)^\top + \mathbf K_k\mathbf R_{\mathbf y,k}\mathbf K_k^\top,
\qquad \mathbf P_k^+ \leftarrow \tfrac12\big(\mathbf P_k^+ + (\mathbf P_k^+)^\top\big).
$$

For the optimal gain this equals the paper's $(\mathbb I - \mathbf K_k\mathbf H_k)\mathbf P_k^-$, because
$\mathbf K\mathbf S\mathbf K^\top = \mathbf K\mathbf H\mathbf P^-$; the Joseph form only keeps the result symmetric and
positive semidefinite in floating point. Like the paper, the filter then treats $\mathbf P_k^+$ as the covariance of the
error about the corrected estimate, without re-expressing it in the tangent space of the corrected attitude. Such a
covariance reset would multiply the attitude rows and columns by
$\mathbf J_r(\delta\hat{\boldsymbol\theta}_k) \approx \mathbb I - \tfrac12[\delta\hat{\boldsymbol\theta}_k]_\times$, a
relative change of order $\lVert\delta\hat{\boldsymbol\theta}_k\rVert$, and make a different filter.

### 4.8 Contact switching with a finite swing density

**What a swing foot does.** With an infinite swing density a foot's covariance becomes unbounded at the first swing
step, and its kinematic measurement only places the foot: the gain on every other state goes to zero. In information
terms, the foot appears in exactly one measurement, whose Jacobian with respect to the foot,
$({}^{\mathcal W}\mathbf R_{\mathcal B})^\top$, is invertible, so the measurement can always be satisfied by moving the
foot. A swing leg then neither helps nor hurts the base estimate; it only keeps the foot estimate near the real foot.
With the finite density used here this holds up to a small link, bounded below.

**Touchdown.** In the limit of an infinite swing density, the update at the touchdown sample $l$, where the foot's
prior is still uninformative after its last swing interval, has a closed form, which the ordinary update with a large
finite density approaches. Write the subscript $o$ for all other states
(base, attitude, other feet, biases) and $\mathbf H_{i,o}$ for foot $i$'s Jacobian with respect to them, and let foot
$i$'s noise be uncorrelated with the other feet's. Foot $i$'s measurement carries no information on the other states,
so their correction $\delta\hat{\mathbf x}_{o,l}$ and their covariance $\mathbf P_{oo}^+$ come from the other feet's
measurements in the same update; if no other foot is in stance over $[t_{l-1}, t_l]$, then
$\mathbf H_{i,o}\,\delta\hat{\mathbf x}_{o,l} = \mathbf 0$. Given those,

$$
\hat{\mathbf p}_{c_i}^+ = \hat{\mathbf p}_{b,l}^- + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_l}^-\big(\mathbf y_{i,l} - \mathbf H_{i,o}\,\delta\hat{\mathbf x}_{o,l}\big), \qquad
\mathbf P_{c_io}^+ = -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_l}^-\,\mathbf H_{i,o}\,\mathbf P_{oo}^+, \qquad
\mathbf P_{c_ic_i}^+ = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_l}^-\big(\mathbf H_{i,o}\mathbf P_{oo}^+\mathbf H_{i,o}^\top + \mathbf R_{i,l}\big)({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_l}^-)^\top .
$$

To first order the mean equals
$\hat{\mathbf p}_{b,l}^+ + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_l}^+\,\mathbf y_{i,l}$: the new foothold is where
the kinematics put it, seen from the corrected base, with exactly the correlation to the base that this placement
implies, as when Hartley's filter adds a foot (Section 5.10). A filter that reset the foot at touchdown instead of
measuring it in swing would have to keep this cross-covariance and must not apply $\mathbf y_{i,l}$ a second time.

**How large the swing density must be.** A finite density keeps a link between consecutive foot positions during the
swing. Because the swing foot is still measured at every sample, this link acts like a pseudo-measurement saying that
the foot did not move, step after step, while it actually swings. The bias this causes is negligible, whatever other
information the filter has, if along each body axis $a$ the matching diagonal entry of
$\boldsymbol\Sigma_c^{\mathrm{sw}}$ satisfies $\sigma_{\mathrm{sw},a}^2 \gg \int_{\text{swing}} v_{c,a}^2\,\mathrm dt$,
where $v_{c,a}$ is the foot's true velocity along that axis: to first order, the bias of any estimate is then at most

$$
\Big(\int_{\text{swing}} \mathbf v_c^\top(\boldsymbol\Sigma_c^{\mathrm{sw}})^{-1}\mathbf v_c\,\mathrm dt\Big)^{1/2}
$$

of its posterior standard deviations, and strong information from the IMU and the stance feet can make it smaller
still. The rule applies on every axis along which the foot moves, the vertical one included, since the foot lifts even
when it lands at the same height. For a step of length $L_a$ in time $T_{\mathrm{sw}}$ the integral is at least
$L_a^2/T_{\mathrm{sw}}$, and about $1.5\,L_a^2/T_{\mathrm{sw}}$ for a smooth velocity profile. A step of 0.3 m in
0.2 s gives about $0.7\ \mathrm{m^2/s}$; against a swing density of about $10^3\ \mathrm{m^2/s}$ on every axis, as on
B1, the bound is about 0.03 posterior standard deviations per swing.

### 4.9 The observability-constrained linearization

The filter keeps the model, the mean propagation, the innovation and the process noise of Sections 4.2 to 4.7, and
moves only the points where $\mathbf F_k$ and $\mathbf H_k$ are evaluated, written $\mathbf x_k^*$, away from those
of a standard EKF (Sections 7.2 and 7.3 explain why). Its points are first estimates: the prior of the step for the
base and the biases, and for a foot in stance the prior at the sample its stance began, kept fixed through the stance,

$$
\mathbf p_{b,k}^* = \hat{\mathbf p}_{b,k}^-, \quad \mathbf v_{b,k}^* = \hat{\mathbf v}_{b,k}^-, \quad
{}^{\mathcal W}\mathbf R_{\mathcal B_k}^* = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-, \qquad
\mathbf p_{c_i,k}^* =
\begin{cases}
\hat{\mathbf p}_{c_i,l_i}^-, & i \in \mathcal C_{k-1} \cap \mathcal C_k, \\
\hat{\mathbf p}_{c_i,k}^-, & \text{otherwise,}
\end{cases}
$$

where $l_i$ is the first sample of the foot's current stance, the start of its first interval with
$i \in \mathcal C_{l_i} \cap \mathcal C_{l_i+1}$, and the point is the prior of that sample, before that sample's
update. A foot not in stance over $[t_{k-1}, t_k]$ is linearized at its current prior. The paper keeps every foot at
the first estimate of its last foothold from one touchdown to the next, through the swing, and takes a touchdown to be
the first sample with the flag. Here the swing foot is measured at every sample, and the old foothold would linearize
that measurement with a lever arm off by the step length; and a touchdown is the first stance interval by the AND rule,
so a flag that lasts one sample freezes no point. From a touchdown whose flag lasts two samples or more to the last
sample with the flag, the two rules give the same point.

Consecutive priors do not satisfy the noiseless propagation with the measured readings, so the filter replaces the
readings in $\mathbf F_k$ by the **virtual inputs** that carry $\mathbf x_k^*$ exactly to $\mathbf x_{k+1}^*$, whose
base is the next prior $\hat{\mathbf x}_{k+1}^- = \mathbf f(\hat{\mathbf x}_k^+)$. Position and velocity imply
different accelerations, so there are two:

$$
\begin{aligned}
{}^{\mathcal B}\mathbf a_{k,1}^* &= ({}^{\mathcal W}\mathbf R_{\mathcal B_k}^*)^\top\Big(\frac{\mathbf p_{b,k+1}^* - \mathbf p_{b,k}^* - \delta t\,\mathbf v_{b,k}^*}{\tfrac12\delta t^2} - \mathbf g\Big), \\
{}^{\mathcal B}\mathbf a_{k,2}^* &= ({}^{\mathcal W}\mathbf R_{\mathcal B_k}^*)^\top\Big(\frac{\mathbf v_{b,k+1}^* - \mathbf v_{b,k}^*}{\delta t} - \mathbf g\Big), \\
{}^{\mathcal B}\boldsymbol\omega_k^* &= \frac{1}{\delta t}\operatorname{Log}\big(({}^{\mathcal W}\mathbf R_{\mathcal B_k}^*)^\top\,{}^{\mathcal W}\mathbf R_{\mathcal B_{k+1}}^*\big).
\end{aligned}
$$

The virtual inputs are already bias-corrected, and ${}^{\mathcal B}\boldsymbol\omega_k^*$ is a rate. $\mathbf F_k^*$ is
the $\mathbf F_k$ of Section 4.4 with ${}^{\mathcal W}\mathbf R_{\mathcal B_k}^*$ for the attitude,
${}^{\mathcal B}\mathbf a_{k,1}^*$ in the position row, ${}^{\mathcal B}\mathbf a_{k,2}^*$ in the velocity row and
$\boldsymbol\Gamma_n({}^{\mathcal B}\boldsymbol\omega_k^*, \delta t)$ in the attitude row; it does not depend on the
feet. $\mathbf H_k^*$ is $\mathbf H_k$ evaluated at $\mathbf x_k^*$, feet included. Only the Jacobians change: the mean
is still propagated from the posterior with the measured readings, the innovation is still taken at the real prior,
and $\mathbf Q_k$ is evaluated at the posterior, its attitude in $\boldsymbol\Pi_k$ and its gyroscope bias in
$\boldsymbol\Gamma_2$ and $\boldsymbol\Gamma_3$, exactly as Section 4.5 has it. Section 10.1 lists two misprints of
the paper's formulas.

<a id="sec-5"></a>

## 5. Hartley's invariant EKF

### 5.1 The group $SE_{2+m}(3)$

An element of $SE_{2+m}(3)$ is a rotation together with $2 + m$ vectors, written as a square matrix of size $5 + m$:

$$
\mathbf X =
\begin{bmatrix}
\mathbf R & \mathbf t_1 & \cdots & \mathbf t_{2+m} \\
\mathbf 0 & & \mathbb I_{2+m} &
\end{bmatrix} \equiv \big(\mathbf R,\ \mathbf t_1, \dots, \mathbf t_{2+m}\big).
$$

Its inverse is $\mathbf X^{-1} = (\mathbf R^\top,\ -\mathbf R^\top\mathbf t_1, \dots, -\mathbf R^\top\mathbf t_{2+m})$,
and a product rotates and shifts every column of the right factor by the left one,
$\mathbf X_1\mathbf X_2 = (\mathbf R_1\mathbf R_2,\ \mathbf R_1\mathbf t'_1 + \mathbf t_1, \dots)$ with
$\mathbf t'_1$ the first column of $\mathbf X_2$. Every column transforms like a point under the common rotation, and
the columns do not interact. A tangent vector
$\boldsymbol\xi = (\boldsymbol\phi, \boldsymbol\rho_1, \dots, \boldsymbol\rho_{2+m}) \in \mathbb R^{9+3m}$ is mapped
to the Lie algebra by the hat map, and the exponential has a closed form:

$$
\boldsymbol\xi^\wedge =
\begin{bmatrix}
[\boldsymbol\phi]_\times & \boldsymbol\rho_1 & \cdots & \boldsymbol\rho_{2+m} \\
\mathbf 0 & & \mathbf 0 &
\end{bmatrix},
\qquad
\operatorname{Exp}(\boldsymbol\xi) = \exp(\boldsymbol\xi^\wedge) = \big(\operatorname{Exp}(\boldsymbol\phi),\ \mathbf J_l(\boldsymbol\phi)\boldsymbol\rho_1,\ \dots,\ \mathbf J_l(\boldsymbol\phi)\boldsymbol\rho_{2+m}\big).
$$

Its inverse is $\operatorname{Log}(\mathbf X) = (\boldsymbol\phi,\ \mathbf J_l^{-1}(\boldsymbol\phi)\mathbf t_1, \dots)$
with $\boldsymbol\phi = \operatorname{Log}(\mathbf R)$. The **adjoint** moves a tangent vector across a group element,
$\mathbf X\boldsymbol\xi^\wedge\mathbf X^{-1} = (\operatorname{Ad}_{\mathbf X}\boldsymbol\xi)^\wedge$, so that
$\mathbf X\operatorname{Exp}(\boldsymbol\xi) = \operatorname{Exp}(\operatorname{Ad}_{\mathbf X}\boldsymbol\xi)\,\mathbf X$:

$$
\operatorname{Ad}_{\mathbf X} =
\begin{bmatrix}
\mathbf R & & & \\
[\mathbf t_1]_\times\mathbf R & \mathbf R & & \\
\vdots & & \ddots & \\
[\mathbf t_{2+m}]_\times\mathbf R & & & \mathbf R
\end{bmatrix}, \qquad \operatorname{Ad}_{\mathbf X}^{-1} = \operatorname{Ad}_{\mathbf X^{-1}} .
$$

The filter needs only $\operatorname{Exp}$, which applies a correction, and $\operatorname{Ad}$, which carries an error
between the body and the world. The windowed estimators also need the group's left and right Jacobians, defined as for
$SO(3)$, with $\mathbf J_r(\boldsymbol\xi) = \mathbf J_l(-\boldsymbol\xi)$. $\mathbf J_l(\boldsymbol\xi)$ is block lower
triangular, with $\mathbf J_l(\boldsymbol\phi)$ on the diagonal and, in the rows of column $j$, the block
$\mathbf C(\boldsymbol\phi, \boldsymbol\rho_j)$ of $SE(3)$ below it. With
$\boldsymbol\phi_\times = [\boldsymbol\phi]_\times$, $\boldsymbol\rho_\times = [\boldsymbol\rho]_\times$ and
$\theta = \lVert\boldsymbol\phi\rVert$,

$$
\begin{aligned}
\mathbf C(\boldsymbol\phi, \boldsymbol\rho) = {} & \tfrac12\boldsymbol\rho_\times + c_1\big(\boldsymbol\phi_\times\boldsymbol\rho_\times + \boldsymbol\rho_\times\boldsymbol\phi_\times + \boldsymbol\phi_\times\boldsymbol\rho_\times\boldsymbol\phi_\times\big) \\
& + c_2\big(\boldsymbol\phi_\times^2\boldsymbol\rho_\times + \boldsymbol\rho_\times\boldsymbol\phi_\times^2 - 3\boldsymbol\phi_\times\boldsymbol\rho_\times\boldsymbol\phi_\times\big) + c_3\big(\boldsymbol\phi_\times\boldsymbol\rho_\times\boldsymbol\phi_\times^2 + \boldsymbol\phi_\times^2\boldsymbol\rho_\times\boldsymbol\phi_\times\big), \\
c_1 = {} & \frac{\theta - \sin\theta}{\theta^3}, \qquad c_2 = \frac{\theta^2 + 2\cos\theta - 2}{2\theta^4}, \qquad c_3 = \frac{2\theta - 3\sin\theta + \theta\cos\theta}{2\theta^5}.
\end{aligned}
$$

The inverse is block lower triangular as well, with $\mathbf J_l^{-1}(\boldsymbol\phi)$ on the diagonal and
$-\mathbf J_l^{-1}(\boldsymbol\phi)\,\mathbf C(\boldsymbol\phi, \boldsymbol\rho_j)\,\mathbf J_l^{-1}(\boldsymbol\phi)$
below it.

### 5.2 State and invariant error

The filter's state is one group element and the bias vector:

$$
\mathbf X_k =
\begin{bmatrix}
{}^{\mathcal W}\mathbf R_{\mathcal B} & \mathbf v_b & \mathbf p_b & \mathbf p_{c_{i_1}} & \cdots & \mathbf p_{c_{i_m}} \\
\mathbf 0 & & & \mathbb I_{2+m} & &
\end{bmatrix}_{t_k} \in SE_{2+m}(3),
\qquad
\mathbf b_k = (\mathbf b_\omega, \mathbf b_a)\big|_{t_k} \in \mathbb R^6 ,
$$

where $i_1, \dots, i_m$ are the feet in the state, in the order in which they were added (feet added at the same step
in leg order). A foot in swing is not in the state at all (Section 3.4). Footholds are world positions, so a foot in
stance does not move and the joint encoders become a relative measurement between two columns of $\mathbf X$. The
error is not a difference. The **right-invariant error** multiplies the estimate by the inverse of the truth,

$$
\boldsymbol\eta = \hat{\mathbf X}\mathbf X^{-1} = \big(\boldsymbol\eta_R,\ \hat{\mathbf v}_b - \boldsymbol\eta_R\mathbf v_b,\ \hat{\mathbf p}_b - \boldsymbol\eta_R\mathbf p_b,\ \hat{\mathbf p}_{c_{i_1}} - \boldsymbol\eta_R\mathbf p_{c_{i_1}},\ \dots\big),
\qquad \boldsymbol\eta_R = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}({}^{\mathcal W}\mathbf R_{\mathcal B})^\top,
$$

and the filter keeps the uncertainty of its logarithm, together with an ordinary difference for the biases:

$$
\boldsymbol\eta = \operatorname{Exp}(\boldsymbol\xi), \qquad
\boldsymbol\xi = (\boldsymbol\xi_R,\ \boldsymbol\xi_v,\ \boldsymbol\xi_p,\ \boldsymbol\xi_{c_{i_1}}, \dots, \boldsymbol\xi_{c_{i_m}}) \in \mathbb R^{9+3m}, \qquad
\boldsymbol\zeta = \hat{\mathbf b} - \mathbf b = (\boldsymbol\zeta_\omega, \boldsymbol\zeta_a).
$$

Every covariance of this section is a $(15 + 3m) \times (15 + 3m)$ matrix in the block order
$(\boldsymbol\xi_R, \boldsymbol\xi_v, \boldsymbol\xi_p, \boldsymbol\xi_{c_{i_1}}, \dots, \boldsymbol\zeta_\omega, \boldsymbol\zeta_a)$,
the papers' order, gyroscope bias first; Section 5.7 holds it in other coordinates. Both $\boldsymbol\eta$ and
$\boldsymbol\zeta$ are "estimate relative to truth": the truth is
$\mathbf X = \operatorname{Exp}(-\boldsymbol\xi)\hat{\mathbf X}$ and $\mathbf b = \hat{\mathbf b} - \boldsymbol\zeta$,
the estimate moved on the left by $-(\boldsymbol\xi, \boldsymbol\zeta)$, a left increment of the kind the moving
horizon estimator works with. The error is expressed in the world frame: $\boldsymbol\xi_R$ is a rotation vector in
$\mathcal W$, and to first order
$\boldsymbol\xi_v \approx \hat{\mathbf v}_b - \mathbf v_b + [\mathbf v_b]_\times\boldsymbol\xi_R$, so the velocity,
position and foot errors carry the attitude error times the lever arm from the world origin.

This error is chosen because the IMU model is **group affine**: for its deterministic part $f$,
$f(\mathbf X_1\mathbf X_2) = f(\mathbf X_1)\mathbf X_2 + \mathbf X_1 f(\mathbf X_2) - \mathbf X_1 f(\mathbf I)\mathbf X_2$.
The invariant errors of such a system evolve independently of the trajectory, and the logarithm of the error obeys a
linear differential equation exactly (Barrau and Bonnabel). The kinematic measurement is a **right-invariant
observation** $\mathbf X^{-1}\mathbf s$ (Section 5.8), whose innovation depends on $\boldsymbol\eta$ alone. Both
properties hold without the biases; with them, some Jacobian blocks depend on the estimate again, and the filter is the
papers' imperfect InEKF.

> **Relation to Bloesch's error.**
>
> To first order, at the same estimate, the invariant error and the error $\delta\mathbf x$ of Section 4.1 (truth minus
> estimate, right attitude error) are related by
>
> $$
> \begin{aligned}
> \boldsymbol\xi_R &= -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\boldsymbol\theta, &
> \boldsymbol\xi_v &= -\delta\mathbf v_b - [\hat{\mathbf v}_b]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\boldsymbol\theta, &
> \boldsymbol\zeta_\omega &= -\delta\mathbf b_\omega, \\
> \boldsymbol\xi_p &= -\delta\mathbf p_b - [\hat{\mathbf p}_b]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\boldsymbol\theta, &
> \boldsymbol\xi_{c_i} &= -\delta\mathbf p_{c_i} - [\hat{\mathbf p}_{c_i}]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\boldsymbol\theta, &
> \boldsymbol\zeta_a &= -\delta\mathbf b_a .
> \end{aligned}
> $$
>
> Write the left increment as $-(\boldsymbol\xi, \boldsymbol\zeta) = \mathbf M\,\delta\mathbf x$; $\mathbf M$ also
> reorders the blocks and has zero columns for the feet not in Hartley's state. A covariance is carried across with
> $\mathbf M\mathbf P\mathbf M^\top$, never entry by entry: the lever arms put the attitude uncertainty into the
> velocity, position and foot blocks, and the attitude estimate rotates the attitude block. The map starts Hartley's
> filter from Bloesch's base prior (Section 6.3), and its inverse $\mathbf N = \mathbf M^{-1}$, on the coordinates in
> the state, carries Hartley's covariance into Bloesch's error, where the two filters' covariances are compared.

### 5.3 Mean propagation by the exact zero-order hold

Between two samples the IMU reading is held (Section 2.1) and the biases are held at their posterior estimate. With
${}^{\mathcal B}\hat{\boldsymbol\omega}_k = {}^{\mathcal B}\tilde{\boldsymbol\omega}_k - \hat{\mathbf b}_{\omega,k}^+$,
${}^{\mathcal B}\hat{\mathbf a}_k = {}^{\mathcal B}\tilde{\mathbf a}_k - \hat{\mathbf b}_{a,k}^+$ and
$\boldsymbol\Gamma_n = \boldsymbol\Gamma_n({}^{\mathcal B}\hat{\boldsymbol\omega}_k, \delta t)$, integrating the model
exactly gives the prior at $t_{k+1}$:

$$
\begin{aligned}
{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_{k+1}}^- &= {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,\boldsymbol\Gamma_0, \\
\hat{\mathbf v}_{b,k+1}^- &= \hat{\mathbf v}_{b,k}^+ + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,\boldsymbol\Gamma_1\,{}^{\mathcal B}\hat{\mathbf a}_k + \mathbf g\,\delta t, \\
\hat{\mathbf p}_{b,k+1}^- &= \hat{\mathbf p}_{b,k}^+ + \delta t\,\hat{\mathbf v}_{b,k}^+ + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,\boldsymbol\Gamma_2\,{}^{\mathcal B}\hat{\mathbf a}_k + \tfrac12\mathbf g\,\delta t^2, \\
\hat{\mathbf p}_{c_i,k+1}^- &= \hat{\mathbf p}_{c_i,k}^+, \qquad \hat{\mathbf b}_{k+1}^- = \hat{\mathbf b}_k^+ .
\end{aligned}
$$

At time $s$ into the step the attitude is ${}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\boldsymbol\Gamma_0$ evaluated
at $({}^{\mathcal B}\hat{\boldsymbol\omega}_k, s)$; applied to ${}^{\mathcal B}\hat{\mathbf a}_k$ and integrated over
the step it gives the velocity term with $\boldsymbol\Gamma_1$, and integrated twice the position term with
$\boldsymbol\Gamma_2$: the acceleration is constant in the body frame, which turns. We call this map $f_k$, so that
$(\hat{\mathbf X}_{k+1}^-, \hat{\mathbf b}_{k+1}^-) = f_k(\hat{\mathbf X}_k^+, \hat{\mathbf b}_k^+)$. It is the exact
solution of the continuous model with the noise set to zero and the reading held, so it is part of the model; every
matrix below is exact for it.

The map has a structure that the whole filter rests on. It factors into three group operations,

$$
f_k(\mathbf X) = \mathbf D_k\,\mathcal S_{\delta t}(\mathbf X)\,\boldsymbol\Upsilon_k, \qquad
\mathbf D_k = \big(\mathbb I,\ \mathbf g\,\delta t,\ \tfrac12\mathbf g\,\delta t^2,\ \mathbf 0, \dots\big), \qquad
\boldsymbol\Upsilon_k = \big(\boldsymbol\Gamma_0,\ \boldsymbol\Gamma_1{}^{\mathcal B}\hat{\mathbf a}_k,\ \boldsymbol\Gamma_2{}^{\mathcal B}\hat{\mathbf a}_k,\ \mathbf 0, \dots\big),
$$

where $\mathbf D_k$ carries gravity, $\boldsymbol\Upsilon_k$ the body-frame IMU increment, and
$\mathcal S_{\delta t}(\mathbf X) = ({}^{\mathcal W}\mathbf R_{\mathcal B},\ \mathbf v_b,\ \mathbf p_b + \delta t\,\mathbf v_b,\ \mathbf p_{c_i}, \dots)$
shifts the position by the velocity. $\mathcal S_{\delta t}$ preserves products, so a perturbation of the state on the
left passes through the step unchanged in form:

$$
f_k\big(\operatorname{Exp}(\boldsymbol\delta)\,\mathbf X\big) = \operatorname{Exp}(\boldsymbol\Phi_g\boldsymbol\delta)\,f_k(\mathbf X)
\quad \text{for every } \mathbf X,
\qquad
\boldsymbol\Phi_g =
\begin{bmatrix}
\mathbb I_3 & & & \\
[\mathbf g]_\times\delta t & \mathbb I_3 & & \\
\tfrac12[\mathbf g]_\times\delta t^2 & \delta t\,\mathbb I_3 & \mathbb I_3 & \\
 & & & \mathbb I_{3m}
\end{bmatrix}.
$$

$\boldsymbol\Phi_g$ depends neither on the state nor on the IMU reading. ($\mathbf D_k$ is the gravity factor of this
map, not the matrix $\mathbf D$ of Section 5.7.)

### 5.4 Error dynamics in body coordinates

Substituting $\hat{\mathbf X} = \operatorname{Exp}(\boldsymbol\xi)\mathbf X$ and
$\hat{\mathbf b} = \mathbf b + \boldsymbol\zeta$ into the continuous model and keeping first-order terms gives the
papers' linear error dynamics $\mathbf A_t$ in the world frame, with the noise entering through
$\operatorname{blockDiag}(\operatorname{Ad}_{\hat{\mathbf X}}, \mathbb I_6)$. Their group block is constant, the
generator $\mathbf A_g$ of $\boldsymbol\Phi_g$, with $[\mathbf g]_\times$ from attitude to velocity and $\mathbb I_3$
from velocity to position: this is the log-linear property. Their bias columns are
$-\operatorname{Ad}_{\hat{\mathbf X}}$ restricted to the rotation and velocity inputs, so they depend on the estimate
and change during a step as the estimate moves. The same error seen from the body,
$\boldsymbol\varepsilon = \operatorname{Ad}_{\hat{\mathbf X}}^{-1}\boldsymbol\xi$ (the logarithm of the left-invariant
error $\mathbf X^{-1}\hat{\mathbf X}$), has dynamics whose coefficients depend on the corrected readings only:

$$
\frac{\mathrm d}{\mathrm dt}\begin{bmatrix}\boldsymbol\varepsilon \\ \boldsymbol\zeta\end{bmatrix} = \mathbf A^{\mathrm L}\begin{bmatrix}\boldsymbol\varepsilon \\ \boldsymbol\zeta\end{bmatrix} + \mathbf n ,
\qquad
\mathbf A^{\mathrm L} =
\begin{bmatrix}
-[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times & \mathbf 0 & \mathbf 0 & \mathbf 0 & -\mathbb I_3 & \mathbf 0 \\
-[{}^{\mathcal B}\hat{\mathbf a}]_\times & -[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times & \mathbf 0 & \mathbf 0 & \mathbf 0 & -\mathbb I_3 \\
\mathbf 0 & \mathbb I_3 & -[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times & \mathbf 0 & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & -[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0
\end{bmatrix},
$$

with block columns
$(\boldsymbol\varepsilon_R, \boldsymbol\varepsilon_v, \boldsymbol\varepsilon_p, \boldsymbol\varepsilon_c, \boldsymbol\zeta_\omega, \boldsymbol\zeta_a)$,
the foot row repeated for every foot in the state, and the noise
$\mathbf n = (\mathbf n_\omega, \mathbf n_a, \mathbf 0, \mathbf n_{c_{i_1}}, \dots, \mathbf n_{c_{i_m}}, \mathbf n_{b_\omega}, \mathbf n_{b_a})$
of density

$$
\mathbf Q_c = \operatorname{blockDiag}\big(\sigma_\omega^2\mathbb I_3,\ \boldsymbol\Sigma_a,\ \mathbf 0_3,\ s_{i_1,k}\sigma_c^2\mathbb I_3, \dots, s_{i_m,k}\sigma_c^2\mathbb I_3,\ \sigma_{b_\omega}^2\mathbb I_3,\ \sigma_{b_a}^2\mathbb I_3\big),
$$

with the diagonal $\boldsymbol\Sigma_a$ of Section 2.1 and each foot's density scaled over the interval by the front
end (Section 3.2). The position has no noise of its own: it only integrates the velocity. The signs of the noise terms
do not matter for the covariance. No estimate enters
$\mathbf A^{\mathrm L}$ except through the biases in the corrected readings, and under the zero-order hold it is
constant over a step: in these coordinates one step is the exact discretization of a linear time-invariant system. The
two descriptions are linked at $t_k$ by
$(\boldsymbol\xi, \boldsymbol\zeta) = \mathbf T_k(\boldsymbol\varepsilon, \boldsymbol\zeta)$ with
$\mathbf T_k = \operatorname{blockDiag}(\operatorname{Ad}_{\hat{\mathbf X}_k}, \mathbb I_6)$.

<details>
<summary>Derivation of the body-frame error dynamics</summary>

Write $\mathbf E = \mathbf X^{-1}\hat{\mathbf X} = \operatorname{Exp}(\boldsymbol\varepsilon)$, whose rotation is
$\mathbf E_R = \mathbf R^\top\hat{\mathbf R} \approx \mathbb I + [\boldsymbol\varepsilon_R]_\times$ ($\mathbf R$ the
true attitude) and whose columns $\mathbf R^\top(\hat{\mathbf v}_b - \mathbf v_b)$,
$\mathbf R^\top(\hat{\mathbf p}_b - \mathbf p_b)$, $\mathbf R^\top(\hat{\mathbf p}_{c_i} - \mathbf p_{c_i})$ equal
$\boldsymbol\varepsilon_v$, $\boldsymbol\varepsilon_p$, $\boldsymbol\varepsilon_{c_i}$ to first order. The truth turns
at $\boldsymbol\omega = \tilde{\boldsymbol\omega} - \mathbf b_\omega - \mathbf n_\omega$ and the estimate at
$\hat{\boldsymbol\omega} = \tilde{\boldsymbol\omega} - \hat{\mathbf b}_\omega$, so
$\hat{\boldsymbol\omega} - \boldsymbol\omega = -\boldsymbol\zeta_\omega + \mathbf n_\omega$, and likewise
$\hat{\mathbf a} - \mathbf a = -\boldsymbol\zeta_a + \mathbf n_a$ for the specific forces.

**Attitude.** The rotation part obeys
$\dot{\mathbf E}_R = -[\boldsymbol\omega]_\times\mathbf E_R + \mathbf E_R[\hat{\boldsymbol\omega}]_\times$, whose
first-order part is
$[\dot{\boldsymbol\varepsilon}_R]_\times = [\hat{\boldsymbol\omega} - \boldsymbol\omega]_\times + [\boldsymbol\varepsilon_R \times \hat{\boldsymbol\omega}]_\times$,
that is
$\dot{\boldsymbol\varepsilon}_R = -[\hat{\boldsymbol\omega}]_\times\boldsymbol\varepsilon_R - \boldsymbol\zeta_\omega + \mathbf n_\omega$.

**Velocity.** Gravity cancels in $\dot{\hat{\mathbf v}}_b - \dot{\mathbf v}_b$, so the velocity column changes at
$-[\boldsymbol\omega]_\times\mathbf R^\top(\hat{\mathbf v}_b - \mathbf v_b) + \mathbf E_R\hat{\mathbf a} - \mathbf a$.
With $\mathbf E_R\hat{\mathbf a} \approx \hat{\mathbf a} - [\hat{\mathbf a}]_\times\boldsymbol\varepsilon_R$ the
first-order part is
$\dot{\boldsymbol\varepsilon}_v = -[\hat{\mathbf a}]_\times\boldsymbol\varepsilon_R - [\hat{\boldsymbol\omega}]_\times\boldsymbol\varepsilon_v - \boldsymbol\zeta_a + \mathbf n_a$.

**Position and feet.** In the same way
$\dot{\boldsymbol\varepsilon}_p = \boldsymbol\varepsilon_v - [\hat{\boldsymbol\omega}]_\times\boldsymbol\varepsilon_p$,
and a foot, which the estimate keeps still while the truth slips, gives
$\dot{\boldsymbol\varepsilon}_{c_i} = -[\hat{\boldsymbol\omega}]_\times\boldsymbol\varepsilon_{c_i} \pm \mathbf n_{c_i}$.
The bias errors are random walks.

</details>

### 5.5 The discrete transition $\boldsymbol\Phi_k$

The covariance is propagated with the exact Jacobian of $f_k$ in the error coordinates, taken at the posterior:
$\boldsymbol\Phi_k = \mathbf T_{k+1}\,\boldsymbol\Phi^{\mathrm L}_k\,\mathbf T_k^{-1}$ with
$\boldsymbol\Phi^{\mathrm L}_k = \exp(\mathbf A^{\mathrm L}\delta t)$, where $\mathbf T_k$ uses the posterior
$\hat{\mathbf X}_k^+$ and $\mathbf T_{k+1}$ the prior $\hat{\mathbf X}_{k+1}^-$. Written out, with
${}^{\mathcal W}\hat{\mathbf R}_{\mathcal B} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+$ and
$\boldsymbol\Gamma_n$ at $({}^{\mathcal B}\hat{\boldsymbol\omega}_k, \delta t)$,

$$
\boldsymbol\Phi_k =
\begin{bmatrix}
\mathbb I_3 & \mathbf 0 & \mathbf 0 & \mathbf 0 & -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_1 & \mathbf 0 \\
[\mathbf g]_\times\delta t & \mathbb I_3 & \mathbf 0 & \mathbf 0 & -[\hat{\mathbf v}_{b,k+1}^-]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_1 + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Psi_1 & -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_1 \\
\tfrac12[\mathbf g]_\times\delta t^2 & \delta t\,\mathbb I_3 & \mathbb I_3 & \mathbf 0 & -[\hat{\mathbf p}_{b,k+1}^-]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_1 + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Psi_2 & -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_2 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_3 & -[\hat{\mathbf p}_{c_i}]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_1 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_3 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_3
\end{bmatrix},
$$

where

- **all block columns except the two bias columns** are $\boldsymbol\Phi_g$: the error of the group part propagates
  independently of the state and of the readings;
- **$\hat{\mathbf v}_{b,k+1}^-$ and $\hat{\mathbf p}_{b,k+1}^-$** are the propagated mean, not the posterior: the bias
  columns are $\operatorname{Ad}_{\hat{\mathbf X}_{k+1}^-}$ times body-frame blocks;
- **$\boldsymbol\Psi_1$, $\boldsymbol\Psi_2$** carry a gyroscope-bias error into velocity and position: the error turns
  the body a little during the step, and with it the measured acceleration:

$$
\boldsymbol\Psi_1 = \int_0^{\delta t}\big[\boldsymbol\Gamma_0(\hat{\boldsymbol\omega}, s)\,\hat{\mathbf a}\big]_\times\boldsymbol\Gamma_1(\hat{\boldsymbol\omega}, s)\,\mathrm ds,
\qquad
\boldsymbol\Psi_2 = \int_0^{\delta t}\int_0^{s}\big[\boldsymbol\Gamma_0(\hat{\boldsymbol\omega}, r)\,\hat{\mathbf a}\big]_\times\boldsymbol\Gamma_1(\hat{\boldsymbol\omega}, r)\,\mathrm dr\,\mathrm ds .
$$

Expanding both factors in powers of $[\hat{\boldsymbol\omega}]_\times$ gives series that are exact and stable at every
rate, with leading terms $\tfrac12\delta t^2[\hat{\mathbf a}]_\times$ and $\tfrac16\delta t^3[\hat{\mathbf a}]_\times$:

$$
\boldsymbol\Psi_1 = \sum_{i,j \ge 0} \frac{\delta t^{\,i+j+2}}{(i+j+2)\,i!\,(j+1)!}\big[[\hat{\boldsymbol\omega}]_\times^i\hat{\mathbf a}\big]_\times[\hat{\boldsymbol\omega}]_\times^j,
\qquad
\boldsymbol\Psi_2 = \sum_{i,j \ge 0} \frac{\delta t^{\,i+j+3}}{(i+j+2)(i+j+3)\,i!\,(j+1)!}\big[[\hat{\boldsymbol\omega}]_\times^i\hat{\mathbf a}\big]_\times[\hat{\boldsymbol\omega}]_\times^j .
$$

The filter needs neither these series nor closed forms: it takes
$\boldsymbol\Phi^{\mathrm L}_k = \exp(\mathbf A^{\mathrm L}\delta t)$ from the same matrix exponential that gives the
process noise (Section 5.6), with $\boldsymbol\Gamma_0^\top$ on the feet, and maps it with $\mathbf T$. The written-out
form serves to read the blocks.

<details>
<summary>Why the group block is constant and the bias block is an adjoint</summary>

**Group block.** Let the truth be $\mathbf X = \operatorname{Exp}(-\boldsymbol\xi)\hat{\mathbf X}$ with the same
biases. By the factorization,
$f_k(\mathbf X) = \operatorname{Exp}(-\boldsymbol\Phi_g\boldsymbol\xi)\,f_k(\hat{\mathbf X})$ exactly, so the next
error is $\boldsymbol\Phi_g\boldsymbol\xi$ for any size of $\boldsymbol\xi$. Concretely,
$\mathcal S_{\delta t}$ is a group automorphism whose differential maps a tangent vector by
$\boldsymbol\rho_p \mapsto \boldsymbol\rho_p + \delta t\,\boldsymbol\rho_v$; $\mathbf D_k$ then moves the perturbation
across itself with $\operatorname{Ad}_{\mathbf D_k}$, whose blocks $[\mathbf g]_\times\delta t$ and
$\tfrac12[\mathbf g]_\times\delta t^2$ appear in the first column, and $\boldsymbol\Upsilon_k$ on the right does not
touch a perturbation on the left. Hence $\boldsymbol\Phi_g = \exp(\mathbf A_g\delta t)$.

**Bias block.** With $\mathbf b = \hat{\mathbf b} - \boldsymbol\zeta$, the increment changes on the right,
$\boldsymbol\Upsilon_k(\mathbf b) \approx \boldsymbol\Upsilon_k(\hat{\mathbf b})\operatorname{Exp}(-\mathbf B_k\boldsymbol\zeta)$,
where $\mathbf B_k$ is the bias block of $\boldsymbol\Phi^{\mathrm L}_k$ (its base rows, its bias columns). A
perturbation on the right of $f_k(\hat{\mathbf X})$ is the perturbation
$\operatorname{Ad}_{f_k(\hat{\mathbf X})}\mathbf B_k\boldsymbol\zeta$ on the left, hence the adjoint of the propagated
state. The blocks of $\mathbf B_k$ are, by rows, $(-\boldsymbol\Gamma_0^\top\boldsymbol\Gamma_1,\ \mathbf 0)$ for the
attitude, $(\boldsymbol\Gamma_0^\top\boldsymbol\Psi_1,\ -\boldsymbol\Gamma_0^\top\boldsymbol\Gamma_1)$ for the velocity,
$(\boldsymbol\Gamma_0^\top\boldsymbol\Psi_2,\ -\boldsymbol\Gamma_0^\top\boldsymbol\Gamma_2)$ for the position and zero
for the feet; $\boldsymbol\Gamma_0\boldsymbol\Gamma_0^\top = \mathbb I$ turns
$\operatorname{Ad}_{\hat{\mathbf X}_{k+1}^-}\mathbf B_k$ into the bias columns above.

</details>

### 5.6 The process noise $\mathbf Q_k$ by Van Loan's method

The noise that enters during one step has the covariance the IJRR paper defines in its appendix, the integral over the
step of $\boldsymbol\Phi(t_{k+1}, t)\,\mathbf T_t\mathbf Q_c\mathbf T_t^\top\boldsymbol\Phi(t_{k+1}, t)^\top$, where
$\boldsymbol\Phi(t, \tau)$ is the transition of the error dynamics and $\mathbf T_t$ is $\mathbf T$ at the estimate at
time $t$. In body coordinates the integrand has constant coefficients, and the integral becomes

$$
\mathbf Q_k = \mathbf T_{k+1}\,\mathbf Q^{\mathrm L}_k\,\mathbf T_{k+1}^\top, \qquad
\mathbf Q^{\mathrm L}_k = \int_0^{\delta t}\exp(\mathbf A^{\mathrm L}s)\,\mathbf Q_c\,\exp(\mathbf A^{\mathrm L}s)^\top\mathrm ds ,
$$

with $\mathbf T_{k+1}$ at the prior $\hat{\mathbf X}_{k+1}^-$. $\mathbf Q^{\mathrm L}_k$ depends on the corrected
readings, $\delta t$ and the densities, and on the state only through the biases in the corrected readings. It is
linear in the variances, because $\mathbf Q_c$ is and $\mathbf A^{\mathrm L}$ does not depend on them. One matrix
exponential gives both $\boldsymbol\Phi^{\mathrm L}_k$ and $\mathbf Q^{\mathrm L}_k$ (Van Loan's method):

$$
\exp\left(\begin{bmatrix} -\mathbf A^{\mathrm L} & \mathbf Q_c \\ \mathbf 0 & (\mathbf A^{\mathrm L})^\top \end{bmatrix}\delta t\right)
= \begin{bmatrix} \ast & \mathbf E_{12} \\ \mathbf 0 & \mathbf E_{22} \end{bmatrix},
\qquad
\boldsymbol\Phi^{\mathrm L}_k = \mathbf E_{22}^\top, \qquad \mathbf Q^{\mathrm L}_k = \mathbf E_{22}^\top\mathbf E_{12},
$$

with $\mathbf Q^{\mathrm L}_k$ symmetrized afterwards. The feet need no exponential: their rows of
$\mathbf A^{\mathrm L}$ couple to nothing else, so each foot contributes $\boldsymbol\Gamma_0^\top$ to
$\boldsymbol\Phi^{\mathrm L}_k$ and the block $s_{i,k}\sigma_c^2\,\delta t\,\mathbb I_3$ to $\mathbf Q^{\mathrm L}_k$,
uncorrelated with every other block. That block is exact only because the slip density is isotropic, which
$\boldsymbol\Gamma_0^\top$ rotates into itself, and a scalar scale keeps it so. The base and the biases form a system
of 15 coordinates, whose
$30 \times 30$ Van Loan matrix is exponentiated in scaled coordinates (Section 9); it integrates the diagonal
$\boldsymbol\Sigma_a$ exactly, like any density.

$\mathbf Q^{\mathrm L}_k$ is positive definite whenever $\delta t > 0$ and all densities are positive. The position has
no noise of its own but integrates the velocity noise, so the smallest eigenvalue is about the smallest of
$\tfrac1{12}\sigma_a^2\delta t^3$ (the weights $\delta t^3/3$, $\delta t^2/2$, $\delta t$ of the accelerometer noise in
position and velocity have determinant $\delta t^4/12$; $\sigma_a^2$ is the smallest entry of $\boldsymbol\Sigma_a$),
$\sigma_{b_\omega}^2\delta t$ and $\sigma_{b_a}^2\delta t$. The blocks of $\mathbf Q^{\mathrm L}_k$ span more than
fifteen orders of magnitude on the robots here, from the position against the gyroscope bias, which reaches the
position through three integrations, to the velocity (Section 9).

The papers' experiments and the authors' released code approximate the integral by
$\boldsymbol\Phi_k\mathbf T_k\mathbf Q_c\mathbf T_k^\top\boldsymbol\Phi_k^\top\delta t$, all the noise of the step
injected at its start, a matrix of rank $12 + 3m$ that is too large by a factor between 2 and 4 in every block a noise
reaches through an integration; the filter always takes the exact $\mathbf Q_k$, and the approximation survives only in
a test that runs the filter with it against the released code.

### 5.7 Relative coordinates and the working frame

The filter holds the uncertainty of $(\boldsymbol\xi, \boldsymbol\zeta)$ in other coordinates, through two exact
linear changes that move no estimate beyond rounding, where the papers hold it as it stands; the end of this section
says why.

**Relative coordinates.** The covariance $\mathbf P^{\mathrm r}$ the filter holds keeps each foot relative to the
base, $\boldsymbol\zeta_{c_i} = \boldsymbol\xi_{c_i} - \boldsymbol\xi_p$ (the subscript tells it from the bias error):

$$
\mathbf D\,(\boldsymbol\xi, \boldsymbol\zeta) =
(\boldsymbol\xi_R, \boldsymbol\xi_v, \boldsymbol\xi_p, \boldsymbol\zeta_{c_{i_1}}, \dots, \boldsymbol\zeta_{c_{i_m}}, \boldsymbol\zeta_\omega, \boldsymbol\zeta_a),
\qquad
\mathbf P^{\mathrm r} = \mathbf D\mathbf P\mathbf D^\top, \quad
\boldsymbol\Phi^{\mathrm r}_k = \mathbf D\boldsymbol\Phi_k\mathbf D^{-1}, \quad
\mathbf Q^{\mathrm r}_k = \mathbf D\mathbf Q_k\mathbf D^\top, \quad
\mathbf H^{\mathrm r} = \mathbf H\mathbf D^{-1}, \quad
\boldsymbol\delta_k = \mathbf D^{-1}\boldsymbol\delta^{\mathrm r}_k ,
$$

where $\mathbf D$ is the identity with $-\mathbb I_3$ in each foot's rows at the position's columns, and
$\mathbf D^{-1}$ has $+\mathbb I_3$ there. The prediction, the update and the contact switching apply the matrices of
this section through these maps. The covariance is propagated as

$$
\mathbf P^{\mathrm r-}_{k+1} = \boldsymbol\Phi^{\mathrm r}_k\,\mathbf P^{\mathrm r+}_k\,(\boldsymbol\Phi^{\mathrm r}_k)^\top + \mathbf Q^{\mathrm r}_k ,
$$

the same covariance as $\boldsymbol\Phi_k\mathbf P_k^+\boldsymbol\Phi_k^\top + \mathbf Q_k$ in other coordinates, with
the feet in $\mathcal C'_k$; the prediction is not symmetrized. A foot's rows of $\mathbf H^{\mathrm r}$ hold
$\mathbb I_3$ on its $\boldsymbol\zeta_{c_i}$ and nothing else, and a correction $\boldsymbol\delta^{\mathrm r}_k$
computed in these coordinates gets the position's increment added back to each foot's. $\boldsymbol\Phi_k$ keeps a
translation of the base and every foot ($\boldsymbol\Phi_k\mathbf U = \mathbf U$, Section 7.4), so the position's
column of $\boldsymbol\Phi^{\mathrm r}_k$ is exactly the identity's, and the filter writes it so: the rounding of that
column cannot then carry the position's variance, which grows without bound on a long walk, into the other blocks.

**Working frame.** The state is held in a frame translated from the world. When the base is farther than a radius,
30 m, from that frame's origin, which is checked when the prior is set and at the end of every step, the frame moves to
the base.
With $\mathbf t = -\hat{\mathbf p}_b$ and the translation
$\mathbf G_{\mathbf t} = (\mathbb I, \mathbf 0, \mathbf t, \mathbf t, \dots, \mathbf t)$, the estimate becomes
$\mathbf G_{\mathbf t}\hat{\mathbf X}$ and the covariance of $(\boldsymbol\xi, \boldsymbol\zeta)$ is mapped with
$\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf G_{\mathbf t}}, \mathbb I_6)$, exactly, since a translation of the
world changes no reading (Section 7.1). $\operatorname{Ad}_{\mathbf G_{\mathbf t}}$ adds
$[\mathbf t]_\times\boldsymbol\xi_R$ to $\boldsymbol\xi_p$ and to every $\boldsymbol\xi_{c_i}$; in the relative
coordinates only the block from the attitude to the position changes, by $[\mathbf t]_\times$, and the feet's rows do
not. The filter keeps the frame's origin in the world and undoes the translation whenever it reports the estimate in
the world.

Both changes answer the lever arm from the origin that the world-frame error carries. With a yaw standard deviation
of 0.06 rad and 100 m in position, the world-frame form loses the definiteness of $\mathbf S_k$ and of the covariance at
about 10 km, the relative form not up to $10^7$ m; without the working frame the estimates also lose precision with
the distance, by $10^{-10}$ to $10^{-9}$ m at 10 km.

### 5.8 Innovation and constant Jacobian

In matrix form the kinematic measurement reads $\mathbf Y_{i,k} = \mathbf X^{-1}\mathbf s_i + \mathbf V$, a
right-invariant observation. For a foot in the state,

$$
\mathbf Y_{i,k} = (\mathbf y_{i,k},\ 0,\ 1,\ 0, \dots, -1, \dots, 0), \qquad
\mathbf s_i = (\mathbf 0,\ 0,\ 1,\ 0, \dots, -1, \dots, 0), \qquad
\mathbf V = (\mathbf n_{y_i},\ 0, \dots, 0),
$$

with the $1$ in the entry of $\mathbf p_b$ and the $-1$ in the entry of $\mathbf p_{c_i}$: the last rows of
$\mathbf X^{-1}\mathbf s_i$ reproduce $\mathbf s_i$, and its first three rows are
$({}^{\mathcal W}\mathbf R_{\mathcal B})^\top(\mathbf p_{c_i} - \mathbf p_b)$. At $t_k$ the filter corrects with the
feet of the first row of the table of Section 3.4. For such a foot, the first three rows of
$\hat{\mathbf X}_k^-\mathbf Y_{i,k} - \mathbf s_i$ are the **innovation**, the measured foot position rotated into the
world frame minus the predicted one:

$$
\mathbf z_{i,k} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-\,\mathbf y_{i,k} - \big(\hat{\mathbf p}_{c_i,k}^- - \hat{\mathbf p}_{b,k}^-\big)
= \mathbf J_l(\boldsymbol\xi_R)\big(\boldsymbol\xi_p - \boldsymbol\xi_{c_i}\big) + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-\,\mathbf n_{y_i} .
$$

The second form is exact. It depends on the error alone, not on the estimate. To first order,
$\mathbf z_{i,k} \approx -\mathbf H_i\boldsymbol\xi + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\mathbf n_{y_i}$, with
the constant Jacobian

$$
\mathbf H_i = \big[\,\mathbf 0 \quad \mathbf 0 \quad -\mathbb I_3 \quad \cdots\ \mathbb I_3 \text{ (block of } \boldsymbol\xi_{c_i}) \cdots \quad \mathbf 0 \quad \mathbf 0\,\big].
$$

The filter stacks the corrected feet into $\mathbf z_k$ and $\mathbf H_k$. Their noise, rotated into the world frame at
the prior attitude, is

$$
\bar{\mathbf N}_k = (\mathbb I \otimes {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-)\,\mathbf R_{\mathbf y,k}\,
(\mathbb I \otimes {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-)^\top,
$$

with $\mathbf R_{\mathbf y,k}$ of Section 2.2 taken over the corrected feet, its cross blocks kept when two chains share
a joint. In the relative coordinates $\mathbf H^{\mathrm r}_k$ is $\mathbb I_3$ on each corrected
$\boldsymbol\zeta_{c_i}$ and zero elsewhere.

<details>
<summary>Derivation of the innovation</summary>

With $\mathbf Y_{i,k} = \mathbf X^{-1}\mathbf s_i + \mathbf V$, the estimate maps the measurement to
$\hat{\mathbf X}\mathbf Y_{i,k} = \boldsymbol\eta\,\mathbf s_i + \hat{\mathbf X}\mathbf V$. The vector $\mathbf s_i$
selects the difference of the position column and the foot column, so the first three rows of
$\boldsymbol\eta\mathbf s_i - \mathbf s_i$ are the translation part of $\boldsymbol\eta$ for $\mathbf p_b$ minus that
for $\mathbf p_{c_i}$. With $\boldsymbol\eta = \operatorname{Exp}(\boldsymbol\xi)$ these are
$\mathbf J_l(\boldsymbol\xi_R)\boldsymbol\xi_p - \mathbf J_l(\boldsymbol\xi_R)\boldsymbol\xi_{c_i}$. The first three
rows of $\hat{\mathbf X}\mathbf V$ are ${}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\mathbf n_{y_i}$. Since
$\mathbf J_l(\boldsymbol\xi_R)$ differs from the identity by a term of order $\lVert\boldsymbol\xi_R\rVert$, the
first-order Jacobian is constant.

</details>

### 5.9 Gain, left correction and covariance update

The gain is the usual one, and the correction multiplies the state on the **left** and adds to the biases:

$$
\mathbf S_k = \mathbf H_k\mathbf P_k^-\mathbf H_k^\top + \bar{\mathbf N}_k, \qquad
\mathbf K_k = \mathbf P_k^-\mathbf H_k^\top\mathbf S_k^{-1}, \qquad
(\boldsymbol\delta_\xi, \boldsymbol\delta_\zeta) = \mathbf K_k\,\mathbf z_k, \qquad
\hat{\mathbf X}_k^+ = \operatorname{Exp}(\boldsymbol\delta_\xi)\,\hat{\mathbf X}_k^-, \qquad
\hat{\mathbf b}_k^+ = \hat{\mathbf b}_k^- + \boldsymbol\delta_\zeta .
$$

The signs fit together: to first order the new error is $(\boldsymbol\xi, \boldsymbol\zeta) + \mathbf K\mathbf z$,
which is $(\mathbb I - \mathbf K\mathbf H)(\boldsymbol\xi, \boldsymbol\zeta) + \mathbf K\bar{\mathbf n}$ with
$\bar{\mathbf n}$ the stacked rotated noise: the usual linear update of an error. The full exponential of
$SE_{2+m}(3)$ moves every column, so a correction of the attitude also rotates the velocity, the position and the
footholds about the origin of the frame the state is held in. The posterior covariance is the Joseph form,

$$
\mathbf P_k^+ = (\mathbb I - \mathbf K_k\mathbf H_k)\,\mathbf P_k^-\,(\mathbb I - \mathbf K_k\mathbf H_k)^\top + \mathbf K_k\bar{\mathbf N}_k\mathbf K_k^\top ,
$$

symmetrized. Like the papers, the filter then treats it as the covariance of the error about $\hat{\mathbf X}_k^+$,
with no covariance reset by $\mathbf J_l(\boldsymbol\delta_\xi)$. In the relative coordinates the gain uses the same
$\mathbf S_k$, since
$\mathbf H^{\mathrm r}\mathbf P^{\mathrm r}(\mathbf H^{\mathrm r})^\top = \mathbf H\mathbf P\mathbf H^\top$,

$$
\mathbf K^{\mathrm r}_k = \mathbf P^{\mathrm r-}_k(\mathbf H^{\mathrm r}_k)^\top\mathbf S_k^{-1} = \mathbf D\mathbf K_k,
\qquad \boldsymbol\delta_k = \mathbf D^{-1}\mathbf K^{\mathrm r}_k\mathbf z_k ,
$$

and the Joseph form applied to $\mathbf P^{\mathrm r}$ with $\mathbf K^{\mathrm r}_k$ and $\mathbf H^{\mathrm r}_k$
gives $\mathbf D\mathbf P_k^+\mathbf D^\top$. As in Bloesch's filter, $\mathbf S_k$ is checked by a Cholesky
factorization and the gain is solved (Section 9).

### 5.10 Removing and adding a foot

**Removing a foot.** A foot that lifts off is marginalized: its column is deleted from $\hat{\mathbf X}$ and its three
rows and columns from the covariance. For a Gaussian this is the exact marginal, whatever the choice of error. In the
relative coordinates the rows and columns of its $\boldsymbol\zeta_{c_i}$ are deleted from $\mathbf P^{\mathrm r}$; no
other coordinate involves $\boldsymbol\xi_{c_i}$, so this is the same marginal.

**Adding a foot.** A foot that touches down at $t_k$ is added after the correction and the removals of that step. Its
mean is where the kinematics put it, seen from the corrected base with the posterior attitude, and its error follows
from the same relation:

$$
\hat{\mathbf p}_{c_i} = \hat{\mathbf p}_{b,k}^+ + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,\mathbf y_{i,k}, \qquad
\boldsymbol\eta_{c_i} = \boldsymbol\eta_p + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\mathbf n_{y_i}
\ \Rightarrow\ \boldsymbol\xi_{c_i} \approx \boldsymbol\xi_p + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\mathbf n_{y_i},
$$

where $\boldsymbol\eta_{c_i}$ and $\boldsymbol\eta_p$ are the translation parts of $\boldsymbol\eta$: substituting the
true foot $\mathbf p_{c_i} = \mathbf p_b + {}^{\mathcal W}\mathbf R_{\mathcal B}(\mathbf y_{i,k} - \mathbf n_{y_i})$
into $\hat{\mathbf p}_{c_i} - \boldsymbol\eta_R\mathbf p_{c_i}$ and using
$\boldsymbol\eta_R\,{}^{\mathcal W}\mathbf R_{\mathcal B} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}$ cancels the
measurement exactly. The covariance grows by one block:

$$
\mathbf P \leftarrow \mathbf F_{\mathrm a}\,\mathbf P\,\mathbf F_{\mathrm a}^\top + \mathbf G_{\mathrm a}\,\mathbf R_{i,k}\,\mathbf G_{\mathrm a}^\top,
\qquad
\mathbf F_{\mathrm a} =
\begin{bmatrix}
\mathbb I_{9+3m} & \mathbf 0 \\
[\,\mathbf 0 \ \ \mathbf 0 \ \ \mathbb I_3 \ \ \mathbf 0\,] & \mathbf 0 \\
\mathbf 0 & \mathbb I_6
\end{bmatrix},
\qquad
\mathbf G_{\mathrm a} = \begin{bmatrix} \mathbf 0 \\ {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+ \\ \mathbf 0 \end{bmatrix},
$$

where the new block is inserted after the feet in the state and before the biases, the middle row of
$\mathbf F_{\mathrm a}$ copies the position rows, and $\mathbf R_{i,k}$ is the foot's own block of the kinematic
noise, $\sigma_{\mathbf q}^2\mathbf J_{i,k}\mathbf J_{i,k}^\top + \boldsymbol\Sigma_{\mathrm{kin}}$, with the
kinematic-model term of Section 2.2 that the papers do not have. In the relative coordinates the new block is
$\boldsymbol\zeta_{c_i} \approx {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\mathbf n_{y_i}$: the middle row of
$\mathbf F_{\mathrm a}$ is zero there, and $\mathbf P^{\mathrm r}$ simply gains the uncorrelated block
${}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\mathbf R_{i,k}({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+)^\top$.
Feet added at the same step are appended one by one, in leg order.

The new foot is exactly as correlated with the rest as this placement implies. This is the update an infinite prior on
the foot would receive from its measurement: the measurement places the foot and carries no information on the other
states. None is lost, and nothing is counted twice, because the measurement is not also used for a correction. The
argument needs the foot's measurement noise to be uncorrelated with the measurements the step corrects or adds with
it. When two chains share a joint it is not: the addition would need a joint update, which is not implemented, and the
filter refuses such a step before its correction; a chain shared with a foot the step does not measure does not count.
A touchdown flagged at a repeated joint sample is added at the next fresh sample if the flag lasts (Section 3.4).

<a id="sec-6"></a>

## 6. Initialization

### 6.1 The still window and the initial mean

A run starts at the end of a still window, in which the robot stands with every foot down: online the robot's first
`startup.still_s` of readings, 2 s on every robot here, and over a recorded log the first 2 s of the log's own still
window $[s_0, s_1)$, that is $[s_0, \min(s_1, s_0 + 2\ \mathrm s))$. On B1, whose log stands still from 1 s to 16 s,
the window holds the samples 200 to 599 and the run starts at sample 600, 3 s into the log. The window's samples serve
the initialization only and are not used again, so that nothing they tell is counted twice; the first sample after the
window is $t_0$.
From the window's IMU samples, as read, come the accelerometer scale
$s_a = \lVert\mathbf g\rVert/\lVert\bar{\mathbf a}\rVert$ of Section 2.1, from the mean raw specific force
$\bar{\mathbf a}$; the roll and pitch, which put the mean specific force on the body's up direction,
$({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_0})^\top\mathbf e_z = \bar{\mathbf a}/\lVert\bar{\mathbf a}\rVert$, since
at rest the accelerometer reads $\lVert\mathbf g\rVert\,({}^{\mathcal W}\mathbf R_{\mathcal B})^\top\mathbf e_z$ plus
its bias; and the gyroscope bias $\hat{\mathbf b}_{\omega,0}$, the mean angular rate over the window. The contact front
end runs from the window's first sample, in swing, and measures over the window the load of which its thresholds are
shares (Section 3.2).

Online, a start is refused when the IMU moves over the window (the rms of its rate about the mean above 0.05 rad/s,
that of its specific force above 0.5 m/s², or a mean specific force below half of gravity's) or when a contact is out
of stance at the window's end: the prior would hold a wrong tilt or a wrong contact. The readings that follow then
fill the next window.

The yaw and the position, which no sensor observes (Section 7.1), only fix the world frame, and the filter measures
neither: it starts in the run's own frame, with $\hat{\mathbf p}_{b,0} = \mathbf 0$ and
${}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_0} = \mathbf R_z(\psi_0)\mathbf R_y(\vartheta_0)\mathbf R_x(\varphi_0)$ for
the roll $\varphi_0$ and pitch $\vartheta_0$ above and the yaw $\psi_0 = 0$. A run on a log with a recorded truth may
instead start from the truth's yaw and position at $t_0$, or be mapped to the truth's frame afterwards by them, a turn
about gravity and a translation, which change no reading. The velocity and the accelerometer bias start at zero.

The prior on the base and the biases is diagonal in Bloesch's error, with the blocks
$(\delta\mathbf p_b, \delta\mathbf v_b, \delta\boldsymbol\theta, \delta\mathbf b_a, \delta\mathbf b_\omega)$; call it
$\mathbf P_{\mathrm{base}}$ (on B1 and the G1 alike, standard deviations of 1 mm, 0.02 m/s, 5 mrad, 0.05 m/s² and
$3 \times 10^{-4}$ rad/s; the prior is an initial condition and is not calibrated). The tilt taken from
$\bar{\mathbf a}$ with $\hat{\mathbf b}_{a,0} = \mathbf 0$ is off by the horizontal accelerometer bias over
$\lVert\mathbf g\rVert$; the diagonal prior leaves out this correlation between the tilt and the accelerometer bias.

### 6.2 Bloesch's prior

The initial prior $(\hat{\mathbf x}_0^-, \mathbf P_0^-)$ must not already contain the first kinematic measurement if
the filter is then updated with it. Placing the feet at
$\hat{\mathbf p}_{b,0} + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_0}\,\mathbf y_{i,0}$ with the matching correlated
covariance and then also running the update with $\mathbf y_0$ would count $\mathbf y_0$ twice, as if its noise were
halved. The filter takes a prior without $\mathbf y_0$: the feet's means come from $\mathbf y_0$, but their covariance
is so large that the prior carries no weight on them, and the update at $t_0$ uses $\mathbf y_0$ once:

$$
\hat{\mathbf p}_{c_i,0} = \hat{\mathbf p}_{b,0} + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_0}\,\mathbf y_{i,0}, \qquad
\sigma_{c,0}^2 = \max\Big(\sigma_{\mathrm{foot}}^2,\ \kappa\,\max_i\lVert\mathbf y_{i,0}\rVert^2\,\max_j\sigma_{\theta_j}^2\Big),
$$

where $\sigma_{\theta_j}^2$ are the attitude variances of $\mathbf P_{\mathrm{base}}$. $\mathbf P_0^-$ holds
$\mathbf P_{\mathrm{base}}$ on the base and the biases and $\sigma_{c,0}^2\mathbb I$ on the feet, uncorrelated with
each other and with the rest. The floor is $\kappa$ times the largest variance an attitude error of the prior gives a
foot at the distance of the kinematics, so that the prior stays uninformative whatever the robot's size. On B1,
$\sigma_{\mathrm{foot}}^2 = 1\ \mathrm{m^2}$ and $\kappa = 100$, and the floor, about
$1.3 \times 10^{-3}\ \mathrm{m^2}$, does not bind. The update at $t_0$ then has a zero innovation, since the feet's
means reproduce $\mathbf y_0$; it sets the feet's covariance and their correlation with the base.

### 6.3 Hartley's prior

Hartley's prior covers the base and the biases only, a $15 \times 15$ covariance; a prior that held feet would use
$\mathbf y_0$ twice, and is refused. Its mean is the base and the biases of Section 6.1. Its covariance is
$\mathbf P_{\mathrm{base}}$ carried into the invariant error by the map $\mathbf M$ of Section 5.2, restricted to the
base and the biases and evaluated at the prior mean:
$\mathbf P_0 = \mathbf M_{15}\mathbf P_{\mathrm{base}}\mathbf M_{15}^\top$, where $\mathbf M_{15}$ sends the attitude
error to ${}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_0}\delta\boldsymbol\theta$, the velocity error to
$\delta\mathbf v_b$ (the lever arm $[\hat{\mathbf v}_{b,0}]_\times$ vanishes), the position error to
$\delta\mathbf p_b + [\hat{\mathbf p}_{b,0}]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_0}\delta\boldsymbol\theta$,
and the biases to the order $(\delta\mathbf b_\omega, \delta\mathbf b_a)$. Copying the diagonal would be wrong: the
position's lever arm puts the attitude uncertainty into the position block whenever the base starts away from the
origin.

The first sample ends no interval, so it has no prediction. With no foot in the state before it, it only adds: the
feet in $\mathcal C_0$ are added from $\mathbf y_{i,0}$ as in Section 5.10, without a correction, which uses
$\mathbf y_0$ once. At a repeated joint sample the additions wait for the next fresh one (Section 3.4).

<a id="sec-7"></a>

## 7. Observability and consistency

### 7.1 What cannot be observed

The sensors measure accelerations, rates and foot positions relative to the base. Shifting the whole world, or
rotating it about the gravity axis, changes none of them. Let ${}^{\mathcal W'}\mathbf R_{\mathcal W}$ be a rotation
about the gravity axis, so ${}^{\mathcal W'}\mathbf R_{\mathcal W}\,\mathbf g = \mathbf g$, and let $\mathbf t$ be any
translation. The map

$$
\mathbf p_b \mapsto {}^{\mathcal W'}\mathbf R_{\mathcal W}\,\mathbf p_b + \mathbf t, \quad
\mathbf v_b \mapsto {}^{\mathcal W'}\mathbf R_{\mathcal W}\,\mathbf v_b, \quad
{}^{\mathcal W}\mathbf R_{\mathcal B} \mapsto {}^{\mathcal W'}\mathbf R_{\mathcal W}\,{}^{\mathcal W}\mathbf R_{\mathcal B}, \quad
\mathbf p_{c_i} \mapsto {}^{\mathcal W'}\mathbf R_{\mathcal W}\,\mathbf p_{c_i} + \mathbf t,
$$

with the biases unchanged, leaves the IMU model, the process model and every kinematic measurement unchanged; for
example the foot relative to the base in body coordinates is
$({}^{\mathcal W'}\mathbf R_{\mathcal W}{}^{\mathcal W}\mathbf R_{\mathcal B})^\top{}^{\mathcal W'}\mathbf R_{\mathcal W}(\mathbf p_{c_i} - \mathbf p_b) = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top(\mathbf p_{c_i} - \mathbf p_b)$.
The absolute position (3 directions) and the yaw (1 direction) are therefore **unobservable**. Bloesch's paper shows
that, apart from degenerate motions (its Table I lists them; for example no rotation at all, or a rotation axis
perpendicular to gravity), everything else is observable as long as one foot is on the ground: roll, pitch, the
body-frame velocity ${}^{\mathcal B}\mathbf v_b = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top\mathbf v_b$, the biases
and the footholds relative to the base in body coordinates, ${}^{\mathcal B}\mathbf r_{b,c_i}$.

**In Bloesch's error.** A turn by $\psi$ about the up direction $\mathbf e_z$ and a translation $\mathbf t$ move the
error, to first order, by $\mathbf U(\mathbf x)\,(\mathbf t, \psi)$ with

$$
\mathbf U(\mathbf x) =
\begin{bmatrix}
\mathbb I_3 & \mathbf e_z \times \mathbf p_b \\
\mathbf 0 & \mathbf e_z \times \mathbf v_b \\
\mathbf 0 & ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top\mathbf e_z \\
\mathbb I_3 & \mathbf e_z \times \mathbf p_{c_i} \ (\text{one row block per foot}) \\
\mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0
\end{bmatrix} \in \mathbb R^{(15+3n_c) \times 4}.
$$

The attitude entry is $({}^{\mathcal W}\mathbf R_{\mathcal B})^\top\mathbf e_z$ because a turn applied on the left of
the attitude is the right error $\operatorname{Exp}(({}^{\mathcal W}\mathbf R_{\mathcal B})^\top\mathbf e_z\,\psi)$. The
paper builds the yaw column on $\hat{\mathbf g}$, which points down, and gets the negative of this column; the span is
the same. The directions depend on the state: the world-frame velocity and the world-frame footholds relative to the
base turn with the yaw, as the second row block and the difference of the fourth and first row blocks show.

**In Hartley's error.** Both operations are left multiplications by a fixed group element:
$\mathbf X \mapsto \operatorname{Exp}(\mathbf u)\,\mathbf X$ with
$\mathbf u = (\hat{\mathbf g}\,\psi, \mathbf 0, \dots, \mathbf 0)$ turns every column about the gravity axis through
the origin, and $\mathbf u = (\mathbf 0, \mathbf 0, \mathbf t, \mathbf t, \dots, \mathbf t)$ translates the base and
every foot. In the invariant error they are the constant directions

$$
\mathbf U =
\begin{bmatrix}
\hat{\mathbf g} & \mathbf 0 \\
\mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbb I_3 \\
\mathbf 0 & \mathbb I_3 \ (\text{one row block per foot}) \\
\mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0
\end{bmatrix} \in \mathbb R^{(15+3m) \times 4},
$$

the first column for the yaw, built on $\hat{\mathbf g}$ as in the papers, and the other three for the translation.
They do not depend on the state. They are the same directions as Bloesch's: at a common estimate the map $\mathbf M$ of
Section 5.2 carries the columns of $\mathbf U(\hat{\mathbf x})$ onto those of $\mathbf U$, up to sign, because
$\mathbf e_z \times \mathbf v_b + [\mathbf v_b]_\times\mathbf e_z = \mathbf 0$ and likewise for the position and the
feet.

### 7.2 Why a standard EKF becomes overconfident in yaw

A linearized filter should never gain information along $\mathbf U$: over any horizon, the stacked rows
$\mathbf H_k$, $\mathbf H_{k+1}\mathbf F_k$, $\mathbf H_{k+2}\mathbf F_{k+1}\mathbf F_k, \dots$ (the local
observability matrix) must annihilate $\mathbf U_k$. A sufficient condition, step by step, is
$\mathbf H_k\mathbf U_k = \mathbf 0$ and $\mathbf F_k\mathbf U_k = \mathbf U_{k+1}$ for directions $\mathbf U_k$
evaluated where the Jacobians are evaluated. Each condition holds on its own: at any single state,
$\mathbf H(\mathbf x)\mathbf U(\mathbf x) = \mathbf 0$, and
$\mathbf F(\mathbf x)\mathbf U(\mathbf x) = \mathbf U(\mathbf f(\mathbf x))$ exactly when the next point is the
noiseless propagation $\mathbf f(\mathbf x)$. A standard EKF breaks the chain because it uses two points per step:
$\mathbf H_k$ at the prior $\hat{\mathbf x}_k^-$, then $\mathbf F_k$ at the posterior $\hat{\mathbf x}_k^+$. The
unobservable direction that arrives from the previous step, $\mathbf U(\hat{\mathbf x}_k^-)$, is not the one that
$\mathbf F_k$ maps forward. Noise thus makes the yaw look observable, its covariance shrinks without any information,
and in the long run the estimate degrades.

### 7.3 The constrained EKF

Bloesch's filter therefore evaluates both Jacobians on one chain of points (Section 4.9), the first estimates
$\mathbf x_k^*$, and carries the chain with the virtual inputs. Then $\mathbf H_k^*\mathbf U(\mathbf x_k^*) = \mathbf 0$
holds exactly at every point used, and $\mathbf F_k^*\mathbf U(\mathbf x_k^*) = \mathbf U(\mathbf x_{k+1}^*)$ holds
exactly in every row but those of a foot whose point moves over the step.

<details>
<summary>Derivation of the two identities</summary>

Write $\mathbf p_k$, $\mathbf v_k$, $\mathbf R_k$ and $\mathbf p_{c_i,k}$ for the parts of $\mathbf x_k^*$, and
$\mathbf a_1$, $\mathbf a_2$, $\boldsymbol\omega$ for the virtual inputs of step $k$.

**The measurement.** With $\mathbf r_i = \mathbf R_k^\top(\mathbf p_{c_i,k} - \mathbf p_k)$, foot $i$'s rows of
$\mathbf H_k^*$ applied to a translation give $-\mathbf R_k^\top + \mathbf R_k^\top = \mathbf 0$, and applied to the yaw
column, with $\mathbf R^\top(\mathbf a \times \mathbf b) = (\mathbf R^\top\mathbf a) \times (\mathbf R^\top\mathbf b)$,

$$
-\mathbf R_k^\top(\mathbf e_z \times \mathbf p_k) + [\mathbf r_i]_\times\mathbf R_k^\top\mathbf e_z + \mathbf R_k^\top(\mathbf e_z \times \mathbf p_{c_i,k})
= (\mathbf R_k^\top\mathbf e_z) \times \mathbf r_i + \mathbf r_i \times (\mathbf R_k^\top\mathbf e_z) = \mathbf 0 .
$$

**The transition.** The translation columns are kept, since the position row of $\mathbf F_k^*$ has $\mathbb I_3$ on
$\delta\mathbf p_b$ and the foot rows $\mathbb I_3$ on the feet. For the yaw column, the position row gives

$$
\mathbf e_z \times \mathbf p_k + \delta t\,\mathbf e_z \times \mathbf v_k - \tfrac12\delta t^2\mathbf R_k[\mathbf a_1]_\times\mathbf R_k^\top\mathbf e_z
= \mathbf e_z \times \big(\mathbf p_k + \delta t\,\mathbf v_k + \tfrac12\delta t^2\mathbf R_k\mathbf a_1\big)
= \mathbf e_z \times \mathbf p_{k+1},
$$

because the definition of $\mathbf a_1$ makes the bracket equal to $\mathbf p_{k+1} - \tfrac12\delta t^2\mathbf g$, and
$\mathbf e_z \times \mathbf g = \mathbf 0$. The velocity row gives
$\mathbf e_z \times \mathbf v_k + \delta t\,\mathbf e_z \times (\mathbf R_k\mathbf a_2) = \mathbf e_z \times \mathbf v_{k+1}$
in the same way. The attitude row gives
$\boldsymbol\Gamma_0^\top\mathbf R_k^\top\mathbf e_z = (\mathbf R_k\boldsymbol\Gamma_0)^\top\mathbf e_z = \mathbf R_{k+1}^\top\mathbf e_z$,
because the definition of $\boldsymbol\omega$ makes $\boldsymbol\Gamma_0(\boldsymbol\omega, \delta t)$ equal to
$\mathbf R_k^\top\mathbf R_{k+1}$. The bias rows of $\mathbf U$ are zero. A foot's rows of $\mathbf F_k^*$ are the
identity, so they keep $\mathbf e_z \times \mathbf p_{c_i,k}$ where $\mathbf U(\mathbf x_{k+1}^*)$ has
$\mathbf e_z \times \mathbf p_{c_i,k+1}$.

</details>

A foot's point moves over the step from $t_k$ to $t_{k+1}$ exactly when the foot is not in stance over that interval:
in swing it follows its prior, which the update at $t_k$ moved, and at a lift-off it leaves its frozen touchdown point
for its current prior; a touchdown freezes the point where it already was. In that foot's rows of the yaw column the
chain then fails by $\mathbf e_z \times (\mathbf p_{c_i,k}^* - \mathbf p_{c_i,k+1}^*)$, and
$\mathbf H_{k+1}^*\mathbf F_k^*\mathbf U(\mathbf x_k^*)$ is zero except in foot $i$'s rows, where it equals
$({}^{\mathcal W}\mathbf R_{\mathcal B_{k+1}}^*)^\top\big(\mathbf e_z \times (\mathbf p_{c_i,k}^* - \mathbf p_{c_i,k+1}^*)\big)$.
Under the paper's rule the same term appears once per touchdown, with the distance from the old foothold to the new
one; here it appears at every step over which the foot is not in stance, with the point's change over the step. The
large swing density, which nearly decorrelates the swing foot from the rest of the state, keeps the information this
lets through small; an infinite density would make it vanish.

### 7.4 Why the invariant EKF stays consistent

Every matrix the invariant filter uses maps $\mathbf U$ to itself or annihilates it, **at every estimate**:

$$
\boldsymbol\Phi_k\mathbf U = \mathbf U, \qquad \mathbf H_i\mathbf U = \mathbf 0, \qquad
\mathbf F_{\mathrm a}\mathbf U_m = \mathbf U_{m+1},
$$

and removing a foot maps $\mathbf U_m$ to $\mathbf U_{m-1}$, where $\mathbf U_m$ is $\mathbf U$ for $m$ feet. The first
holds because $[\mathbf g]_\times\hat{\mathbf g} = \mathbf 0$, because the group block $\boldsymbol\Phi_g$ keeps a
translation of the position and the feet, and because the bias rows of $\mathbf U$ are zero, so the state-dependent bias
columns of $\boldsymbol\Phi_k$ never act on it. The second holds because $\mathbf H_i$ has no attitude column and takes
the difference of the position and foot blocks, which a translation leaves at zero. The third holds because the new
foot's rows copy the position's. No point of evaluation enters any of these identities, so the filter cannot gain
information along $\mathbf U$, whatever its estimate, and needs no repair of the kind of Section 4.9. The papers show
this for the filter without biases; with them the transition depends on the state again, through its bias columns, but
the identities still hold exactly.

The changes of coordinates of Section 5.7 keep this structure. In the relative coordinates the directions are
$\mathbf D\mathbf U$, whose translation columns vanish on every $\boldsymbol\zeta_{c_i}$, and
$\boldsymbol\Phi^{\mathrm r}_k\mathbf D\mathbf U = \mathbf D\boldsymbol\Phi_k\mathbf U = \mathbf D\mathbf U$ and
$\mathbf H^{\mathrm r}\mathbf D\mathbf U = \mathbf H\mathbf U = \mathbf 0$. A recentring by $\mathbf G_{\mathbf t}$ maps
the yaw column, a turn about the gravity axis through the old origin, to the same turn about the new origin plus the
translation $[\mathbf t]_\times\hat{\mathbf g}$ of the position and every foot, and so maps the span of $\mathbf U$ to
itself.

<a id="sec-8"></a>

## 8. One step of each filter

### 8.1 Algorithm of Bloesch's EKF

> **Algorithm: one step of Bloesch's EKF from $t_k$ to $t_{k+1}$.**
>
> 1. **Contacts.** For each foot, take $\boldsymbol\Sigma_{c_i,k}$ by the AND rule:
>    $s_{i,k}\boldsymbol\Sigma_c^{\mathrm{st}}$ if $i \in \mathcal C_k \cap \mathcal C_{k+1}$,
>    $\boldsymbol\Sigma_c^{\mathrm{sw}}$ otherwise.
> 2. **Predict the mean** with the reading interval $k$ holds (Section 2.1) and the posterior at $t_k$,
>    $\hat{\mathbf x}_{k+1}^- = \mathbf f(\hat{\mathbf x}_k^+)$.
> 3. **Predict the covariance**, $\mathbf P_{k+1}^- = \mathbf F_k^*\mathbf P_k^+(\mathbf F_k^*)^\top + \mathbf Q_k$,
>    with $\mathbf Q_k = \boldsymbol\Pi_k\mathbf Q_{\mathcal B,k}\boldsymbol\Pi_k^\top$ at the posterior and
>    $\mathbf F_k^*$ at $\mathbf x_k^*$ with the virtual inputs that carry it to $\hat{\mathbf x}_{k+1}^-$; a foot that
>    starts a stance interval at $t_k$ takes its prior at $t_k$ as its point.
> 4. **Measure.** Select the feet with $\mathrm{use}_{i,k+1}$, from the flags and the joint sample of $t_{k+1}$ alone;
>    compute their $\mathbf y_{i,k+1}$, $\mathbf J_{i,k+1}$ and the stacked $\mathbf R_{\mathbf y,k+1}$. If no foot is
>    selected, the step ends here.
> 5. **Update.** Innovation at the prior; $\mathbf H_{k+1}^*$ at $\mathbf x_{k+1}^*$: the attitude and the base at the
>    prior, a foot in stance over $[t_k, t_{k+1}]$ at its point, every other foot at its prior; $\mathbf S_{k+1}$,
>    checked by Cholesky; the gain, solved; then inject $\delta\hat{\mathbf x}_{k+1}$ with $\boxplus$.
> 6. **Covariance.** Joseph form; symmetrize.

### 8.2 Algorithm of Hartley's invariant EKF

The order inside a step follows from Section 3.4. The correction uses only feet that were in the state over the
interval; the removal after it is the exact marginal of the corrected covariance; the addition after both places the
new foot at the posterior base and uses its measurement once.

> **Algorithm: one step of Hartley's InEKF from $t_k$ to $t_{k+1}$.**
>
> 1. **Predict the mean** by the exact zero-order hold with the reading interval $k$ holds and the posterior at $t_k$,
>    with the feet in $\mathcal C'_k$.
> 2. **Predict the covariance.** From the corrected readings, compute $\boldsymbol\Phi^{\mathrm L}_k$ and
>    $\mathbf Q^{\mathrm L}_k$: one Van Loan exponential for the base and the biases, $\boldsymbol\Gamma_0^\top$ and
>    $s_{i,k}\sigma_c^2\delta t\,\mathbb I_3$ for each foot. Map them with $\mathbf T_k$ at the posterior and
>    $\mathbf T_{k+1}$ at the prior into $\boldsymbol\Phi_k$ and the exact $\mathbf Q_k$, and propagate
>    $\mathbf P^{\mathrm r}$ with $\boldsymbol\Phi^{\mathrm r}_k$ and $\mathbf Q^{\mathrm r}_k$.
> 3. **Decide the contacts.** From $\mathcal C'_k$, $\mathcal C_{k+1}$ and $\mathrm{fresh}_{k+1}$, sort each foot into
>    correct, keep, remove, add, defer or nothing (Section 3.4).
> 4. **Refuse** the step if a foot to add has kinematic noise correlated with another foot the step corrects or adds.
> 5. **Correct** with the feet to correct: stacked innovation, $\mathbf H^{\mathrm r}$ and $\bar{\mathbf N}$ at the
>    prior attitude, $\mathbf S$ checked by Cholesky, $\mathbf K^{\mathrm r}$ solved,
>    $\boldsymbol\delta = \mathbf D^{-1}\mathbf K^{\mathrm r}\mathbf z$, $\operatorname{Exp}(\boldsymbol\delta_\xi)$ on
>    the left and $\boldsymbol\delta_\zeta$ added to the biases, Joseph form.
> 6. **Remove** the feet that lifted off.
> 7. **Add** the feet that touched down, at the posterior, in leg order.
> 8. **Symmetrize** $\mathbf P^{\mathrm r}$.
> 9. **Recentre** the working frame on the base if the base is farther than 30 m from its origin.

### 8.3 Identities that must hold

Along any run the following hold exactly or to rounding, and are the quickest checks of an implementation. For
Bloesch's filter: $\mathbf F_k$ and $\mathbf H_k$ are the exact Jacobians of $\mathbf f$ and $\mathbf h$ in the
right-error coordinates; $\mathbf Q_{\mathcal B,k}$ equals the Van Loan integral of the frozen-attitude error dynamics
of Section 4.5; $\mathbf H(\mathbf x)\mathbf U(\mathbf x) = \mathbf 0$ at every state; and
$\mathbf F_k^*\mathbf U(\mathbf x_k^*) = \mathbf U(\mathbf x_{k+1}^*)$ in every row but those of a foot whose point
moved over the step. For Hartley's filter: $\boldsymbol\Phi_k$ is the exact Jacobian of $f_k$ in the coordinates
$(\boldsymbol\xi, \boldsymbol\zeta)$, bias columns included, and its group block equals $\boldsymbol\Phi_g$;
$\mathbf Q^{\mathrm L}_k$ is positive definite and its foot blocks equal $s_{i,k}\sigma_c^2\delta t\,\mathbb I_3$;
$\mathbf X\operatorname{Exp}(\boldsymbol\xi)\mathbf X^{-1} = \operatorname{Exp}(\operatorname{Ad}_{\mathbf X}\boldsymbol\xi)$;
$\boldsymbol\Phi_k\mathbf U = \mathbf U$, $\mathbf H\mathbf U = \mathbf 0$ and
$\mathbf F_{\mathrm a}\mathbf U_m = \mathbf U_{m+1}$; and the position column of $\boldsymbol\Phi^{\mathrm r}_k$ is the
identity's. In both filters $\mathbf P$ stays symmetric and positive definite after every step.

<a id="sec-9"></a>

## 9. Numerical notes

The choices below change no formula of the preceding sections; they decide how each formula is evaluated in floating
point.

**Small angles.** Every closed form of Section 1 is $0/0$ at zero angle, the normal case of a robot at rest or of a
small correction. $\operatorname{Exp}$, $\operatorname{Log}$, $\mathbf J_r$ and $\mathbf J_r^{-1}$, and with them
$\mathbf J_l$ and $\mathbf J_l^{-1}$, switch to Taylor expansions below $\theta = 10^{-4}$, where these are exact to
rounding:

$$
\frac{\sin\theta}{\theta} \approx 1 - \frac{\theta^2}{6}, \qquad
\frac{1 - \cos\theta}{\theta^2} \approx \frac12 - \frac{\theta^2}{24}, \qquad
\frac{\theta - \sin\theta}{\theta^3} \approx \frac16 - \frac{\theta^2}{120}, \qquad
\frac{1}{\theta^2} - \frac{1 + \cos\theta}{2\theta\sin\theta} \approx \frac1{12} + \frac{\theta^2}{720}, \qquad
\frac{\theta}{\sin\theta} \approx 1 + \frac{\theta^2}{6}.
$$

Above the switch, $(1 - \cos\theta)/\theta^2$ is evaluated in its half-angle form
$\tfrac12\big(\sin(\theta/2)/(\theta/2)\big)^2$, since $1 - \cos\theta$ itself loses digits at small angles. The
logarithm chooses its branch by $\sin\theta = \tfrac12\lVert(\mathbf R - \mathbf R^\top)^\vee\rVert < 10^{-4}$ with
$\cos\theta > 0$ and uses $\sin^2\theta$ for $\theta^2$, which agrees with a test on $\theta$ to rounding there. Its
angle comes from $\operatorname{atan2}$ (Section 1), exact at small angles, where the arccos of the trace returns 0
below about $10^{-8}$ rad; within $10^{-6}$ of $\pi$ it refuses. The filters take a logarithm only of the rotation
between two consecutive priors, in the virtual rate of Bloesch's filter, far from $\pi$.

**Integrated rotations.** $\boldsymbol\Gamma_0$ to $\boldsymbol\Gamma_3$ are summed to ten terms of their series below
$\theta = \lVert\boldsymbol\omega\rVert\delta t = 0.1$ and taken from the closed forms above. At $\theta = 10^{-2}$,
four terms of the series would leave an error of about $4 \times 10^{-10}$ in $\boldsymbol\Gamma_0$, and the closed
form of $\boldsymbol\Gamma_3$ one of about $10^{-10}$; ten terms are exact to rounding below 0.1. Just above the switch
the closed forms of $\boldsymbol\Gamma_2$ and $\boldsymbol\Gamma_3$ lose up to several hundred units of rounding,
fewer at larger angles. Hartley's propagation takes its rotation and $\delta t\,\mathbf J_l$ as $\boldsymbol\Gamma_0$
and $\boldsymbol\Gamma_1$ from these sums; Bloesch's takes its rotation from $\operatorname{Exp}$ itself.

**The group's Jacobian.** The coefficients $c_1$, $c_2$, $c_3$ of Section 5.1 cancel catastrophically at small angles
($c_2$ loses digits like $\epsilon/\theta^4$, with $\epsilon$ the rounding unit). They are summed to eighteen terms of
their series below $\theta = 2$ rad, where that is exact to rounding, and taken from the closed forms above:

$$
c_1 = \sum_{j \ge 0}\frac{(-1)^j\theta^{2j}}{(2j+3)!}, \qquad
c_2 = \sum_{j \ge 0}\frac{(-1)^j\theta^{2j}}{(2j+4)!}, \qquad
c_3 = \sum_{j \ge 0}\frac{(-1)^j(j+1)\,\theta^{2j}}{(2j+5)!}.
$$

The filters do not use these Jacobians; the windowed estimators do. The double series of $\boldsymbol\Psi_1$ and
$\boldsymbol\Psi_2$ (Section 5.5) are summed to $i + j \le 8$ below $\theta = 0.1$ and to $i + j \le 18$ below 1; the
filter does not need them either, since it takes $\boldsymbol\Phi^{\mathrm L}_k$ from the matrix exponential.

**The Van Loan exponential.** The blocks of $\mathbf Q^{\mathrm L}_k$ span more than fifteen orders of magnitude
(Section 5.6), and the exponential of the raw $30 \times 30$ matrix loses relative accuracy in the smallest of them.
It is therefore taken in coordinates scaled by each block's leading-order standard deviation:
$\sigma_\omega\sqrt{\delta t}$, $\sigma_a\sqrt{\delta t}$, $\sigma_a\sqrt{\delta t^3/3}$,
$\sigma_{b_\omega}\sqrt{\delta t}$ and $\sigma_{b_a}\sqrt{\delta t}$ for the attitude, velocity, position,
gyroscope-bias and accelerometer-bias blocks, with
$\sigma_a^2$ the largest entry of $\boldsymbol\Sigma_a$. With $\boldsymbol\Lambda$ the diagonal matrix of these numbers,
each repeated on the three axes,

$$
\mathbf A_s = \boldsymbol\Lambda^{-1}\mathbf A^{\mathrm L}\boldsymbol\Lambda, \qquad
\mathbf Q_s = \boldsymbol\Lambda^{-1}\mathbf Q_c\boldsymbol\Lambda^{-1}, \qquad
\boldsymbol\Phi^{\mathrm L}_k = \boldsymbol\Lambda\boldsymbol\Phi_s\boldsymbol\Lambda^{-1}, \qquad
\mathbf Q^{\mathrm L}_k = \boldsymbol\Lambda\mathbf Q^{\mathrm L}_s\boldsymbol\Lambda,
$$

where $\boldsymbol\Phi_s$ and $\mathbf Q^{\mathrm L}_s$ come from the Van Loan exponential of $\mathbf A_s$ and
$\mathbf Q_s$. The scaling is a change of coordinates, so it changes no exact value, and every block keeps its relative
accuracy.

**Positive definiteness and the gain.** Every density is positive and finite (Section 2.1), so both filters' process
noises are positive definite: Bloesch's $\mathbf Q_k$ because each of its blocks integrates independent noises with
independent weights, Hartley's $\mathbf Q_k$ as Section 5.6 shows. $\mathbf S_k$ is factored by Cholesky before
it is used, so that a NaN, an infinity or a loss of definiteness stops the filter at the update where it happens
instead of spreading. The gain $\mathbf K_k = \big(\mathbf S_k^{-1}(\mathbf H_k\mathbf P_k^-)\big)^\top$ is a linear
solve; no matrix is inverted.

**Symmetrization.** The Joseph form keeps the posterior positive semidefinite in floating point, and its result is
symmetrized, $\tfrac12(\mathbf P + \mathbf P^\top)$, in both filters. The predictions are not symmetrized. Hartley's
filter symmetrizes $\mathbf Q^{\mathrm L}_k$ after the exponential, and $\mathbf P^{\mathrm r}$ again at the end of
every step and after a recentring.

**Distance from the origin.** The relative coordinates and the working frame of Section 5.7 keep Hartley's covariance
positive definite and its estimates precise far from the origin. Bloesch's error carries no lever arm from the
origin: its attitude error is in the body frame and its vectors are plain differences.

<a id="sec-10"></a>

## 10. Correspondence with the papers

### 10.1 Bloesch et al. 2012

| this page | Bloesch et al. 2012 |
| --- | --- |
| ${}^{\mathcal W}\mathbf R_{\mathcal B}$ | $C^\top$ (their $C$ maps world to body coordinates, $C = {}^{\mathcal B}\mathbf R_{\mathcal W}$) |
| $\mathcal W$, $\mathcal B$ | $I$ (inertial), $B$ |
| $\mathbf x$, $\delta\mathbf x$, $\delta\boldsymbol\theta$ | Eq. (8)–(13) |
| $\mathbf p_b$, $\mathbf v_b$, $\mathbf p_{c_i}$ | $r$, $v$, $p_i$ |
| $\mathbf q$, $\tilde{\mathbf q}$; $\mathrm{fk}_i$, $\mathbf J_{i,k}$ | $\alpha$, $\tilde\alpha$; $\mathrm{lkin}_i$, $J_{\mathrm{lkin},i}$ (the paper's $q$ is the attitude quaternion, not the joints) |
| $\mathbf b_a$, $\mathbf b_\omega$; ${}^{\mathcal B}\tilde{\mathbf a}$, ${}^{\mathcal B}\tilde{\boldsymbol\omega}$ | $b_f$, $b_\omega$; $\tilde f$, $\tilde\omega$ (here the reading an interval holds, scaled; Section 2.1) |
| $\delta\boldsymbol\theta$ (right error on ${}^{\mathcal W}\mathbf R_{\mathcal B}$) | $\delta\phi$ (left error on the JPL quaternion of $C$), the same vector |
| $\boldsymbol\Sigma_a$, $\sigma_\omega^2\mathbb I_3$, $\sigma_{b_a}^2\mathbb I_3$, $\sigma_{b_\omega}^2\mathbb I_3$, $\boldsymbol\Sigma_{c_i}$ | $Q_f$ (isotropic in the paper, diagonal here), $Q_\omega$, $Q_{bf}$, $Q_{b\omega}$, $Q_{p,i}$ (in stance scaled by $s_{i,k}$ here; Section 3.3) |
| $\mathbf y_{i,k}$, $\mathbf R_{i,k}$, $\sigma_{\mathbf q}^2\mathbb I$, $\boldsymbol\Sigma_{\mathrm{kin}}$ | $\tilde s_i$, $R_i$, $R_\alpha$, $R_s$ (stacked here into $\mathbf R_{\mathbf y,k}$; Section 2.2) |
| $\mathrm{use}_{i,k}$ | none: every leg at every sample |
| sensor models; process model | Eq. (1)–(7); Eq. (14)–(21) |
| measurement model and its noise | Eq. (22)–(27) |
| $\boldsymbol\Gamma_n$ | Eq. (28)–(29) |
| mean propagation; error dynamics | Eq. (30)–(37); Eq. (38)–(43) |
| $\mathbf F_k$; $\mathbf Q_k$; covariance propagation | Eq. (44); the matrix below it, with ${}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Sigma_a({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top$ for $Q_f$; Eq. (45) |
| update | Eq. (46)–(53) |
| $\boldsymbol\nu_k$, $\delta\hat{\mathbf x}_k$ | $y_k$ (Eq. 46: the paper's $y_k$ is the innovation, not the measurement), $\Delta x_k$ (Eq. 51) |
| $\mathbf U(\mathbf x)$ | Eq. (64)–(66) and Table I (yaw column built on $\hat{\mathbf g}$ there, on $\mathbf e_z$ here) |
| constrained EKF | Eq. (69)–(79), with the two corrections below; a foot not in stance at its current prior here (Section 4.9) |
| ${}^{\mathcal B}\mathbf a_{k,1}^*$, ${}^{\mathcal B}\mathbf a_{k,2}^*$, $\mathbf x_k^*$ | $f_{k,1}^*$, $f_{k,2}^*$, the starred states of Eq. (71)–(79) |

The paper's constrained EKF has two misprints and leaves one choice open:

- It prints $C_k^{*\top}$ in front of the virtual accelerations (its Eq. (77)–(78)). Solving its own constraints for
  the input gives $C_k^*$, which is $({}^{\mathcal W}\mathbf R_{\mathcal B_k}^*)^\top$ as in Section 4.9; with the
  printed transpose the constraint $\mathbf F^*\mathbf U = \mathbf U$ fails.
- Its Eq. (73) and (79) drop the $\delta t$ that its Eq. (32) has, so its $\omega_k^*$ is a rotation increment,
  $\delta t\,{}^{\mathcal B}\boldsymbol\omega_k^*$. $\boldsymbol\Gamma_n$ takes a rate: without the division by
  $\delta t$ the attitude row of $\mathbf F_k^*$ is wrong.
- It does not say where $\mathbf Q_k$ is evaluated in the constrained filter; here at the posterior, where a standard
  EKF takes it.

### 10.2 Hartley et al. 2018 and 2020

IJRR equation numbers refer to the arXiv v2 preprint.

| this page | Hartley et al. RSS 2018 | Hartley et al. IJRR 2020 (arXiv v2) |
| --- | --- | --- |
| ${}^{\mathcal W}\mathbf R_{\mathcal B}$, $\mathbf v_b$, $\mathbf p_b$, $\mathbf p_{c_i}$ | $R_t$, $v_t$, $p_t$, $d_t$ | $\mathbf R_t$, $\mathbf v_t$, $\mathbf p_t$, $\mathbf d_t$ |
| $\mathbf b = (\mathbf b_\omega, \mathbf b_a)$, $\boldsymbol\zeta$ | $\theta_t = (b^g, b^a)$, (15)–(16) | (22)–(23) |
| $\boldsymbol\eta$, $\boldsymbol\xi$ (estimate times inverse truth) | (1), (5) | (1), (11) |
| $\mathbf q$, $\mathrm{fk}_i$, $\mathbf J_{i,k}$, $\sigma_{\mathbf q}^2\mathbb I$ | $\alpha$, $h_p$, $J_v$, $\Sigma^\alpha$, (9)–(11) | $\alpha$, $h_p$, $J_p$, $\Sigma^\alpha$, (15)–(17) |
| $\sigma_\omega^2$, $\boldsymbol\Sigma_a$, $\sigma_{b_\omega}^2$, $\sigma_{b_a}^2$, $\sigma_c^2$ | $\Sigma^g$, $\Sigma^a$, $\Sigma^{bg}$, $\Sigma^{ba}$, $\Sigma^v$; Table I | the same; Table 1 |
| $\boldsymbol\Gamma_n(\boldsymbol\omega, \delta t)$ | – | $\Gamma_n(\boldsymbol\omega\delta t)\,\delta t^n$, (48)–(49) |
| $SE_{2+m}(3)$, hat, $\operatorname{Ad}$, $\operatorname{Exp}$ | Sec. III-A | (6), (7), (62)–(66) |
| continuous model; matrix form | (4) and Sec. IV-B | (8)–(9), (24)–(25) |
| $\mathbf A_t$ with bias columns | Sec. IV-D | (28) |
| $\mathbf A^{\mathrm L}$ | – | (34) |
| mean propagation | Sec. IV-E (Euler) | (50) |
| $\boldsymbol\Phi_k$, $\boldsymbol\Phi^{\mathrm L}_k$, $\boldsymbol\Psi_1$, $\boldsymbol\Psi_2$ | $\exp_m(\mathbf A\Delta t)$, Sec. IV-E | (54)–(60); signs of (56)–(57) corrected below |
| exact $\mathbf Q_k$; the papers' approximation of it | –; Sec. IV-E | (52); (61) |
| $\mathbf Y$, $\mathbf s_i$ (the papers' $b$), $\mathbf z$, $\mathbf H$, $\bar{\mathbf N}$, update | (12)–(14) | (18)–(20), (29) |
| removing a foot | Sec. V-A | (30) |
| adding a foot | (21) and Sec. V-B | (31)–(32) |
| $\mathbf U$, observability | Sec. III-D | Sec. 5.4 |
| the map $\mathbf M$ to an additive error | – | (67)–(70) (attitude, velocity, position, contacts) |

Where the repository's model or computation differs from the papers, or the papers need a correction:

- **Noise.** The papers write general densities; the accelerometer's is a diagonal $\boldsymbol\Sigma_a$ here and the
  others are isotropic. The kinematic noise is stacked over the feet a step uses and holds
  $\boldsymbol\Sigma_{\mathrm{kin}}$, where the papers have $J\Sigma^\alpha J^\top$ per foot (Section 2.2). Each foot's
  slip density is scaled over each interval by the front end's scalar $s_{i,k}$, so it stays isotropic (Section 3.2).
  The papers write the slip in the frame of the contact, which an isotropic $\sigma_c^2$ makes irrelevant
  (Section 3.1).
  The RSS Table I gives its values in the units of the readings and the IJRR Table 1 its bias rows in rate units; the
  filter uses the values as continuous-time densities.
- **Inputs and contacts.** The interval holds the reading of Section 2.1, the reading at $t_k$ only for a synchronized
  IMU; the flags and probabilities come from the front end of Section 3.2; repeated joint samples are skipped, and
  touchdowns at them deferred (Section 3.4).
- **Coordinates.** The covariance is held relative to the base and in a working frame (Section 5.7); the estimates are
  those of the papers' coordinates to rounding.
- **Process noise.** The filter takes the exact integral (52); the papers' results use the approximation (61), which
  the IJRR appendix states was used for all its results.
- **Observability matrix.** For the filter without biases the papers compute
  $\mathcal O = [\mathbf H;\ \mathbf H\boldsymbol\Phi;\ \mathbf H\boldsymbol\Phi^2; \dots]$. Its third block row is
  $\mathbf H\boldsymbol\Phi^2 = [\,-2[\mathbf g]_\times\delta t^2,\ -2\delta t\,\mathbb I,\ -\mathbb I,\ \mathbb I\,]$;
  both papers print $-2\,\mathbb I\,\delta t^2$ in the velocity column.
- **$\boldsymbol\Psi_1$, $\boldsymbol\Psi_2$.** The IJRR appendix prints "+" before every term inside the bracket of
  its closed forms, and no operator between the first term and the bracket. In its notation, with $W$ the skew matrix
  of the corrected rate and $C$ that of the corrected specific force, the terms in $WCW$ and $W^2CW$ of
  $\boldsymbol\Psi_1$, and those in $WC$, $WCW$, $WCW^2$ and $W^2CW$ of $\boldsymbol\Psi_2$, need "−". The corrected
  closed forms agree with the series of Section 5.5, which this repository uses instead; they divide by up to the
  seventh power of the rate and lose digits at small angles, where the series does not.
- **The group's Jacobian.** Its block $\mathbf C(\boldsymbol\phi, \boldsymbol\rho)$ of Section 5.1 is the block
  $Q(\boldsymbol\rho, \boldsymbol\phi)$ of $SE(3)$ in Barfoot's book, moved from the upper right to the lower left by
  the order $(\boldsymbol\phi, \boldsymbol\rho)$ of the tangent vector.

## References

- M. Bloesch, M. Hutter, M. A. Hoepflinger, S. Leutenegger, C. Gehring, C. D. Remy and R. Siegwart, *State Estimation
  for Legged Robots – Consistent Fusion of Leg Kinematics and IMU*, Robotics: Science and Systems VIII, 2012,
  [doi:10.15607/RSS.2012.VIII.003](https://doi.org/10.15607/RSS.2012.VIII.003).
- R. Hartley, M. Ghaffari Jadidi, J. W. Grizzle and R. M. Eustice, *Contact-Aided Invariant Extended Kalman Filtering
  for Legged Robot State Estimation*, Robotics: Science and Systems XIV, 2018,
  [doi:10.15607/RSS.2018.XIV.050](https://doi.org/10.15607/RSS.2018.XIV.050),
  [arXiv:1805.10410](https://arxiv.org/abs/1805.10410).
- R. Hartley, M. Ghaffari, R. M. Eustice and J. W. Grizzle, *Contact-Aided Invariant Extended Kalman Filtering for
  Robot State Estimation*, The International Journal of Robotics Research 39(4):402–430, 2020,
  [doi:10.1177/0278364919894385](https://doi.org/10.1177/0278364919894385),
  [arXiv:1904.09251](https://arxiv.org/abs/1904.09251).
- A. Barrau and S. Bonnabel, *The Invariant Extended Kalman Filter as a Stable Observer*, IEEE Transactions on
  Automatic Control 62(4):1797–1812, 2017, [doi:10.1109/TAC.2016.2594085](https://doi.org/10.1109/TAC.2016.2594085).
- C. F. Van Loan, *Computing Integrals Involving the Matrix Exponential*, IEEE Transactions on Automatic Control
  23(3):395–404, 1978.
- T. D. Barfoot, *State Estimation for Robotics*, Cambridge University Press, 2017.
