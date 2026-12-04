# Contact: the front end and the slip density

Every estimator here reads its contacts from one front end (`data/frontend.py`): from the joints' angles, velocities
and torques and the IMU, sample by sample and causally, it gives each contact a normal force, a flag $C_{i,k}$ and a
probability $p_{i,k}$. No estimate and no truth enters it, so its outputs are data, the same for every estimator, online
(`online.py`) as over a log (`data/preprocessing.py prepare_inputs`). The robot's own foot-force reading is not read.

## The momentum observer

The model is the robot's URDF in Pinocchio with each joint's armature, the rotor inertia reflected through its gearbox,
which the URDF lacks. The base's linear velocity is taken as zero and its angular velocity as the gyro's, with gravity
replaced by minus the specific force $\mathbf f_s$, so that only the joints' rows are read. With
$\boldsymbol\pi = \mathbf M\boldsymbol\nu$ and $\dot{\mathbf M} = \mathbf C + \mathbf C^\top$, they read

$$
\dot{\boldsymbol\pi} + \mathbf b - \boldsymbol\tau = \mathbf J^\top\mathbf f,\qquad
\mathbf b = \mathbf M_{J,v}\,\mathbf f_s - [\mathbf C^\top\boldsymbol\nu]_J ,
$$

which needs no derivative of a measurement. The momentum observer of gain $K$ is the backward Euler step of the
first-order low-pass $\dot{\mathbf y} = K(\mathbf z - \mathbf y)$ of $\mathbf z = K\boldsymbol\pi + \boldsymbol\tau -
\mathbf b$ over the interval $h_k$ since the last fresh sample:

$$
\bar{\mathbf y}_k = \gamma_k\bar{\mathbf y}_j + (1 - \gamma_k)\mathbf z_k,\qquad \gamma_k = \frac{1}{1 + K h_k},\qquad
\hat{\boldsymbol\tau}_{\mathrm{ext},k} = K\boldsymbol\pi_k - \bar{\mathbf y}_k ,
$$

started at $\bar{\mathbf y}_0 = \mathbf z_0$. A sample whose joint angles repeat the previous ones exactly is a repeated
packet: every output is held, and the next fresh sample advances the observer over the whole interval since the last
one. Each contact's force in B is the damped least-squares solution of $\mathbf J^\top\mathbf f =
\hat{\boldsymbol\tau}_{\mathrm{ext}}$,

$$
\mathbf f_k = (\mathbf J\mathbf J^\top + \lambda\mathbf I)^{-1}\mathbf J\,\hat{\boldsymbol\tau}_{\mathrm{ext},k},
$$

$\lambda$ $10^{-8}$ of $\mathbf J\mathbf J^\top$'s largest diagonal entry: on B1 one 3 by 3 block per leg, on the G1 a
point force on a leg of six joints, exact when the torques hold a force without a moment. The normal force is its
component along the specific force's direction, low-passed at the same $K$: $n_{i,k} = \mathbf f_{i,k}\cdot\mathbf
u_k$. Every robot here runs it at $K = 75$ 1/s.

## The flags and the forces they are set at

A contact enters stance once $n \ge F_{\mathrm{enter}}$ for two samples in a row and leaves it at the first sample with
$n < F_{\mathrm{leave}}$; leaving waits for nothing, as a foot kept in stance after it lifts pulls the base along. The
probability of contact is a logistic of the normal force,

$$
p_{i,k} = \frac{1}{1 + e^{-(n_{i,k} - F_0)/s}} .
$$

The four forces $(F_{\mathrm{enter}}, F_{\mathrm{leave}}, F_0, s)$ are shares of the load each contact carries over the
still window at the start of a run,

$$
(F_{\mathrm{enter}}, F_{\mathrm{leave}}, F_0, s) = (0.596, 0.298, 0.893, 0.0893)\,L,\qquad
L = \operatorname*{median}_{k \in \text{still}}\ \frac{1}{m}\sum_i n_{i,k},
$$

measured before any flag is read: the normal forces do not depend on the flags. The shares are B1's own forces, 100 and
50 N, 150 and 15 N, over its log's 167.9 N, and serve every robot here. The thresholds then follow the weight the robot
stands with as it is estimated at the contact point: a robot carrying more keeps its contacts, and so does a point
whose force reads low. At the G1's toe, ahead of the sole's centre of pressure while the robot stands flat-footed, the
load reads about 100 N per foot where the sole frame reads 176: in newtons, 100 N is not reached, and the start is
refused on 22 of the 48 G1 logs ([G1 results](results_g1.md)).

## The slip density

Each interval's stance density of a contact is scaled by

$$
s_{i,k} = \frac{1}{\min(p_{i,k}, p_{i,k+1}) + \epsilon},\qquad \epsilon = 10^{-3} ,
$$

the expected precision, within a relative $\epsilon = \sigma_{\mathrm{st}}^2/\sigma_{\mathrm{sw}}^2$, of a slip that has
the stance density with probability $p$ and the swing density otherwise:
$p/\sigma_{\mathrm{st}}^2 + (1 - p)/\sigma_{\mathrm{sw}}^2 = (p + (1 - p)\epsilon)/\sigma_{\mathrm{st}}^2$.
The models read it differently:

- **Bloesch's** slip density over an interval is $s_{i,k}\boldsymbol\Sigma_{\mathrm{st}}$ when the contact is in stance
  at both of its ends (the AND rule) and the swing density $\boldsymbol\Sigma_{\mathrm{sw}}$ otherwise, whatever $s$
  says there. The density alone would give a swinging foot $\sigma_{\mathrm{st}}^2/\epsilon$: on B1's calibrated noise
  0.02 and 0.04 m²/s along the body's x and y, far below the $\gg 0.7$ m²/s a foot needs to swing freely, and the foot
  would drag the base.
- **Hartley's** feet are in the state only in stance; each foot's density over an interval is $s_{i,k}\sigma_c^2$,
  isotropic, so that its block of the process noise stays exact and uncorrelated with the others.

With $s \equiv 1$ both models are the published ones.

## The kinematic measurement and the start

A contact's kinematics are read at every sample but one whose joints repeat the previous sample while the contact is
in stance: $\mathrm{use}_{i,k} = \neg(\mathrm{stale}_k \wedge C_{i,k})$, as a repeated packet is no new measurement of a
foot that does not move. The IMU's repeats are held as read, never interpolated.

The start is a still window: the robot's first `startup.still_s` (2 s) of readings, or the log's own still window if it
is shorter. The accelerometer's scale, the tilt and the gyro's bias come from it, the front end runs from its first
sample, in swing, and the first estimate comes at its end. A start is refused (`data/preprocessing.py
startup_refusal`) when the IMU moves over the window (its rate's rms about the mean above 0.05 rad/s, the specific
force's above 0.5 m/s², or the mean below half of gravity's) or when a contact is out of stance at its end: the prior
would hold a wrong tilt or a wrong contact. The online estimator starts again from the next readings.

## The armature

The armature is fitted where the true contact force is zero, on the swing samples (`fit_armature`): with an armature
$a$, the external torque the observer reports there is $\mathbf r_0 + a\,\mathbf u$, $\mathbf r_0$ without one and
$\mathbf u$ the observer's response to $\dot{\mathbf q}$ ($\boldsymbol\pi$ is linear in $a$), so each depth along the
contacts' chains (a quadruped's hip, thigh and calf; a humanoid leg's six joints) has
$a_g = -\sum\mathbf r_0\mathbf u/\sum\mathbf u\mathbf u$ over its joints' swing samples. With no motion capture the
swing samples are the front end's own, from no armature, labelled again with each fit until two fits in a row pick the
same samples. On B1 this fixed point gives the thigh 0.0874 and the calf 0.1534 kg m², the hip none (a negative fit is
taken as 0); the G1's armature is its hardware's reflected rotor inertia.
