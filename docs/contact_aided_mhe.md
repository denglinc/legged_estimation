# Contact-aided (invariant) MHE

This page holds the mathematics of the repository's two moving horizon estimators (MHE) for a legged robot with an IMU,
joint encoders and, per foot, the contact flag and slip density of one front end ([Contact](contact.md)). **Bloesch's
window** is built on the model of Bloesch et al. (RSS 2012): every foot's contact point is in the state, and the
attitude is perturbed on the right. **Hartley's window**, the invariant MHE, is built on the model of the contact-aided
invariant EKF of Hartley et al. (RSS 2018, IJRR 2020): the base and the feet in contact form one element of the group
$SE_{2+m}(3)$, perturbed on the left. The page states the window problem, how the window slides, and how it is solved:
by the repository's own Gauss-Newton, in Python and in the custom C++ kernel, and in the forms that the optimizers
Fatrop and acados take.

A filter updates one state per sample. A window keeps the states of the last $N$ IMU intervals and solves for all of
them at once, as a weighted nonlinear least-squares problem. Each interval contributes a **transition residual** that
ties two consecutive states, each sample a **kinematic residual** on one state, and everything older than the window is
summarized by one quadratic term on its oldest state, the **arrival cost**. When a sample arrives, the window gains a
state; when it then spans more than $N$ intervals, its oldest state is marginalized and its information passes into a
new arrival cost. The window is the filter's generalization: with $N = 0$ and one Gauss-Newton step it is a filter step,
exactly where [Checking against the filters](#checking-against-the-filters) says, and with $N \ge 1$ it smooths $N + 1$
states, with the arrival as their prior.

The two windows share everything that does not depend on the model: a chain of states, residuals that touch one state or
two consecutive ones, whitening, residuals written in the body frame, the elimination by QR along the chain, the slide,
the stopping rules and the solvers. They differ in the model, and in one choice of the inference:

| | Bloesch's window | Hartley's window |
| --- | --- | --- |
| state | base pose and velocity, every foot's contact point, the IMU biases | base pose and velocity and the feet in contact as one element of $SE_{2+m}(3)$, the IMU biases |
| increments | additive, the attitude on the right, in the body frame | on the group from the left, in the world frame; the biases additive |
| transition | the attitude frozen at the start of the interval | the exact zero-order hold |
| contacts | every foot in every state; a swinging foot has a large, finite slip density | a foot is in the state from its touchdown to its lift-off |
| arrival cost | the exact derivative, in coordinates that set the unobservable directions apart | the Jacobian kept at its anchor |
| the estimate | the minimizer of a cost | a first-estimate fixed point, which minimizes no cost |
| Gauss-Newton | full steps, and a retreat when a step does not contract | full steps |

**Reading guide.** The models' sensors, their continuous-time process models and the two filters are on [Contact-aided
(invariant) EKF](contact_aided_ekf.md), which this page cites by section; the contact front end, which gives every
estimator its flags and slip densities, is on [Contact](contact.md), and each solver's code and settings are on [The
window solvers](solvers.md). Within this page:

- **Contributing a residual or a model.** [Notation for the window](#notation-for-the-window), [The estimation
  problem](#the-estimation-problem), the three residual sections, [Sliding the window](#sliding-the-window) and
  [Observability and consistency](#observability-and-consistency). The slide, the sweep, the stopping rules and the
  solvers' forms hold for any residual that touches one state or two consecutive ones and carries a weight fixed when it
  is created; one that is also invariant under the motions the sensors cannot see keeps the window consistent.
- **Writing or replacing a solver.** [The estimation problem](#the-estimation-problem), [Solving one
  window](#solving-one-window) and [Numerical notes](#numerical-notes).
- **Calibrating the noise.** The noise densities enter the window only through the covariances of its transition and
  kinematic residuals, each fixed when its factor is created ([Transition residuals](#transition-residuals), [Kinematic
  residuals](#kinematic-residuals)), and through those factors its arrivals ([Sliding the
  window](#sliding-the-window)); [Calibration](calibration.md) fits them through each model's JAX twin, the MHE's by
  implicit differentiation at each window's solution.

## Notation for the window

The frames, the sensor models and the Lie groups are those of [Contact-aided (invariant) EKF](contact_aided_ekf.md)
([sections 1](contact_aided_ekf.md#sec-1) and [2](contact_aided_ekf.md#sec-2)). In brief: the world frame
$\mathcal W$ is fixed to the ground with $z$ up,
$\mathbf e_z$ is its upward unit vector, $\mathbf g = [0, 0, -9.81]^\top\,\mathrm{m/s^2}$ is gravity and
$\hat{\mathbf g} = \mathbf g/\lVert\mathbf g\rVert = -\mathbf e_z$. The body frame $\mathcal B$ is the IMU frame, its
origin at the accelerometer's measuring point, and $\mathcal B_j$ is the body at $t_j$.
${}^{\mathcal W}\mathbf R_{\mathcal B}$ maps body coordinates to world coordinates, and
${}^{\mathcal B}\mathbf R_{\mathcal W} = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top$. A left superscript names the
frame a vector is written in; without one, positions and velocities are in $\mathcal W$, and the biases and the
kinematic measurements in $\mathcal B$. A bold $\mathbf R$ with only a time index, such as $\mathbf R_j$, is a
measurement covariance and never a rotation. The sans-serif $\mathsf R$ and $\mathsf T$ are the triangular factors of a
QR factorization, neither a covariance nor a rotation.

### States and increments

| | Bloesch's window | Hartley's window |
| --- | --- | --- |
| state at $t_j$ | $\mathbf x_j = \big(\mathbf p_b,\ \mathbf v_b,\ {}^{\mathcal W}\mathbf R_{\mathcal B},\ \mathbf p_{c_1}, \dots, \mathbf p_{c_m},\ \mathbf b_a,\ \mathbf b_\omega\big)$, every contact of the robot, in the robot's order | $\mathbf x_j = (\mathbf X_j, \boldsymbol\theta_j)$, $\mathbf X_j = \big({}^{\mathcal W}\mathbf R_{\mathcal B},\ \mathbf v_b,\ \mathbf p_b,\ \mathbf p_{c_{i_1}}, \dots, \mathbf p_{c_{i_{m_j}}}\big) \in SE_{2+m_j}(3)$, $\boldsymbol\theta_j = (\mathbf b_\omega, \mathbf b_a)$, the feet in the state, in the order they were added |
| increment | $\delta\mathbf x = \big(\delta\mathbf p_b,\ \delta\mathbf v_b,\ \delta\boldsymbol\theta,\ \delta\mathbf p_{c_1}, \dots, \delta\mathbf p_{c_m},\ \delta\mathbf b_a,\ \delta\mathbf b_\omega\big) \in \mathbb R^{15+3m}$ | $\delta\mathbf x = (\boldsymbol\delta, \delta\boldsymbol\theta)$, $\boldsymbol\delta = \big(\boldsymbol\delta_R,\ \boldsymbol\delta_v,\ \boldsymbol\delta_p,\ \boldsymbol\delta_{c_{i_1}}, \dots\big)$, $\delta\boldsymbol\theta = (\delta\mathbf b_\omega, \delta\mathbf b_a)$, in $\mathbb R^{15+3m_j}$ |
| $\mathbf x \boxplus \delta\mathbf x$ | vector parts added; ${}^{\mathcal W}\mathbf R_{\mathcal B}\operatorname{Exp}(\delta\boldsymbol\theta)$, a right increment, $\delta\boldsymbol\theta$ in $\mathcal B$ | $\big(\operatorname{Exp}(\boldsymbol\delta)\,\mathbf X,\ \boldsymbol\theta + \delta\boldsymbol\theta\big)$, a left increment, $\boldsymbol\delta$ in $\mathcal W$ |
| $\mathbf x \boxminus \mathbf x'$ | vector differences; $\operatorname{Log}\big(({}^{\mathcal W}\mathbf R'_{\mathcal B})^\top\,{}^{\mathcal W}\mathbf R_{\mathcal B}\big)$ for the attitude | $\big(\operatorname{Log}(\mathbf X\mathbf X'^{-1}),\ \boldsymbol\theta - \boldsymbol\theta'\big)$ |

$m$ is the robot's number of contacts, four on a quadruped, so Bloesch's state has $15 + 3m$ coordinates, 27 on a
quadruped; Hartley's has $15 + 3m_j$, with $m_j$ the feet in the state at $t_j$: 27 with four feet down, 21 in a trot.
In Bloesch's window $\delta\boldsymbol\theta$ is the attitude increment, in the body frame; in Hartley's,
$\boldsymbol\theta$ is the bias vector, gyroscope first, and $\delta\boldsymbol\theta$ its increment. Each formula below
belongs to one family, named in its heading or its text, so the two uses never meet. The EKF page, which holds both
filters' error states side by side, writes Hartley's bias vector $\mathbf b$ and the robot's number of contacts $n_c$:
the same quantities as $\boldsymbol\theta$ and $m$ here. A left increment rotates every
column of $\mathbf X$ about the world origin and then translates it. Hartley's increment is the invariant EKF's
right-invariant error $\operatorname{Log}(\hat{\mathbf X}\mathbf X^{-1})$ with the sign changed, truth relative to
estimate; the two have the same covariance.

### Lie tools

$\operatorname{Exp}$ and $\operatorname{Log}$ of $SO(3)$ and of $SE_{2+m}(3)$, their left and right Jacobians
$\mathbf J_l$, $\mathbf J_r$ and the inverses, and the adjoint $\operatorname{Ad}_{\mathbf X}$ are defined, with their
small-angle series, on [Contact-aided (invariant) EKF](contact_aided_ekf.md) ([sections 1](contact_aided_ekf.md#sec-1),
[5](contact_aided_ekf.md#sec-5) and [9](contact_aided_ekf.md#sec-9)). An element of
$SE_{2+m}(3)$ is written $\mathbf X = (\mathbf R, \mathbf t_1, \dots, \mathbf t_{2+m})$, a
rotation and $2 + m$ columns, and a tangent vector
$\boldsymbol\xi = (\boldsymbol\phi, \boldsymbol\rho_1, \dots, \boldsymbol\rho_{2+m})$. This page uses the following
facts. For a residual $\mathbf r$ and a small $\boldsymbol\epsilon$,

$$
\operatorname{Log}\big(\operatorname{Exp}(\boldsymbol\epsilon)\operatorname{Exp}(\mathbf r)\big) \approx \mathbf r + \mathbf J_l^{-1}(\mathbf r)\,\boldsymbol\epsilon,
\qquad
\operatorname{Log}\big(\operatorname{Exp}(\mathbf r)\operatorname{Exp}(\boldsymbol\epsilon)\big) \approx \mathbf r + \mathbf J_r^{-1}(\mathbf r)\,\boldsymbol\epsilon .
$$

The adjoint moves a tangent vector across a group element, and relates the two Jacobians:

$$
\mathbf X\operatorname{Exp}(\boldsymbol\xi) = \operatorname{Exp}(\operatorname{Ad}_{\mathbf X}\boldsymbol\xi)\,\mathbf X,
\qquad
\mathbf J_l(\boldsymbol\xi) = \operatorname{Ad}_{\operatorname{Exp}(\boldsymbol\xi)}\mathbf J_r(\boldsymbol\xi),
\qquad
\mathbf J_l(\boldsymbol\xi) = \mathbb I + \tfrac12\operatorname{ad}_{\boldsymbol\xi} + O(\lVert\boldsymbol\xi\rVert^2),
$$

with $\operatorname{ad}_{\boldsymbol\xi}\boldsymbol\eta = [\boldsymbol\xi, \boldsymbol\eta]$ the Lie bracket. Both are
block lower triangular, one block row per column of $\mathbf X$:

$$
\operatorname{Ad}_{\mathbf X} =
\begin{bmatrix}
\mathbf R & & \\
[\mathbf t_i]_\times\mathbf R & \mathbf R & \\
\vdots & & \ddots
\end{bmatrix},
\qquad
\operatorname{ad}_{\boldsymbol\xi} =
\begin{bmatrix}
[\boldsymbol\phi]_\times & & \\
[\boldsymbol\rho_i]_\times & [\boldsymbol\phi]_\times & \\
\vdots & & \ddots
\end{bmatrix},
$$

the second row standing for every column $i$. A translation of the world by $\mathbf t$ is the element
$\mathbf G = (\mathbb I, \mathbf 0, \mathbf t, \mathbf t, \dots, \mathbf t)$, acting by
$\mathbf X \mapsto \mathbf G\mathbf X$. The **integrated rotation matrices** are

$$
\boldsymbol\Gamma_n(\boldsymbol\omega, \delta t) = \sum_{q=0}^{\infty} \frac{\delta t^{\,q+n}}{(q+n)!}\,[\boldsymbol\omega]_\times^q ,
\qquad \boldsymbol\Gamma_0 = \operatorname{Exp}(\boldsymbol\omega\,\delta t), \quad \boldsymbol\Gamma_1 = \delta t\,\mathbf J_l(\boldsymbol\omega\,\delta t),
$$

the rotation over one step and its single, double and triple integrals for $n = 1, 2, 3$.

### Whitening and units

A residual $\mathbf r$ with covariance $\boldsymbol\Sigma = \mathbf L\mathbf L^\top$, $\mathbf L$ its lower Cholesky
factor, enters a window **whitened**: $\mathbf e = \mathbf L^{-1}\mathbf r$, its Jacobian $\mathbf L^{-1}$ times its
own, so that $\lVert\mathbf e\rVert^2 = \mathbf r^\top\boldsymbol\Sigma^{-1}\mathbf r$. $\boldsymbol\Sigma$ is never
inverted, and once a residual is whitened its weight lives in $\mathbf e$ and in the Jacobian and is not applied again.
The arrival cost is stored whitened.

A whitened residual is measured in standard deviations of its noise. A step $\delta\mathbf x_{s:k}$ of the whole window
is measured by its norm in the **window's metric**,

$$
n = \lVert\mathbf A\,\delta\mathbf x_{s:k}\rVert = \big(\delta\mathbf x_{s:k}^\top\,\boldsymbol\Lambda\,\delta\mathbf x_{s:k}\big)^{1/2},
\qquad \boldsymbol\Lambda = \mathbf A^\top\mathbf A ,
$$

with $\mathbf A$ the window's stacked whitened Jacobian: its length under the Gauss-Newton posterior covariance
$\boldsymbol\Lambda^{-1}$. By the Cauchy-Schwarz inequality, every linear function
$\boldsymbol\ell^\top\delta\mathbf x_{s:k}$ of the window's states moves by at most
$n\,(\boldsymbol\ell^\top\boldsymbol\Lambda^{-1}\boldsymbol\ell)^{1/2}$, that is $n$ times its posterior standard
deviation. Near a solution $n$ is therefore in **posterior standard deviations**, written $\sigma$; the stopping rules'
thresholds and the distances between solvers' solutions are in this unit.

### Symbols

| symbol | meaning |
| --- | --- |
| $N$, $k$, $s$ | horizon (a number of IMU intervals), newest sample, oldest state of the window $s = \max(0, k - N)$ |
| $\mathbf x_j$, $\mathbf x_{s:k}$ | the state at $t_j$; the window's states $(\mathbf x_s, \dots, \mathbf x_k)$ |
| $\delta t$ | the length $t_{j+1} - t_j$ of the interval at hand |
| $\mathcal C_j$; $\mathcal C'_j$ | the contacts the front end flags at $t_j$; the feet in Hartley's state at $t_j$ |
| $\mathcal K_j$; $\mathrm{stale}_j$ | the contacts whose kinematics the sample at $t_j$ uses; its joint sample repeats the previous one |
| $m$; $m_j$, $m'_j$ | the robot's contacts; the feet in Hartley's state at $t_j$, and in both $\mathbf x_j$ and $\mathbf x_{j+1}$ |
| ${}^{\mathcal B}\tilde{\mathbf a}_j$, ${}^{\mathcal B}\tilde{\boldsymbol\omega}_j$ | specific force and angular rate held over interval $j$, from $t_j$ to $t_{j+1}$ |
| ${}^{\mathcal B}\hat{\mathbf a}_j$, ${}^{\mathcal B}\hat{\boldsymbol\omega}_j$ | the same corrected by the biases of $\mathbf x_j$ |
| $\mathbf y_{i,j}$ | kinematic measurement of contact $i$ at $t_j$: the contact point relative to the IMU, in $\mathcal B_j$ |
| $\mathbf e^0$; $\mathbf e^{\mathrm f}_j$; $\mathbf e^{\mathrm y}_j$ | arrival cost (whitened); transition residual of interval $j$; kinematic residual of $\mathbf x_j$, stacked over $\mathcal K_j$ |
| $\mathbf Q_j$; $\mathbf Q^{\mathrm L}_j$; $\mathbf R_j$ | covariance of Bloesch's transition residual; of Hartley's; of the kinematic measurements stacked over $\mathcal K_j$ |
| $\boldsymbol\Sigma_a$, $\sigma_\omega^2$, $\sigma_{b_a}^2$, $\sigma_{b_\omega}^2$ | noise densities: accelerometer (diagonal in $\mathcal B$), gyroscope, and the two bias random walks |
| $\boldsymbol\Sigma_c^{\mathrm{st}}$, $\boldsymbol\Sigma_c^{\mathrm{sw}}$; $\sigma_c^2$ | Bloesch's slip densities in stance and swing (diagonal in $\mathcal B$); Hartley's stance slip density (isotropic) |
| $s_{i,j}$ | the front end's scale of the stance slip density of contact $i$ over interval $j$ |
| $\sigma_q^2$, $\boldsymbol\Sigma_{\mathrm{kin}}$ | variance of every joint encoder; kinematic-model covariance of one contact (diagonal in $\mathcal B$), per sample |
| $f_j$, $\pi$, $\mathbf r_j$ | Hartley's transition map, the projection on the feet of two consecutive states, the group part of the residual |
| $\boldsymbol\Phi_g$, $\boldsymbol\Phi^{\mathrm L}_j$, $\mathbf B_j$ | Hartley: transition of a left increment, of a body-frame error, the bias block of the latter |
| $\mathbf A^{\mathrm L}$, $\mathbf Q_c$ | Hartley: the body-frame error dynamics and noise density that define $\mathbf Q^{\mathrm L}_j$ |
| $\mathbf x^{\mathrm a}$, $\boldsymbol\xi_s$ | anchor of the arrival cost; the coordinates of $\mathbf x_s$ against it |
| $\mathbf W_0$, $\mathbf c_0$, $\mathbf S_0$ | square root and offset of the arrival cost; the selection of the coordinates it holds information on |
| $\mathbf L_0$, $\mathbf b_0$, $\gamma_0$ | the arrival's normal form: $\mathbf W_0^\top\mathbf W_0$, $\mathbf W_0^\top\mathbf c_0$, $\tfrac12\lVert\mathbf c_0\rVert^2$ |
| $\boldsymbol\phi$, $\psi$, $\boldsymbol\Xi$ | Bloesch's invariant arrival: the invariants, the heading, the Jacobian of its coordinates |
| $\mathbf e$, $\mathbf A$, $\boldsymbol\Lambda$ | the window's stacked whitened residuals, their Jacobian, the Gauss-Newton matrix $\mathbf A^\top\mathbf A$ |
| $\mathbf A_{\mathrm{FE}}$, $\mathbf F$ | $\mathbf A$ with Hartley's arrival rows kept at the anchor; the first-estimate condition $\mathbf A_{\mathrm{FE}}^\top\mathbf e$ |
| $\mathsf R_{jj}$, $\mathsf R_{j,j+1}$, $\mathbf d_j$ | blocks of the QR sweep's triangular factor, and its right-hand side |
| $\mathsf T_{11}$, $\mathsf T_{12}$, $\mathsf T_{22}$, $\mathbf t_1$, $\mathbf t_2$ | the same for the slide |
| $n$; $\varepsilon$ | a step's norm in the window's metric; the distance of a solution from a reference one, in $\sigma$ |
| $\mathbf U$, $\mathbf u_\psi$ | the unobservable directions of a state; the yaw column |
| $\mathbf z_l$, $\mathbf v_l$, $\mathbf s_l$, $\mathbf y_l$ | the window as an optimal control problem: scaled increment of node $l$, control, scale, stage residual |
| $[\cdot]_\times$; $\circ$ | skew matrix, $[\mathbf a]_\times\mathbf b = \mathbf a \times \mathbf b$; the entrywise product |
| $\lVert\mathbf e\rVert^2_{\mathbf M}$ | $\mathbf e^\top\mathbf M\,\mathbf e$ |

## The estimation problem

### The window and its residuals

At the newest sample $k$ the window holds the states from $s = \max(0, k - N)$ to $k$:

$$
\mathbf x_{s:k} = (\mathbf x_s, \mathbf x_{s+1}, \dots, \mathbf x_k), \qquad s = \max(0, k - N).
$$

The horizon $N$ counts IMU intervals; both estimators default to $N = 10$. A full window has $N + 1$ states, so on a
quadruped Bloesch's window has $27(N + 1)$ unknowns, 297 for $N = 10$, and Hartley's $\sum_j (15 + 3m_j)$, 231 for
$N = 10$ in a trot. Three kinds of residual enter the window:

- **the arrival cost** $\mathbf e^0(\mathbf x_s)$, already whitened: what everything before $t_s$ says about the oldest
  state ([The arrival cost](#the-arrival-cost));
- **one transition residual** $\mathbf e^{\mathrm f}_j(\mathbf x_j, \mathbf x_{j+1})$ per interval, $j = s, \dots, k-1$,
  with covariance $\mathbf Q_j$ in Bloesch's window and $\mathbf Q^{\mathrm L}_j$ in Hartley's ([Transition
  residuals](#transition-residuals));
- **one kinematic residual** $\mathbf e^{\mathrm y}_j(\mathbf x_j)$ per state whose sample measures a contact, stacked
  over the contacts $\mathcal K_j$ it measures, with covariance $\mathbf R_j$ ([Kinematic
  residuals](#kinematic-residuals)).

Whitened ([Whitening and units](#whitening-and-units)) and stacked, they form the window's residual vector $\mathbf e$,
and their Jacobians on the increments of the states form $\mathbf A$. A transition touches two consecutive states and
everything else touches one, so $\mathbf A$ is block bidiagonal, row group by row group, and the Gauss-Newton matrix
$\boldsymbol\Lambda = \mathbf A^\top\mathbf A$ is block tridiagonal. Nothing else enters: no foot velocity, ground
height, contact force or zero-velocity constraint, and the loss is Gaussian throughout. Both windows write the same
weighted sum of squares,

$$
J(\mathbf x_{s:k}) = \tfrac12\big\lVert\mathbf e^0(\mathbf x_s)\big\rVert^2 +
\tfrac12\sum_{j=s}^{k-1}\big\lVert\mathbf e^{\mathrm f}_j(\mathbf x_j, \mathbf x_{j+1})\big\rVert^2_{\mathbf Q_j^{-1}} +
\tfrac12\sum_{j=s}^{k}\big\lVert\mathbf e^{\mathrm y}_j(\mathbf x_j)\big\rVert^2_{\mathbf R_j^{-1}} ,
$$

with $\mathbf Q^{\mathrm L}_j$ in place of $\mathbf Q_j$ in Hartley's window, and a kinematic term only where the sample
measures a contact. They differ in what the estimate is.

### Bloesch's window is a cost

Bloesch's estimate minimizes $J$. Every Jacobian in $\mathbf A$ is the derivative of its residual at the current states,
the arrival's included ([The arrival cost](#the-arrival-cost)), so $\mathbf A^\top\mathbf e$ is the gradient of $J$ with
respect to the increments at the current states, and the estimate is a stationary point,

$$
\mathbf A(\mathbf x^\star_{s:k})^\top\,\mathbf e(\mathbf x^\star_{s:k}) = \mathbf 0 ,
$$

normally a minimum. The exact Hessian exists, $\nabla^2 J = \mathbf A^\top\mathbf A + \sum_l e_l\,\nabla^2 e_l$ over the
whitened residuals $e_l$, and Gauss-Newton drops its second term. It is positive definite at a minimum and indefinite at
a saddle point. With the invariant arrival ([Bloesch's arrival](#bloeschs-arrival-invariant-coordinates)) the B1 and
G1 windows have no saddle point, and neither Fatrop, which steps with the exact Hessian, nor acados, which takes full
Gauss-Newton steps without a line search, tests its result for one ([Fatrop's form](#fatrops-form); [acados's
form](#acadoss-form)). A cost also lets an iteration test its steps: Bloesch's Gauss-Newton retreats along a step that
did not contract ([Stopping rules](#stopping-rules)).

### Hartley's window is a first-estimate fixed point

Hartley's arrival keeps its Jacobian at its anchor: its rows in the Gauss-Newton system are $\mathbf W_0\mathbf S_0$,
the value of their derivative at the anchor, while their value $\mathbf W_0\mathbf S_0\boldsymbol\xi_s + \mathbf c_0$
follows the state. Write $\mathbf A_{\mathrm{FE}}$ for $\mathbf A$ with those rows, FE for first estimate. Every other
residual keeps its exact Jacobian. The estimate is the point where the Gauss-Newton step built with
$\mathbf A_{\mathrm{FE}}$ vanishes,

$$
\mathbf F(\mathbf x^\star_{s:k}) = \mathbf A_{\mathrm{FE}}(\mathbf x^\star_{s:k})^\top\,\mathbf e(\mathbf x^\star_{s:k}) = \mathbf 0 ,
$$

the **first-estimate fixed point**. $\mathbf F$ is not the gradient of $J$, nor of any other function, and its zero
differs from the minimizer of $J$ at second order in the distances of the solution and of the arrival's mean from the
anchor (derivation below). The window therefore has no cost: no merit function can test a step, and every solver of
Hartley's window takes its Gauss-Newton steps in full.

The reason is observability. The exact derivative of the arrival would let the window gain information on yaw that the
model does not contain, a little at every solve, and the slide would carry it into the next arrival; with the Jacobian
at the anchor, the window's information along the unobservable directions never grows ([Observability and
consistency](#observability-and-consistency)). The second-order offset is the price.

<details>
<summary>Why the first-estimate condition is not the gradient of any function</summary>

Hold every state but the oldest at its value, and write the oldest in the chart of the anchor,
$\mathbf X_s = \operatorname{Exp}(\mathbf z_X)\,\mathbf X^{\mathrm a}$ and
$\boldsymbol\theta_s = \boldsymbol\theta^{\mathrm a} + \mathbf z_\theta$, so that $\boldsymbol\xi_s = \mathbf z$ exactly
and the arrival's derivative in this chart is $\mathbf W_0\mathbf S_0$. A left increment $\delta\mathbf x$ at
$\mathbf x_s$ moves $\mathbf z_X$ to
$\operatorname{Log}(\operatorname{Exp}(\boldsymbol\delta)\operatorname{Exp}(\mathbf z_X))$, which is
$\mathbf z_X + \mathbf J_l^{-1}(\mathbf z_X)\boldsymbol\delta$ to first order, so

$$
\frac{\partial\mathbf z}{\partial\delta\mathbf x} = \mathbf M(\mathbf z) = \operatorname{blockDiag}\big(\mathbf J_l^{-1}(\mathbf z_X),\ \mathbb I_6\big).
$$

A residual with an exact Jacobian has
$\partial\mathbf e/\partial\delta\mathbf x = (\partial\mathbf e/\partial\mathbf z)\,\mathbf M$, while the arrival's rows
of $\mathbf A_{\mathrm{FE}}$ are $\mathbf W_0\mathbf S_0$, without $\mathbf M$. With $\mathbf g(\mathbf z)$ the gradient
of $J$ in the chart, the block of $\mathbf F$ on $\mathbf x_s$ is therefore

$$
\mathbf F_s = \mathbf M^\top\mathbf g + (\mathbb I - \mathbf M^\top)\,\mathbf S_0^\top\mathbf W_0^\top\mathbf e^0 ,
\qquad
\mathbf M^{-\top}\mathbf F_s = \mathbf g + (\mathbf M^{-\top} - \mathbb I)\,\mathbf S_0^\top\mathbf W_0^\top\mathbf e^0 .
$$

If $\mathbf F$ were the differential of some function $\Phi$ in the increments, $\mathbf M^{-\top}\mathbf F_s$ would be
the gradient of $\Phi$ in the chart, and its Jacobian would be symmetric. Since
$\mathbf M^{-1} = \operatorname{blockDiag}(\mathbf J_l(\mathbf z_X), \mathbb I_6)$ and
$\mathbf J_l(\mathbf z_X) = \mathbb I + \tfrac12\operatorname{ad}_{\mathbf z_X} + O(\lVert\mathbf z\rVert^2)$,

$$
\mathbf M^{-\top}\mathbf F_s = \mathbf g + \tfrac12\operatorname{blockDiag}\big(\operatorname{ad}_{\mathbf z_X}^\top,\ \mathbf 0\big)\,\mathbf S_0^\top\mathbf W_0^\top\mathbf e^0 + O\big(\lVert\mathbf z\rVert^2\,\lVert\mathbf e^0\rVert\big).
$$

For a vector $\mathbf w = (\mathbf w_\phi, \mathbf w_1, \mathbf w_2, \dots)$ of the group's tangent,
$\operatorname{ad}_{\mathbf z}^\top\mathbf w$ is linear in $\mathbf z$, and the block form of $\operatorname{ad}$ in
[Lie tools](#lie-tools) gives it as $\mathbf N(\mathbf w)\,\mathbf z$ with

$$
\mathbf N(\mathbf w) =
\begin{bmatrix}
[\mathbf w_\phi]_\times & [\mathbf w_1]_\times & [\mathbf w_2]_\times & \cdots \\
[\mathbf w_1]_\times & \mathbf 0 & & \\
[\mathbf w_2]_\times & & \mathbf 0 & \\
\vdots & & & \ddots
\end{bmatrix},
\qquad \mathbf N(\mathbf w)^\top = -\mathbf N(\mathbf w) .
$$

At the anchor, $\mathbf z = \mathbf 0$ and $\mathbf S_0^\top\mathbf W_0^\top\mathbf e^0 = \mathbf S_0^\top\mathbf b_0$,
with $\mathbf b_0 = \mathbf W_0^\top\mathbf c_0$ ([The arrival cost](#the-arrival-cost)). The Jacobian of
$\mathbf M^{-\top}\mathbf F_s$ there is the symmetric Hessian of $J$ plus the skew-symmetric
$\tfrac12\operatorname{blockDiag}(\mathbf N(\mathbf w), \mathbf 0)$, $\mathbf w$ the group part of
$\mathbf S_0^\top\mathbf b_0$: it is not symmetric as soon as the arrival's offset has a component on the group, which a
slide gives it in general. The same second term separates the fixed point from the minimizer of $J$. It is the product
of $\mathbf z$ and of the arrival's gradient $\mathbf S_0^\top(\mathbf L_0\mathbf S_0\mathbf z + \mathbf b_0)$, and both
factors are of the order of the distances of $\mathbf x_s$ and of the arrival's mean from the anchor.

</details>

### The window as a posterior

In the Gaussian approximation $J$ is the negative log-posterior of the window given every measurement up to $t_k$: the
arrival is the distribution of $\mathbf x_s$ given everything before $t_s$, the transitions are the process model, and
the kinematic terms are the measurements from $t_s$ to $t_k$. Each piece of information appears exactly once; the
measurement at $t_s$ is inside the window and must not also be in the arrival, or it would be counted twice. Bloesch's
first arrival is the one deliberate exception: it holds the first sample's kinematics, weakly ([The first
arrivals](#the-first-arrivals)). The newest state $\mathbf x^\star_k$ is the estimate; the older states are smoothed,
since they also use later measurements.

Read linearly, the window is a Kalman smoother. For a linear Gaussian model its minimizer is the Rauch-Tung-Striebel
smoother's estimate of its $N + 1$ states given everything up to $t_k$, and its newest state and covariance are the
Kalman filter's at $t_k$, for every $N$ ([Checking against the filters](#checking-against-the-filters)). The QR sweep
that solves a Gauss-Newton step is that filter and smoother, run on the window linearized at the iterate ([How the
custom Gauss-Newton iterates](#how-the-custom-gauss-newton-iterates)).

The window only looks back: what a sample adds reads that sample and the ones before it, the contact flags, the slip
densities and the rule for a repeated joint sample included ([Kinematic residuals](#kinematic-residuals), [Contacts in
the window](#contacts-in-the-window)), so an online estimator solves each window as soon as its sample arrives.

## Transition residuals

Both models hold one IMU reading constant over each interval: the raw sample nearest the interval's middle once the
IMU's lag behind the joint clock is removed, or, for an IMU read with the joints, the reading of $t_j$; a repeated IMU
sample is held as read, a repeat of the previous reading, never interpolated. Both correct the reading with the biases
of the state at the start of the interval, which are unknowns of the window:

$$
{}^{\mathcal B}\hat{\mathbf a}_j = {}^{\mathcal B}\tilde{\mathbf a}_j - \mathbf b_{a,j},
\qquad
{}^{\mathcal B}\hat{\boldsymbol\omega}_j = {}^{\mathcal B}\tilde{\boldsymbol\omega}_j - \mathbf b_{\omega,j}.
$$

Each model's discrete transition is part of the model, not a numerical scheme: its residual, the residual's Jacobians
and its covariance are exact for it, and the model's filter propagates with the same transition. A more accurate
integration would define another model, with another covariance and other Jacobians. The continuous-time models and the
noise densities are on [Contact-aided (invariant) EKF](contact_aided_ekf.md): the noise densities in
[section 2](contact_aided_ekf.md#sec-2), the continuous-time models in [section 3](contact_aided_ekf.md#sec-3), and each
filter's process noise in [sections 4](contact_aided_ekf.md#sec-4) and [5](contact_aided_ekf.md#sec-5).

### Bloesch's transition

**The discrete transition.** Position, velocity and the foot slip use the attitude at the start of the step: the paper
neglects how the attitude turns within one step for these. One step of the noiseless model moves $\mathbf x_j$ to

$$
\begin{aligned}
\bar{\mathbf p}_{b,j+1} &= \mathbf p_{b,j} + \delta t\,\mathbf v_{b,j} + \tfrac12\delta t^2\big({}^{\mathcal W}\mathbf R_{\mathcal B_j}\,{}^{\mathcal B}\hat{\mathbf a}_j + \mathbf g\big), \\
\bar{\mathbf v}_{b,j+1} &= \mathbf v_{b,j} + \delta t\,\big({}^{\mathcal W}\mathbf R_{\mathcal B_j}\,{}^{\mathcal B}\hat{\mathbf a}_j + \mathbf g\big), \\
{}^{\mathcal W}\bar{\mathbf R}_{\mathcal B_{j+1}} &= {}^{\mathcal W}\mathbf R_{\mathcal B_j}\operatorname{Exp}\big({}^{\mathcal B}\hat{\boldsymbol\omega}_j\,\delta t\big), \\
\bar{\mathbf p}_{c_i,j+1} &= \mathbf p_{c_i,j}, \qquad \bar{\mathbf b}_{a,j+1} = \mathbf b_{a,j}, \qquad \bar{\mathbf b}_{\omega,j+1} = \mathbf b_{\omega,j},
\end{aligned}
$$

where $\operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_j\,\delta t)$ is the gyroscope's estimate of
${}^{\mathcal B_j}\mathbf R_{\mathcal B_{j+1}}$, how the body turned during the step.

**The residual.** It compares $\mathbf x_{j+1}$ with this prediction, seen from the body at $t_j$:

$$
\begin{aligned}
\mathbf e^{p}_j &= ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\big(\mathbf p_{b,j+1} - \mathbf p_{b,j} - \delta t\,\mathbf v_{b,j} - \tfrac12\delta t^2\mathbf g\big) - \tfrac12\delta t^2\,{}^{\mathcal B}\hat{\mathbf a}_j, \\
\mathbf e^{v}_j &= ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\big(\mathbf v_{b,j+1} - \mathbf v_{b,j} - \delta t\,\mathbf g\big) - \delta t\,{}^{\mathcal B}\hat{\mathbf a}_j, \\
\mathbf e^{\theta}_j &= \operatorname{Log}\Big(\operatorname{Exp}\big({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t\big)^\top\,({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\,{}^{\mathcal W}\mathbf R_{\mathcal B_{j+1}}\Big), \\
\mathbf e^{c_i}_j &= ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\big(\mathbf p_{c_i,j+1} - \mathbf p_{c_i,j}\big), \qquad i = 1, \dots, m, \\
\mathbf e^{b_a}_j &= \mathbf b_{a,j+1} - \mathbf b_{a,j}, \qquad \mathbf e^{b_\omega}_j = \mathbf b_{\omega,j+1} - \mathbf b_{\omega,j},
\end{aligned}
$$

stacked as $\mathbf e^{\mathrm f}_j \in \mathbb R^{15+3m}$ in the order
$(p, v, \theta, c_1, \dots, c_m, b_a, b_\omega)$:

- **$\mathbf e^{p}_j$, $\mathbf e^{v}_j$** compare the change of position and velocity, corrected for gravity and seen
  from the body at $t_j$, with what the accelerometer integrated;
- **$\mathbf e^{\theta}_j$** compares the rotation of the body during the step,
  $({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top{}^{\mathcal W}\mathbf R_{\mathcal B_{j+1}}$, with the gyroscope's
  estimate of it;
- **$\mathbf e^{c_i}_j$** is how far foot $i$ moved, seen from the body; it is there for every foot, in stance or not;
- **$\mathbf e^{b_a}_j$, $\mathbf e^{b_\omega}_j$** are the bias random-walk steps.

Rotating the $p$, $v$ and $c_i$ rows back to the world gives the familiar world-frame residual,
$\mathbf T_j\,\mathbf e^{\mathrm f}_j = \mathbf x_{j+1} \boxminus \bar{\mathbf x}_{j+1}$ with
$\mathbf T_j = \operatorname{blockDiag}({}^{\mathcal W}\mathbf R_{\mathcal B_j}, {}^{\mathcal W}\mathbf R_{\mathcal B_j}, \mathbb I_3, {}^{\mathcal W}\mathbf R_{\mathcal B_j}, \dots, {}^{\mathcal W}\mathbf R_{\mathcal B_j}, \mathbb I_3, \mathbb I_3)$:
the two carry the same information at the linearization point. The body-frame form is used for two reasons: its
covariance below does not depend on the attitude, and it is invariant under the motions the sensors cannot see, which
keeps yaw unobservable inside the solver ([Observability and consistency](#observability-and-consistency)).

**The covariance.** To first order in the noise the residual is Gaussian with covariance $\mathbf Q_j$, symmetric, whose
upper blocks are listed below; every block not listed is zero:

| block | value |
| --- | --- |
| $p\,p$ | $\tfrac13\delta t^3\,\boldsymbol\Sigma_a + \tfrac1{20}\delta t^5\sigma_{b_a}^2\,\mathbb I_3$ |
| $p\,v$ | $\tfrac12\delta t^2\,\boldsymbol\Sigma_a + \tfrac18\delta t^4\sigma_{b_a}^2\,\mathbb I_3$ |
| $v\,v$ | $\delta t\,\boldsymbol\Sigma_a + \tfrac13\delta t^3\sigma_{b_a}^2\,\mathbb I_3$ |
| $p\,b_a$ | $-\tfrac16\delta t^3\sigma_{b_a}^2\,\mathbb I_3$ |
| $v\,b_a$ | $-\tfrac12\delta t^2\sigma_{b_a}^2\,\mathbb I_3$ |
| $\theta\,\theta$ | $\delta t\,\sigma_\omega^2\,\mathbb I_3 + \sigma_{b_\omega}^2\big(\boldsymbol\Gamma_3 + \boldsymbol\Gamma_3^\top\big)$ |
| $\theta\,b_\omega$ | $-\sigma_{b_\omega}^2\,\boldsymbol\Gamma_2^\top$ |
| $c_i\,c_i$ | $\delta t\,\boldsymbol\Sigma_{c_i,j}$ |
| $b_a\,b_a$ | $\delta t\,\sigma_{b_a}^2\,\mathbb I_3$ |
| $b_\omega\,b_\omega$ | $\delta t\,\sigma_{b_\omega}^2\,\mathbb I_3$ |

$\boldsymbol\Gamma_n$ is evaluated at $({}^{\mathcal B}\hat{\boldsymbol\omega}_j, \delta t)$. The accelerometer density
is a diagonal $\boldsymbol\Sigma_a$ in the body frame, in B1's calibrated noise for this model
$\operatorname{diag}(0.21, 9.6, 247) \times 10^{-3}\ \mathrm{m^2/s^3}$; the closed form stays the exact discretization
with it, because this noise enters through the attitude at the start of the step, while the gyroscope and the two bias
densities stay isotropic. The B1 values on this page are its calibrated noise, each model's own
([Calibration](calibration.md)). The slip density of foot $i$ over interval $j$ follows the stance rule of [Contacts
in the window](#contacts-in-the-window): the stance density scaled by the front end,
$s_{i,j}\boldsymbol\Sigma_c^{\mathrm{st}}$, if the foot is flagged in contact at both ends, and
$\boldsymbol\Sigma_c^{\mathrm{sw}}$, large and finite, otherwise. Every entry is the variance that white noise
accumulates through integrators over one step: accelerometer noise integrated once is velocity noise
$\delta t\,\boldsymbol\Sigma_a$, twice it is position noise $\tfrac13\delta t^3\boldsymbol\Sigma_a$, and the two are
strongly correlated. The whole matrix whitens the whole residual; weighting the rows separately would be a different
model.

> **This is the paper's process noise, in the body frame.**
>
> The world-frame residual $\mathbf T_j\mathbf e^{\mathrm f}_j$ has covariance $\mathbf T_j\mathbf Q_j\mathbf T_j^\top$:
> $\mathbf Q_j$ with the position, velocity and foot rows and columns rotated by
> ${}^{\mathcal W}\mathbf R_{\mathcal B_j}$. It is the matrix the paper prints below its Eq. (44), with the
> accelerometer's density
> ${}^{\mathcal W}\mathbf R_{\mathcal B_j}\boldsymbol\Sigma_a({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top$: the exact
> discretization of a model in which position and velocity see the attitude error frozen at the start of the step. The
> integral of the full continuous error dynamics would add blocks that couple the gyroscope noise into position and
> velocity, a slightly different model.

**Evaluated once.** $\mathbf Q_j$ depends on the state only through the gyroscope bias in
${}^{\mathcal B}\hat{\boldsymbol\omega}_j$. It is evaluated once, when $\mathbf x_{j+1}$ is added, at the solved
estimate of $\mathbf x_j$, and its whitener is kept for the life of the factor. Every weight of the window is then
fixed, and the objective is an ordinary weighted least-squares problem, without the derivative of a weight or a
$\tfrac12\log\det\mathbf Q_j$ term, which a weight re-evaluated at each iterate would need to be a consistent objective.

**Jacobians.** With the shorthands

$$
\Delta\mathbf p_j = \mathbf p_{b,j+1} - \mathbf p_{b,j} - \delta t\,\mathbf v_{b,j} - \tfrac12\delta t^2\mathbf g, \qquad
\Delta\mathbf v_j = \mathbf v_{b,j+1} - \mathbf v_{b,j} - \delta t\,\mathbf g, \qquad
\Delta\mathbf p_{c_i,j} = \mathbf p_{c_i,j+1} - \mathbf p_{c_i,j},
$$

${}^{\mathcal B_j}\mathbf R_{\mathcal W} = ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top$,
${}^{\mathcal B_{j+1}}\mathbf R_{\mathcal B_j} = ({}^{\mathcal W}\mathbf R_{\mathcal B_{j+1}})^\top\,{}^{\mathcal W}\mathbf R_{\mathcal B_j}$
and $\mathbf e^\theta$ short for $\mathbf e^\theta_j$, the non-zero blocks of the Jacobian of $\mathbf e^{\mathrm f}_j$
are

| residual | with respect to $\delta\mathbf x_j$ | with respect to $\delta\mathbf x_{j+1}$ |
| --- | --- | --- |
| $\mathbf e^{p}_j$ | $\delta\mathbf p_b$: $-{}^{\mathcal B_j}\mathbf R_{\mathcal W}$; $\delta\mathbf v_b$: $-\delta t\,{}^{\mathcal B_j}\mathbf R_{\mathcal W}$; $\delta\boldsymbol\theta$: $[{}^{\mathcal B_j}\mathbf R_{\mathcal W}\Delta\mathbf p_j]_\times$; $\delta\mathbf b_a$: $\tfrac12\delta t^2\,\mathbb I_3$ | $\delta\mathbf p_b$: ${}^{\mathcal B_j}\mathbf R_{\mathcal W}$ |
| $\mathbf e^{v}_j$ | $\delta\mathbf v_b$: $-{}^{\mathcal B_j}\mathbf R_{\mathcal W}$; $\delta\boldsymbol\theta$: $[{}^{\mathcal B_j}\mathbf R_{\mathcal W}\Delta\mathbf v_j]_\times$; $\delta\mathbf b_a$: $\delta t\,\mathbb I_3$ | $\delta\mathbf v_b$: ${}^{\mathcal B_j}\mathbf R_{\mathcal W}$ |
| $\mathbf e^{\theta}_j$ | $\delta\boldsymbol\theta$: $-\mathbf J_r^{-1}(\mathbf e^\theta)\,{}^{\mathcal B_{j+1}}\mathbf R_{\mathcal B_j}$; $\delta\mathbf b_\omega$: $\delta t\,\mathbf J_l^{-1}(\mathbf e^\theta)\,\mathbf J_r({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)$ | $\delta\boldsymbol\theta$: $\mathbf J_r^{-1}(\mathbf e^\theta)$ |
| $\mathbf e^{c_i}_j$ | $\delta\mathbf p_{c_i}$: $-{}^{\mathcal B_j}\mathbf R_{\mathcal W}$; $\delta\boldsymbol\theta$: $[{}^{\mathcal B_j}\mathbf R_{\mathcal W}\Delta\mathbf p_{c_i,j}]_\times$ | $\delta\mathbf p_{c_i}$: ${}^{\mathcal B_j}\mathbf R_{\mathcal W}$ |
| $\mathbf e^{b_a}_j$, $\mathbf e^{b_\omega}_j$ | $\delta\mathbf b_a$, $\delta\mathbf b_\omega$: $-\mathbb I_3$ | $\delta\mathbf b_a$, $\delta\mathbf b_\omega$: $\mathbb I_3$ |

The attitude columns of the $p$, $v$ and foot rows come from
$({}^{\mathcal W}\mathbf R_{\mathcal B_j}\operatorname{Exp}(\delta\boldsymbol\theta))^\top \approx (\mathbb I - [\delta\boldsymbol\theta]_\times)({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top$
and $-[\delta\boldsymbol\theta]_\times\mathbf a = [\mathbf a]_\times\delta\boldsymbol\theta$.

<details>
<summary>Derivation of the rotation row</summary>

Write
$\mathbf E = \operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)^\top({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top{}^{\mathcal W}\mathbf R_{\mathcal B_{j+1}}$,
so that $\mathbf e^\theta = \operatorname{Log}(\mathbf E)$.

- Perturbing $\mathbf x_{j+1}$ multiplies $\mathbf E$ on the right by
  $\operatorname{Exp}(\delta\boldsymbol\theta_{j+1})$, hence $\mathbf J_r^{-1}(\mathbf e^\theta)$.
- Perturbing $\mathbf x_j$ inserts $\operatorname{Exp}(-\delta\boldsymbol\theta_j)$ after the gyroscope rotation, a left
  multiplication of $\mathbf E$ by
  $\operatorname{Exp}(-\operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)^\top\delta\boldsymbol\theta_j)$.
  This gives
  $-\mathbf J_l^{-1}(\mathbf e^\theta)\operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)^\top$, and
  $\mathbf J_l^{-1}(\mathbf e^\theta) = \mathbf J_r^{-1}(\mathbf e^\theta)\mathbf E^\top$ turns it into
  $-\mathbf J_r^{-1}(\mathbf e^\theta)\,{}^{\mathcal B_{j+1}}\mathbf R_{\mathcal B_j}$.
- Perturbing the gyroscope bias changes the gyroscope rotation to
  $\operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)\operatorname{Exp}(-\delta t\,\mathbf J_r({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)\,\delta\mathbf b_\omega)$,
  a left multiplication of $\mathbf E$ by $\operatorname{Exp}(\delta t\,\mathbf J_r\,\delta\mathbf b_\omega)$, hence
  $\delta t\,\mathbf J_l^{-1}(\mathbf e^\theta)\mathbf J_r({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)$.

</details>

Where the residual is zero, as at a freshly propagated state, these blocks reduce to
$\mathbf T_j^\top[-\mathbf F_j,\ \mathbb I]$, with $\mathbf F_j$ the Jacobian of the discrete transition with respect to
$\delta\mathbf x_j$: the EKF's transition matrix. Away from zero every entry that depends on the residual matters: the
factors $\mathbf J_r^{-1}(\mathbf e^\theta)$ and $\mathbf J_l^{-1}(\mathbf e^\theta)$, and the attitude columns of the
$p$, $v$ and foot rows, which are those of $-\mathbf T_j^\top\mathbf F_j$ plus $[\mathbf e^p_j]_\times$,
$[\mathbf e^v_j]_\times$ and $[\mathbf e^{c_i}_j]_\times$, since
${}^{\mathcal B_j}\mathbf R_{\mathcal W}\Delta\mathbf p_j = \mathbf e^p_j + \tfrac12\delta t^2\,{}^{\mathcal B}\hat{\mathbf a}_j$,
${}^{\mathcal B_j}\mathbf R_{\mathcal W}\Delta\mathbf v_j = \mathbf e^v_j + \delta t\,{}^{\mathcal B}\hat{\mathbf a}_j$
and ${}^{\mathcal B_j}\mathbf R_{\mathcal W}\Delta\mathbf p_{c_i,j} = \mathbf e^{c_i}_j$. A Jacobian taken as
$\mathbf T_j^\top[-\mathbf F_j,\ \mathbb I]$ at every iterate makes Gauss-Newton converge to a point that does not
minimize $J$. The reference Gauss-Newton takes these blocks as the automatic derivatives of the residual; the custom
kernel writes them as in the table.

### Hartley's transition

**The discrete transition.** Integrating the noiseless model exactly, with the reading held and the bias of
$\mathbf x_j$ held over the interval, moves $\mathbf x_j$ to

$$
\begin{aligned}
f_j(\mathbf X_j, \boldsymbol\theta_j):\quad
{}^{\mathcal W}\bar{\mathbf R}_{\mathcal B_{j+1}} &= {}^{\mathcal W}\mathbf R_{\mathcal B_j}\boldsymbol\Gamma_0, \\
\bar{\mathbf v}_{b,j+1} &= \mathbf v_{b,j} + {}^{\mathcal W}\mathbf R_{\mathcal B_j}\boldsymbol\Gamma_1\,{}^{\mathcal B}\hat{\mathbf a}_j + \mathbf g\,\delta t, \\
\bar{\mathbf p}_{b,j+1} &= \mathbf p_{b,j} + \delta t\,\mathbf v_{b,j} + {}^{\mathcal W}\mathbf R_{\mathcal B_j}\boldsymbol\Gamma_2\,{}^{\mathcal B}\hat{\mathbf a}_j + \tfrac12\mathbf g\,\delta t^2, \\
\bar{\mathbf p}_{c_i,j+1} &= \mathbf p_{c_i,j},
\end{aligned}
$$

with $\boldsymbol\Gamma_n = \boldsymbol\Gamma_n({}^{\mathcal B}\hat{\boldsymbol\omega}_j, \delta t)$ and the biases
unchanged. The map factors into group operations,
$f_j(\mathbf X) = \mathbf D_j\,\mathcal S_{\delta t}(\mathbf X)\,\boldsymbol\Upsilon_j$: gravity
$\mathbf D_j = (\mathbb I, \mathbf g\,\delta t, \tfrac12\mathbf g\,\delta t^2, \mathbf 0, \dots)$, the body-frame IMU
increment
$\boldsymbol\Upsilon_j = (\boldsymbol\Gamma_0, \boldsymbol\Gamma_1{}^{\mathcal B}\hat{\mathbf a}_j, \boldsymbol\Gamma_2{}^{\mathcal B}\hat{\mathbf a}_j, \mathbf 0, \dots)$
and the shift
$\mathcal S_{\delta t}(\mathbf X) = ({}^{\mathcal W}\mathbf R_{\mathcal B}, \mathbf v_b, \mathbf p_b + \delta t\,\mathbf v_b, \mathbf p_{c_i}, \dots)$,
which preserves products. Two consequences are used throughout:

$$
\begin{aligned}
f_j\big(\operatorname{Exp}(\boldsymbol\delta)\,\mathbf X, \boldsymbol\theta\big) &= \operatorname{Exp}(\boldsymbol\Phi_g\boldsymbol\delta)\,f_j(\mathbf X, \boldsymbol\theta) && \text{exactly}, \\
f_j(\mathbf X, \boldsymbol\theta + \delta\boldsymbol\theta) &\approx f_j(\mathbf X, \boldsymbol\theta)\,\operatorname{Exp}(\mathbf B_j\,\delta\boldsymbol\theta) && \text{to first order},
\end{aligned}
$$

where

- **$\boldsymbol\Phi_g$** is constant: $\mathbb I$ on the diagonal, $[\mathbf g]_\times\delta t$ from attitude to
  velocity, $\tfrac12[\mathbf g]_\times\delta t^2$ from attitude to position and $\delta t\,\mathbb I$ from velocity to
  position; it is $\operatorname{Ad}_{\mathbf D_j}$ composed with the shift's action on a tangent vector;
- **$\mathbf B_j$** is the bias block of $\boldsymbol\Phi^{\mathrm L}_j$ defined below: how a bias change moves the end
  of the step, seen from the body at the end of the step. Its foot rows are zero.

**The residual.** Only the feet in the state at both ends take part: let $\pi$ keep the velocity, the position and the
feet in $\mathcal C'_j \cap \mathcal C'_{j+1}$, in a fixed order, and drop the other columns. $\pi$ preserves products.
With $m'_j$ those feet,

$$
\mathbf r_j = \operatorname{Log}\Big(f_j\big(\pi\mathbf X_j, \boldsymbol\theta_j\big)^{-1}\,\pi\mathbf X_{j+1}\Big) \in \mathbb R^{9 + 3m'_j},
\qquad
\mathbf e^{\mathrm f}_j = \big(\mathbf r_j,\ \boldsymbol\theta_{j+1} - \boldsymbol\theta_j\big) \in \mathbb R^{15 + 3m'_j}.
$$

$\mathbf r_j$ is the right perturbation that takes the prediction to $\pi\mathbf X_{j+1}$: its rotation part is the
rotation of the body from the predicted attitude to the actual one, and its translation parts are the velocity, position
and foot differences rotated into the predicted body frame and multiplied by $\mathbf J_l^{-1}$ of the rotation part,
the identity to first order. The world form
$\operatorname{Log}(\pi\mathbf X_{j+1}\,f_j(\pi\mathbf X_j, \boldsymbol\theta_j)^{-1})$ carries the same information at
a zero residual, with covariance
$\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf F}, \mathbb I_6)\,\mathbf Q^{\mathrm L}_j\,\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf F}, \mathbb I_6)^\top$
at the prediction $\mathbf F$. The body form is used for the same two reasons as Bloesch's: its covariance depends on
the state only through the bias, so it can be fixed once, and it is invariant under the unobservable motions, where the
world form is only equivariant ([Observability and consistency](#observability-and-consistency)).

**The covariance.** To first order in the noise, the residual is Gaussian with the covariance that the continuous noise
accumulates over one step, written in the body frame at the end of the step. In these coordinates the linearized error
dynamics have constant coefficients over the step,

$$
\mathbf A^{\mathrm L} =
\begin{bmatrix}
-[{}^{\mathcal B}\hat{\boldsymbol\omega}_j]_\times & \mathbf 0 & \mathbf 0 & \mathbf 0 & -\mathbb I_3 & \mathbf 0 \\
-[{}^{\mathcal B}\hat{\mathbf a}_j]_\times & -[{}^{\mathcal B}\hat{\boldsymbol\omega}_j]_\times & \mathbf 0 & \mathbf 0 & \mathbf 0 & -\mathbb I_3 \\
\mathbf 0 & \mathbb I_3 & -[{}^{\mathcal B}\hat{\boldsymbol\omega}_j]_\times & \mathbf 0 & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & -[{}^{\mathcal B}\hat{\boldsymbol\omega}_j]_\times & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0
\end{bmatrix},
\qquad
\mathbf Q_c = \operatorname{blockDiag}\big(\sigma_\omega^2\mathbb I_3,\ \boldsymbol\Sigma_a,\ \mathbf 0_3,\ s_{i_1,j}\sigma_c^2\mathbb I_3, \dots, s_{i_{m'_j},j}\sigma_c^2\mathbb I_3,\ \sigma_{b_\omega}^2\mathbb I_3,\ \sigma_{b_a}^2\mathbb I_3\big),
$$

with block columns $(R, v, p, \text{feet}, b_\omega, b_a)$, the foot row repeated for every foot, and
$i_1, \dots, i_{m'_j}$ the feet of $\mathcal C'_j \cap \mathcal C'_{j+1}$. The accelerometer's density is a diagonal
$\boldsymbol\Sigma_a$, as in Bloesch's model; the gyroscope and bias densities are isotropic, and so is each foot's slip
density, the stance density $\sigma_c^2$ scaled by the front end ([Contacts in the window](#contacts-in-the-window)).
The transition of a body-frame error and the covariance are

$$
\boldsymbol\Phi^{\mathrm L}_j = \exp(\mathbf A^{\mathrm L}\delta t), \qquad
\mathbf Q^{\mathrm L}_j = \int_0^{\delta t}\exp(\mathbf A^{\mathrm L}\tau)\,\mathbf Q_c\,\exp(\mathbf A^{\mathrm L}\tau)^\top\mathrm d\tau ,
$$

and one matrix exponential gives both, Van Loan's method:

$$
\exp\left(\begin{bmatrix} -\mathbf A^{\mathrm L} & \mathbf Q_c \\ \mathbf 0 & (\mathbf A^{\mathrm L})^\top \end{bmatrix}\delta t\right)
= \begin{bmatrix} \ast & \mathbf E_{12} \\ \mathbf 0 & \mathbf E_{22} \end{bmatrix},
\qquad
\boldsymbol\Phi^{\mathrm L}_j = \mathbf E_{22}^\top, \qquad \mathbf Q^{\mathrm L}_j = \mathbf E_{22}^\top\mathbf E_{12},
$$

symmetrized afterwards. The feet need no exponential: their rows couple to nothing, so each contributes the block
$s_{i,j}\sigma_c^2\delta t\,\mathbb I_3$ to $\mathbf Q^{\mathrm L}_j$, uncorrelated with every other block, and
$\boldsymbol\Gamma_0^\top$ to $\boldsymbol\Phi^{\mathrm L}_j$. The base and the biases form a $15 \times 15$ system with
a $30 \times 30$ Van Loan matrix. The bias block of $\boldsymbol\Phi^{\mathrm L}_j$, rows $(R, v, p, \text{feet})$ and
columns $(b_\omega, b_a)$, is the $\mathbf B_j$ above. This is the exact process noise of the invariant EKF on the same
model, which uses it in world coordinates at its prior. The approximation of the paper's experiments,
$\boldsymbol\Phi^{\mathrm L}_j\mathbf Q_c(\boldsymbol\Phi^{\mathrm L}_j)^\top\delta t$, has the rank of $\mathbf Q_c$,
three less than full, and cannot weight a residual.

**Evaluated once, and differentiated at the iterate.** $\mathbf Q^{\mathrm L}_j$ depends on the state only through the
biases in the corrected readings. It is evaluated once, when the factor is created, at the bias of the solved estimate
of $\mathbf x_j$ and with the interval's scales $s_{i,j}$, and its whitener is kept for the life of the factor, for the
same reason as Bloesch's. The block $\mathbf B_j$ inside the Jacobian, in contrast, is part of the residual's
derivative and is evaluated at the current iterate. It is the automatic derivative of the residual, exact at every step
angle $\lVert{}^{\mathcal B}\hat{\boldsymbol\omega}_j\rVert\delta t$, so no solver needs to guard the rate.

**Jacobians.** Write $\mathbf F_j = f_j(\pi\mathbf X_j, \boldsymbol\theta_j)$ for the prediction, so
$\mathbf r_j = \operatorname{Log}(\mathbf F_j^{-1}\pi\mathbf X_{j+1})$. The increments of $\mathbf X_j$ and
$\mathbf X_{j+1}$ enter through the components that $\pi$ keeps, and the columns of the feet that $\pi$ drops are zero.
The non-zero blocks are

| residual | with respect to $\delta\mathbf x_j$ | with respect to $\delta\mathbf x_{j+1}$ |
| --- | --- | --- |
| $\mathbf r_j$ | $\boldsymbol\delta$: $-\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}\boldsymbol\Phi_g$; $\delta\boldsymbol\theta$: $-\mathbf J_l^{-1}(\mathbf r_j)\,\mathbf B_j$ | $\boldsymbol\delta$: $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}$ |
| $\boldsymbol\theta_{j+1} - \boldsymbol\theta_j$ | $\delta\boldsymbol\theta$: $-\mathbb I_6$ | $\delta\boldsymbol\theta$: $\mathbb I_6$ |

with $\mathbf J_r^{-1}$, $\mathbf J_l^{-1}$ those of $SE_{2+m'_j}(3)$ and
$\operatorname{Ad}^{-1}_{\mathbf X} = \operatorname{Ad}_{\mathbf X^{-1}}$.

<details>
<summary>Derivation of the transition Jacobians</summary>

- Perturbing $\mathbf X_{j+1}$ on the left inserts $\operatorname{Exp}(\boldsymbol\delta)$ before $\pi\mathbf X_{j+1}$:
  $\mathbf F_j^{-1}\operatorname{Exp}(\boldsymbol\delta)\,\pi\mathbf X_{j+1} = \mathbf F_j^{-1}\pi\mathbf X_{j+1}\operatorname{Exp}(\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}\boldsymbol\delta)$,
  a right multiplication of $\operatorname{Exp}(\mathbf r_j)$, hence
  $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}^{-1}_{\pi\mathbf X_{j+1}}$.
- Perturbing $\mathbf X_j$ moves the prediction to
  $\operatorname{Exp}(\boldsymbol\Phi_g\boldsymbol\delta)\,\mathbf F_j$, so its inverse gains
  $\operatorname{Exp}(-\boldsymbol\Phi_g\boldsymbol\delta)$ in front of $\pi\mathbf X_{j+1}$: again a right
  multiplication, by
  $\operatorname{Exp}(-\operatorname{Ad}^{-1}_{\pi\mathbf X_{j+1}}\boldsymbol\Phi_g\boldsymbol\delta)$.
- Perturbing the bias moves the prediction to $\mathbf F_j\operatorname{Exp}(\mathbf B_j\delta\boldsymbol\theta)$, so
  the residual's argument gains $\operatorname{Exp}(-\mathbf B_j\delta\boldsymbol\theta)$ on the left, hence
  $-\mathbf J_l^{-1}(\mathbf r_j)\mathbf B_j$.

</details>

At a zero residual, as at a freshly propagated state, $\mathbf J_r^{-1} = \mathbf J_l^{-1} = \mathbb I$, and multiplying
the rows of $\mathbf r_j$ by $\operatorname{Ad}_{\pi\mathbf X_{j+1}}$ gives
$[-\boldsymbol\Phi_g,\ -\operatorname{Ad}_{\pi\mathbf X_{j+1}}\mathbf B_j \mid \mathbb I]$: the invariant EKF's
transition matrix in world coordinates, with a constant group block. Away from a zero residual both factors
$\mathbf J_r^{-1}(\mathbf r_j)$ and $\mathbf J_l^{-1}(\mathbf r_j)$ matter; dropping them makes Gauss-Newton converge to
a point that does not solve the window's equations. The reference Gauss-Newton takes these blocks as automatic
derivatives of $\mathbf r_j$; the custom kernel writes them in closed form, in its own increments ([The custom C++
kernel](#the-custom-c-kernel)).

## Kinematic residuals

### The stacked residual

Forward kinematics turns the measured joint angles into the position of each contact relative to the IMU, in body
coordinates; the state predicts the same vector as the world offset from base to foot, rotated into the body
([Contact-aided (invariant) EKF, section 2](contact_aided_ekf.md#sec-2)). Each contact $i$ that the sample at $t_j$ uses
contributes

$$
\mathbf e^{\mathrm y}_{i,j} = \mathbf y_{i,j} - ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\big(\mathbf p_{c_i,j} - \mathbf p_{b,j}\big),
$$

in both families. The contacts of one sample are weighted jointly: their residuals are stacked into
$\mathbf e^{\mathrm y}_j = (\mathbf e^{\mathrm y}_{i,j})_{i \in \mathcal K_j}$, in ascending contact order, with the
covariance of the stacked measurements

$$
\mathbf R_j = \sigma_q^2\,\mathbf J_j\mathbf J_j^\top + \mathbb I_{\lvert\mathcal K_j\rvert} \otimes \boldsymbol\Sigma_{\mathrm{kin}},
\qquad
\mathbf J_j = \begin{bmatrix} \partial\mathrm{fk}_{i_1}/\partial\mathbf q \\ \vdots \end{bmatrix}_{\tilde{\mathbf q}_j},
$$

each row block the Jacobian of one contact's forward kinematics at the measured angles, taken over every joint of the
robot, with zero columns for the joints off the chain from the IMU frame to that contact. $\sigma_q^2$ is one encoder
variance for every joint, and $\boldsymbol\Sigma_{\mathrm{kin}}$ a kinematic-model covariance, diagonal in
$\mathcal B$, added in both families. B1's calibrated values are $\sigma_q^2 = 1.8 \times 10^{-8}\ \mathrm{rad^2}$
and $\boldsymbol\Sigma_{\mathrm{kin}} = \operatorname{diag}(0.18, 22.7, 0.28) \times 10^{-7}\ \mathrm{m^2}$ in Bloesch's
model, $1.1 \times 10^{-9}\ \mathrm{rad^2}$ and $\operatorname{diag}(0.083, 11.0, 0.0016) \times 10^{-7}\ \mathrm{m^2}$
in Hartley's. The off-diagonal
blocks $\sigma_q^2\,\mathbf J_{\mathrm{fk},i}\mathbf J_{\mathrm{fk},l}^\top$ vanish when two chains share no joint, as
on a quadruped with the IMU on the trunk, and $\mathbf R_j$ is then the block diagonal of the per-contact covariances; a
joint shared by two chains, a humanoid's waist under a torso IMU for instance, correlates their measurements, and the
joint whitening keeps that correlation. $\mathbf R_j$ is evaluated at the measured angles, so it depends on the
measurement only and never changes during a solve. It is a per-sample covariance, not a density. A state whose sample
uses no contact has no kinematic residual.

**Which contacts a sample uses.** The contact front end flags a set $\mathcal C_j$ per sample ([Contact](contact.md)),
and a joint sample that repeats the previous one exactly in every joint, $\mathrm{stale}_j$, is not a new measurement:
using it would count one measurement twice.

- **Bloesch's window** measures every contact, in stance or not, at every sample, except at a repeated joint sample,
  which is dropped for every contact flagged in contact there and kept for a contact that swings, whose foot is a state
  of its own: $i \in \mathcal K_j$ exactly when $\neg(\mathrm{stale}_j \wedge i \in \mathcal C_j)$. The rule reads the
  sample's own flags only.
- **Hartley's window** measures, at a fresh joint sample, the feet in $\mathcal C_j$: those it corrects and those it
  adds there ([Contacts in the window](#contacts-in-the-window)); at a repeated joint sample it measures none. A foot
  added with a noise correlated with that of another foot measured at the same sample is taken, where the invariant EKF
  refuses the addition.

### Jacobians in each family

**Bloesch's window.** With
${}^{\mathcal B}\mathbf r_{b,c_i} = ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top(\mathbf p_{c_i,j} - \mathbf p_{b,j})$,
the residual of contact $i$ has three non-zero blocks, on $\delta\mathbf x_j$ only:

$$
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\delta\mathbf p_b} = ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top, \qquad
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\delta\boldsymbol\theta} = -\big[{}^{\mathcal B}\mathbf r_{b,c_i}\big]_\times, \qquad
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\delta\mathbf p_{c_i}} = -({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top ,
$$

the attitude column from
$({}^{\mathcal W}\mathbf R_{\mathcal B_j}\operatorname{Exp}(\delta\boldsymbol\theta))^\top \approx (\mathbb I - [\delta\boldsymbol\theta]_\times)({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top$.

**Hartley's window.** Under a left increment the residual changes exactly as

$$
\mathbf e^{\mathrm y}_{i,j}\big(\operatorname{Exp}(\boldsymbol\delta)\mathbf X_j\big) = \mathbf e^{\mathrm y}_{i,j}(\mathbf X_j) - ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\mathbf J_r(\boldsymbol\delta_R)\big(\boldsymbol\delta_{c_i} - \boldsymbol\delta_p\big),
$$

because the rotation $\operatorname{Exp}(\boldsymbol\delta_R)$ turns base and foot alike and
$\operatorname{Exp}(-\boldsymbol\delta_R)\mathbf J_l(\boldsymbol\delta_R) = \mathbf J_r(\boldsymbol\delta_R)$. Its only
non-zero blocks are therefore

$$
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\boldsymbol\delta_p} = ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top, \qquad
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\boldsymbol\delta_{c_i}} = -({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top,
$$

at any point: there is no attitude column, as rotating the whole state about the world origin does not change the
body-frame vector from base to foot. Multiplied by ${}^{\mathcal W}\mathbf R_{\mathcal B_j}$, the residual is the
invariant EKF's innovation
${}^{\mathcal W}\mathbf R_{\mathcal B_j}\mathbf y_{i,j} - (\mathbf p_{c_i,j} - \mathbf p_{b,j})$, whose Jacobian at a
zero residual is a constant, the filter's measurement matrix up to the signs of its error and its residual, and whose
covariance is ${}^{\mathcal W}\mathbf R_{\mathcal B}\,\mathbf R_{i,j}({}^{\mathcal W}\mathbf R_{\mathcal B})^\top$ for
the per-contact block $\mathbf R_{i,j}$. The cost is the same; the body form keeps a fixed weight.

### Two linearizations of a corrected contact

In Hartley's window a kinematic residual is linearized in one of two ways.

- **At the current iterate**, the default: value and Jacobian are re-evaluated at every iterate, in the solve and in the
  slide. This is the window's problem, which every solver takes.
- **As the linear model of the step that corrected it**, used only to check the window against the invariant EKF. When a
  state is added, the residual of each foot it corrects, not of a foot it adds, is frozen at the warm start
  $\mathbf x_{\mathrm{lin}}$ of that state, with $\mathbf e_0 = \mathbf e^{\mathrm y}_{i,j}(\mathbf x_{\mathrm{lin}})$
  and $\mathbf J_0$ its Jacobian there. Wherever it is evaluated afterwards, in the solve as in the slide, its value is
  $\mathbf e_0 + \mathbf J_0\,(\mathbf x_j \boxminus \mathbf x_{\mathrm{lin}})$ and its Jacobian $\mathbf J_0$. At the
  warm start both equal the exact ones, so the first Gauss-Newton step is unchanged; after it,
  $\mathbf x_j \boxminus \mathbf x_{\mathrm{lin}}$ is that step's increment, and the residual carries into the slide the
  linearization the filter's correction used. [Checking against the filters](#checking-against-the-filters) shows that
  this makes the window at $N = 0$ equal to the invariant EKF, step by step. Only the reference Gauss-Newton solves
  this variant.

## The arrival cost

### Square-root and normal forms

The arrival cost carries everything the window no longer contains: a Gaussian on the oldest state that summarizes every
measurement and transition before $t_s$. It is stored in square-root information form, around a fixed linearization
point, the **anchor** $\mathbf x^{\mathrm a}$, the estimate of $\mathbf x_s$ when the cost was formed:

$$
\mathbf e^0(\mathbf x_s) = \mathbf W_0\,\mathbf S_0\,\boldsymbol\xi_s + \mathbf c_0 ,
$$

where

- **$\boldsymbol\xi_s$** are the family's coordinates of $\mathbf x_s$ against the anchor, zero at the anchor;
- **$\mathbf S_0$** selects the coordinates the cost holds information on: all of them in Bloesch's window, and in
  Hartley's all but the feet that touched down at $t_s$, which have no past yet;
- **$\mathbf W_0$** and **$\mathbf c_0$** are the square root and the offset that the marginalization produces ([Sliding
  the window](#sliding-the-window)).

Its **normal form** is the quadratic it stands for:

$$
\tfrac12\lVert\mathbf e^0\rVert^2 = \tfrac12\,\boldsymbol\xi^\top\mathbf L_0\,\boldsymbol\xi + \mathbf b_0^\top\boldsymbol\xi + \gamma_0,
\qquad \boldsymbol\xi = \mathbf S_0\boldsymbol\xi_s, \qquad
\mathbf L_0 = \mathbf W_0^\top\mathbf W_0, \quad \mathbf b_0 = \mathbf W_0^\top\mathbf c_0, \quad \gamma_0 = \tfrac12\lVert\mathbf c_0\rVert^2 .
$$

$\mathbf L_0$ is the arrival's information matrix and $-\mathbf b_0$ its information vector. A square root is unique
only up to an orthogonal transformation of its rows, so $\mathbf W_0$ and $\mathbf c_0$ depend on the factorization that
produced them; $\mathbf L_0$ and $\mathbf b_0$ do not, and comparisons between solvers use them. The arrival
alone is smallest where $\mathbf L_0\boldsymbol\xi + \mathbf b_0 = \mathbf 0$, which is generally not the anchor,
$\boldsymbol\xi = \mathbf 0$: dropping $\mathbf c_0$ would move the prior's mean. The full matrix is kept: its
off-diagonal blocks, base against feet, velocity against biases, are information, and a diagonal approximation is not
even conservative, losing information along some directions and inventing it along others, a common shift of the base
and every foot for instance.

### Bloesch's arrival: invariant coordinates

Bloesch's arrival holds its Gaussian on $\mathbf x_s$ in $16 + 3m$ coordinates that set the unobservable directions
apart, for the reason given in [Observability and consistency](#the-arrival-anchor-and-invariant-coordinates):

$$
\boldsymbol\xi_s = \big(\boldsymbol\phi(\mathbf x_s) - \boldsymbol\phi(\mathbf x^{\mathrm a}),\ \ \mathbf p_{b,s} - \mathbf p^{\mathrm a}_b,\ \ \psi_s - \psi^{\mathrm a}\big) \in \mathbb R^{16+3m},
$$

where $\boldsymbol\phi$ collects the $12 + 3m$ quantities that a world translation and a rotation about the vertical
leave unchanged, the up direction, the velocity and the contacts relative to the base, all in $\mathcal B$, and the
biases:

$$
\boldsymbol\phi(\mathbf x) = \big({}^{\mathcal B}\mathbf R_{\mathcal W}\,\mathbf e_z,\ \ {}^{\mathcal B}\mathbf R_{\mathcal W}\,\mathbf v_b,\ \ {}^{\mathcal B}\mathbf r_{b,c_1}, \dots, {}^{\mathcal B}\mathbf r_{b,c_m},\ \ \mathbf b_a,\ \ \mathbf b_\omega\big).
$$

The last coordinate is the heading of the body's $x$ axis against the anchor's. With $(r_{11}, r_{21})$ the horizontal
part of the first column of ${}^{\mathcal W}\mathbf R_{\mathcal B_s}$ and $(r^{\mathrm a}_{11}, r^{\mathrm a}_{21})$ the
anchor's,

$$
\psi_s - \psi^{\mathrm a} = \operatorname{atan2}\big(r^{\mathrm a}_{11}r_{21} - r^{\mathrm a}_{21}r_{11},\ \ r^{\mathrm a}_{11}r_{11} + r^{\mathrm a}_{21}r_{21}\big),
$$

the angle from the anchor's horizontal heading to the state's, positive for a turn about $\mathbf e_z$, smooth through
zero and never wrapped, and defined while the body's $x$ axis is not vertical. The arrival's Jacobian is the exact
derivative at the current $\mathbf x_s$, $\mathbf W_0\,\boldsymbol\Xi(\mathbf x_s)$, the rows of
$\boldsymbol\Xi = \partial\boldsymbol\xi_s/\partial\delta\mathbf x_s$ being

$$
\begin{aligned}
\delta\big({}^{\mathcal B}\mathbf R_{\mathcal W}\mathbf e_z\big) &= \big[{}^{\mathcal B}\mathbf R_{\mathcal W}\mathbf e_z\big]_\times\delta\boldsymbol\theta, \\
\delta\big({}^{\mathcal B}\mathbf R_{\mathcal W}\mathbf v_b\big) &= \big[{}^{\mathcal B}\mathbf R_{\mathcal W}\mathbf v_b\big]_\times\delta\boldsymbol\theta + {}^{\mathcal B}\mathbf R_{\mathcal W}\,\delta\mathbf v_b, \\
\delta\,{}^{\mathcal B}\mathbf r_{b,c_i} &= \big[{}^{\mathcal B}\mathbf r_{b,c_i}\big]_\times\delta\boldsymbol\theta + {}^{\mathcal B}\mathbf R_{\mathcal W}\big(\delta\mathbf p_{c_i} - \delta\mathbf p_b\big), \\
\delta\psi &= \frac{r_{11}\,\delta r_{21} - r_{21}\,\delta r_{11}}{r_{11}^2 + r_{21}^2},
\qquad (\delta r_{11}, \delta r_{21}) \text{ the first two entries of } -{}^{\mathcal W}\mathbf R_{\mathcal B_s}[\mathbf e_x]_\times\delta\boldsymbol\theta,
\end{aligned}
$$

with $\mathbf e_x = [1, 0, 0]^\top$, and identities on $\delta\mathbf b_a$, $\delta\mathbf b_\omega$ and
$\delta\mathbf p_b$. The anchor only offsets $\psi$, so $\boldsymbol\Xi$ depends on $\mathbf x_s$ alone. It has full
column rank, $15 + 3m$: the up direction is a unit vector, so the rows of $\boldsymbol\phi$ have rank $11 + 3m$, and the
last four rows complete them. Its first $12 + 3m$ rows annihilate the unobservable directions at every point, and its
last four are invertible on them: along those directions only position and heading move, and the window carries exactly
the prior's information on them however far $\mathbf x_s$ moves from its anchor. $\mathbf W_0$ is
$(15 + 3m) \times (16 + 3m)$; at the anchor, $\mathbf W_0\boldsymbol\Xi(\mathbf x^{\mathrm a})$ is the square root that
the marginalization gives on the increment of the anchor ([Bloesch's arrival after the
slide](#bloeschs-arrival-after-the-slide)), so that there the arrival is the marginalized quadratic, and a Gauss-Newton
step from the anchor is that quadratic's.

The arrival's Jacobian follows the iterate, every Jacobian of the window is the derivative of its residual, and
**Bloesch's window is a cost**, whose stationary points are Gauss-Newton's fixed points.

### Hartley's arrival: the Jacobian at the anchor

Hartley's coordinates are the left increment from the anchor, with the anchor's feet:

$$
\boldsymbol\xi_s = \mathbf x_s \boxminus \mathbf x^{\mathrm a} = \big(\boldsymbol\xi_{s,X},\ \boldsymbol\theta_s - \boldsymbol\theta^{\mathrm a}\big),
\qquad
\boldsymbol\xi_{s,X} = \operatorname{Log}\big(\mathbf X_s(\mathbf X^{\mathrm a})^{-1}\big) = (\boldsymbol\xi_R, \boldsymbol\xi_v, \boldsymbol\xi_p, \boldsymbol\xi_{c_i}, \dots).
$$

The exact derivative of $\boldsymbol\xi_s$ with respect to a left increment of $\mathbf x_s$ is
$\operatorname{blockDiag}(\mathbf J_l^{-1}(\boldsymbol\xi_{s,X}), \mathbb I_6)$. The window uses its value at the
anchor, the identity:

$$
\frac{\partial\mathbf e^0}{\partial\delta\mathbf x_s} = \mathbf W_0\,\mathbf S_0 ,
$$

a first-estimate Jacobian for the arrival only, while the value $\mathbf W_0\mathbf S_0\boldsymbol\xi_s + \mathbf c_0$
follows the state. It is what the invariant EKF does: after each correction the filter keeps its covariance as the
covariance of the error about the corrected estimate, without a factor $\mathbf J_l$. The consequence is that
**Hartley's window is not a cost** ([The estimation problem](#the-estimation-problem)). With the exact derivative in
place of the identity the window would be a cost, and it would gain information on yaw ([Observability and
consistency](#observability-and-consistency)).

### The first arrivals

**Bloesch's window** starts from the EKF's prior. Its anchor $\mathbf m_0$ holds the base and the biases of the
initial prior, and places each foot at the kinematics of the first sample,
$\mathbf p_{c_i} = \mathbf p_{b,0} + {}^{\mathcal W}\mathbf R_{\mathcal B_0}\mathbf y_{i,0}$. Its covariance is the
prior's on the base and the biases, and on every foot, uncorrelated, $\sigma^2_{\mathrm{f}}\mathbb I_3$ with

$$
\sigma^2_{\mathrm{f}} = \max\Big(\sigma^2_{\mathrm{foot}},\ \kappa\,\max_i\lVert\mathbf y_{i,0}\rVert^2\,\max\sigma_\theta^2\Big),
$$

$\max\sigma_\theta^2$ the largest attitude variance of the prior, and $\sigma^2_{\mathrm{foot}} = 1\ \mathrm{m^2}$,
$\kappa = 100$ for the B1 robot. With $\mathbf P_0 = \mathbf L\mathbf L^\top$ that whole covariance,
$\mathbf W_0 = \mathbf L^{-1}\boldsymbol\Xi^+$ with $\boldsymbol\Xi$ at $\mathbf m_0$ ($\mathbf L^{-1}$ the prior's
square root on the increment at $\mathbf m_0$; $\boldsymbol\Xi^+$ in [Bloesch's arrival after the
slide](#bloeschs-arrival-after-the-slide)) and $\mathbf c_0 = \mathbf 0$. The kinematic residual of the first sample
stays in the window, so $\mathbf y_{i,0}$ also enters the feet's prior, through the anchor, weighted by
$1/\sigma^2_{\mathrm f}$. The floor makes that variance at least $\kappa$ times what the attitude's uncertainty alone
gives a foot at the lever arm $\lVert\mathbf y_{i,0}\rVert$, so that the prior holds the first kinematics only weakly:
the EKF's "prior without $\mathbf y_0$". It is the one piece of information the window counts twice, weakly, and it
makes one Gauss-Newton step at $N = 0$ the Kalman update of that prior exactly ([Checking against the
filters](#checking-against-the-filters)).

**Hartley's window** starts from the initial prior on the base and the biases, 15 coordinates. Its anchor is the prior
mean without contacts, $\mathbf W_0 = \mathbf L^{-1}$ with $\mathbf P_0 = \mathbf L\mathbf L^\top$ the prior covariance
in left increments, and $\mathbf c_0 = \mathbf 0$. The feet in contact at the first sample are then placed by their
kinematics, at $\mathbf p_{b,0} + {}^{\mathcal W}\mathbf R_{\mathcal B_0}\mathbf y_{i,0}$, and enter the anchor without
a prior: $\mathbf S_0$ skips their coordinates, and their kinematic residuals, in the window, place them exactly once. A
prior that holds feet is refused. A prior given in Bloesch's error, the attitude perturbed on the right,
${}^{\mathcal W}\mathbf R_{\mathcal B} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\operatorname{Exp}(\delta\boldsymbol\theta)$,
and every vector additively, is mapped to left increments by the first-order map $\mathbf M$ at its mean,

$$
\boldsymbol\delta_R = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\boldsymbol\theta, \qquad
\boldsymbol\delta_v = \delta\mathbf v_b + [\hat{\mathbf v}_b]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\boldsymbol\theta, \qquad
\boldsymbol\delta_p = \delta\mathbf p_b + [\hat{\mathbf p}_b]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\boldsymbol\theta,
$$

the biases reordered, so that $\mathbf P_0 = \mathbf M\mathbf P\mathbf M^\top$. Copying the covariance entry by entry
would be wrong wherever the velocity or the position is away from zero: the attitude's uncertainty appears in those
blocks through the lever arms. In this map $\delta\boldsymbol\theta$ is Bloesch's attitude increment; Hartley's bias
increment does not enter it, the biases being only reordered.

## Solving one window

Four solvers take the same windows: the reference Gauss-Newton in Python, the custom C++ kernel, and Fatrop and acados
through their Python interfaces, CasADi for Fatrop and acados_template for acados. The reference is the benchmark the
others are held to, and the kernel is the one a robot runs. This section states how each one poses and iterates a
window, and what it reaches; [The window solvers](solvers.md) holds their code and settings.

### Gauss-Newton on the manifold and on the group

Gauss-Newton linearizes every factor at the current iterate $\mathbf x^{(i)}_{s:k}$, with the increments at zero,
$\mathbf x_j = \mathbf x^{(i)}_j \boxplus \delta\mathbf x_j$: each factor gives its whitened residual and its Jacobians
on the increments of the one or two states it touches. Two Jacobians are not taken at the iterate: Hartley's arrival
keeps $\mathbf W_0\mathbf S_0$, and, in the check against the invariant EKF only, a corrected contact keeps the Jacobian
of its frozen linear model ([Kinematic residuals](#kinematic-residuals)). Stacked, the factors give the linear model of
the window,

$$
\tfrac12\big\lVert\mathbf e + \mathbf A\,\delta\mathbf x_{s:k}\big\rVert^2,
\qquad\text{minimized where}\qquad
\boldsymbol\Lambda\,\delta\mathbf x_{s:k} = -\mathbf A^\top\mathbf e, \quad \boldsymbol\Lambda = \mathbf A^\top\mathbf A ,
$$

the normal equations, which are never formed. Every state then moves by its full increment:

$$
\text{Bloesch:}\quad \mathbf p_b \leftarrow \mathbf p_b + \delta\mathbf p_b,\ \dots,\quad
{}^{\mathcal W}\mathbf R_{\mathcal B} \leftarrow {}^{\mathcal W}\mathbf R_{\mathcal B}\operatorname{Exp}(\delta\boldsymbol\theta);
\qquad
\text{Hartley:}\quad \mathbf X \leftarrow \operatorname{Exp}(\boldsymbol\delta)\,\mathbf X,\quad \boldsymbol\theta \leftarrow \boldsymbol\theta + \delta\boldsymbol\theta .
$$

There is no Levenberg-Marquardt damping, and no line search except Bloesch's retreat ([Stopping
rules](#stopping-rules)). The weights do not move during a solve: each transition's whitener was fixed when it was
created, each kinematic whitener depends on the measured angles only, and the arrival is fixed by the slide. The
iteration starts from a warm start: the previous window's solution for the states it shares, and for the new state the
discrete transition from the one before, which makes its transition residual zero, with each foot Hartley's window adds
at $\mathbf p_b + {}^{\mathcal W}\mathbf R_{\mathcal B}\mathbf y_{i,k}$, which makes its kinematic residual zero.

### How the custom Gauss-Newton iterates

The reference Gauss-Newton and the custom kernel solve the linear model by one sweep of QR factorizations along the
chain of states, from the oldest to the newest, then a back substitution from the newest to the oldest.

**The sweep.** Node $j$ gathers the rows carried from node $j - 1$, none at the oldest node, and the factors whose first
state is $j$: the arrival at the oldest node, the kinematic residual of $\mathbf x_j$ and the transition to
$\mathbf x_{j+1}$. With the columns of $\delta\mathbf x_j$, then of $\delta\mathbf x_{j+1}$, then the residual, one
Householder QR factorization gives

$$
\begin{bmatrix} \mathbf A_{jj} & \mathbf A_{j,j+1} & \mathbf e_j \end{bmatrix} = \mathbf O_j
\begin{bmatrix}
\mathsf R_{jj} & \mathsf R_{j,j+1} & \mathbf d_j \\
\mathbf 0 & \bar{\mathsf R}_{j+1} & \bar{\mathbf d}_{j+1} \\
\mathbf 0 & \mathbf 0 & \ast
\end{bmatrix},
$$

with $\mathbf O_j$ orthogonal and $\mathsf R_{jj}$, $\bar{\mathsf R}_{j+1}$ upper triangular; the carried rows have
zeros in the columns of $\delta\mathbf x_{j+1}$. The block row $(\bar{\mathsf R}_{j+1}, \bar{\mathbf d}_{j+1})$ is
carried to node $j + 1$, and the entries marked $\ast$ are what the linear model cannot reduce. The newest node has no
next node: its rows reduce to $[\mathsf R_{kk}\ \ \mathbf d_k]$. Every node's pivots are tested: if the smallest
$\lvert(\mathsf R_{jj})_{ll}\rvert$ is not above $10^{-10}$ times the largest, node $j$ is not determined by the factors
that touch it, and the sweep fails.

**The back substitution.**

$$
\delta\mathbf x_k = -\mathsf R_{kk}^{-1}\mathbf d_k, \qquad
\delta\mathbf x_j = -\mathsf R_{jj}^{-1}\big(\mathbf d_j + \mathsf R_{j,j+1}\,\delta\mathbf x_{j+1}\big), \quad j = k-1, \dots, s .
$$

**What it gives.** The block upper bidiagonal $\mathsf R$ is a square root of the Gauss-Newton matrix,
$\mathsf R^\top\mathsf R = \boldsymbol\Lambda$: up to the signs of its rows it is the transpose of the block-tridiagonal
Cholesky factor of $\boldsymbol\Lambda$, obtained without forming $\boldsymbol\Lambda$, whose condition number is the
square of $\mathbf A$'s. The work is linear in $N$. The step's norm in the window's metric and the decrease of $J$ that
the linear model predicts are

$$
n = \lVert\mathbf A\,\delta\mathbf x_{s:k}\rVert = \Big(\sum_{j=s}^{k}\lVert\mathbf d_j\rVert^2\Big)^{1/2},
\qquad
J(\mathbf x^{(i)}) - \tfrac12\big\lVert\mathbf e + \mathbf A\,\delta\mathbf x_{s:k}\big\rVert^2 = \tfrac12 n^2 ,
$$

and the newest state's block of the inverse is read off the last diagonal block,

$$
\big[\boldsymbol\Lambda^{-1}\big]_{kk} = \big(\mathsf R_{kk}^\top\mathsf R_{kk}\big)^{-1}.
$$

This holds for the newest node only: an older node's block of $\boldsymbol\Lambda^{-1}$ would need the rest of the
inverse. A row order other than the sweep's, or rows whitened by another square root of the same covariance, change
$\mathsf R$ only by the signs of its rows, since $\mathsf R^\top\mathsf R = \mathbf A^\top\mathbf A$ does not change and
the Cholesky factor is unique.

<details>
<summary>Derivation of the step, its norm and the newest covariance</summary>

Embedded in the whole stack of rows, the orthogonal factors $\mathbf O_j$ of the sweep compose into one orthogonal
$\mathbf O$ with

$$
\mathbf O^\top\begin{bmatrix} \mathbf A & \mathbf e \end{bmatrix} = \begin{bmatrix} \mathsf R & \mathbf d \\ \mathbf 0 & \boldsymbol\rho \end{bmatrix},
$$

$\mathsf R$ block upper bidiagonal with the blocks $\mathsf R_{jj}$ and $\mathsf R_{j,j+1}$, $\mathbf d$ stacking the
$\mathbf d_j$, and $\boldsymbol\rho$ every entry marked $\ast$. Orthogonal transformations preserve norms, so

$$
\lVert\mathbf e + \mathbf A\,\delta\mathbf x\rVert^2 = \lVert\mathsf R\,\delta\mathbf x + \mathbf d\rVert^2 + \lVert\boldsymbol\rho\rVert^2 .
$$

With every $\mathsf R_{jj}$ invertible, the minimizer solves $\mathsf R\,\delta\mathbf x = -\mathbf d$, block row by
block row from the last, which is the back substitution, and the minimum is $\lVert\boldsymbol\rho\rVert^2$. Also
$\mathbf A^\top\mathbf A = \mathsf R^\top\mathsf R$ and $\mathbf A^\top\mathbf e = \mathsf R^\top\mathbf d$. At the
step, $\lVert\mathbf A\,\delta\mathbf x\rVert = \lVert\mathsf R\,\delta\mathbf x\rVert = \lVert\mathbf d\rVert$, and
since $\lVert\mathbf e\rVert^2 = \lVert\mathbf d\rVert^2 + \lVert\boldsymbol\rho\rVert^2$ the model's decrease is
$\tfrac12\lVert\mathbf d\rVert^2$. Finally $\boldsymbol\Lambda^{-1} = \mathsf R^{-1}\mathsf R^{-\top}$, and the last
block row of the block upper triangular $\mathsf R^{-1}$ is $(\mathbf 0, \dots, \mathbf 0, \mathsf R_{kk}^{-1})$, so
$[\boldsymbol\Lambda^{-1}]_{kk} = \mathsf R_{kk}^{-1}\mathsf R_{kk}^{-\top}$.

</details>

**The sweep is a filter, the back substitution a smoother.** The carried pair
$(\bar{\mathsf R}_{j+1}, \bar{\mathbf d}_{j+1})$ is the square-root information of $\mathbf x_{j+1}$ given every factor
of the states $s$ to $j$: for any $\delta\mathbf x_{j+1}$,
$\lVert\bar{\mathsf R}_{j+1}\delta\mathbf x_{j+1} + \bar{\mathbf d}_{j+1}\rVert^2$ is the least those factors' squared
residuals can be over $\delta\mathbf x_s, \dots, \delta\mathbf x_j$, up to a constant. Eliminating node $j$ is therefore
the prediction of a square-root information filter across interval $j$, and stacking the kinematic rows of node $j + 1$
is its update; at the newest node, $\mathsf R_{kk}$ is the filter's square-root information of $\mathbf x_k$ given
everything in the window, which is why the newest covariance costs nothing more. The back substitution is the
Rauch-Tung-Striebel smoother's backward pass in square-root form. One Gauss-Newton step is thus one filter and smoother
pass over the window linearized at the iterate. A backward pass of differential dynamic programming performs the same
elimination from the other end of the chain.

### The custom C++ kernel

The custom kernel holds the whole estimator step in C++: the window, its slide and its working frame, every factor in
closed form, and the iteration above under the same stopping rules, comparison by comparison; its steps, step norms and
solutions are the reference's to rounding. The contact rule and the covariance of the kinematics stay outside it: each
sample comes with what the rule decided, the stance and use flags of Bloesch's window or the contact events of
Hartley's, with the interval's slip scales and with that covariance. Its buffers have a fixed maximum size and nothing
is allocated in its loop; each Gauss-Newton step is one sweep of unblocked Householder QR factorizations, in place. It
holds Bloesch's window with the invariant arrival, and Hartley's with the arrival's Jacobian at its anchor and the
kinematics linearized at the iterate. Four things differ in form.

- **Closed forms.** Every residual and Jacobian is written out, as in the tables of this page, where the reference takes
  its Jacobians as the automatic derivatives of the residuals. $\mathbf Q^{\mathrm L}_j$ and $\mathbf B_j$ are summed as
  series ([Numerical notes](#numerical-notes)).
- **Hartley's window in body increments.** The kernel moves a state on the right,
  $\mathbf X \leftarrow \mathbf X\operatorname{Exp}(\mathbf d)$ and
  $\boldsymbol\theta \leftarrow \boldsymbol\theta + \delta\boldsymbol\theta$. Since
  $\mathbf X\operatorname{Exp}(\mathbf d) = \operatorname{Exp}(\operatorname{Ad}_{\mathbf X}\mathbf d)\,\mathbf X$, the
  body increment is the left one in other coordinates, $\boldsymbol\delta = \operatorname{Ad}_{\mathbf X}\mathbf d$, one
  invertible linear map per state. A Gauss-Newton step does not depend on such a change of variables: the columns of
  $\mathbf A$ are multiplied by $\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf X_j}, \mathbb I_6)$, the solution
  by its inverse, and the retraction gives the same states, so the steps, their norms and the fixed point are the same.
  In these coordinates the Jacobians no longer see the pose:

  $$
  \frac{\partial\mathbf r_j}{\partial\mathbf d_{j+1}} = \mathbf J_r^{-1}(\mathbf r_j), \qquad
  \frac{\partial\mathbf r_j}{\partial\mathbf d_j} = -\mathbf J_l^{-1}(\mathbf r_j)\,\boldsymbol\Phi^{\mathrm L}_g, \qquad
  \frac{\partial\mathbf r_j}{\partial\delta\boldsymbol\theta_j} = -\mathbf J_l^{-1}(\mathbf r_j)\,\mathbf B_j, \qquad
  \frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\mathbf d_j} = \big[-[\mathbf h_{i,j}]_\times\ \ \mathbf 0\ \ \mathbb I_3\ \ \cdots\ \ -\mathbb I_3\ \ \cdots\big],
  $$

  with $\boldsymbol\Phi^{\mathrm L}_g$ the group block of $\boldsymbol\Phi^{\mathrm L}_j$,
  $\mathbf h_{i,j} = {}^{\mathcal B}\mathbf r_{b,c_i}$ at $t_j$, the columns of the kinematic row in the order
  $(R, v, p)$ and then $-\mathbb I_3$ in the column of foot $i$. The arrival keeps its value, written with the anchor's
  adjoint, $\mathbf e^0 = \tilde{\mathbf W}_0\mathbf S_0\boldsymbol\eta_s + \mathbf c_0$, where
  $\boldsymbol\eta_s = (\operatorname{Log}((\mathbf X^{\mathrm a})^{-1}\mathbf X_s), \boldsymbol\theta_s - \boldsymbol\theta^{\mathrm a})$
  and
  $\tilde{\mathbf W}_0 = \mathbf W_0\,\mathbf S_0\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf X^{\mathrm a}}, \mathbb I_6)\,\mathbf S_0^\top$,
  and its Jacobian kept at the anchor becomes
  $\tilde{\mathbf W}_0\mathbf S_0\operatorname{blockDiag}(\operatorname{Ad}_{(\mathbf X^{\mathrm a})^{-1}\mathbf X_s}, \mathbb I_6)$
  on $(\mathbf d_s, \delta\boldsymbol\theta_s)$. $\tilde{\mathbf W}_0$ does not change when the window is translated, so
  the kernel takes the first arrival's whitener in the world, where the prior is given, and keeps it through every move
  of the working frame. The pivots are tested in these coordinates, at the same threshold.
- **Rows.** A node's rows come in the order carried rows or arrival, kinematics, transition; Hartley's transition rows
  are those of the base and the biases, then those of the feet. The transitions are whitened by blocks: Hartley's by the
  $15 \times 15$ factor of the base-and-bias block of $\mathbf Q^{\mathrm L}_j$ and one scalar
  $(s_{i,j}\sigma_c^2\delta t)^{-1/2}$ on each foot, which no other block correlates with; Bloesch's by three
  $3 \times 3$ factors on $(p, v, b_a)$, one axis each, which $\boldsymbol\Sigma_a$ diagonal and $\sigma_{b_a}^2$
  isotropic decouple, a $6 \times 6$ factor on $(\theta, b_\omega)$, and scalars on the feet. Such rows differ from the
  reference's by an orthogonal factor, and $\mathsf R$ only by the signs of its rows.
- **Covariance.** The kernel reads the newest block from its last factorization instead of sweeping again at the
  output. That factorization was taken at the state $\mathbf F$ before the last step. On
  Hartley's window its block is in body increments, and the kernel maps it to left increments,
  $\operatorname{Ad}_{\mathbf F}(\mathsf R_{kk}^\top\mathsf R_{kk})^{-1}\operatorname{Ad}_{\mathbf F}^\top$ on the group
  part. On Bloesch's window it takes the block as it is where the last step lies below $10^{-6}$, and sweeps again when
  the four-step rule stops with a larger step: that window's Gauss-Newton matrix moves with the states at first order,
  and no rigid map carries the factorization across the step. On both windows it sweeps again where a rule kept another
  iterate than the last (the guard's one step, the four-step rule's warm start), and under a fixed number of steps,
  whose last step is not small.

<details>
<summary>Derivation of the kernel's Jacobians</summary>

The left Jacobians of [Hartley's transition](#hartleys-transition) are multiplied on the right by
$\operatorname{Ad}_{\mathbf X}$ of the state they act on.

- On $\mathbf d_{j+1}$:
  $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}^{-1}_{\pi\mathbf X_{j+1}}\operatorname{Ad}_{\pi\mathbf X_{j+1}} = \mathbf J_r^{-1}(\mathbf r_j)$.
- On $\mathbf d_j$: a right increment of $\mathbf X_j$ moves the prediction on the right,
  $f_j(\mathbf X\operatorname{Exp}(\mathbf d)) = \operatorname{Exp}(\boldsymbol\Phi_g\operatorname{Ad}_{\mathbf X}\mathbf d)\,f_j(\mathbf X) = f_j(\mathbf X)\operatorname{Exp}(\boldsymbol\Phi^{\mathrm L}_g\mathbf d)$
  with
  $\boldsymbol\Phi^{\mathrm L}_g = \operatorname{Ad}^{-1}_{f_j(\mathbf X)}\boldsymbol\Phi_g\operatorname{Ad}_{\mathbf X}$,
  the transition of a body-frame error, which does not depend on $\mathbf X$. Then
  $-\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}^{-1}_{\pi\mathbf X_{j+1}}\boldsymbol\Phi_g\operatorname{Ad}_{\pi\mathbf X_j} = -\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{(\pi\mathbf X_{j+1})^{-1}\mathbf F_j}\boldsymbol\Phi^{\mathrm L}_g$,
  and $(\pi\mathbf X_{j+1})^{-1}\mathbf F_j = \operatorname{Exp}(-\mathbf r_j)$ with
  $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\operatorname{Exp}(\mathbf r_j)}^{-1} = \mathbf J_l^{-1}(\mathbf r_j)$
  give $-\mathbf J_l^{-1}(\mathbf r_j)\boldsymbol\Phi^{\mathrm L}_g$.
- The bias block does not involve $\mathbf X$ and is unchanged.
- The kinematic row $[\mathbf 0\ \ \mathbf 0\ \ \mathbf R^\top\ \cdots -\mathbf R^\top \cdots]$ times
  $\operatorname{Ad}_{\mathbf X}$, whose rows give
  $\boldsymbol\delta_p = [\mathbf p_b]_\times\mathbf R\,\mathbf d_R + \mathbf R\,\mathbf d_p$ and
  $\boldsymbol\delta_{c_i} = [\mathbf p_{c_i}]_\times\mathbf R\,\mathbf d_R + \mathbf R\,\mathbf d_{c_i}$, has the
  attitude column $\mathbf R^\top[\mathbf p_b - \mathbf p_{c_i}]_\times\mathbf R = -[\mathbf h_i]_\times$ and identities
  on $\mathbf d_p$ and $\mathbf d_{c_i}$.
- The arrival:
  $\operatorname{Log}(\mathbf X_s(\mathbf X^{\mathrm a})^{-1}) = \operatorname{Ad}_{\mathbf X^{\mathrm a}}\operatorname{Log}((\mathbf X^{\mathrm a})^{-1}\mathbf X_s)$,
  and $\operatorname{Ad}$ is block lower triangular with the attitude in the first column, so the rows $\mathbf S_0$
  keeps read only the coordinates $\mathbf S_0$ keeps. Its Jacobian at the anchor on the left increment,
  $\mathbf W_0\mathbf S_0$, becomes
  $\mathbf W_0\mathbf S_0\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf X_s}, \mathbb I_6)$ on the body increment,
  which is the form above. Under a translation $\mathbf G$ of the window, $\mathbf W_0$ becomes
  $\mathbf W_0\operatorname{Ad}_{\mathbf G}^{-1}$ on the group part ([The working frame](#the-working-frame)) and
  $\mathbf X^{\mathrm a}$ becomes $\mathbf G\mathbf X^{\mathrm a}$, so
  $\mathbf W_0\operatorname{Ad}_{\mathbf X^{\mathrm a}}$ does not change.

</details>

### Stopping rules

The step-by-step solvers, the reference Gauss-Newton, the custom kernel and the outer loop in which Fatrop and acados
solve Hartley's window, decide after each step whether to stop, by one of four rules, and what to keep when a step
fails; each rule's name in the estimators' settings is given in parentheses. $n$ is the step's norm in the window's
metric, in $\sigma$ near a solution, and $n_{\mathrm{prev}}$ the previous step's, infinite at the first step.

| rule | stops | when it does not stop by its rule | used by |
| --- | --- | --- | --- |
| convergence (`converged`) | at $n < 10^{-10}$, or at $n < 10^{-6}$ once $n > n_{\mathrm{prev}}/10$; at most 20 steps | the guard: if the last step is not below $10^{-3}$, or a sweep failed, back to the start and one step from it (the start itself if the state after one step is the one that failed); else the last iterate that factorizes; reported as failed | Hartley's window: the reference Gauss-Newton, the kernel, the outer loop of Fatrop and acados |
| retreat (`bloesch`) | as the convergence rule, with at most 20 steps; from the second step a step found wanting first retreats along the previous one | the last iterate, or the last that factorizes after a failure | Bloesch's window: the reference Gauss-Newton, the kernel |
| four steps (`p3`) | after at least two steps, at the first $n \le 0.03$; at most four steps | a failed sweep, a step that is not finite, or a step not shorter than the previous one and at least $10^{-6}$ long: the warm start, the window marked invalid; after four shrinking steps, the last iterate | the custom kernel, its candidate for the robot, in place of the two above, on either window |
| fixed (`one_step`, $k = 1$) | after exactly $k$ steps | | one step per window, at $N = 0$, against the invariant EKF |

**The floor.** Above $10^{-6}\sigma$ a step that shrinks slowly, or grows, is not convergence. Below it, a step that no
longer shrinks tenfold is taken to be rounding, and the run stops there; the first step, with no previous one, stops
only below the tolerance. The floor sits above the rounding level of a long walk in its working frame.

**The guard.** A run of the convergence rule that reaches its cap, or whose sweep fails after the first step, keeps the
state one Gauss-Newton step from its start when its last step was not below $10^{-3}\sigma$: an estimate of a filter's
kind, from the warm start, rather than an iterate that wandered. A last step below $10^{-3}\sigma$ is close to the fixed
point although not at the rule, and the last iterate that factorizes is kept. Either way the run is reported as failed.

**The retreat.** Bloesch's window has a cost, and plain Gauss-Newton does not contract on some windows. From the second
step on, a sweep that fails, or a step with $n \ge 10^{-3}$ and $n > n_{\mathrm{prev}}/2$, finds the previous full step
wanting. The iteration goes back to the previous iterate $\mathbf x^{(i-1)}$ and tries
$\mathbf x^{(i-1)} \boxplus \alpha\,\delta\mathbf x^{(i-1)}$ for $\alpha = \tfrac12, \tfrac14, \dots$, at most 30
halvings, until the cost meets the Armijo condition

$$
J\big(\mathbf x^{(i-1)} \boxplus \alpha\,\delta\mathbf x^{(i-1)}\big) \le J\big(\mathbf x^{(i-1)}\big) - 10^{-4}\,\alpha\,\big(n^{(i-1)}\big)^2 ,
$$

whose last term is $10^{-4}\alpha$ times the directional derivative of $J$ along the Gauss-Newton step,
$\mathbf e^\top\mathbf A\,\delta\mathbf x = -n^2$. If no trial meets it the full step stands. The iteration sweeps again
at the point reached and goes on with full steps. Hartley's window cannot retreat: it has no cost to test a step with.

**The four-step rule.** It bounds the work per window, and with it the latency of a step on the robot: two steps, more
only while the last one exceeds $0.03\sigma$, at most four. A step that does not shrink, at or above the floor, marks
the window invalid, and the window keeps its warm start. A second step has one excuse: far from the origin, the first
step's small turn of the attitude can move the states metres along the lever arm, and the second puts that right and
may exceed the first. A second step that grew and does not end the run is therefore judged by the third, which must
land at or below $10^{-3}\sigma$; otherwise, or without a third step, the window is marked. A second step at or below
$0.03\sigma$ ends the run, as any step there does.

**Failures.** A failure is a pivot that fails the test, a step that is not finite, or, in the outer loop of Fatrop and
acados, a quadratic program that the solver does not solve. A failure at the first step ends the estimator's step with
an error under every rule: no iterate has a factorization, and the covariance needs one. At the cap the last iterate
was never factorized; if it does not factorize, the last one that did is kept, and the failure is counted among the
steps. A run reports that it converged, took its one step or its fixed steps, reached its cap or failed, or marked the
window invalid.

### The window as an optimal control problem

Fatrop and acados take a problem in stages, an optimal control problem, and the window becomes one over scaled
increments, called **form B** here; both solvers are handed the same stages, written once from the window's own
residuals. Number the window's nodes $l = 0, \dots, N$, node $l$ holding $\mathbf x_{s+l}$ (a window of fewer states is
the same with $N$ replaced by $k - s$), and let $\bar{\mathbf x}_l$ be the state of node $l$ when the problem is posed.
The stage state is the node's scaled increment $\mathbf z_l$, and the control of interval $l$ is the next node's
increment:

$$
\mathbf x_l = \bar{\mathbf x}_l \boxplus (\mathbf s_l \circ \mathbf z_l),
\qquad
\mathbf z_{l+1} = \mathbf v_l,
\qquad
\min_{\mathbf z, \mathbf v}\ \ \tfrac12\lVert\mathbf y_0\rVert^2 + \sum_{l=1}^{N-1}\tfrac12\lVert\mathbf y_l\rVert^2 + \tfrac12\lVert\mathbf y_N\rVert^2 ,
$$

with $\mathbf s_l$ a positive scale and $\circ$ the entrywise product. In this subsection $\mathbf v_l$ is a control and
$\mathbf y_l$ a stage residual, the solvers' names for them; the base velocity is always $\mathbf v_b$ and a measurement
always $\mathbf y_{i,j}$. The stage residuals hold every factor of the window, whitened:

- $\mathbf y_0(\mathbf z_0, \mathbf v_0)$: the arrival cost, the transition from node 0 to node 1, and node 0's
  kinematic residual;
- $\mathbf y_l(\mathbf z_l, \mathbf v_l)$: the transition from node $l$ to node $l + 1$, and node $l$'s kinematic
  residual;
- $\mathbf y_N(\mathbf z_N)$: the newest node's kinematic residual. A window of one state has one terminal residual, its
  arrival and its kinematics.

Each cost is a least-squares one with unit weight and zero reference, the whiteners being inside the residuals. There is
no constraint but the dynamics, and the first node is free: the arrival is a cost on it, not an initial condition. The
dynamics are linear and say nothing about the robot; every model equation sits in the stage residuals, and the process
noise is not a control but a residual, as in the window. Bloesch's arrival enters as its exact residual,
$\mathbf W_0\boldsymbol\xi(\mathbf x_0) + \mathbf c_0$; Hartley's as its first-estimate linearization at the states the
problem is posed at, $\mathbf e^0(\bar{\mathbf x}_0) + \mathbf W_0\mathbf S_0(\mathbf s_0 \circ \mathbf z_0)$, linear in
$\mathbf z_0$ with the anchor's Jacobian.

Since the dynamics only identify $\mathbf v_l$ with $\mathbf z_{l+1}$, the Gauss-Newton quadratic program of form B at
$\mathbf z = \mathbf 0$ is the window's linear model in the scaled increments,
$\min\tfrac12\lVert\mathbf e + \mathbf A\operatorname{diag}(\mathbf s)\,\mathbf z\rVert^2$: one Gauss-Newton iteration
of form B from zero increments is one Gauss-Newton step of the window,
$\delta\mathbf x_l = \mathbf s_l \circ \mathbf z_l$.

**Fixed shapes.** Both solvers take stages of one size at every node. Bloesch's states all hold the robot's $m$
contacts. Hartley's hold a varying number, so in form B every node carries one slot per contact of the robot, with a
mask. A slot whose contact is not in the state holds a placeholder, the base position; no factor weighs it, its rows in
the transition's and the kinematics' whiteners being zero; and it carries a unit residual on its own scaled increment,
zero at the start, so that its increment stays zero and the solution is the variable-size window's. The group acts
column by column and the Jacobians are block lower triangular in the columns, so a placeholder changes no other
residual.

**At the oldest base.** Before Fatrop or acados solve Hartley's window, the window is translated so that its oldest base
lies at the origin, which is exact by invariance ([The working frame](#the-working-frame)); this removes the lever arm
of the left increments from the attitude's curvature. The solution is moved back.

**The scale.** Each window is scaled by its Gauss-Newton diagonal at its start, each coordinate in units of its
curvature there. With $\boldsymbol\Lambda_{ll}$ the diagonal block of node $l$,

$$
\text{Hartley:}\quad (\mathbf s_l)_r = \big((\boldsymbol\Lambda_{ll})_{rr}\big)^{-1/2};
\qquad
\text{Bloesch:}\quad (\mathbf s_l)_r = \big(\operatorname{median}_{l'}\,(\boldsymbol\Lambda_{l'l'})_{rr}\big)^{-1/2}
\ \text{at every node},
$$

and a scale of 1 on a coordinate that nothing weighs, an empty slot included. Bloesch's scale is one vector for the
whole window, since each of its stages reads one scale for both of its nodes. A diagonal scaling changes no
Gauss-Newton or Newton step: with $\delta\mathbf x = \mathbf S\mathbf z$ and
$\mathbf S = \operatorname{diag}(\mathbf s)$, the scaled system
$\mathbf S\mathbf H\mathbf S\,\Delta\mathbf z = -\mathbf S\,\mathbf g$ gives
$\mathbf S\,\Delta\mathbf z = -\mathbf H^{-1}\mathbf g$. It changes what is not invariant under it: the stopping tests,
which read scaled gradients and residuals, each coordinate in units of its curvature; the pivots; and the metric of an
inertia correction.

### Fatrop's form

Fatrop is handed form B through CasADi as one nonlinear program in the variables
$(\mathbf z_0, \mathbf v_0, \mathbf z_1, \mathbf v_1, \dots, \mathbf z_N)$: its cost is the sum of the stages'
$\tfrac12\lVert\mathbf y_l\rVert^2$, its only constraints are the dynamics $\mathbf z_{l+1} = \mathbf v_l$, and its
structure is given to it rather than detected, $N$ intervals, $15 + 3m$ states at every node, as many controls at every
node below the newest, and no stage constraint. Fatrop is an interior-point method. With no inequality to keep, an
iteration is a Newton step on this equality-constrained problem: the constraints being linear, the Hessian of its
Lagrangian is the Hessian $\mathbf H$ of the cost, which CasADi derives, regularized to $\mathbf H + \delta_w\mathbb I$
by an inertia correction $\delta_w > 0$ only when the factorization finds a pivot that is not positive, and the step is
followed by Fatrop's filter line search.

- **Bloesch's window.** Fatrop solves the nonlinear stages with the exact Hessian, from zero increments, to its own
  stopping test on the scaled problem, a tolerance of $10^{-8}$ within 50 iterations. Every iteration stays in the
  chart of the window's start, $\bar{\mathbf x}_l \boxplus (\mathbf s_l \circ \mathbf z_l)$, which a cost's minimum does
  not depend on: the path differs from the reference's, the minimizer is the same. With the invariant arrival the B1 and
  G1 windows have no saddle point for the exact steps to end at, and the result is not tested for one. A solve that does
  not succeed keeps its last iterate if that is finite, else the start, and the failure is reported.
- **Hartley's window.** The window has no cost, so Fatrop never sees the nonlinear stages. The outer Gauss-Newton
  loop, which acados shares, poses the stages at the current states, linearizes them at zero increments,
  $\mathbf y_l(\mathbf 0) + \mathbf J_l\,[\mathbf z_l;\ \mathbf v_l]$, with the scale of the window's start, and hands
  Fatrop that quadratic program, whose Hessian is the window's Gauss-Newton matrix in the scaled increments: Fatrop's
  first Newton step solves it, to a tolerance of $10^{-12}$ within 50 iterations. Its solution is one Gauss-Newton step
  of the window. The convergence rule decides after each step, reading the step's norm from the window's linearization,
  and a program that Fatrop does not solve is a failed step.

### acados's form

acados runs sequential quadratic programming (SQP) on form B with nonlinear least-squares costs, full steps, no
regularization of the Hessian, and its quadratic programs solved by HPIPM's Riccati recursion; the Hessian of each
quadratic program is Gauss-Newton's, $\mathbf J^\top\mathbf J$ of the stages, and there is one solver per number of
states. Every solve starts from zero increments and zero multipliers, with nothing of the previous window: the solver's
stopping test reads the multipliers, and stale ones could stop a solve before its first step.

- **Bloesch's window.** Gauss-Newton SQP with full steps, at most 20 iterations, stopping when each of acados's
  residuals, in scaled units, is below $10^{-5}$. Every iteration stays in the chart of the window's start, as with
  Fatrop: the path differs from the reference's, the minimizer is the same. There is no line search: the invariant
  arrival leaves no saddle point on the B1 and G1 windows. A solve that does not succeed keeps its iterate if that
  factorizes, else the start; an iterate that is not finite goes straight to the start; the failure is reported.
- **Hartley's window.** The shared outer Gauss-Newton loop: each step is one SQP iteration of form B posed at the
  current states, from zero increments and multipliers, with every tolerance at zero so that acados solves the
  quadratic program instead of stopping before it; the iteration cap, reached after that one iteration, is the solve's
  success. The convergence rule decides, reading the step's norm from the window's linearization. Posing the problem
  again at every step is needed, not a convenience: the first-estimate condition is written in the increments at the
  iterate, and its arrival rows are not the derivative of anything, so it does not survive a change of chart; iterating
  in the chart of the start would converge elsewhere.

### What each solver reaches

| solver | Hartley's window | Bloesch's window |
| --- | --- | --- |
| reference Gauss-Newton | the first-estimate fixed point, by full steps under the convergence rule | the minimizer, by full steps with the retreat rule |
| custom C++ kernel | the reference's steps, in body increments, and its fixed point, to rounding | the reference's steps and minimizer, to rounding |
| Fatrop | each step a reference step, one quadratic program from zero; stops by the convergence rule | the same minimizer, by exact-Hessian Newton steps with a filter line search, in the start's chart |
| acados | each step a reference step, one SQP iteration from zero; stops by the convergence rule | the same minimizer, by Gauss-Newton SQP with full steps, in the start's chart |

One variant has fewer solvers: the frozen linear models of Hartley's corrected contacts, which serve the check against
the invariant EKF, are solved by the reference Gauss-Newton only.

### Output and covariance

The estimate at $t_k$ is the newest state of the solution, $\mathbf x^\star_k$, not an average over the window. Its
covariance in the Gauss-Newton approximation is the newest block of $\boldsymbol\Lambda^{-1}$, taken from a fresh sweep
at the output, at the solution's states, and symmetrized:

$$
\mathbf P_k = \big[\boldsymbol\Lambda^{-1}\big]_{kk} = \big(\mathsf R_{kk}^\top\mathsf R_{kk}\big)^{-1}.
$$

It is the covariance of $\mathbf x_k \boxminus \mathbf x^\star_k$ in the family's increments: for Bloesch's window the
EKF's error coordinates, the attitude on the right; for Hartley's the invariant EKF's, up to the sign, so that the two
can be compared entry by entry. Whichever solver produced the solution, the covariance is computed this way, except in
the custom kernel, which reads its last factorization ([The custom C++ kernel](#the-custom-c-kernel)).
$\boldsymbol\Lambda$ depends on the point where it is assembled. At $N = 0$ the matrix of the one Gauss-Newton step,
assembled at the prior, gives the covariance of a Kalman correction of that prior, while the matrix at the output gives
a foot added at that sample the corrected attitude, as the invariant EKF's addition does ([Checking against the
filters](#checking-against-the-filters)).

Hartley's estimate and its covariance are then moved from the working frame to the world, by the translation
$\mathbf G_o$ by the frame's origin $\mathbf o$: $\mathbf G_o\mathbf X^\star_k$, and
$\mathbf T\mathbf P_k\mathbf T^\top$ with
$\mathbf T = \operatorname{blockDiag}(\operatorname{Ad}_{\mathbf G_o}, \mathbb I_6)$ ([The working
frame](#the-working-frame)). Bloesch's window works in the world: its Jacobians hold no lever arm from the origin.

## Sliding the window

### Marginalizing the oldest state

When sample $k + 1$ has added $\mathbf x_{k+1}$ and the window spans more than $N$ intervals, the oldest state
$\mathbf x_s$ is integrated out of the factors that touch it, and only those: the arrival cost, the kinematic residual
of $\mathbf x_s$, and the transition from $t_s$ to $t_{s+1}$. They are linearized at the current estimates: the previous
window's solution, and at $N = 0$ the warm start of $\mathbf x_{s+1}$. Stack their whitened Jacobians with the columns
of $\delta\mathbf x_s$ first; of $\delta\mathbf x_{s+1}$ keep only the columns the three factors touch, selected by
$\mathbf S'_0$, with $\delta\mathbf x' = \mathbf S'_0\,\delta\mathbf x_{s+1}$. One QR factorization gives

$$
\begin{bmatrix} \mathbf A_s & \mathbf A_{s+1}\mathbf S_0'^\top & \mathbf e \end{bmatrix} = \mathbf O
\begin{bmatrix} \mathsf T_{11} & \mathsf T_{12} & \mathbf t_1 \\ \mathbf 0 & \mathsf T_{22} & \mathbf t_2 \\ \mathbf 0 & \mathbf 0 & \ast \end{bmatrix},
$$

with $\mathbf O$ orthogonal and $\mathsf T_{11}$, $\mathsf T_{22}$ upper triangular. Since $\mathbf O$ preserves norms,

$$
\big\lVert\mathbf e + \mathbf A_s\,\delta\mathbf x_s + \mathbf A_{s+1}\mathbf S_0'^\top\delta\mathbf x'\big\rVert^2
= \big\lVert\mathsf T_{11}\,\delta\mathbf x_s + \mathsf T_{12}\,\delta\mathbf x' + \mathbf t_1\big\rVert^2 + \big\lVert\mathsf T_{22}\,\delta\mathbf x' + \mathbf t_2\big\rVert^2 + \text{const},
$$

and minimizing over $\delta\mathbf x_s$ makes the first term zero, $\mathsf T_{11}$ being invertible: the sweep's pivot
test applies to it, as $\mathbf x_s$ must be determined by its three factors. What is left is the new arrival cost,

$$
\mathbf W_0 \leftarrow \mathsf T_{22}, \qquad \mathbf c_0 \leftarrow \mathbf t_2, \qquad \mathbf S_0 \leftarrow \mathbf S'_0,
$$

anchored at the current estimate of $\mathbf x_{s+1}$, which stays fixed from now on. In Hartley's window the increment
from the anchor is the arrival's coordinate, $\delta\mathbf x' = \mathbf S_0\boldsymbol\xi_{s+1}$, so the quadratic is
the arrival as it stands; Bloesch's invariant coordinates take one more step ([Bloesch's arrival after the
slide](#bloeschs-arrival-after-the-slide)). This is the first node of the QR sweep, taken on the three factors alone.
As $\mathbf x_s$ is connected only to $\mathbf x_{s+1}$, the new arrival involves $\mathbf x_{s+1}$ only, and
$\boldsymbol\Lambda$ stays block tridiagonal. For a linear Gaussian model the marginalization is exact; for these
models it is exact for the quadratic linearized at the current estimates, the usual approximation, and the anchor
records where that was. With Hartley's arrival Jacobian kept at its anchor, the old arrival's rows in $\mathbf A_s$ are
the old $\mathbf W_0\mathbf S_0$ here too.

The untouched columns are dropped before factorizing, not after: a zero column in the middle of $\mathbf A_{s+1}$ would
leave a zero pivot, and deleting its row of $\mathsf T_{22}$ afterwards would throw away information on the columns that
follow it.

### The Schur complement, and why QR

In information form the same result is a Schur complement. With
$\boldsymbol\Lambda^{\mathrm m} = \mathbf A^\top\mathbf A$ and $\boldsymbol\eta^{\mathrm m} = -\mathbf A^\top\mathbf e$
of the three factors, in blocks of $\delta\mathbf x_s$ and $\delta\mathbf x'$,

$$
\mathbf L_0 = \mathsf T_{22}^\top\mathsf T_{22} = \boldsymbol\Lambda^{\mathrm m}_{s+1,s+1} - \boldsymbol\Lambda^{\mathrm m}_{s+1,s}\big(\boldsymbol\Lambda^{\mathrm m}_{s,s}\big)^{-1}\boldsymbol\Lambda^{\mathrm m}_{s,s+1},
\qquad
\mathbf b_0 = \mathsf T_{22}^\top\mathbf t_2 = -\Big(\boldsymbol\eta^{\mathrm m}_{s+1} - \boldsymbol\Lambda^{\mathrm m}_{s+1,s}\big(\boldsymbol\Lambda^{\mathrm m}_{s,s}\big)^{-1}\boldsymbol\eta^{\mathrm m}_{s}\Big),
$$

which follows from $\mathbf A^\top\mathbf A = \mathsf T^\top\mathsf T$ and
$\mathbf A^\top\mathbf e = \mathsf T^\top\mathbf t$ block by block. $\boldsymbol\Lambda^{\mathrm m}$ is not a block of
the window's $\boldsymbol\Lambda$: its $(s + 1, s + 1)$ block holds only the transition into $\mathbf x_{s+1}$, not the
factors that stay. The repository never forms it: $\mathbf A^\top\mathbf A$ squares the condition number of the
transition weights. The position block of a transition's inverse covariance is of order $1/(\delta t^3\sigma_a^2)$, and
the information form obtains a much smaller prior information by subtracting numbers of that size, which at a few
hundred hertz costs several significant digits per slide; the QR factorization works on $\mathbf A$ itself.

### Bloesch's arrival after the slide

Bloesch's window keeps every coordinate of $\mathbf x_{s+1}$, $\mathbf S'_0 = \mathbb I$, and the quadratic that
$\mathsf T_{22}$ and $\mathbf t_2$ give on the increment of $\mathbf x_{s+1}$ is carried into the invariant
coordinates at the new anchor:

$$
\mathbf W_0 = \mathsf T_{22}\,\boldsymbol\Xi^+, \qquad \boldsymbol\Xi^+\boldsymbol\Xi = \mathbb I,
$$

with $\boldsymbol\Xi$ the Jacobian of the invariant coordinates at the new anchor, $(16 + 3m) \times (15 + 3m)$ and of
full column rank, and $\boldsymbol\Xi^+$ its Moore-Penrose left inverse, computed by a QR factorization of
$\boldsymbol\Xi$. Then $\mathbf W_0\boldsymbol\Xi = \mathsf T_{22}$: at the anchor the arrival is the marginalized
quadratic to first order, with the same $\mathbf c_0$, and away from it its Jacobian
$\mathbf W_0\boldsymbol\Xi(\mathbf x_{s+1})$ follows the state. At the start, the whitener $\mathbf L^{-1}$ of the prior
takes the place of $\mathsf T_{22}$ ([The first arrivals](#the-first-arrivals)).

### Contacts across the slide

Bloesch's states hold every contact, and the slide keeps all their columns. In Hartley's window $\mathbf S'_0$ selects
the base, the biases and the feet in $\mathcal C'_s \cap \mathcal C'_{s+1}$, the only feet of $\mathbf x_{s+1}$ that the
transition from $\mathbf x_s$ touches. A foot that lifts off at $t_{s+1}$ appears only in the three factors, and leaves
with $\mathbf x_s$. A foot that touched down at $t_{s+1}$ has no information from the past: its coordinates stay outside
$\mathbf S_0$, and are not filled with a guess. The selected block is positive definite: the transition's Jacobian on
those coordinates is invertible.

### The working frame

Hartley's window is held in a working frame: the world translated, its origin $\mathbf o$ moved to the newest base
whenever that base lies farther than 30 m from it. After the slide, if the newest base
$\mathbf p_b$, the warm start's, satisfies $\lVert\mathbf p_b\rVert > 30\ \mathrm m$, the window moves by the
translation $\mathbf G = (\mathbb I, \mathbf 0, -\mathbf p_b, \dots, -\mathbf p_b)$ that takes that base to the origin,
and $\mathbf o \leftarrow \mathbf o + \mathbf p_b$. Every state, the anchor and the linearization points of the frozen
kinematic models move by $\mathbf G$. No transition or kinematic residual changes, by their invariance ([Observability
and consistency](#observability-and-consistency)); the arrival keeps its value, and its Jacobian becomes

$$
\mathbf W_0\,\mathbf S_0\operatorname{blockDiag}\big(\operatorname{Ad}_{\mathbf G}^{-1},\ \mathbb I_6\big),
$$

which changes only its attitude columns, $\operatorname{Ad}_{\mathbf G}^{-1}$ being the identity apart from its first
block column. A prior whose base lies farther than 30 m from the world origin starts the frame at once, its covariance
mapped by $\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf G}, \mathbb I_6)$. A translation changes the estimate by
rounding only, but rounding is what the frame is for: left increments put the lever arm from the origin into the
transitions' Jacobians, $\operatorname{Ad}^{-1}_{\pi\mathbf X_{j+1}}$ holding the skew matrices of the state's columns,
$[\mathbf p_b]_\times$ and $[\mathbf p_{c_i}]_\times$ among them, and through them into the arrival's, so without the
frame the rounding floor of a step and the pivots of the sweep would grow with the distance travelled. The radius is the
invariant EKF's, so that the two hold their states in one frame, which the equality at $N = 0$ needs. Bloesch's window
needs no frame: its increments hold no lever arm from the origin.

> **Mistakes that count information twice or lose it.**
>
> - **Marginalizing from the whole window.** The arrival comes from the three factors that touch $\mathbf x_s$, never
>   from the window's $\boldsymbol\Lambda$: a Schur complement of the whole window's system also folds in the factors
>   that stay, which then count twice.
> - **Using a smoothed marginal as the prior.** The previous window's solution supplies the linearization point, not the
>   information. Its marginal covariance of $\mathbf x_{s+1}$ already contains the measurements that stay in the window.
> - **Dropping $\mathbf c_0$.** It is non-zero in general, even at convergence; without it the prior's mean is the
>   anchor.
> - **Diagonalizing $\mathbf L_0$.** It loses information along some directions and invents it along others.
> - **Giving a new foot a prior.** A foot that touched down at $t_{s+1}$ holds no information from the marginalized
>   factors; its coordinates are left out of $\mathbf S_0$.
> - **Placing the first feet and keeping their first kinematics at full weight.** A first arrival that places the feet
>   at the first sample's kinematics with the correlated covariance the base implies, while the window keeps that
>   sample's kinematic residual, counts the measurement twice, as if its noise were halved, and the error stays in every
>   later arrival. Bloesch's first arrival places them with a large variance and no correlation, so that the measurement
>   counts a second time only weakly; Hartley's leaves them out of its coordinates ([The first
>   arrivals](#the-first-arrivals)).

## Contacts in the window

### Bloesch's window: every foot, with a finite swing density

Every state holds every foot, and the contacts enter the transitions only through each interval's slip density. A foot
was on the ground during all of $[t_j, t_{j+1}]$ only if the front end flagged it at both ends, the **stance rule**,
and its stance density is scaled by how sure the front end is of the contact over the interval:

$$
\boldsymbol\Sigma_{c_i,j} =
\begin{cases}
s_{i,j}\,\boldsymbol\Sigma_c^{\mathrm{st}}, & i \in \mathcal C_j \cap \mathcal C_{j+1}, \\
\boldsymbol\Sigma_c^{\mathrm{sw}}, & \text{otherwise,}
\end{cases}
\qquad
s_{i,j} = \frac{1}{\min(p_{i,j}, p_{i,j+1}) + 10^{-3}} ,
$$

with $p_{i,j}$ the front end's probability that contact $i$ is on the ground at $t_j$ ([Contact](contact.md)), so that
$s_{i,j}$ is near 1 for a foot planted firmly at both ends and grows as the contact weakens; with $s_{i,j} = 1$ the
rule is the paper's. The flag at one end only would tie the foot to its old foothold during a lift-off or a touchdown
and push about one sample of foot motion into the base at every step of the gait. On a swing interval the swing density
holds whatever $s_{i,j}$ says: the scaled stance density, at most $10^3$ times the stance density, would give a
swinging foot $0.02$ and $0.04\ \mathrm{m^2/s}$ along the body's $x$ and $y$ on B1's calibrated noise, far below what
the bound below asks, and the foot would drag the base. The swing density is finite, and a swinging foot keeps its rows
in every interval: in B1's calibrated noise for this model
$\boldsymbol\Sigma_c^{\mathrm{st}} = \operatorname{diag}(0.21, 0.42, 15.7) \times 10^{-4}$ and
$\boldsymbol\Sigma_c^{\mathrm{sw}} = 963\,\mathbb I_3$, in $\mathrm{m^2/s}$.

A finite swing density keeps a link between consecutive positions of a swinging foot. Since the swing leg is measured at
every sample, the link acts as a pseudo-measurement that the foot did not move, step after step, while it swings. The
bias this causes is negligible, whatever other information the window holds, if along each body axis $a$ the matching
entry of $\boldsymbol\Sigma_c^{\mathrm{sw}}$ satisfies

$$
\sigma_{\mathrm{sw},a}^2 \gg \int_{\text{swing}} v_{c,a}^2\,\mathrm dt ,
$$

$v_{c,a}$ the foot's true velocity along that axis: to first order the bias of any estimate is at most
$\big(\int_{\text{swing}}\mathbf v_c^\top(\boldsymbol\Sigma_c^{\mathrm{sw}})^{-1}\mathbf v_c\,\mathrm dt\big)^{1/2}$ of
its posterior standard deviations. For a step of length $L_a$ in time $T_{\mathrm{sw}}$ the integral is at least
$L_a^2/T_{\mathrm{sw}}$, and about $1.5\,L_a^2/T_{\mathrm{sw}}$ for a smooth velocity profile: 0.7 and
$0.3\ \mathrm{m^2/s}$ for steps of 0.3 and 0.2 m in 0.2 s, far below the swing density, which puts the bias at about
0.03 posterior standard deviations per swing. The rule holds on every axis along which the foot moves, the vertical one
included.
Leaving out a swinging foot's rows, the exact form of an infinite swing density, is not implemented: the arrival would
then lose that foot's coordinates and need a selection. With every row kept, the arrival covers every coordinate, and
$\mathbf S_0 = \mathbb I$.

A swinging foot's kinematic residual places it at every sample: its Jacobian with respect to the foot,
$-({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top$, is invertible, and for any base pose the foot at
$\mathbf p_{b,j} + {}^{\mathcal W}\mathbf R_{\mathcal B_j}\mathbf y_{i,j}$ zeroes it, so it tells the solver almost
nothing about the base. At touchdown the stance density starts tying the foot to its next positions. The kinematic
residuals the window uses at a repeated joint sample follow [Kinematic residuals](#kinematic-residuals).

### Hartley's window: the feet in contact

A foot has a variable only while it is in contact, and the feet in the state follow the contact flags and the freshness
of the joint samples:

$$
\mathcal C'_j =
\begin{cases}
\mathcal C_j & \text{if the joint sample at } t_j \text{ is fresh}, \\
\mathcal C_j \cap \mathcal C'_{j-1} & \text{if it repeats the previous one},
\end{cases}
$$

with no foot in the state before the first sample. At a fresh sample the feet of $\mathcal C'_{j-1} \cap \mathcal C_j$
are **corrected**, their kinematic residuals added to $\mathbf x_j$, and the other feet of $\mathcal C_j$ are **added**,
placed at $\mathbf p_{b,j} + {}^{\mathcal W}\mathbf R_{\mathcal B_j}\mathbf y_{i,j}$ by the warm start, which makes
their kinematic residual zero. At a repeated sample nothing is measured: the feet of
$\mathcal C'_{j-1} \cap \mathcal C_j$ continue without a kinematic residual, and a foot that touches down there is added
at the next fresh sample that still reports it, or never. A foot is **removed** at the first sample without its flag,
fresh or not. The transition from $t_j$ to $t_{j+1}$ ties the variables of the feet in
$\mathcal C'_j \cap \mathcal C'_{j+1}$, through $\pi$. This is what the invariant EKF does when it adds and removes
feet.

Each stance run of a foot, from touchdown to lift-off, is one chain of variables, one per state, linked by the foot rows
of the transitions; a foot that lands again starts a new chain.

- **Touchdown.** At the first state of a run the foot appears only in its own kinematic residual, whose Jacobian with
  respect to the foot, $-({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top$, is invertible. That residual places the foot
  and tells the solver nothing about the base; the run's next transition then starts to tie the foothold to the base.
- **Lift-off.** The run ends: the transition into the first state without the foot has no rows for it. Its variables
  stay in the window, tying the earlier states together, until they are marginalized.
- **Dropping a foot's rows is exact in this form.** In $\mathbf Q^{\mathrm L}_j$ every foot block,
  $s_{i,j}\sigma_c^2\delta t\,\mathbb I_3$ with the front end's scale defined above, is uncorrelated with everything
  else, so the whitened transition cost splits into one term per foot plus the rest, and leaving a foot out is the
  limit of an infinite slip density, not an approximation of it. The world form of the residual has no such split: its
  covariance couples each foot to the attitude through the lever arm
  $[\mathbf p_{c_i}]_\times{}^{\mathcal W}\mathbf R_{\mathcal B}$.
- **Flags.** A flag set for one sample creates a variable with a single kinematic residual and no transition: it carries
  no information and does no harm. A flag that drops for one sample ends a run and starts another, losing the link
  across the gap.

## Positive definiteness

Every weight in a window is an inverse covariance, so every covariance must be positive definite, not merely positive
semidefinite.

- **Bloesch's $\mathbf Q_j$** is positive definite when $\delta t > 0$, $\sigma_{b_a}^2 > 0$, $\sigma_{b_\omega}^2 > 0$
  and every slip density is positive definite, the scaled stance density and the swing density included, since every
  foot's rows are kept.
- **Hartley's $\mathbf Q^{\mathrm L}_j$** is positive definite when $\delta t > 0$ and $\sigma_c^2$, the scales
  $s_{i,j}$, $\sigma_{b_\omega}^2$ and $\sigma_{b_a}^2$ are positive: the position has no noise of its own, but it
  integrates the velocity noise, and the bias random walks feed every integrator.

A zero $\boldsymbol\Sigma_a$ or $\sigma_\omega^2$ alone does not make either singular, but it makes it badly
conditioned, and even the normal case is ([Numerical notes](#numerical-notes)). A zero-variance direction would be a
hard constraint, to be imposed as one or eliminated, never weighted through a pseudo-inverse, which leaves the
constrained direction free instead of fixing it. The repository refuses every density, variance and slip scale that is
not positive and finite, so a rigid contact, bias estimation switched off by a zero random walk, or an infinite swing
density cannot be set, and running without bias estimation is not implemented.

**Every sample is a state.** The samples lie on the robot's nominal grid: every interval has the length of the robot's
cycle, against which the timestamps are checked and never differenced, and a cycle dropped on the way to the log is a
repeat of the last reading, held as read for the IMU and taken as a repeated joint sample by the kinematic rules. No
interval is therefore shorter than the cycle, and every sample adds a state whose transition has $\delta t > 0$, the
cycle itself.

**The window's matrix.** $\boldsymbol\Lambda$ is positive definite as long as the initial prior covers the base and the
biases. Sweep forward through the window:

- **Bloesch's window.** The arrival fixes every coordinate of $\mathbf x_s$, feet included. Each transition keeps all
  its rows, and its Jacobian with respect to $\delta\mathbf x_{j+1}$,
  $\operatorname{blockDiag}({}^{\mathcal B_j}\mathbf R_{\mathcal W}, {}^{\mathcal B_j}\mathbf R_{\mathcal W}, \mathbf J_r^{-1}(\mathbf e^\theta), {}^{\mathcal B_j}\mathbf R_{\mathcal W}, \dots, \mathbb I_6)$,
  is invertible, so it fixes the whole next state, whatever kinematic residuals a sample drops.
- **Hartley's window.** The arrival fixes the base, the biases and the feet in $\mathbf S_0$; a foot added at a state is
  fixed by its kinematic residual; each transition fixes the base, the biases and the continuing feet of the next state,
  its Jacobian with respect to them, $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}^{-1}_{\pi\mathbf X_{j+1}}$ with
  $\mathbb I_6$ on the biases, being invertible.

Absolute position and yaw are only weakly determined, through the initial prior; no gauge needs fixing, and pinning the
position or the yaw of $\mathbf x_s$ would add information the model does not have. The sweep checks the argument state
by state: a pivot not above $10^{-10}$ of its node's largest marks a state that the factors touching it do not
determine, and the factorization fails there, in the solve as in the slide.

## Checking against the filters

The window reproduces a Kalman filter exactly in a few cases, and knowing which is the strongest check of an
implementation and of a new residual. The repository's filters, the observability-constrained EKF of Bloesch's model
and the invariant EKF of Hartley's, are on [Contact-aided (invariant) EKF](contact_aided_ekf.md) ([sections
4](contact_aided_ekf.md#sec-4) and [5](contact_aided_ekf.md#sec-5)).

### Two identities of linear estimation

Take a linear model $\mathbf x_{j+1} = \mathbf F_j\mathbf x_j + \mathbf w_j$,
$\mathbf y_j = \mathbf H_j\mathbf x_j + \mathbf n_j$, with $\mathbf w_j \sim \mathcal N(\mathbf 0, \mathbf Q_j)$ and
$\mathbf n_j \sim \mathcal N(\mathbf 0, \mathbf R_j)$. The Kalman filter alternates

$$
\mathbf P_{j+1}^- = \mathbf F_j\mathbf P_j^+\mathbf F_j^\top + \mathbf Q_j, \qquad
\mathbf K_j = \mathbf P_j^-\mathbf H_j^\top\big(\mathbf H_j\mathbf P_j^-\mathbf H_j^\top + \mathbf R_j\big)^{-1}, \qquad
\mathbf P_j^+ = (\mathbb I - \mathbf K_j\mathbf H_j)\,\mathbf P_j^- ,
$$

with $\mathbf P^-_j$ and $\mathbf P^+_j$ the covariances of the error before and after the measurement at $t_j$.

**One correction is one least-squares step.** With $\boldsymbol\nu_j = \mathbf y_j - \mathbf H_j\mathbf x_j^-$ the
innovation, a window of one state minimizes, over the increment from the prior mean, the prior cost plus the measurement
cost,
$\tfrac12\lVert\delta\mathbf x_j\rVert^2_{(\mathbf P_j^-)^{-1}} + \tfrac12\lVert\boldsymbol\nu_j - \mathbf H_j\delta\mathbf x_j\rVert^2_{\mathbf R_j^{-1}}$,
and its minimizer is the Kalman correction, the inverse of its Gauss-Newton matrix the posterior covariance:

$$
\big[(\mathbf P_j^-)^{-1} + \mathbf H_j^\top\mathbf R_j^{-1}\mathbf H_j\big]\,\delta\mathbf x_j^\star = \mathbf H_j^\top\mathbf R_j^{-1}\boldsymbol\nu_j
\quad\Longrightarrow\quad
\delta\mathbf x_j^\star = \mathbf K_j\boldsymbol\nu_j, \qquad
\big[(\mathbf P_j^-)^{-1} + \mathbf H_j^\top\mathbf R_j^{-1}\mathbf H_j\big]^{-1} = \mathbf P_j^+ .
$$

**One prediction is one marginalization.** The posterior on $\mathbf x_j$ and the transition to $\mathbf x_{j+1}$ give
the two-factor cost
$\tfrac12\lVert\delta\mathbf x_j\rVert^2_{(\mathbf P_j^+)^{-1}} + \tfrac12\lVert\delta\mathbf x_{j+1} - \mathbf F_j\delta\mathbf x_j\rVert^2_{\mathbf Q_j^{-1}}$,
and marginalizing $\delta\mathbf x_j$ leaves on $\delta\mathbf x_{j+1}$ the information of the Kalman prediction:

$$
\mathbf Q_j^{-1} - \mathbf Q_j^{-1}\mathbf F_j\big((\mathbf P_j^+)^{-1} + \mathbf F_j^\top\mathbf Q_j^{-1}\mathbf F_j\big)^{-1}\mathbf F_j^\top\mathbf Q_j^{-1} = \big(\mathbf F_j\mathbf P_j^+\mathbf F_j^\top + \mathbf Q_j\big)^{-1} = \big(\mathbf P_{j+1}^-\big)^{-1} .
$$

<details>
<summary>Derivation of the two identities</summary>

The correction's normal equations come from setting the gradient of the two-term cost to zero. The push-through identity

$$
\mathbf H^\top\mathbf R^{-1}\big(\mathbf H\mathbf P^-\mathbf H^\top + \mathbf R\big) = \big((\mathbf P^-)^{-1} + \mathbf H^\top\mathbf R^{-1}\mathbf H\big)\,\mathbf P^-\mathbf H^\top ,
$$

both sides being $\mathbf H^\top\mathbf R^{-1}\mathbf H\mathbf P^-\mathbf H^\top + \mathbf H^\top$, gives
$\big((\mathbf P^-)^{-1} + \mathbf H^\top\mathbf R^{-1}\mathbf H\big)^{-1}\mathbf H^\top\mathbf R^{-1} = \mathbf P^-\mathbf H^\top(\mathbf H\mathbf P^-\mathbf H^\top + \mathbf R)^{-1} = \mathbf K$,
hence $\delta\mathbf x^\star = \mathbf K\boldsymbol\nu$. The Woodbury identity gives the inverse of the bracket,
$\mathbf P^- - \mathbf P^-\mathbf H^\top(\mathbf H\mathbf P^-\mathbf H^\top + \mathbf R)^{-1}\mathbf H\mathbf P^- = (\mathbb I - \mathbf K\mathbf H)\mathbf P^-$.
For the prediction, the two-factor cost has the information matrix

$$
\begin{bmatrix} (\mathbf P^+)^{-1} + \mathbf F^\top\mathbf Q^{-1}\mathbf F & -\mathbf F^\top\mathbf Q^{-1} \\ -\mathbf Q^{-1}\mathbf F & \mathbf Q^{-1} \end{bmatrix},
$$

whose Schur complement on the second block is the left-hand side above; the Woodbury identity, read the other way, turns
it into $(\mathbf F\mathbf P^+\mathbf F^\top + \mathbf Q)^{-1}$.

</details>

From the two identities, for a **linear Gaussian model**, the window's newest state and its covariance equal the Kalman
filter's for every $N$, to rounding: the slide turns the arrival into the filter's prediction, and the sweep is a
square-root information filter. The older states differ, being smoothed. A window that slides and one that never does,
holding the whole history, give the same newest state. The linear case checks the slide independently of either model.

### Bloesch's window and the EKF

The repository's filter of Bloesch's model is the observability-constrained EKF, which evaluates its Jacobians at
other points than the standard EKF and equals no Gauss-Newton step. The window and that filter share the model, the
noise and the contact semantics, the stance rule, the front end's scale of the stance density and the rule for a
repeated joint sample; they are not one estimator. The identities below hold against the standard EKF of the same model,
which linearizes the transition at its posterior and the measurement at its prior, and the tests check them one update
at a time: along a run of the filter, a standard Kalman update from the filter's own prior at every sample.

- **One Gauss-Newton step from a prior is one Kalman update.** With $N = 0$, a prior as the arrival (anchor
  $\mathbf x^-$, $\mathbf W_0 = \mathbf L^{-1}\boldsymbol\Xi^+$ with $\mathbf P^- = \mathbf L\mathbf L^\top$,
  $\mathbf c_0 = \mathbf 0$) and the sample's stacked kinematic residual, one Gauss-Newton step from $\mathbf x^-$ gives
  the mean of the standard Kalman update exactly, and the inverse of that step's Gauss-Newton matrix, assembled at the
  prior, gives its posterior covariance: the arrival's square root at its anchor is the prior's,
  $\mathbf W_0\boldsymbol\Xi(\mathbf x^-) = \mathbf L^{-1}$. A matrix assembled at the corrected state differs at first
  order in the correction. The estimator's first window is of this kind, its arrival the EKF's prior: one step of it
  lands on the Kalman update of that prior with the first sample. The equality holds with any subset of contacts and
  with correlated kinematic noise, the stacked $\mathbf R_j$ being the filter's too.
- **One prediction is one marginalization.** A posterior as the arrival and the transition to $\mathbf x_{j+1}$,
  linearized at the posterior and at its propagation, where the residual is zero and its Jacobian is
  $\mathbf T_j^\top[-\mathbf F_j,\ \mathbb I]$, give after marginalization, in the new arrival's Jacobian
  $\mathbf W_0\boldsymbol\Xi$, the information of the standard EKF's prediction,
  $(\mathbf F_j\mathbf P^+\mathbf F_j^\top + \mathbf T_j\mathbf Q_j\mathbf T_j^\top)^{-1}$, with the EKF's world-frame
  process noise.
- **Over many samples at $N = 0$ the two part.** The slide linearizes the kinematic residual at the corrected state,
  where the standard EKF keeps the linearization at its prior, so the next prior differs from that EKF's by a term of
  the order of the correction; the difference shrinks along the observable directions and accumulates along position
  and yaw. It is an expected difference of the inference, not an error. Gauss-Newton run to convergence at $N = 0$ is an
  iterated EKF on the attitude manifold, and with $N \ge 1$ the window is a smoother: neither equals an EKF, and that
  difference, with the constrained filter's own linearization points, is what a comparison of the window with the
  repository's filter measures.

### Hartley's window and the invariant EKF

The invariant EKF keeps $(\hat{\mathbf X}, \hat{\boldsymbol\theta})$ and the covariance of its error, which is minus
Hartley's increment and has the same covariance. It predicts with
$\boldsymbol\Phi_j = \mathbf T_{j+1}\boldsymbol\Phi^{\mathrm L}_j\mathbf T_j^{-1}$ and the exact
$\mathbf T_{j+1}\mathbf Q^{\mathrm L}_j\mathbf T_{j+1}^\top$, with
$\mathbf T = \operatorname{blockDiag}(\operatorname{Ad}_{\hat{\mathbf X}}, \mathbb I_6)$ at the posterior for $j$ and at
the prior for $j + 1$; it corrects with a constant measurement matrix and the world-frame covariance of the innovation;
it removes the feet that lift off, and adds the feet that touch down at its posterior, at
$\hat{\mathbf p}^+_b + {}^{\mathcal W}\hat{\mathbf R}^+_{\mathcal B}\mathbf y_{i,j}$.

- **One correction is one Gauss-Newton step.** With $N = 0$, the filter's prior as the arrival (anchor
  $\hat{\mathbf x}^-$, $\mathbf W_0 = \mathbf L^{-1}$ with $\mathbf P^- = \mathbf L\mathbf L^\top$,
  $\mathbf c_0 = \mathbf 0$) and the kinematic residuals of the corrected feet, one Gauss-Newton step from the prior
  gives exactly the filter's corrected mean, and $\boldsymbol\Lambda^{-1}$ assembled at the prior its covariance. The
  kinematic Jacobian, $-({}^{\mathcal W}\mathbf R_{\mathcal B})^\top$ times the filter's measurement matrix, with weight
  $\mathbf R_j^{-1}$, carries exactly the information of the filter's world-frame innovation. Assembled at the corrected
  state instead, the covariance differs at first order in the correction.
- **One prediction is one marginalization.** The filter's posterior as the arrival plus the transition to
  $\mathbf x_{j+1}$, initialized by $f_j$, marginalized, gives exactly the information
  $(\boldsymbol\Phi_j\mathbf P^+\boldsymbol\Phi_j^\top + \mathbf T_{j+1}\mathbf Q^{\mathrm L}_j\mathbf T_{j+1}^\top)^{-1}$
  of the filter's prediction, on the feet that stay. A process noise mapped at the posterior, $\mathbf T_j$ in place of
  $\mathbf T_{j+1}$, would not.
- **Step by step at $N = 0$.** With one Gauss-Newton step per window, the arrival's Jacobian at its anchor, and every
  corrected foot's kinematic residual frozen at the warm start $\hat{\mathbf x}^-$ as its linear model
  $\mathbf e_0 + \mathbf J_0(\mathbf x \boxminus \hat{\mathbf x}^-)$, in the solve and in the slide ([Kinematic
  residuals](#kinematic-residuals)), while an added foot's residual stays exact, the window reproduces the invariant EKF
  at every sample: means and covariances, contact additions and removals included, and samples whose corrections are
  skipped or whose additions are deferred. The covariance must then be read at the output, from a fresh sweep at the
  corrected state ([Output and covariance](#output-and-covariance)): the frozen feet keep their Jacobians at the prior,
  as the filter's correction does, while an added foot's rows carry the corrected attitude, as the filter's addition
  does. $\boldsymbol\Lambda^{-1}$ assembled at the prior would give an added foot the prior attitude instead. The added
  foot itself lands where the filter places it: its residual is zero at the warm start and its Jacobian has no attitude
  column, so the step moves it with the base, $\boldsymbol\delta_{c_i} = \boldsymbol\delta_p$, and the exact retraction
  keeps its residual at zero, at $\hat{\mathbf p}^+_b + {}^{\mathcal W}\hat{\mathbf R}^+_{\mathcal B}\mathbf y_{i,j}$.
  The equality holds where the filter runs at all: the filter refuses to add a foot whose noise is correlated with that
  of another foot the same sample measures, and the window takes it. Both work in one frame, as the working frames
  share their radius.
- **With the residuals re-evaluated at the iterate**, the default, the slide differs from the filter's prediction by the
  nonlinearity of the kinematic residual, an expected and small difference, which comes mostly from that nonlinearity
  rather than from the attitude in the residual's Jacobian. With $N \ge 1$ and steps to convergence, the window differs
  from any filter.

**What must hold.** The identities above, and a few more, are what an implementation, or a new residual, must satisfy:
every Jacobian is the derivative of its residual, at and away from zero residual, checked against automatic
differentiation or an exact identity, never against finite differences; at zero residual, Bloesch's transition
Jacobian is $\mathbf T_j^\top[-\mathbf F_j,\ \mathbb I]$ and Hartley's gives the invariant EKF's transition matrix; the
window's own residuals satisfy $\mathbf A_r\mathbf U = \mathbf 0$ at any point ([Observability and
consistency](#observability-and-consistency)); the slide's $\mathsf T_{22}^\top\mathsf T_{22}$ and
$\mathsf T_{22}^\top\mathbf t_2$ equal the Schur complements; at a solution of Hartley's window the first-estimate
condition, scaled per coordinate, $\max_i\lvert(\mathbf A_{\mathrm{FE}}^\top\mathbf e)_i\rvert/\Lambda_{ii}^{1/2}$, is
at rounding level; and the equalities at $N = 0$ hold step by step.

## Observability and consistency

### What cannot be observed

The sensors measure accelerations, rates and foot positions relative to the base. Rotating the whole world about the
vertical, or translating it, changes none of them: absolute position and yaw are unobservable. In each family's
increments of one state, these four directions are

$$
\mathbf U_{\mathrm{Bloesch}}(\mathbf x) =
\begin{bmatrix}
\mathbb I_3 & \mathbf e_z \times \mathbf p_b \\
\mathbf 0 & \mathbf e_z \times \mathbf v_b \\
\mathbf 0 & ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top\mathbf e_z \\
\mathbb I_3 & \mathbf e_z \times \mathbf p_{c_i} \\
\mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0
\end{bmatrix},
\qquad
\mathbf U_{\mathrm{Hartley}} =
\begin{bmatrix}
\mathbf 0 & \mathbf e_z \\
\mathbf 0 & \mathbf 0 \\
\mathbb I_3 & \mathbf 0 \\
\mathbb I_3 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0
\end{bmatrix},
$$

with the rows in each family's order, $(p, v, \theta, c_i, b_a, b_\omega)$ and $(R, v, p, c_i, b_\omega, b_a)$, one row
block per foot. The first three columns translate the world, and the last one, $\mathbf u_\psi$, turns it about the
vertical; a column's sign is a convention, and a turn about $\hat{\mathbf g}$ spans the same direction. For the whole
window the same columns are stacked over its states. Bloesch's directions depend on the state; Hartley's are constant,
because a rotation about the origin and a translation are left multiplications by a fixed group element. Apart from
degenerate motions, no rotation at all for instance, everything else is observable while a foot is on the ground: roll,
pitch, the body-frame velocity, the biases and the footholds relative to the base in body coordinates.

### Why the residuals are written in the body frame

A consistent estimator must not gain information along $\mathbf U$ from its measurements. Let $\mathbf A_r$ be the rows
of $\mathbf A$ from the transition and kinematic residuals, every row but the arrival's. Consistency inside the window
requires

$$
\mathbf A_r\,\mathbf U = \mathbf 0 :
$$

the arrival may keep the information on position and yaw that it inherited from the initial prior, but the window's own
residuals must not add any. Every transition and kinematic residual of this page is **invariant** under the four
motions, so this holds exactly, at any linearization point, not only at a zero residual.

- **Bloesch's residuals** are functions of quantities seen from the body at $t_j$: under
  $\mathbf p \mapsto \mathbf R'\mathbf p + \mathbf t$, $\mathbf v_b \mapsto \mathbf R'\mathbf v_b$,
  ${}^{\mathcal W}\mathbf R_{\mathcal B} \mapsto \mathbf R'\,{}^{\mathcal W}\mathbf R_{\mathcal B}$, for every position
  $\mathbf p$ of base and feet and $\mathbf R'$ a rotation about the vertical, none of them changes. The world-frame
  residual $\mathbf T_j\mathbf e^{\mathrm f}_j$ would instead rotate with the world: along the yaw direction its
  derivative is $\mathbf G_0\mathbf T_j\mathbf e^{\mathrm f}_j$, with
  $\mathbf G_0 = \operatorname{blockDiag}([\mathbf e_z]_\times, [\mathbf e_z]_\times, \mathbf 0, [\mathbf e_z]_\times, \dots, [\mathbf e_z]_\times, \mathbf 0, \mathbf 0)$,
  which is not zero at a solution of noisy data. Gauss-Newton turns it into information on yaw that the model does not
  contain, about as large as the $\chi^2$ of the transition residuals, and the slide accumulates it in the arrival.
- **Hartley's residuals.** For $\mathbf G$ a rotation about the vertical or a translation, the prediction moves along,
  $f_j(\mathbf G\mathbf X, \boldsymbol\theta) = \mathbf G\,f_j(\mathbf X, \boldsymbol\theta)$, since $\mathbf G$
  commutes with the gravity element $\mathbf D_j$ and with the shift. Hence
  $\mathbf r_j(\mathbf G\mathbf X_j, \mathbf G\mathbf X_{j+1}) = \operatorname{Log}(f_j(\mathbf X_j)^{-1}\mathbf G^{-1}\mathbf G\mathbf X_{j+1}) = \mathbf r_j(\mathbf X_j, \mathbf X_{j+1})$.
  The world form $\operatorname{Log}(\mathbf X_{j+1}f_j(\mathbf X_j)^{-1})$ is only equivariant: under $\mathbf G$ it
  becomes $\operatorname{Ad}_{\mathbf G}$ times itself, a rotation of the residual for the yaw, and for a translation a
  shear that adds $\mathbf t \times \mathbf r_R$ to its position and foot components. At a solution of noisy data that
  is not the residual itself, and Gauss-Newton turns the difference into information on yaw and translation, which grows
  with the distance from the origin.
- **The kinematic residual**
  $\mathbf y_{i,j} - ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top(\mathbf p_{c_i,j} - \mathbf p_{b,j})$ is invariant
  in both families.

### The arrival: anchor and invariant coordinates

Inside the window only the arrival holds information along $\mathbf U$, inherited from the initial prior through the
slides. The slide cannot add any: the new arrival's quadratic is the least the three factors' squared residuals can be
over $\delta\mathbf x_s$, so along a direction $\mathbf u$ of $\mathbf U$ it is at most their value with the same motion
$\mathbf u$ applied to $\mathbf x_s$, where the transition and the kinematics do not change. The new arrival's
information along $\mathbf U$ is therefore at most the old arrival's, evaluated with the Jacobian the slide used. It
grows only if that Jacobian, along $\mathbf U$, grows as the oldest state moves from its anchor, and that is where the
two windows' arrivals differ.

**Hartley's: the Jacobian at the anchor.** $\mathbf U_{\mathrm{Hartley}}$ is constant in left increments, and the
arrival's Jacobian $\mathbf W_0\mathbf S_0$ is constant too, so its information along $\mathbf U$ is what it was when
the arrival was formed, slide after slide. The exact Jacobian would contain $\mathbf J_l^{-1}(\boldsymbol\xi_{s,X})$,
and $\mathbf J_l^{-1}(\boldsymbol\xi)\mathbf u = \mathbf u - \tfrac12[\boldsymbol\xi, \mathbf u] + \cdots$. For a
translation the bracket is again a translation of the base and every foot, by $\boldsymbol\xi_R \times \mathbf t$, so
translations never gain information. For the yaw,

$$
[\boldsymbol\xi, \mathbf u_\psi] = \big(\boldsymbol\xi_R \times \mathbf e_z,\ \boldsymbol\xi_v \times \mathbf e_z,\ \boldsymbol\xi_p \times \mathbf e_z,\ \boldsymbol\xi_{c_i} \times \mathbf e_z, \dots\big),
$$

which has components along roll, pitch, the velocity and the feet relative to the base: directions on which the arrival
holds information. With the exact Jacobian, every relinearization away from the anchor would give the arrival a little
information on yaw, and the slide would pass it into the next arrival. Keeping the anchor's Jacobian removes this leak
at the price of the first-estimate fixed point of [The estimation problem](#the-estimation-problem). It is also what
the invariant EKF does.

**Bloesch's: invariant coordinates.** An arrival on the plain difference $\mathbf x_s \boxminus \mathbf x^{\mathrm a}$
would hold no information along $\mathbf U(\mathbf x^{\mathrm a})$ beyond the prior's, but with its Jacobian following
$\mathbf x_s$ it would gain information along $\mathbf U(\mathbf x_s)$, which moves with the state, once $\mathbf x_s$
drifts from the anchor; first-estimate Jacobians are the textbook remedy, and the invariant coordinates are this
window's. Their Jacobian at the current state is $\mathbf W_0\boldsymbol\Xi(\mathbf x_s)$, and

$$
\boldsymbol\Xi(\mathbf x_s)\,\mathbf U_{\mathrm{Bloesch}}(\mathbf x_s) = \begin{bmatrix} \mathbf 0 \\ \mathbf E(\mathbf x_s) \end{bmatrix}
$$

at every point, the zero block on the $12 + 3m$ rows of $\boldsymbol\phi$ and $\mathbf E$ an invertible $4 \times 4$
block on the position and the heading. Along $\mathbf U$ only the position and the heading move, and the arrival's
information on them is the prior's, however far $\mathbf x_s$ moves; every factor is still relinearized at the current
estimates, and the window remains a cost.

Started from an initial prior with no information along $\mathbf U$, both windows therefore keep
$\lVert\mathbf A\,\mathbf U\rVert$ at rounding level slide after slide. Such a prior leaves $\boldsymbol\Lambda$
singular along $\mathbf U$: its steps must be taken with minimum norm, it has no covariance, and $\mathbf A\,\mathbf U$
is to be formed directly, as $\mathbf U^\top\boldsymbol\Lambda\,\mathbf U$ squares the small numbers.

### What to evaluate

Consistency is compared along the observable directions only: roll, pitch, the body-frame velocity, the biases and the
footholds relative to the base in body coordinates. It is measured by the normalized estimation error squared, the error
weighted by the inverse of the reported covariance, and by how often the truth falls inside the reported covariance. The
world-frame velocity contains the unobservable yaw. Hartley's covariance mixes the attitude into the position and foot
blocks through the lever arm from the working frame's origin, so it is mapped to those quantities first. Roll and pitch
are observable while the body rotates about an axis that is not perpendicular to gravity; when it does not rotate at
all, standing perfectly still, they trade off against the horizontal accelerometer bias and are fixed only by the bias
prior. Position drift is measured over windows after aligning each window's start in translation and yaw, otherwise the
yaw error at the start counts as drift.

## One MHE step

> **Algorithm: one step, from sample $k$ to sample $k + 1$, in either window.**
>
> 0. **Start** (once). The first window holds $\mathbf x_0$ with its first arrival ([The first
>    arrivals](#the-first-arrivals)): for Bloesch's window the EKF's prior, its feet at the first sample's kinematics;
>    for Hartley's the prior on the base and the biases, in a working frame at its base if that lies farther than 30 m
>    from the origin, and the feet in contact at the first sample placed by their kinematics. The first sample's
>    kinematic residual is added, and the window solved as in step 5.
> 1. **Add a state**, one per sample, over an interval of the robot's cycle. Bloesch's window: $\mathbf x_{k+1}$ is the
>    discrete transition of $\mathbf x_k$ with the reading interval $k$ holds. Hartley's window: the sample's contact
>    events follow the rule of [Contacts in the window](#contacts-in-the-window);
>    $\mathbf x_{k+1} = f_k(\pi\mathbf x_k)$ over the feet that stay, and each foot added at
>    $\mathbf p_b + {}^{\mathcal W}\mathbf R_{\mathcal B}\mathbf y_{i,k+1}$.
> 2. **Add the transition residual** $(k, k + 1)$, its covariance evaluated once, at the solved $\mathbf x_k$, and
>    factored by Cholesky: Bloesch's $\mathbf Q_k$ with the stance rule's slip densities, the front end's scale on a
>    stance interval, every foot's rows kept; Hartley's $\mathbf Q^{\mathrm L}_k$ over the feet in
>    $\mathcal C'_k \cap \mathcal C'_{k+1}$, by Van Loan for the base and the biases and
>    $s_{i,k}\sigma_c^2\delta t\,\mathbb I_3$ per foot.
> 3. **Add the kinematic residual** of $\mathbf x_{k+1}$, stacked over $\mathcal K_{k+1}$ and whitened with
>    $\mathbf R_{k+1}$: in Bloesch's window every contact but those flagged in contact at a repeated joint sample; in
>    Hartley's the corrected and the added feet at a fresh sample, none at a repeated one. To check against the
>    invariant EKF, freeze the corrected feet at the warm start.
> 4. **Slide.** While the window spans more than $N$ intervals, marginalize its oldest state from the three factors that
>    touch it, by QR, into a new arrival anchored at the current estimate of the next state:
>    $\mathbf W_0 = \mathsf T_{22}\boldsymbol\Xi^+$ in Bloesch's window, $\mathbf W_0 = \mathsf T_{22}$ on the columns
>    $\mathbf S'_0$ in Hartley's, and $\mathbf c_0 = \mathbf t_2$. Then, in Hartley's window, move the working frame to
>    the newest base if that lies farther than 30 m from its origin.
> 5. **Solve** from the warm start: by QR sweeps and full Gauss-Newton steps, under the retreat rule for Bloesch's
>    window and the convergence rule for Hartley's, or the four-step rule, the custom kernel's candidate for the robot;
>    or by Fatrop or acados through CasADi and acados_template ([Solving one window](#solving-one-window)).
> 6. **Output** $\mathbf x^\star_{k+1}$ and its covariance $(\mathsf R_{k+1,k+1}^\top\mathsf R_{k+1,k+1})^{-1}$ from a
>    fresh sweep at the solution, or from the kernel's last factorization; Hartley's moved to the world by the working
>    frame's origin.

## Numerical notes

**Conditioning.** The transition weights are badly conditioned: along each axis the position-velocity block of
$\mathbf Q_j$ has a condition number of about $12/\delta t^2$, $4.8 \times 10^5$ at 200 Hz and $1.9 \times 10^6$ at 400
Hz, and $\mathbf Q^{\mathrm L}_j$ is conditioned alike. Every covariance is therefore whitened by its Cholesky factor
and never inverted, and every elimination, the solve's sweep as the slide, is a QR factorization of the whitened
Jacobian, never the normal equations, whose condition number is the square of the Jacobian's. A transition's whitener
grows as $\delta t^{-3/2}$ as its interval shrinks, and with it the rounding floor of a step in the window's metric;
every interval is the robot's cycle ([Positive definiteness](#positive-definiteness)), so the cycle sets that floor.

**Lever arms and the working frame.** Left increments put the lever arm from the origin into Hartley's Jacobians, so the
rounding floor of a step and the pivots of the sweep grow with the distance of the states from the origin. Three devices
keep it short: the working frame within 30 m of the newest base; the translation of each window to its oldest base
before Fatrop or acados see it; and the custom kernel's body increments, whose Jacobians do not see the pose, with an
arrival whitener $\tilde{\mathbf W}_0$ that reads no translation. Bloesch's increments are additive or in the body
frame, and its Jacobians hold only differences of positions: it needs none of the three.

**The process noise.** The windows built in Python take $\mathbf Q^{\mathrm L}_j$ from one Van Loan exponential computed
in coordinates scaled by each block's leading standard deviation, $\sigma_\omega\sqrt{\delta t}$,
$\sigma_a\sqrt{\delta t}$, $\sigma_a\sqrt{\delta t^3/3}$, $\sigma_{b_\omega}\sqrt{\delta t}$ and
$\sigma_{b_a}\sqrt{\delta t}$ with $\sigma_a^2$ the largest entry of $\boldsymbol\Sigma_a$, so that every block keeps
its relative accuracy though the blocks span many orders of magnitude, and $\mathbf B_j$ from the automatic derivative
of $\mathbf r_j$. The custom kernel sums the series

$$
\mathbf Q^{\mathrm L}_j = \sum_{q \ge 0}\frac{\delta t^{\,q+1}}{(q+1)!}\,\mathcal L^q[\mathbf Q_c], \qquad
\mathcal L[\mathbf Y] = \mathbf A^{\mathrm L}\mathbf Y + \mathbf Y(\mathbf A^{\mathrm L})^\top ,
$$

which follows from
$\tfrac{\mathrm d}{\mathrm d\tau}\big(e^{\mathbf A^{\mathrm L}\tau}\mathbf Q_c e^{\mathbf A^{\mathrm L\top}\tau}\big) = \mathcal L\big[e^{\mathbf A^{\mathrm L}\tau}\mathbf Q_c e^{\mathbf A^{\mathrm L\top}\tau}\big]$,
until two terms lie below $10^{-17}$ in the same scaled coordinates, and takes Van Loan's exponential from
$\lVert{}^{\mathcal B}\hat{\boldsymbol\omega}_j\rVert\delta t = 1$ up, or when the series has not settled in 40 terms;
it sums $\mathbf B_j$'s series below the same rate and takes the exponential above. Bloesch's $\mathbf Q_j$ is the
closed form of its table, with $\boldsymbol\Gamma_2$ and $\boldsymbol\Gamma_3$.

**Series at small angles.** Every linearization takes place at a zero increment, where the closed forms of
$\operatorname{Exp}$, $\operatorname{Log}$, the Jacobians and $\boldsymbol\Gamma_n$ are $0/0$. Each map switches to its
power series below a threshold angle, and the residuals whose automatic derivatives give the Jacobians keep their value,
their Jacobian and their Hessian exact at exactly zero angle. The residual rotations of the windows stay far from
$\pi$, near which the logarithm's series branch would be wrong.

**The window's metric.** Two solutions of one window are compared by

$$
\varepsilon = \big\lVert\mathsf R^\star\,(\mathbf x_{s:k} \boxminus \mathbf x^\star_{s:k})\big\rVert ,
$$

$\mathsf R^\star$ the chained QR factor at the reference solution $\mathbf x^\star_{s:k}$, the attitudes projected onto
$SO(3)$ first: a distance in posterior standard deviations of the whole window, which bounds the difference of every
linear function of the states by $\varepsilon$ times its posterior standard deviation. The reference solution is the
reference Gauss-Newton's, under the window's own rule, and every other solver is held within $10^{-3}$ of it, window by
window ([The window solvers](solvers.md)). The solvers' agreement, the stopping rules' thresholds and the rounding
floors are all read in this unit.

## Correspondence with the papers

**Bloesch's model.**

| this page | Bloesch et al. 2012 |
| --- | --- |
| $\mathcal W$, $\mathcal B$; ${}^{\mathcal W}\mathbf R_{\mathcal B}$ | $I$ (inertial), $B$; $C^\top$, their $C = {}^{\mathcal B}\mathbf R_{\mathcal W}$ |
| $\mathbf x$, $\delta\mathbf x$ | Eq. (8)–(13) |
| $\mathbf p_b$, $\mathbf v_b$, $\mathbf p_{c_i}$; $\mathbf b_a$, $\mathbf b_\omega$; ${}^{\mathcal B}\tilde{\mathbf a}$, ${}^{\mathcal B}\tilde{\boldsymbol\omega}$ | $r$, $v$, $p_i$; $b_f$, $b_\omega$; $\tilde f$, $\tilde\omega$ |
| $\delta\boldsymbol\theta$, the right increment of ${}^{\mathcal W}\mathbf R_{\mathcal B}$ | $\delta\phi$, the left error of the JPL quaternion of $C$: the same vector |
| joint angles, $\mathrm{fk}_i$, its Jacobian | $\alpha$, $\mathrm{lkin}_i$, $J_{\mathrm{lkin},i}$ |
| $\mathbf y_{i,j}$; $\sigma_q^2\mathbb I$; $\boldsymbol\Sigma_{\mathrm{kin}}$ | $\tilde s_i$; $R_\alpha$; $R_s$ |
| $\boldsymbol\Sigma_a$ (diagonal in $\mathcal B$), $\sigma_\omega^2\mathbb I_3$, $\sigma_{b_a}^2\mathbb I_3$, $\sigma_{b_\omega}^2\mathbb I_3$, $\boldsymbol\Sigma_{c_i}$ | $Q_f$ (isotropic in the paper), $Q_\omega$, $Q_{bf}$, $Q_{b\omega}$, $Q_{p,i}$ |
| $\boldsymbol\Gamma_n$ | Eq. (28)–(29) |
| sensor and process model; measurement model and its noise | Eq. (1)–(7), (14)–(21); Eq. (22)–(27) |
| discrete transition | Eq. (30)–(37) |
| $\mathbf T_j\mathbf Q_j\mathbf T_j^\top$, the world-frame process noise | the matrix below Eq. (44) |
| unobservable directions | Eq. (64)–(66) and Table I |

**Hartley's model.**

| this page | Hartley et al. RSS 2018 | Hartley et al. IJRR 2020 |
| --- | --- | --- |
| ${}^{\mathcal W}\mathbf R_{\mathcal B}$, $\mathbf v_b$, $\mathbf p_b$, $\mathbf p_{c_i}$; $\boldsymbol\theta = (\mathbf b_\omega, \mathbf b_a)$ | $R_t$, $v_t$, $p_t$, $d_t$; $\theta_t$, (15) | $\mathbf R_t$, $\mathbf v_t$, $\mathbf p_t$, $\mathbf d_t$; (22) |
| increment $\boldsymbol\delta$, truth relative to estimate | $-\xi$, from (1) | $-\boldsymbol\xi$, from (1) |
| joint angles, $\mathrm{fk}_i$, its Jacobian, $\sigma_q^2\mathbb I$ | $\alpha$, $h_p$, $J_v$, $\Sigma^\alpha$, (9)–(11) | $\alpha$, $h_p$, $J_p$, $\Sigma^\alpha$, (15)–(17) |
| $\sigma_\omega^2$, $\boldsymbol\Sigma_a$, $\sigma_{b_\omega}^2$, $\sigma_{b_a}^2$, $\sigma_c^2$ | $\Sigma^g$, $\Sigma^a$, $\Sigma^{bg}$, $\Sigma^{ba}$, $\Sigma^v$; Table I | the same; Table 1 |
| $\boldsymbol\Gamma_n(\boldsymbol\omega, \delta t)$ | – | $\Gamma_n(\boldsymbol\omega\delta t)\,\delta t^n$, (48)–(49) |
| $SE_{2+m}(3)$, $\operatorname{Ad}$, $\operatorname{Exp}$ | Sec. III-A | (6), (7), (62)–(66) |
| continuous model | (4), (18) | (8)–(9), (24)–(25) |
| $f_j$, the exact zero-order hold | –, Euler in Sec. IV-E | (50) |
| $\mathbf A^{\mathrm L}$, $\boldsymbol\Phi^{\mathrm L}_j$ | – | (34), (54)–(57) |
| $\mathbf Q^{\mathrm L}_j$ and its world form | – | (52), (59) |
| kinematic residual, whose world form is the innovation | (12)–(14) | (18)–(20) |
| adding and removing feet | Sec. V | (30)–(32) |
| $\mathbf U_{\mathrm{Hartley}}$ | Sec. III-D | Sec. 5.4 |

The moving horizon formulation itself, the residuals, the arrival cost, the marginalization and the solvers, is in none
of these papers: it is built here on their models and discretizations. Neither is the front end's scale of the stance
slip density: with $s_{i,j} = 1$ the two models are the published ones. Two related formulations make other choices.
Invariant smoothing (Chauchat, Barrau and Bonnabel, 2018) writes smoothing problems for group-affine systems with
increments on the right, propagation residuals $\operatorname{Log}(f(\mathbf X_j)^{-1}\mathbf X_{j+1})$, and the
residual-dependent Jacobian factors set to the identity, optionally the prior's Jacobian too; on Hartley's model the
unobservable directions are not constant in right increments, so that simplification is not free of leaks here. The
invariant smoother of Yoon, Kim and Park (2024) applies the idea to legged robots on $SE_{N+2}(3)$, with world-form
residuals and the same simplification, and another model: propagation with the attitude frozen over the step, every foot
kept in the state with a slip-dependent contact covariance, and an additional contact-loop factor. Hartley's window here
keeps the invariant EKF's model, the exact Jacobians of body-frame residuals, and only the arrival at its first
estimate.

**References.**

- M. Bloesch, M. Hutter, M. A. Hoepflinger, S. Leutenegger, C. Gehring, C. D. Remy and R. Siegwart, *State Estimation
  for Legged Robots – Consistent Fusion of Leg Kinematics and IMU*, Robotics: Science and Systems, 2012,
  [doi:10.15607/RSS.2012.VIII.003](https://doi.org/10.15607/RSS.2012.VIII.003).
- R. Hartley, M. Ghaffari Jadidi, J. W. Grizzle and R. M. Eustice, *Contact-Aided Invariant Extended Kalman Filtering
  for Legged Robot State Estimation*, Robotics: Science and Systems XIV, 2018,
  [doi:10.15607/RSS.2018.XIV.050](https://doi.org/10.15607/RSS.2018.XIV.050).
- R. Hartley, M. Ghaffari, R. M. Eustice and J. W. Grizzle, *Contact-Aided Invariant Extended Kalman Filtering for Robot
  State Estimation*, The International Journal of Robotics Research 39(4):402–430, 2020,
  [doi:10.1177/0278364919894385](https://doi.org/10.1177/0278364919894385).
- P. Chauchat, A. Barrau and S. Bonnabel, *Invariant Smoothing on Lie Groups*, IEEE/RSJ IROS, 2018, pp. 1703–1710,
  [doi:10.1109/IROS.2018.8594068](https://doi.org/10.1109/IROS.2018.8594068).
- Z. Yoon, J.-H. Kim and H.-W. Park, *Invariant Smoother for Legged Robot State Estimation With Dynamic Contact Event
  Information*, IEEE Transactions on Robotics 40:193–212, 2024,
  [doi:10.1109/TRO.2023.3328202](https://doi.org/10.1109/TRO.2023.3328202).
- C. F. Van Loan, *Computing Integrals Involving the Matrix Exponential*, IEEE Transactions on Automatic Control
  23(3), 1978.
- L. Vanroye, A. Sathya, J. De Schutter and W. Decré, *FATROP: A Fast Constrained Optimal Control Problem Solver for
  Robot Trajectory Optimization and Control*, IEEE/RSJ IROS, 2023, arXiv:2303.16746.
- J. A. E. Andersson, J. Gillis, G. Horn, J. B. Rawlings and M. Diehl, *CasADi: a software framework for nonlinear
  optimization and optimal control*, Mathematical Programming Computation 11(1):1–36, 2019.
- R. Verschueren, G. Frison, D. Kouzoupis, J. Frey, N. van Duijkeren, A. Zanelli, B. Novoselnik, T. Albin, R. Quirynen
  and M. Diehl, *acados – a modular open-source framework for fast embedded optimal control*, Mathematical Programming
  Computation 14, 2022, arXiv:1910.13753.
- G. Frison and M. Diehl, *HPIPM: a high-performance quadratic programming framework for model predictive control*,
  IFAC-PapersOnLine 53(2), 2020, arXiv:2003.02547.
