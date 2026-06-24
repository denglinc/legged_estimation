# Moving Horizon Estimation (MHE)

Moving horizon estimation (MHE) in `legged_estimation` retains the most recent $N$ IMU intervals (default $N = 10$, spanning $N + 1$ states $\mathbf x_{s:k} = (\mathbf x_s, \dots, \mathbf x_k)$ with $s = \max(0, k - N)$) and solves jointly over the sliding window as a structured weighted nonlinear least-squares or fixed-point problem.

Both MHE formulations — **Bloesch MHE** and **Hartley $SE_{2+m}(3)$ InMHE** — lift their corresponding filter models onto a sliding state chain using the same sensor models, GMO contact front end, Householder QR arrival marginalization, stopping policies, and four solver backends.

| Property | Bloesch MHE | Hartley InMHE |
| :--- | :--- | :--- |
| **State at $t_j$** | Base pose/velocity, all $m$ contacts, biases ($15 + 3m$, 27D on quadruped) | Base + $m_j$ active stance contacts in $SE_{2+m_j}(3)$, biases ($15 + 3m_j$, 21D in trot) |
| **Increments** | Additive vectors + right body-frame attitude $\delta\boldsymbol\theta \in \mathcal B$ | Left group increment $\boldsymbol\delta \in \mathcal W$ + additive biases $\delta\mathbf b = (\delta\mathbf b_\omega, \delta\mathbf b_a)$ |
| **Discrete transition** | Attitude frozen at start of step | Zero-order hold ($\boldsymbol\Gamma_0, \boldsymbol\Gamma_1, \boldsymbol\Gamma_2$) |
| **Contacts** | Every foot kept in every state; finite swing density | Foot exists in state only from touchdown to lift-off |
| **Arrival cost** | Analytical derivative in invariant coordinates separating yaw and position | First-estimate Jacobian frozen at anchor $\mathbf W_0\mathbf S_0$ |
| **Optimality condition** | Minimizer of scalar objective $J(\mathbf x_{s:k})$ | First-estimate fixed point $\mathbf A_{\mathrm{FE}}^\top \mathbf e = \mathbf 0$ (no scalar objective) |
| **Gauss–Newton step** | Full steps + Armijo backtracking retreat on non-contracting steps | Full steps (no merit function) |

- {doc}`bloesch_mhe`: Nonlinear least-squares objective with body-frame transition residuals and invariant-coordinate arrival cost.
- {doc}`hartley_inmhe`: $SE_{2+m}(3)$ transition residuals, dynamic contact chains, anchor-Jacobian fixed point, and 30 m working frame.
- {doc}`solvers`: Chain-QR Gauss–Newton (SRIF/RTS), `C++17` `Eigen` kernel (`0` heap allocations), stopping policies (`p3`), and `Fatrop`/`acados` Form B transcription.

---

## 1. Sliding-Window Factor Formulation

### Three Factor Types & Whitening

Three factor families enter each window:

1. **Arrival cost** $\mathbf e^0(\mathbf x_s)$ (pre-whitened): summarizes all measurements and transitions prior to $t_s$.
2. **Transition residuals** $\mathbf e^{\mathrm f}_j(\mathbf x_j, \mathbf x_{j+1})$ for $j = s, \dots, k - 1$, weighted by $\mathbf Q_j^{-1}$ (Bloesch) or $(\mathbf Q^{\mathrm L}_j)^{-1}$ (Hartley).
3. **Kinematic residuals** $\mathbf e^{\mathrm y}_j(\mathbf x_j)$ for every state whose sample measures contacts $\mathcal K_j$, weighted by $\mathbf R_j^{-1}$.

Each unwhitened factor residual $\mathbf r_f$ with covariance $\boldsymbol\Sigma_f = \mathbf L_f\mathbf L_f^\top$ (lower-triangular Cholesky factor $\mathbf L_f$) enters whitened via its triangular whitener $\mathbf W_f = \mathbf L_f^{-1}$ (applied by triangular solve without inverting $\boldsymbol\Sigma_f$), so $\lVert\mathbf W_f\mathbf r_f\rVert_2^2 = \mathbf r_f^\top\boldsymbol\Sigma_f^{-1}\mathbf r_f = \lVert\mathbf r_f\rVert_{\boldsymbol\Sigma_f^{-1}}^2$. Stacking all whitened factor residuals ($\mathbf e^0$, $\mathbf W^{\mathrm f}_j\mathbf e^{\mathrm f}_j$, $\mathbf W^{\mathrm y}_j\mathbf e^{\mathrm y}_j$) gives $\mathbf e(\mathbf x_{s:k})$ and block-bidiagonal Jacobian $\mathbf A(\mathbf x_{s:k}) = \partial\mathbf e / \partial\delta\mathbf x_{s:k}$, defining the block-tridiagonal Gauss–Newton information (normal) matrix $\boldsymbol\Lambda = \mathbf A^\top\mathbf A$ and Gaussian negative log-posterior:

$$
J(\mathbf x_{s:k}) = \tfrac12\big\lVert\mathbf e^0(\mathbf x_s)\big\rVert_2^2 +
\tfrac12\sum_{j=s}^{k-1}\big\lVert\mathbf e^{\mathrm f}_j(\mathbf x_j, \mathbf x_{j+1})\big\rVert^2_{\mathbf Q_j^{-1}} +
\tfrac12\sum_{j=s}^{k}\big\lVert\mathbf e^{\mathrm y}_j(\mathbf x_j)\big\rVert^2_{\mathbf R_j^{-1}}
= \tfrac12\big\lVert\mathbf e(\mathbf x_{s:k})\big\rVert_2^2 .
$$

All factor whiteners are frozen at factor creation (each transition's $\mathbf Q$ evaluated once at the solved $\mathbf x_j$; each $\mathbf R_j$ depending only on measured joint angles), avoiding weight-derivative or $\tfrac12\log\det\mathbf Q_j$ bias terms. The online estimate reported at $t_k$ is the newest state $\mathbf x^\star_k$ (older window states are smoothed), with Gauss–Newton covariance $\mathbf P_k = [\boldsymbol\Lambda^{-1}]_{kk} = (\mathcal R_{kk}^\top\mathcal R_{kk})^{-1}$.

### Gauss–Newton Decrement ($\sigma$ Metric) & Positive Definiteness

Any window increment $\delta\mathbf x_{s:k}$ is measured by its **Gauss–Newton decrement** in the window's posterior information metric $\boldsymbol\Lambda = \mathbf A^\top\mathbf A$:

$$
\eta = \lVert\delta\mathbf x_{s:k}\rVert_{\boldsymbol\Lambda} = \lVert\mathbf A\,\delta\mathbf x_{s:k}\rVert_2 = \big(\delta\mathbf x_{s:k}^\top\,\boldsymbol\Lambda\,\delta\mathbf x_{s:k}\big)^{1/2}.
$$

By Cauchy–Schwarz, any linear functional $\boldsymbol\ell^\top\delta\mathbf x_{s:k}$ changes by at most $\eta$ times its posterior standard deviation $(\boldsymbol\ell^\top\boldsymbol\Lambda^{-1}\boldsymbol\ell)^{1/2}$. Step decrements $\eta$ are therefore expressed in posterior standard deviations ($\sigma$) for stopping rules and cross-solver parity tolerances.

Because all continuous noise densities are positive and finite and every step uses $\delta t > 0$, both $\mathbf Q_j$ and $\mathbf Q^{\mathrm L}_j$ are positive definite, and forward elimination yields $\boldsymbol\Lambda \succ 0$ without gauge-pinning position or yaw.

---

## 2. Sliding the Window: Arrival Cost & QR Marginalization

### Square-Root Information Form

The arrival cost is stored in square-root information form around a fixed anchor $\mathbf x^{\mathrm a}$:

$$
\mathbf e^0(\mathbf x_s) = \mathbf W_0\,\mathbf S_0\,\boldsymbol\xi_s + \mathbf c_0 ,
\qquad
\tfrac12\big\lVert\mathbf e^0(\mathbf x_s)\big\rVert_2^2 = \tfrac12\boldsymbol\xi^\top\boldsymbol\Lambda_0\boldsymbol\xi + \mathbf g_0^\top\boldsymbol\xi + \gamma_0 ,
$$

where $\boldsymbol\xi = \mathbf S_0\boldsymbol\xi_s$ selects coordinates covered by the prior (all coordinates in Bloesch; all except newly touching-down feet at $t_s$ in Hartley), $\boldsymbol\Lambda_0 = \mathbf W_0^\top\mathbf W_0$ is the prior information matrix, $\mathbf g_0 = \mathbf W_0^\top\mathbf c_0$ is the prior gradient at the anchor, and $\gamma_0 = \tfrac12\lVert\mathbf c_0\rVert_2^2$. In general $\mathbf c_0 \neq \mathbf 0$; omitting $\mathbf c_0$ shifts the prior mean onto the anchor.

### Marginalizing $\mathbf x_s$ via Householder QR

When appending $\mathbf x_{k+1}$ causes the window to exceed $N$ intervals, $\mathbf x_s$ is marginalized out of only the three factors touching $\mathbf x_s$: the previous arrival cost, the kinematics of $\mathbf x_s$, and the transition $(s, s+1)$, linearized at the previous window solution. Stacking their whitened Jacobians $\mathbf A_{\mathrm m} = [\mathbf A_s,\ \mathbf A_{s+1}(\mathbf S'_0)^\top]$ and residual $\mathbf e_{\mathrm m}$ (dropping untouched columns of $\mathbf x_{s+1}$ via $\mathbf S'_0$) and applying one Householder QR decomposition ($\mathcal Q^\top\mathcal Q = \mathbf I$) gives:

$$
\begin{bmatrix} \mathbf A_s & \mathbf A_{s+1}(\mathbf S'_0)^\top & \mathbf e_{\mathrm m} \end{bmatrix} = \mathcal Q
\begin{bmatrix} \mathcal R_{11} & \mathcal R_{12} & \mathbf d_1 \\ \mathbf 0 & \mathcal R_{22} & \mathbf d_2 \\ \mathbf 0 & \mathbf 0 & \ast \end{bmatrix}
\quad\Longrightarrow\quad
\mathbf W_0 \leftarrow \mathcal R_{22},\quad \mathbf c_0 \leftarrow \mathbf d_2,\quad \mathbf S_0 \leftarrow \mathbf S'_0 ,
$$

anchored at the current estimate of $\mathbf x_{s+1}$ (with Bloesch projecting $\mathcal R_{22}$ into invariant coordinates via $\mathbf W_0 = \mathcal R_{22}\boldsymbol\Xi^\dagger$; see {doc}`bloesch_mhe`).

### Numerical Conditioning of QR vs. Normal-Equation Schur Complement

In exact arithmetic, $\mathcal R_{22}^\top\mathcal R_{22}$ and $\mathcal R_{22}^\top\mathbf d_2$ equal the Schur complement of the 3-factor normal matrix $\boldsymbol\Lambda^{\mathrm m} = \mathbf A_{\mathrm m}^\top\mathbf A_{\mathrm m}$ and gradient $\mathbf g^{\mathrm m} = \mathbf A_{\mathrm m}^\top\mathbf e_{\mathrm m}$ partitioned over $(\delta\mathbf x_s, \boldsymbol\xi_{s+1})$:

$$
\boldsymbol\Lambda_0 = \mathcal R_{22}^\top\mathcal R_{22} = \boldsymbol\Lambda^{\mathrm m}_{22} - \boldsymbol\Lambda^{\mathrm m}_{21}\big(\boldsymbol\Lambda^{\mathrm m}_{11}\big)^{-1}\boldsymbol\Lambda^{\mathrm m}_{12},
\qquad
\mathbf g_0 = \mathcal R_{22}^\top\mathbf d_2 = \mathbf g^{\mathrm m}_2 - \boldsymbol\Lambda^{\mathrm m}_{21}\big(\boldsymbol\Lambda^{\mathrm m}_{11}\big)^{-1}\mathbf g^{\mathrm m}_1 .
$$

In `float64`, however, the position–velocity block of $\mathbf Q_j$ has condition number $\sim 12/\delta t^2$ ($4.8\times 10^5$ at 200 Hz, $3\times 10^6$ at 500 Hz). Forming $\mathbf A_{\mathrm m}^\top\mathbf A_{\mathrm m}$ squares this condition number and suffers subtractive cancellation when subtracting $O(\delta t^{-3}\sigma_a^{-2})$ entries on every slide. Factoring $\mathbf A_{\mathrm m}$ directly via Householder QR avoids squaring the condition number.

:::{warning}
**Arrival-Cost Marginalization Requirements:**
1. **Three-factor scope**: Marginalizing from the full window's $\boldsymbol\Lambda$ double-counts factors that remain inside the window. Only the three factors touching $\mathbf x_s$ enter marginalization.
2. **Filtering prior vs. smoothed marginal**: Using the smoothed marginal covariance of $\mathbf x_{s+1}$ as the new arrival prior double-counts future measurements still present in the window.
3. **Linear offset $\mathbf c_0$**: Dropping $\mathbf c_0$ ($\mathbf g_0 = \mathbf W_0^\top\mathbf c_0$) shifts the prior mean onto the anchor state.
4. **Full dense $\mathbf W_0$**: Diagonalizing $\boldsymbol\Lambda_0$ discards base–foot and base–bias correlations and introduces spurious information along unobservable gauge directions.
5. **Newly added contacts**: A foot touching down at $t_{s+1}$ has no prior from $t_s$; its coordinates must be excluded from $\mathbf S_0$.
6. **Single use of $\mathbf y_0$**: Placing initial feet with a correlated prior while retaining $\mathbf y_0$ as a window kinematic factor double-counts $\mathbf y_0$ across subsequent slides.
:::

---

## 3. Body-Frame Residuals & Window Observability

Observability consistency inside a window requires non-arrival residuals $\mathbf A_r$ to contribute zero Fisher information along the four unobservable directions $\mathbf U$ (3D translation + 1D yaw about gravity):

$$
\mathbf A_r\,\mathbf U = \mathbf 0 \qquad\text{at every linearization point, including at non-zero residuals.}
$$

- **Body-frame vs. world-frame residuals**: Both Bloesch's and Hartley's transition and kinematic residuals are expressed in the body frame, making them invariant under world translations and rotations about gravity so $\mathbf A_r\mathbf U = \mathbf 0$ holds away from zero residual. World-frame residuals rotate with the world frame (equivariant rather than invariant); at non-zero noisy residuals, Gauss–Newton turns that rotation derivative into spurious yaw and position information that accumulates in the arrival cost.
- **Arrival yaw preservation**:
  - **Bloesch MHE** parameterizes the arrival in invariant coordinates ({doc}`bloesch_mhe`), freezing yaw information while keeping a scalar objective $J$.
  - **Hartley InMHE** freezes the arrival Jacobian at its anchor $\mathbf W_0\mathbf S_0$ ({doc}`hartley_inmhe`), freezing yaw information via a first-estimate fixed point.

---

## 4. EKF–MHE Equivalence Identities

At horizon $N = 0$ (and for linear Gaussian models at any $N$), the MHE equations reduce to the Kalman filter equations, providing exact numerical regression checks for factor and solver implementations.

![Full 216 s Consistency and EKF-MHE Equivalence on Unitree B1](/figures/readme/b1_ekf_vs_mhe.png)

*216 s hardware run on Unitree B1 comparing Bloesch OC-EKF, Hartley InEKF, Bloesch MHE, and Hartley InMHE against motion capture.*

### Linear Gaussian Identities

For a linear Gaussian system $\mathbf x_{j+1} = \mathbf F_j\mathbf x_j + \mathbf w_j$, $\mathbf y_j = \mathbf H_j\mathbf x_j + \mathbf n_j$:

1. **One Kalman correction equals one $N=0$ least-squares step**:

   $$
   \big[(\mathbf P_j^-)^{-1} + \mathbf H_j^\top\mathbf R_j^{-1}\mathbf H_j\big]\delta\mathbf x_j^\star = \mathbf H_j^\top\mathbf R_j^{-1}\boldsymbol\nu_j \iff \delta\mathbf x_j^\star = \mathbf K_j\boldsymbol\nu_j,\quad \boldsymbol\Lambda^{-1} = \mathbf P_j^+ .
   $$

2. **One Kalman prediction equals one QR marginalization**:

   $$
   \mathbf Q_j^{-1} - \mathbf Q_j^{-1}\mathbf F_j\big((\mathbf P_j^+)^{-1} + \mathbf F_j^\top\mathbf Q_j^{-1}\mathbf F_j\big)^{-1}\mathbf F_j^\top\mathbf Q_j^{-1} = \big(\mathbf F_j\mathbf P_j^+\mathbf F_j^\top + \mathbf Q_j\big)^{-1} = (\mathbf P_{j+1}^-)^{-1} .
   $$

On any linear Gaussian model, the MHE's newest state and covariance match the Kalman filter's for every horizon $N$ to machine rounding (while older window states equal Rauch–Tung–Striebel smoothed estimates).

### Nonlinear Filter Equivalence Checks

- **Bloesch MHE vs. EKF**: At $N = 0$, one Gauss–Newton step from a prior reproduces a standard EKF update (mean and covariance assembled at the prior), and marginalizing a posterior with a zero-residual transition reproduces a standard EKF prediction. Over multiple steps (or relative to OC-EKF, which uses first-estimate points), Bloesch MHE relinearizes its non-invariant model across the window and differs slightly from OC-EKF.
- **Hartley InMHE vs. InEKF**: At $N = 0$ with one Gauss–Newton step, anchor arrival Jacobian, and corrected-foot kinematics frozen as linear models at the warm start, Hartley InMHE matches Hartley InEKF step by step to machine rounding across means, covariances, contact additions/removals, and deferred stale touchdowns. With full relinearization and $N = 10$, InEKF and InMHE agree to three digits on B1 and G1 ({doc}`../results/index`).

```{toctree}
:hidden:
:maxdepth: 2

bloesch_mhe
hartley_inmhe
solvers
```
