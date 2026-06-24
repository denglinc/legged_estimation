# Differentiable Noise Calibration (JAX)

`src/legged_estimation/differentiable/` formulates IMU, foot-slip, and kinematic noise covariance identification as a bi-level optimization problem {cite}`cheng2026legged_bilevel_calibration`: the inner level executes a `float64` `JAX` twin of the Kalman filter or sliding-window MHE, and the outer level updates gauge-projected log-variances against motion-capture velocity and tilt residuals via trust-region Levenberg–Marquardt, followed by 1D velocity NEES covariance scaling.

```text
                       ┌──────────────────────────────────────────────────┐
                       │  Outer Level: Trust-Region Levenberg–Marquardt   │
                       │  Update gauge-free log-variances  φ  (θ = θ₀+Bφ) │
                       └──────────────────┬───────────────▲───────────────┘
                                          │ θ             │ r(φ),  J = ∂r/∂φ
                                          ▼               │
                       ┌──────────────────────────────────┴───────────────┐
                       │  Inner Level: Differentiable JAX Estimator Twin  │
                       │  • EKF Twin  → Forward-Mode AD (jax.jvp + Pool)  │
                       │  • MHE Twin  → Implicit Function Theorem (IFT)   │
                       └──────────────────┬───────────────────────────────┘
                                          │ Estimated trajectory (v̂, R̂)
                                          ▼
                       ┌──────────────────────────────────────────────────┐
                       │  Motion-Capture Loss: Band-Limited Vel + Tilt    │
                       │  L(θ) = ½ mean ‖(e_v/σ_v, e_t/σ_t)‖²            │
                       └──────────────────┬───────────────────────────────┘
                                          │ Converged shape-optimal θ★
                                          ▼
                       ┌──────────────────────────────────────────────────┐
                       │  Post-Hoc Covariance Scale Calibration (NEES)    │
                       │  Bisect log c so mean e_kᵀ(c S_k + Σ_t)⁻¹ e_k = 3│
                       │  Final calibrated noise:  θ_cal = θ★ + log(c)·1  │
                       └──────────────────────────────────────────────────┘
```

- {doc}`differentiation`: `float64` `JAX` EKF and MHE twins, forward-mode `jax.jvp` column sharding, MHE Implicit Function Theorem (matrix-free QR-preconditioned solver), and EKF–MHE gradient comparison.
- {doc}`optimization`: Spectral trust-region Levenberg–Marquardt solver, comparison against Marquardt diagonal scaling and L-BFGS-B, zero-$\delta t$ multi-take G1 batching, adoption gates, and `scripts/train.py` CLI reference.

---

## 1. Log-Variance Parameterization

Calibration optimizes the log-variances $\boldsymbol\theta = \log\boldsymbol\sigma^2$ (`src/legged_estimation/differentiable/params.py`), matching each estimator family's covariance parameterization:

| Parameter Group | Physical Quantity | Units | Hartley (11 params) | Bloesch (16 params; 13 trained) |
| :--- | :--- | :--- | :--- | :--- |
| **Gyroscope** | $\sigma_\omega^2$ (isotropic density) | $\mathrm{rad^2/s}$ | `sigma2_w` | `sigma2_w` |
| **Accelerometer** | $\boldsymbol\Sigma_a = \operatorname{diag}(\sigma_{a,x}^2, \sigma_{a,y}^2, \sigma_{a,z}^2)$ | $\mathrm{m^2/s^3}$ | `sigma2_a_{x,y,z}` | `sigma2_a_{x,y,z}` |
| **Gyro bias RW** | $\sigma_{b_\omega}^2$ (isotropic density) | $\mathrm{rad^2/s^3}$ | `sigma2_bw` | `sigma2_bw` |
| **Accel bias RW** | $\sigma_{b_a}^2$ (isotropic density) | $\mathrm{m^2/s^5}$ | `sigma2_ba` | `sigma2_ba` |
| **Stance foot slip** | $\sigma_c^2$ (Hartley) / $\boldsymbol\Sigma_c^{\mathrm{st}}$ (Bloesch) | $\mathrm{m^2/s}$ | `slip` *(1 isotropic)* | `stance_{x,y,z}` *(3 diagonal)* |
| **Swing foot slip** | $\boldsymbol\Sigma_c^{\mathrm{sw}}$ (Bloesch only) | $\mathrm{m^2/s}$ | *N/A* | `swing_{x,y,z}` *(held fixed during LM)* |
| **Joint encoders** | $\sigma_{\mathbf q}^2$ (per joint, per sample) | $\mathrm{rad^2}$ | `sigma2_q` | `sigma2_q` |
| **Kinematic model** | $\boldsymbol\Sigma_{\mathrm{kin}}$ (diagonal in $\mathcal B$, per sample) | $\mathrm{m^2}$ | `sigma2_kin_{x,y,z}` | `sigma2_kin_{x,y,z}` |

### Parameterization Properties

1. **Log-space domain**: Parameterizing $\theta_i = \log \sigma_i^2$ enforces $\sigma_i^2 = e^{\theta_i} > 0$ without box constraints, expresses variances spanning $10^{-12}$ to $10^3$ in dimensionless log units (an increment of $+1$ multiplies a variance by $e$), and scales derivatives relatively via $\partial/\partial\theta_i = \sigma_i^2\,\partial/\partial\sigma_i^2$.
2. **Linearity of $\mathbf Q$ and $\mathbf R_y$ in $\boldsymbol\sigma^2$**: For fixed IMU inputs and biases, every process and measurement covariance in both families is linear in $\boldsymbol\sigma^2$:

   $$
   \mathbf Q_k(\boldsymbol\theta) = \sum_i e^{\theta_i}\,\mathbf Q_{k,i}, \qquad \mathbf R_{\mathbf y,k}(\boldsymbol\theta) = e^{\theta_q}\,\mathbf J_k\mathbf J_k^\top + \mathbf I \otimes \operatorname{diag}(e^{\boldsymbol\theta_{\mathrm{kin}}}),
   $$

   including Hartley's Van Loan integral (since $\mathbf Q_c$ is linear in $\boldsymbol\sigma^2$ and $\mathbf A^{\mathrm L}$ does not depend on $\boldsymbol\theta$). Discrete mean propagation, measurement functions, GMO contact flags, slip-scale multipliers $s_{i,k}$, and stale-packet masks are independent of $\boldsymbol\theta$.
3. **Held parameters**:
   - **Bloesch swing slip (`swing_{x,y,z}`)**: Held fixed during Levenberg–Marquardt (`FIXED["bloesch"]`), since it only must exceed the swing-velocity bound ({doc}`../ekf/bloesch_ekf`) where $L(\boldsymbol\theta)$ has near-zero curvature. It is scaled together with all other variances by the Stage-2 NEES factor $c$.
   - **Initial prior $\mathbf P_0$**: Held fixed as the post-still-window initial condition.
   - **Bias random walks on short takes**: On 4–27 s Unitree G1 motion-capture takes, bias random-walk densities are unidentifiable; `sigma2_bw` and `sigma2_ba` are held at B1's calibrated densities (`TAKES_FIXED`).

---

## 2. Motion-Capture Supervision Loss

The calibration loss (`src/legged_estimation/differentiable/loss.py`) implements the exact velocity and tilt scoring formulas of `evaluation/metrics.py` in `JAX`:

$$
\begin{aligned}
\hat{\mathbf v}^{\mathrm{band}} &= \boldsymbol\kappa \star \int_0^t \hat{\mathbf v}_b(\tau)\,\mathrm d\tau, &
\mathbf e_{v,k} &= ({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k})^\top \hat{\mathbf v}^{\mathrm{band}}_k - {}^{\mathcal B}\mathbf v_{b,k}^{\mathrm{truth}}, \\
\boldsymbol\phi_{W,k} &= \operatorname{Log}\!\Big({}^{\mathcal W}\mathbf R_{\mathcal B_k}^{\mathrm{truth}}\,({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k})^\top\Big), &
\mathbf e_{t,k} &= (\boldsymbol\phi_{W,k})_{xy} - \overline{(\boldsymbol\phi_{W})_{xy}}^{\,\text{first second}}, \\
\mathbf r &= \begin{bmatrix} \mathbf e_v / \sigma_v \\ \mathbf e_t / \sigma_t \end{bmatrix} \in \mathbb R^m, &
L(\boldsymbol\theta) &= \frac{1}{2m}\lVert\mathbf r\rVert_2^2 = \frac{1}{2}\,\overline{\lVert\mathbf r\rVert^2}.
\end{aligned}
$$

### Residual Construction

- **Band-limited velocity matching ($\boldsymbol\kappa \star \int \hat{\mathbf v}\,\mathrm dt$)**: Motion-capture ground truth computes velocity by applying a finite-impulse-response derivative kernel $\boldsymbol\kappa$ to marker pose. Integrating the estimator's world velocity via the trapezoidal rule and convolving with the same kernel $\boldsymbol\kappa$ compares both signals over the identical frequency band (trimming half a kernel width at segment boundaries).
- **Tilt residual minus static offset**: $\boldsymbol\phi_W \in \mathbb R^3$ is the world-frame attitude error; only its horizontal roll and pitch components $(\boldsymbol\phi_W)_{xy}$ enter after subtracting their mean over the run's first `tilt_offset_s` (`1.0 s`) to remove constant mocap-marker-to-IMU alignment offset.
- **Measurement noise-floor weighting**: Residuals are normalized by the motion-capture noise standard deviations ($\sigma_v = 7\ \mathrm{mm/s}$, $\sigma_t = 0.1^\circ$).
- **Exclusion of position and yaw**: World position and yaw lie in the unobservable subspace $\mathbf U$ ({doc}`../ekf/index`); their errors follow random walks that depend on a log's particular noise realization rather than steady-state filter consistency.
- **Causal startup and temporal split**: On Unitree B1, every rollout starts at the end of the 3 s startup still window (sample 600). Optimization supervises the first half of the trot (`[17.405, 100) s`, ~16,500 samples), while `[100, 176) s` is held out for evaluation.

---

## 3. Common-Scale Invariance, Gauge Projection & NEES Scaling

:::{important}
**Common-Scale Invariance.**
Multiplying all noise covariances ($\mathbf Q_k, \mathbf R_{\mathbf y,k}$) and the initial prior $\mathbf P_0$ by any scalar $c > 0$ multiplies every predicted covariance $\mathbf P_k^-$ and innovation covariance $\mathbf S_k$ by $c$, leaving every Kalman gain $\mathbf K_k = (c\mathbf P_k^-)\mathbf H_k^\top (c\mathbf S_k)^{-1}$ and every MHE trajectory $\mathbf x^\star_{s:k}$ unchanged. The trajectory loss $L(\boldsymbol\theta)$ therefore has zero directional derivative along the common-scale vector $\mathbf 1 = (1, \dots, 1)^\top$ (up to the fixed prior $\mathbf P_0$).
:::

`train_twin` checks $\mathbf 1^\top \nabla_{\boldsymbol\theta} L + \partial L/\partial \log s_0 = 0$ to machine rounding at initialization. Optimizing unconstrained $\boldsymbol\theta$ introduces a near-zero singular value in $\mathbf J$ along $\mathbf 1$. Calibration therefore separates relative noise ratios from overall covariance scale in two stages:

### Stage 1: Gauge-Orthogonal Subspace Optimization

Let $\mathcal I$ index the $p$ trained log-variances (selected by column matrix $\mathbf E \in \mathbb R^{P\times p}$). With reduced dimension $q = p - 1$ (or $q = p$ when common scale is already pinned by held parameters), an orthonormal basis $\mathbf B \in \mathbb R^{p \times q}$ for the subspace orthogonal to $\mathbf 1_p$ is constructed via QR factorization of $\mathbf 1_p$ augmented by the first $p - 1$ columns of $\mathbf I_p$ (`loss.gauge_basis`), parameterizing $\boldsymbol\theta$ by $\boldsymbol\phi \in \mathbb R^q$:

$$
\boldsymbol\theta(\boldsymbol\phi) = \boldsymbol\theta_0 + \mathbf E\,\mathbf B\,\boldsymbol\phi,
\qquad
\mathbf B^\top\mathbf B = \mathbf I_q, \qquad \mathbf 1_p^\top\mathbf B = \mathbf 0 .
$$

Because $\mathbf B$ has orthonormal columns, Euclidean step norms in $\boldsymbol\phi$ equal Euclidean step norms in $\boldsymbol\theta$ ($\lVert\Delta\boldsymbol\theta\rVert_2 = \lVert\mathbf p\rVert_2$ for step $\mathbf p = \Delta\boldsymbol\phi$).

### Stage 2: Covariance Scale Calibration via Velocity NEES Bisection

Given the converged relative log-variances $\boldsymbol\theta^\star$, the scalar multiplier $c > 0$ is chosen so that the mean **Normalized Estimation Error Squared (NEES)** of the 3D body-frame velocity over the training split equals its dimension $d = 3$ (`loss.scale_by_nees`):

$$
f(\log c) = \frac{1}{N_{\mathrm{train}}}\sum_{k \in \text{train}} \mathbf e_{v,k}^\top\big(c\,\mathbf S_k + \boldsymbol\Sigma_{\mathrm{truth}}\big)^{-1}\mathbf e_{v,k} = 3,
$$

where $\boldsymbol\Sigma_{\mathrm{truth}} = \sigma_v^2\mathbf I_3$ and $\mathbf S_k$ is the unscaled ($c = 1$) body-velocity covariance propagated from the estimator's $(v, \theta)$ covariance block:

$$
\mathbf S_k = \mathbf J_{v,k}\,\mathbf P_{v\theta,k}\,\mathbf J_{v,k}^\top, \qquad
\mathbf J_{v,k} = \Big[\,({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k})^\top \quad \big[({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k})^\top\hat{\mathbf v}_{b,k}\big]_\times\,\Big].
$$

Because $f(\log c)$ is strictly decreasing in $c > 0$, 80 bisection iterations on $\log c \in [-30, 30]$ determine the unique root to `float64` precision. The exported parameter vector shifts all log-variances (including Bloesch's swing slip) by $\boldsymbol\theta_{\mathrm{cal}} = \boldsymbol\theta^\star + (\log c)\mathbf 1$.

```{toctree}
:hidden:
:maxdepth: 2

differentiation
optimization
```
