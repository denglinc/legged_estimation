# Bloesch MHE

`bloesch_mhe` (`src/legged_estimation/estimators/bloesch_mhe.py`, `src/legged_estimation/problems/bloesch/`, `cpp/src/bloesch.cpp`) formulates sliding-window nonlinear least-squares estimation over Bloesch's fixed-dimension state with an invariant-coordinate arrival cost that preserves yaw and position unobservability.

---

## 1. State, Increments & Optimization Objective

Each window node $\mathbf x_j = (\mathbf p_b, \mathbf v_b, {}^{\mathcal W}\mathbf R_{\mathcal B}, \mathbf p_{c_1}, \dots, \mathbf p_{c_m}, \mathbf b_a, \mathbf b_\omega)$ stores all $m$ contacts of the robot (27D on a quadruped, 21D on a biped), retracted via right-attitude perturbation $\mathbf x_j \boxplus \delta\mathbf x_j$ ({doc}`../ekf/bloesch_ekf`).

Because every residual in Bloesch's window — including the invariant-coordinate arrival cost — uses its analytical Jacobian at the current iterate, $\mathbf A^\top \mathbf e$ is the exact gradient of the scalar objective $J(\mathbf x_{s:k})$:

$$
\mathbf A(\mathbf x^\star_{s:k})^\top \mathbf e(\mathbf x^\star_{s:k}) = \mathbf 0 .
$$

This provides two solver properties:
1. Gauss–Newton evaluates step descent directly on $J$ and applies Armijo backtracking retreat whenever a full step fails to contract ({doc}`solvers`).
2. Interior-point NLP solvers (`Fatrop`) optimize $J$ directly using `CasADi`'s exact Hessian $\nabla^2 J = \mathbf A^\top\mathbf A + \sum_l e_l \nabla^2 e_l$ in a single NLP call.

---

## 2. Body-Frame Transition Residual & Analytical Jacobians

### Residual

Comparing $\mathbf x_{j+1}$ against Bloesch's frozen-start-attitude discrete prediction $\bar{\mathbf x}_{j+1}$ in body coordinates $\mathcal B_j$ yields $\mathbf e^{\mathrm f}_j \in \mathbb R^{15+3m}$:

$$
\begin{aligned}
\mathbf e^{p}_j &= ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\big(\mathbf p_{b,j+1} - \mathbf p_{b,j} - \delta t\,\mathbf v_{b,j} - \tfrac12\delta t^2\mathbf g\big) - \tfrac12\delta t^2\,{}^{\mathcal B}\hat{\mathbf a}_j, \\
\mathbf e^{v}_j &= ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\big(\mathbf v_{b,j+1} - \mathbf v_{b,j} - \delta t\,\mathbf g\big) - \delta t\,{}^{\mathcal B}\hat{\mathbf a}_j, \\
\mathbf e^{\theta}_j &= \operatorname{Log}\Big(\operatorname{Exp}\big({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t\big)^\top\,({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\,{}^{\mathcal W}\mathbf R_{\mathcal B_{j+1}}\Big), \\
\mathbf e^{c_i}_j &= ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\big(\mathbf p_{c_i,j+1} - \mathbf p_{c_i,j}\big), \qquad i = 1, \dots, m, \\
\mathbf e^{b_a}_j &= \mathbf b_{a,j+1} - \mathbf b_{a,j}, \qquad \mathbf e^{b_\omega}_j = \mathbf b_{\omega,j+1} - \mathbf b_{\omega,j}.
\end{aligned}
$$

Its covariance is the attitude-independent body-frame process noise $\mathbf Q_j = \mathbf Q_{\mathcal B,j}$ ({doc}`../ekf/bloesch_ekf`), evaluated once when $\mathbf x_{j+1}$ is appended (using the solved $\mathbf b_{\omega,j}$ and the interval's AND-rule slip density $s_{i,j}\boldsymbol\Sigma_c^{\mathrm{st}}$ in stance or $\boldsymbol\Sigma_c^{\mathrm{sw}}$ in swing) and held fixed for the lifetime of the factor.

### Analytical Jacobians (Including Non-Zero Residual Terms)

With $\Delta\mathbf p_j = \mathbf p_{b,j+1} - \mathbf p_{b,j} - \delta t\,\mathbf v_{b,j} - \tfrac12\delta t^2\mathbf g$, $\Delta\mathbf v_j = \mathbf v_{b,j+1} - \mathbf v_{b,j} - \delta t\,\mathbf g$, $\Delta\mathbf p_{c_i,j} = \mathbf p_{c_i,j+1} - \mathbf p_{c_i,j}$, and ${}^{\mathcal B_{j+1}}\mathbf R_{\mathcal B_j} = ({}^{\mathcal W}\mathbf R_{\mathcal B_{j+1}})^\top {}^{\mathcal W}\mathbf R_{\mathcal B_j}$:

| Residual | With respect to $\delta\mathbf x_j$ | With respect to $\delta\mathbf x_{j+1}$ |
| :--- | :--- | :--- |
| $\mathbf e^{p}_j$ | $\delta\mathbf p_b$: $-{}^{\mathcal B_j}\mathbf R_{\mathcal W}$; $\delta\mathbf v_b$: $-\delta t\,{}^{\mathcal B_j}\mathbf R_{\mathcal W}$; $\delta\boldsymbol\theta$: $[{}^{\mathcal B_j}\mathbf R_{\mathcal W}\Delta\mathbf p_j]_\times$; $\delta\mathbf b_a$: $\tfrac12\delta t^2\mathbf I_3$ | $\delta\mathbf p_b$: ${}^{\mathcal B_j}\mathbf R_{\mathcal W}$ |
| $\mathbf e^{v}_j$ | $\delta\mathbf v_b$: $-{}^{\mathcal B_j}\mathbf R_{\mathcal W}$; $\delta\boldsymbol\theta$: $[{}^{\mathcal B_j}\mathbf R_{\mathcal W}\Delta\mathbf v_j]_\times$; $\delta\mathbf b_a$: $\delta t\,\mathbf I_3$ | $\delta\mathbf v_b$: ${}^{\mathcal B_j}\mathbf R_{\mathcal W}$ |
| $\mathbf e^{\theta}_j$ | $\delta\boldsymbol\theta$: $-\mathbf J_r^{-1}(\mathbf e^\theta)\,{}^{\mathcal B_{j+1}}\mathbf R_{\mathcal B_j}$; $\delta\mathbf b_\omega$: $\delta t\,\mathbf J_l^{-1}(\mathbf e^\theta)\,\mathbf J_r({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)$ | $\delta\boldsymbol\theta$: $\mathbf J_r^{-1}(\mathbf e^\theta)$ |
| $\mathbf e^{c_i}_j$ | $\delta\mathbf p_{c_i}$: $-{}^{\mathcal B_j}\mathbf R_{\mathcal W}$; $\delta\boldsymbol\theta$: $[{}^{\mathcal B_j}\mathbf R_{\mathcal W}\Delta\mathbf p_{c_i,j}]_\times$ | $\delta\mathbf p_{c_i}$: ${}^{\mathcal B_j}\mathbf R_{\mathcal W}$ |
| $\mathbf e^{b_a}_j, \mathbf e^{b_\omega}_j$ | $-\mathbf I_3$ | $\mathbf I_3$ |

:::{important}
At zero residual, these blocks simplify to $\mathbf T_j^\top[-\mathbf F_j,\ \mathbf I]$. Away from zero residual, the $\mathbf J_r^{-1}(\mathbf e^\theta)$, $\mathbf J_l^{-1}(\mathbf e^\theta)$, and residual skew terms $[\mathbf e^p_j]_\times, [\mathbf e^v_j]_\times, [\mathbf e^{c_i}_j]_\times$ are required for $\mathbf A^\top\mathbf e = \nabla J$; omitting them shifts the Gauss–Newton stationary point away from the minimizer of $J$.
:::

:::{admonition} Derivation of the rotation-row Jacobians
:class: note

Write $\mathbf E = \operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)^\top ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top {}^{\mathcal W}\mathbf R_{\mathcal B_{j+1}}$ so $\mathbf e^\theta = \operatorname{Log}(\mathbf E)$.
- Perturbing $\mathbf x_{j+1}$ right-multiplies $\mathbf E$ by $\operatorname{Exp}(\delta\boldsymbol\theta_{j+1}) \implies \mathbf J_r^{-1}(\mathbf e^\theta)$.
- Perturbing $\mathbf x_j$ inserts $\operatorname{Exp}(-\delta\boldsymbol\theta_j)$ after the gyro rotation, left-multiplying $\mathbf E$ by $\operatorname{Exp}(-\operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)^\top\delta\boldsymbol\theta_j)$, yielding $-\mathbf J_l^{-1}(\mathbf e^\theta)\operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)^\top = -\mathbf J_r^{-1}(\mathbf e^\theta)\mathbf E^\top\operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)^\top = -\mathbf J_r^{-1}(\mathbf e^\theta)\,{}^{\mathcal B_{j+1}}\mathbf R_{\mathcal B_j}$.
- Perturbing $\mathbf b_{\omega,j}$ replaces the gyro rotation with $\operatorname{Exp}({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)\operatorname{Exp}(-\delta t\,\mathbf J_r({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)\delta\mathbf b_\omega)$, left-multiplying $\mathbf E$ by $\operatorname{Exp}(\delta t\,\mathbf J_r\delta\mathbf b_\omega) \implies \delta t\,\mathbf J_l^{-1}(\mathbf e^\theta)\mathbf J_r({}^{\mathcal B}\hat{\boldsymbol\omega}_j\delta t)$.
:::

---

## 3. Kinematic Residuals

For each contact $i \in \mathcal K_j = \{i : \neg(\mathrm{stale}_j \wedge i \in \mathcal C_j)\}$, the stacked body-frame kinematic residual and its non-zero Jacobian blocks are:

$$
\mathbf e^{\mathrm y}_{i,j} = \mathbf y_{i,j} - ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top(\mathbf p_{c_i,j} - \mathbf p_{b,j}),
\qquad
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\delta\mathbf p_b} = ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top,\quad
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\delta\boldsymbol\theta} = -\big[{}^{\mathcal B}\mathbf r_{b,c_i}\big]_\times,\quad
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\delta\mathbf p_{c_i}} = -({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top,
$$

whitened jointly with $\mathbf R_j = \sigma_q^2\mathbf J_j\mathbf J_j^\top + \mathbf I_{|\mathcal K_j|}\otimes\boldsymbol\Sigma_{\mathrm{kin}}$. As in Bloesch OC-EKF, swing feet remain in every node with finite $\boldsymbol\Sigma_c^{\mathrm{sw}} \gg \int_{\text{swing}} v_c^2\,\mathrm dt$, keeping $\mathbf S_0 = \mathbf I$ across every slide.

---

## 4. Invariant-Coordinate Arrival Cost

Writing the arrival cost directly on $\mathbf x_s \boxminus \mathbf x^{\mathrm a}$ leaks yaw information whenever $\mathbf x_s$ moves away from its anchor $\mathbf x^{\mathrm a}$, because $\mathbf U_{\mathrm{Bloesch}}(\mathbf x_s)$ rotates with the state. Rather than freezing the arrival Jacobian (which breaks the scalar objective $J$), Bloesch MHE parameterizes the arrival in $16 + 3m$ coordinates that separate observable invariants from the 4 unobservable gauge coordinates:

$$
\boldsymbol\xi_s = \big(\boldsymbol\phi(\mathbf x_s) - \boldsymbol\phi(\mathbf x^{\mathrm a}),\ \ \mathbf p_{b,s} - \mathbf p^{\mathrm a}_b,\ \ \psi_s - \psi^{\mathrm a}\big) \in \mathbb R^{16+3m},
$$

where the $12 + 3m$ invariants $\boldsymbol\phi(\mathbf x)$ are invariant under world translations and rotations about gravity:

$$
\boldsymbol\phi(\mathbf x) = \big({}^{\mathcal B}\mathbf R_{\mathcal W}\,\mathbf e_z,\ \ {}^{\mathcal B}\mathbf R_{\mathcal W}\,\mathbf v_b,\ \ {}^{\mathcal B}\mathbf r_{b,c_1}, \dots, {}^{\mathcal B}\mathbf r_{b,c_m},\ \ \mathbf b_a,\ \ \mathbf b_\omega\big),
$$

and $\psi_s - \psi^{\mathrm a} = \operatorname{atan2}(r^{\mathrm a}_{11}r_{21} - r^{\mathrm a}_{21}r_{11},\ r^{\mathrm a}_{11}r_{11} + r^{\mathrm a}_{21}r_{21})$ is the unwrapped horizontal heading difference of the body $x$-axis relative to the anchor.

### Arrival Jacobian & Nullspace Structure

The derivative $\boldsymbol\Xi(\mathbf x_s) = \partial\boldsymbol\xi_s/\partial\delta\mathbf x_s \in \mathbb R^{(16+3m)\times(15+3m)}$ has full column rank $15 + 3m$:

$$
\begin{aligned}
\delta({}^{\mathcal B}\mathbf R_{\mathcal W}\mathbf e_z) &= [{}^{\mathcal B}\mathbf R_{\mathcal W}\mathbf e_z]_\times\delta\boldsymbol\theta, &
\delta({}^{\mathcal B}\mathbf R_{\mathcal W}\mathbf v_b) &= [{}^{\mathcal B}\mathbf R_{\mathcal W}\mathbf v_b]_\times\delta\boldsymbol\theta + {}^{\mathcal B}\mathbf R_{\mathcal W}\delta\mathbf v_b, \\
\delta\,{}^{\mathcal B}\mathbf r_{b,c_i} &= [{}^{\mathcal B}\mathbf r_{b,c_i}]_\times\delta\boldsymbol\theta + {}^{\mathcal B}\mathbf R_{\mathcal W}(\delta\mathbf p_{c_i} - \delta\mathbf p_b), &
\delta\psi &= \frac{r_{11}\,\delta r_{21} - r_{21}\,\delta r_{11}}{r_{11}^2 + r_{21}^2},
\end{aligned}
$$

with identity blocks on $\delta\mathbf b_a, \delta\mathbf b_\omega, \delta\mathbf p_b$. At every state $\mathbf x_s$:

$$
\boldsymbol\Xi(\mathbf x_s)\,\mathbf U_{\mathrm{Bloesch}}(\mathbf x_s) = \begin{bmatrix} \mathbf 0 \\ \mathbf E(\mathbf x_s) \end{bmatrix},
$$

where the top $12 + 3m$ rows annihilate $\mathbf U_{\mathrm{Bloesch}}(\mathbf x_s)$ identically and $\mathbf E(\mathbf x_s)$ is an invertible $4\times 4$ block on $(\mathbf p_b, \psi)$. Information along $\mathbf U$ therefore cannot increase as $\mathbf x_s$ moves from its anchor, while every factor retains its exact derivative at the current iterate.

### Arrival Projection After Each Slide

After QR marginalization produces $(\mathcal R_{22}, \mathbf d_2)$ on the increment $\delta\mathbf x_{s+1}$ at the new anchor, the square-root arrival weight is projected into invariant coordinates via the Moore–Penrose pseudoinverse $\boldsymbol\Xi^\dagger = (\boldsymbol\Xi^\top\boldsymbol\Xi)^{-1}\boldsymbol\Xi^\top = \mathcal R_\Xi^{-1}\mathcal Q_\Xi^\top$ (computed via thin QR $\boldsymbol\Xi = \mathcal Q_\Xi\mathcal R_\Xi$):

$$
\mathbf W_0 = \mathcal R_{22}\,\boldsymbol\Xi^\dagger \in \mathbb R^{(15+3m)\times(16+3m)}, \qquad \boldsymbol\Xi^\dagger\boldsymbol\Xi = \mathbf I, \qquad \mathbf c_0 = \mathbf d_2 .
$$

At the anchor, $\mathbf W_0\boldsymbol\Xi(\mathbf x^{\mathrm a}) = \mathcal R_{22}$ matches the marginalized quadratic form; away from the anchor, $\mathbf W_0\boldsymbol\Xi(\mathbf x_s)$ differentiates $\mathbf e^0(\mathbf x_s)$ exactly.

---

## 5. Initial Arrival & One-Step Algorithm

The initial arrival wraps Bloesch's EKF prior $(\mathbf m_0, \mathbf P_0 = \mathbf L\mathbf L^\top)$ — with uncorrelated foot variance $\sigma_{\mathrm f}^2 = \max(\sigma_{\mathrm{foot}}^2, \kappa\max_i\lVert\mathbf y_{i,0}\rVert^2\max\sigma_\theta^2)$ — via $\mathbf W_0 = \mathbf L^{-1}\boldsymbol\Xi^\dagger(\mathbf m_0)$ and $\mathbf c_0 = \mathbf 0$.

:::{admonition} Algorithm: One Step of Bloesch MHE ($k \to k + 1$)
:class: note

1. **Warm start new node**: Propagate $\mathbf x_{k+1} = \mathbf f(\mathbf x_k)$ with the IMU reading held over interval $k$.
2. **Append transition factor**: Evaluate $\mathbf Q_k$ once at solved $\mathbf x_k$ with AND-rule slip density ($s_{i,k}\boldsymbol\Sigma_c^{\mathrm{st}}$ vs. $\boldsymbol\Sigma_c^{\mathrm{sw}}$), factorize by Cholesky, and freeze whitener.
3. **Append kinematic factor**: Stack $\mathbf e^{\mathrm y}_{k+1}$ over $\mathcal K_{k+1}$ with whitener from $\mathbf R_{k+1}$.
4. **Slide**: If window exceeds $N$ intervals, QR-marginalize $\mathbf x_s$ from its 3 touching factors to $(\mathcal R_{22}, \mathbf d_2)$ and set $\mathbf W_0 = \mathcal R_{22}\boldsymbol\Xi^\dagger$, $\mathbf c_0 = \mathbf d_2$ at new anchor $\mathbf x_{s+1}$.
5. **Solve**: Minimize $J(\mathbf x_{s:k+1})$ via Chain-QR Gauss–Newton (`bloesch` Armijo retreat or `p3`), `Fatrop` exact-Hessian NLP, or `acados` SQP ({doc}`solvers`).
6. **Output**: Return $\mathbf x^\star_{k+1}$ and covariance $(\mathcal R_{k+1,k+1}^\top\mathcal R_{k+1,k+1})^{-1}$.
:::
