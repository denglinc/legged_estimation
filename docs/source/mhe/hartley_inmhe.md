# Hartley $SE_{2+m}(3)$ Invariant MHE

`hartley_inmhe` (`src/legged_estimation/estimators/hartley_inmhe.py`, `src/legged_estimation/problems/hartley/`, `cpp/src/hartley.cpp`) extends the contact-aided right-invariant EKF {cite}`hartley2018contact,hartley2020contact` to a sliding window on $SE_{2+m_j}(3) \times \mathbb R^6$ with zero-order hold group transitions, dynamic contact chains, and an anchor-Jacobian arrival cost.

---

## 1. State, Left Increments & Dynamic Contact Chains

Each node $\mathbf x_j = (\mathbf X_j, \mathbf b_j)$ stores $\mathbf X_j \in SE_{2+m_j}(3)$ and bias vector $\mathbf b_j = (\mathbf b_\omega, \mathbf b_a) \in \mathbb R^6$ (21D in a 2-foot quadruped trot, 27D in 4-foot stance), retracted by a left increment in world coordinates:

$$
\mathbf x_j \boxplus \delta\mathbf x_j = \big(\operatorname{Exp}(\boldsymbol\delta)\,\mathbf X_j,\ \mathbf b_j + \delta\mathbf b\big),
\qquad
\mathbf x \boxminus \mathbf x' = \big(\operatorname{Log}(\mathbf X\mathbf X'^{-1}),\ \mathbf b - \mathbf b'\big).
$$

Here $\delta\mathbf x$ equals minus the InEKF right-invariant error $\operatorname{Log}(\hat{\mathbf X}\mathbf X^{-1})$ (truth relative to estimate) and has the same covariance matrix.

Active contacts $\mathcal C'_j$ follow the same stale-sample rule as Hartley InEKF ({doc}`../ekf/hartley_inekf`):
- At a **fresh** sample, feet in $\mathcal C'_{j-1} \cap \mathcal C_j$ are **corrected**, newly touching-down feet in $\mathcal C_j \setminus \mathcal C'_{j-1}$ are **added** (warm-started at $\mathbf p_{b,j} + {}^{\mathcal W}\mathbf R_{\mathcal B_j}\mathbf y_{i,j}$), and lifted feet are **removed**.
- At a **stale** sample, continuing feet receive no kinematic residual and touchdowns are deferred.
- Each stance episode forms a chain of foot variables connected across $\mathcal C'_j \cap \mathcal C'_{j+1}$; a lifted foot remains in earlier window nodes until those nodes are marginalized out.

---

## 2. Group Transition Residual & Analytical Jacobians

### Residual

Let $\pi$ project a state onto velocity, position, and the $m'_j$ feet common to $\mathcal C'_j \cap \mathcal C'_{j+1}$ (a Lie-group homomorphism), and let $f_j(\mathbf X_j, \mathbf b_j) = \mathbf D_j\mathcal S_{\delta t}(\mathbf X_j)\boldsymbol\Upsilon_j$ denote the zero-order hold propagation ({doc}`../ekf/hartley_inekf`). The body-frame group transition residual is:

$$
\mathbf r_j = \operatorname{Log}\!\Big(f_j(\pi\mathbf X_j, \mathbf b_j)^{-1}\,\pi\mathbf X_{j+1}\Big) \in \mathbb R^{9 + 3m'_j},
\qquad
\mathbf e^{\mathrm f}_j = \big(\mathbf r_j,\ \mathbf b_{j+1} - \mathbf b_j\big) \in \mathbb R^{15 + 3m'_j}.
$$

Its covariance is the body-frame integrated process noise $\mathbf Q^{\mathrm L}_j$ from scaled Van Loan exponentiation (or Lyapunov power series in `cpp/`), evaluated once at the solved bias $\mathbf b_j$ with each continuing foot contributing a decoupled block $s_{i,j}\sigma_c^2\delta t\,\mathbf I_3$. Because foot blocks decouple from base and bias rows in $\mathbf Q^{\mathrm L}_j$, omitting non-continuing feet equals the exact limit of infinite swing slip density.

### Analytical Jacobians

Writing $\mathbf F_j = f_j(\pi\mathbf X_j, \mathbf b_j)$ and $\mathbf B_j$ for the bias block of $\boldsymbol\Phi^{\mathrm L}_j = \exp(\mathbf A^{\mathrm L}\delta t)$ (evaluated at the current iterate):

| Residual | With respect to $\delta\mathbf x_j$ | With respect to $\delta\mathbf x_{j+1}$ |
| :--- | :--- | :--- |
| $\mathbf r_j$ | $\boldsymbol\delta$: $-\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}\boldsymbol\Phi_g$; $\delta\mathbf b$: $-\mathbf J_l^{-1}(\mathbf r_j)\,\mathbf B_j$ | $\boldsymbol\delta$: $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}$ |
| $\mathbf b_{j+1} - \mathbf b_j$ | $\delta\mathbf b$: $-\mathbf I_6$ | $\delta\mathbf b$: $\mathbf I_6$ |

:::{admonition} Derivation of Hartley transition Jacobians
:class: note

- **On $\delta\mathbf x_{j+1}$**: Left-perturbing $\pi\mathbf X_{j+1}$ inserts $\operatorname{Exp}(\boldsymbol\delta)$ before $\pi\mathbf X_{j+1}$, which moves across to the right via $\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}$, giving $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}$.
- **On group $\delta\mathbf X_j$**: Because $f_j(\operatorname{Exp}(\boldsymbol\delta)\mathbf X) = \operatorname{Exp}(\boldsymbol\Phi_g\boldsymbol\delta)f_j(\mathbf X)$, inverting places $\operatorname{Exp}(-\boldsymbol\Phi_g\boldsymbol\delta)$ in front of $\pi\mathbf X_{j+1}$, giving $-\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}\boldsymbol\Phi_g$.
- **On bias $\delta\mathbf b_j$**: To first order $f_j(\mathbf X, \mathbf b + \delta\mathbf b) \approx f_j(\mathbf X, \mathbf b)\operatorname{Exp}(\mathbf B_j\delta\mathbf b)$, which left-multiplies $\mathbf F_j^{-1}\pi\mathbf X_{j+1}$ by $\operatorname{Exp}(-\mathbf B_j\delta\mathbf b)$, giving $-\mathbf J_l^{-1}(\mathbf r_j)\mathbf B_j$.
:::

---

## 3. Kinematic Residuals

For each contact $i \in \mathcal K_j$ (all corrected and added contacts at a fresh sample; empty at a stale sample), the body-frame kinematic residual transforms under a left increment as

$$
\mathbf e^{\mathrm y}_{i,j}\big(\operatorname{Exp}(\boldsymbol\delta)\mathbf X_j\big) = \mathbf e^{\mathrm y}_{i,j}(\mathbf X_j) - ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\mathbf J_r(\boldsymbol\delta_R)\big(\boldsymbol\delta_{c_i} - \boldsymbol\delta_p\big),
$$

yielding a Jacobian with zero attitude column at every iterate:

$$
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\boldsymbol\delta_p} = ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top, \qquad
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\boldsymbol\delta_{c_i}} = -({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top.
$$

Stacked over $\mathcal K_j$ with covariance $\mathbf R_j$, Hartley InMHE handles coupled-chain touchdowns directly without refusing the step. For $N = 0$ InEKF parity tests, `reference_gn` also supports freezing corrected contacts as linear models $\mathbf e_0 + \mathbf J_0(\mathbf x_j \boxminus \mathbf x_{\mathrm{lin}})$ at their warm start.

---

## 4. Anchor-Jacobian Arrival Cost & First-Estimate Fixed Point

In Hartley's window, the arrival coordinates are the left group difference from the anchor:

$$
\boldsymbol\xi_s = \mathbf x_s \boxminus \mathbf x^{\mathrm a} = \big(\operatorname{Log}(\mathbf X_s(\mathbf X^{\mathrm a})^{-1}),\ \mathbf b_s - \mathbf b^{\mathrm a}\big),
\qquad
\mathbf e^0(\mathbf x_s) = \mathbf W_0\,\mathbf S_0\,\boldsymbol\xi_s + \mathbf c_0 .
$$

The exact derivative of $\boldsymbol\xi_s$ with respect to a left increment at $\mathbf x_s$ is $\operatorname{blockDiag}(\mathbf J_l^{-1}(\boldsymbol\xi_{s,X}), \mathbf I_6)$. Expanding $\mathbf J_l^{-1}(\boldsymbol\xi)\mathbf u_\psi = \mathbf u_\psi - \tfrac12[\boldsymbol\xi, \mathbf u_\psi] + \cdots$ along the yaw direction $\mathbf u_\psi$ gives:

$$
[\boldsymbol\xi, \mathbf u_\psi] = \big(\boldsymbol\xi_R \times \mathbf e_z,\ \boldsymbol\xi_v \times \mathbf e_z,\ \boldsymbol\xi_p \times \mathbf e_z,\ \boldsymbol\xi_{c_i} \times \mathbf e_z, \dots\big),
$$

which has non-zero components along observable roll, pitch, velocity, and relative-foot directions. Using $\mathbf J_l^{-1}(\boldsymbol\xi_{s,X})$ would therefore introduce spurious yaw information whenever $\mathbf x_s$ moves away from the anchor.

### First-Estimate Fixed Point

To keep yaw information invariant — matching the InEKF's omission of a $\mathbf J_l$ covariance reset — Hartley InMHE evaluates the arrival Jacobian at the anchor ($\mathbf J_l^{-1}(\mathbf 0) = \mathbf I$):

$$
\frac{\partial\mathbf e^0}{\partial\delta\mathbf x_s}\bigg|_{\mathrm{FE}} = \mathbf W_0\,\mathbf S_0,
$$

while the residual vector $\mathbf e^0(\mathbf x_s)$ is evaluated at the current $\mathbf x_s$. Denoting $\mathbf A$ with these anchor arrival rows by $\mathbf A_{\mathrm{FE}}$, the window solution is defined by the **first-estimate fixed-point equation**:

$$
\mathbf F(\mathbf x^\star_{s:k}) = \mathbf A_{\mathrm{FE}}(\mathbf x^\star_{s:k})^\top\,\mathbf e(\mathbf x^\star_{s:k}) = \mathbf 0 .
$$

:::{important}
**Absence of a scalar merit function.**
Because $\mathbf A_{\mathrm{FE}}^\top \mathbf e$ is not the gradient of $J$ (or of any scalar potential), no scalar merit function exists for line search: all solvers take full Gauss–Newton steps, and `Fatrop`/`acados` solve Hartley's window inside an outer Gauss–Newton loop ({doc}`solvers`). In differentiable MHE calibration ({doc}`../calibration/differentiation`), $\partial\mathbf F/\partial\delta\mathbf x$ is asymmetric, so the implicit linear solver does not assume symmetry.
:::

:::{admonition} Proof that $\mathbf F = \mathbf A_{\mathrm{FE}}^\top\mathbf e$ is not the gradient of any function
:class: note

Holding all states except $\mathbf x_s$ fixed, write $\mathbf z = \mathbf x_s \boxminus \mathbf x^{\mathrm a}$ so $\partial\mathbf z/\partial\delta\mathbf x_s = \mathbf M(\mathbf z) = \operatorname{blockDiag}(\mathbf J_l^{-1}(\mathbf z_X), \mathbf I_6)$. With $\mathbf g(\mathbf z) = \nabla_{\mathbf z} J$, the block of $\mathbf F$ on $\mathbf x_s$ satisfies

$$
\mathbf M^{-\top}\mathbf F_s = \mathbf g + (\mathbf M^{-\top} - \mathbf I)\,\mathbf S_0^\top\mathbf W_0^\top\mathbf e^0
= \mathbf g + \tfrac12\operatorname{blockDiag}(\operatorname{ad}_{\mathbf z_X}^\top, \mathbf 0)\,\mathbf S_0^\top\mathbf W_0^\top\mathbf e^0 + O(\lVert\mathbf z\rVert^2\lVert\mathbf e^0\rVert).
$$

For any tangent vector $\mathbf w$, $\operatorname{ad}_{\mathbf z}^\top\mathbf w = \mathbf N(\mathbf w)\mathbf z$ where $\mathbf N(\mathbf w)^\top = -\mathbf N(\mathbf w)$ is skew-symmetric. At the anchor ($\mathbf z = \mathbf 0$), the Jacobian of $\mathbf M^{-\top}\mathbf F_s$ equals the symmetric Hessian $\nabla^2 J$ plus the non-zero skew-symmetric matrix $\tfrac12\operatorname{blockDiag}(\mathbf N(\mathbf w), \mathbf 0)$ whenever the arrival's linear term $\mathbf g_0 = \mathbf W_0^\top\mathbf c_0$ has a group component. By Poincaré's lemma, a vector field with an asymmetric Jacobian is not the gradient of any scalar potential.
:::

---

## 5. Working Frame, Initial Arrival & Literature Comparison

### 30 m Working Frame

After every slide, if the warm-started newest base satisfies $\lVert\mathbf p_b\rVert > 30\ \mathrm m$, the window (states, anchor, and origin offset $\mathbf o$) translates by $\mathbf G = (\mathbf I, \mathbf 0, -\mathbf p_b, \dots, -\mathbf p_b)$. Transition and kinematic residuals are invariant under $\mathbf G$; the arrival updates its Jacobian to $\mathbf W_0\mathbf S_0\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf G}^{-1}, \mathbf I_6)$ (affecting only attitude columns). This bounds left-increment lever arms to $\le 30\ \mathrm m$.

### Initial Arrival & One-Step Algorithm

Hartley's initial arrival holds the 15D base-and-bias prior $\mathbf P_0 = \mathbf M_{15}\mathbf P_{\mathrm{base}}\mathbf M_{15}^\top = \mathbf L\mathbf L^\top$ with $\mathbf W_0 = \mathbf L^{-1}$, $\mathbf c_0 = \mathbf 0$, and $\mathbf S_0$ excluding all initial feet (which are constrained once by their kinematic residuals at $t_0$).

:::{admonition} Algorithm: One Step of Hartley InMHE ($k \to k + 1$)
:class: note

1. **Warm start & contacts**: Classify contact events from $(\mathcal C'_k, \mathcal C_{k+1}, \mathrm{fresh}_{k+1})$; propagate continuing feet via $\mathbf x_{k+1} = f_k(\pi\mathbf x_k)$ and place added feet at $\mathbf p_b + {}^{\mathcal W}\mathbf R_{\mathcal B}\mathbf y_{i,k+1}$.
2. **Append transition factor**: Evaluate $\mathbf Q^{\mathrm L}_k$ once at solved $\mathbf b_k$ over continuing feet $\mathcal C'_k \cap \mathcal C'_{k+1}$ and freeze whitener.
3. **Append kinematic factor**: Stack $\mathbf e^{\mathrm y}_{k+1}$ over corrected + added feet at fresh samples (none at stale samples).
4. **Slide & recentre**: If window exceeds $N$ intervals, QR-marginalize $\mathbf x_s$ keeping columns $\mathbf S'_0$ (base, biases, feet in $\mathcal C'_s \cap \mathcal C'_{s+1}$) into $(\mathbf W_0, \mathbf c_0)$ anchored at $\mathbf x_{s+1}$. Recentre working frame if $\lVert\mathbf p_{b,k+1}\rVert > 30\ \mathrm m$.
5. **Solve**: Iterate full Gauss–Newton steps toward $\mathbf A_{\mathrm{FE}}^\top\mathbf e = \mathbf 0$ via Chain-QR GN (`converged` or `p3`), or outer GN loop over `Fatrop`/`acados` ({doc}`solvers`).
6. **Output**: Map $\mathbf x^\star_{k+1}$ and covariance back from working frame to $\mathcal W$ by $\mathbf G_{\mathbf o}$.
:::

### Comparison with Prior Invariant Smoothers

Relative to Chauchat et al. {cite}`chauchat2018invariant` (which uses right increments and approximates residual-dependent $\mathbf J^{-1}$ factors by $\mathbf I$, leaking yaw on Hartley's model where $\mathbf U$ is state-dependent in right increments) and Yoon et al. {cite}`yoon2024invariant` (which uses world-frame residuals, frozen-attitude propagation, and fixed all-foot states), Hartley InMHE retains exact ZOH $SE_{2+m}(3)$ propagation, body-frame invariant residuals with $\mathbf J_r^{-1}/\mathbf J_l^{-1}$ Jacobians, dynamic contact states, and first-estimate anchoring restricted to the arrival factor.
