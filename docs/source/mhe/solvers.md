# Window Solvers & C++17 Kernel

`legged_estimation` provides four solver backends for the sliding-window MHE problems defined in `src/legged_estimation/problems/`:

| Solver Backend | Implementation | Hartley InMHE Strategy | Bloesch MHE Strategy | Real-Time Capable |
| :--- | :--- | :--- | :--- | :---: |
| **`C++17` Kernel** | `cpp/` (`Eigen`-only, `0` heap allocs) | Chain-QR GN in body increments (`converged` or `p3`) | Chain-QR GN with Armijo retreat (`bloesch` or `p3`) | Yes (`< 0.6 ms` p50) |
| **Reference Gauss–Newton** | `inference/reference_gn.py` (`NumPy` + `CasADi` AD) | Chain-QR GN in left increments (`converged`) | Chain-QR GN with Armijo retreat (`bloesch`) | No (`14–15 ms` p50) |
| **`Fatrop`** (via `CasADi`) | `inference/fatrop/ocp.py` | Outer GN loop: 1 QP per step from zero | Single exact-Hessian interior-point NLP with filter line search | No (`11–52 ms` p50) |
| **`acados`** (`HPIPM` SQP) | `inference/acados/stages.py` | Outer GN loop: 1 SQP iter per step from zero | Full-step GN SQP (up to 20 iters, no line search) | No (`2.8–16 ms` p50) |

All four backends are tested window-by-window across the Unitree B1 and Unitree G1 logs to agree within $10^{-3}\sigma$ of `reference_gn` in the window posterior metric (`inference/window_metric.py`). Over B1's 42,600 steps, the `C++17` kernel matches Python `reference_gn` within $\lVert\mathbf x_k \boxminus \mathbf x_k^{\mathrm{ref}}\rVert_{\mathbf P_k^{-1}}^2 \le 10^{-8}$.

:::{note}
An OS process can load at most one external OCP backend because `acados` links its own `libblasfeo.so.0` whereas `CasADi`'s `Fatrop` plugin links the `conda-forge` `libblasfeo`. `scripts/check.py` and `scripts/run.py` run each backend in an isolated subprocess.
:::

---

## 1. Chain-QR Gauss–Newton Sweep (SRIF + Square-Root RTS)

Both `reference_gn` and the `C++17` kernel solve the linearized least-squares subproblem $\min_{\delta\mathbf x_{s:k}} \tfrac12\lVert\mathbf e + \mathbf A\,\delta\mathbf x_{s:k}\rVert_2^2$ in $O(N)$ operations without forming the normal matrix $\boldsymbol\Lambda = \mathbf A^\top\mathbf A$.

### Forward QR Sweep

At node $j = s, \dots, k$, stack the carried upper-triangular factor $(\bar{\mathcal R}_j, \bar{\mathbf d}_j)$ from node $j - 1$ (empty at $j = s$) above the local factor rows $(\mathbf A_{jj}, \mathbf A_{j,j+1}, \mathbf e_j)$ comprising the arrival factor (at $j = s$), kinematics of node $j$, and transition $(j, j+1)$ (with $\mathbf A_{k,k+1}$ empty at $j = k$). One in-place Householder QR factorization ($\mathcal Q_j^\top\mathcal Q_j = \mathbf I$) reduces the stacked block rows:

$$
\begin{bmatrix}
\bar{\mathcal R}_j & \mathbf 0 & \bar{\mathbf d}_j \\
\mathbf A_{jj} & \mathbf A_{j,j+1} & \mathbf e_j
\end{bmatrix}
= \mathcal Q_j
\begin{bmatrix}
\mathcal R_{jj} & \mathcal R_{j,j+1} & \mathbf d_j \\
\mathbf 0 & \bar{\mathcal R}_{j+1} & \bar{\mathbf d}_{j+1} \\
\mathbf 0 & \mathbf 0 & \ast
\end{bmatrix}.
$$

Each node checks its diagonal pivots: if $\min_l |(\mathcal R_{jj})_{ll}| \le 10^{-10}\max_l |(\mathcal R_{jj})_{ll}|$, the sweep aborts with `UndeterminedNode`.

### Back Substitution, Gauss–Newton Decrement & Newest Covariance

Solving the block upper-bidiagonal system $\mathcal R\,\delta\mathbf x = -\mathbf d$ backward from $k$ to $s$:

$$
\delta\mathbf x_k = -\mathcal R_{kk}^{-1}\mathbf d_k, \qquad
\delta\mathbf x_j = -\mathcal R_{jj}^{-1}\big(\mathbf d_j + \mathcal R_{j,j+1}\,\delta\mathbf x_{j+1}\big), \quad j = k - 1, \dots, s .
$$

Because orthogonal transformations preserve Euclidean norms ($\boldsymbol\Lambda = \mathbf A^\top\mathbf A = \mathcal R^\top\mathcal R$):
- **Gauss–Newton decrement & predicted decrease**: $\eta = \lVert\delta\mathbf x_{s:k}\rVert_{\boldsymbol\Lambda} = \lVert\mathbf A\,\delta\mathbf x_{s:k}\rVert_2 = \big(\sum_{j=s}^k \lVert\mathbf d_j\rVert_2^2\big)^{1/2}$ and $\Delta J_{\mathrm{pred}} = \tfrac12\eta^2$.
- **Newest marginal covariance**: $[\boldsymbol\Lambda^{-1}]_{kk} = (\mathcal R_{kk}^\top\mathcal R_{kk})^{-1}$ directly from the final diagonal block $\mathcal R_{kk}$.
- **SRIF / RTS equivalence**: Forward QR elimination is a Square-Root Information Filter (SRIF) pass, and back substitution is a square-root Rauch–Tung–Striebel (RTS) backward smoothing pass.

---

## 2. Stopping Policies (`configs/estimators/policies.yaml`)

All iterative solvers share a common policy state machine (`inference/policies.py` and `cpp/include/legged/core/policy.hpp`), thresholding the Gauss–Newton decrement $\eta$ (in posterior standard deviations $\sigma$):

| Policy | Stopping Rule | Failure / Cap Behavior | Used By |
| :--- | :--- | :--- | :--- |
| `converged` | Stop at $\eta < 10^{-10}$, or at $\eta < 10^{-6}$ once $\eta > 0.1\,\eta_{\mathrm{prev}}$ (rounding floor); max 20 steps | If last step $\ge 10^{-3}\sigma$ or sweep failed, fall back to 1-step iterate from warm start and mark failed | Hartley InMHE (`reference_gn`, `cpp/`, `Fatrop`/`acados` outer loop) |
| `bloesch` | Same convergence and 20-step cap; from step 2, if a sweep fails or ($\eta \ge 10^{-3}$ and $\eta > 0.5\,\eta_{\mathrm{prev}}$), halve step ($\alpha = \tfrac12, \tfrac14, \dots$, up to 30 halvings) until Armijo condition $J(\mathbf x \boxplus \alpha\,\delta\mathbf x) \le J(\mathbf x) - 10^{-4}\alpha\,\eta^2$ holds | Retain last factorizable iterate | Bloesch MHE (`reference_gn`, `cpp/`) |
| `p3` | Minimum 2 steps; continue while $\eta > 0.03\sigma$; hard cap of 4 steps for bounded latency | Pivot failure, non-finite step, or non-shrinking step $\ge 10^{-6}$ retains warm start and marks window invalid (step 2 growth permitted if step 3 reaches $\le 10^{-3}\sigma$) | `C++17` kernel in online / ROS 2 loops |
| `one_step` | Fixed $k = 1$ step | — | $N = 0$ equivalence check against InEKF |

---

## 3. `C++17` Gauss–Newton Kernel (`cpp/`)

The `C++17` kernel (`cpp/`) depends only on `Eigen` and executes the full MHE cycle (window management, QR marginalization, working-frame translation, analytical factors, Chain-QR sweep, and stopping policies) with `0` dynamic heap allocations after construction:

- **Static capacity bounds**: Preallocated at compile time via `LEGGED_MAX_CONTACTS` (default `4`; configurable to `2` for biped builds).
- **Unblocked in-place Householder QR**: `Eigen`'s blocked Householder QR allocates temporary workspace once reflector count reaches 48 (B1 node matrices reach $66 \times 55$), so `cpp/src/chain_qr.cpp` invokes `Eigen`'s unblocked Householder factorization in place. Zero steady-state allocations are checked in CI via `LD_PRELOAD=liblegged_malloc_count.so`.
- **Hartley solved in body-frame increments**: `cpp/src/hartley.cpp` updates on the right ($\mathbf X_j \leftarrow \mathbf X_j\operatorname{Exp}(\boldsymbol\delta^{\mathcal B}_j)$, with $\boldsymbol\delta_j = \operatorname{Ad}_{\mathbf X_j}\boldsymbol\delta^{\mathcal B}_j$). Because Gauss–Newton is invariant under per-node invertible linear coordinate changes, the iterates, Gauss–Newton decrements, and fixed point match `reference_gn` to floating-point rounding while making transition and kinematic Jacobians independent of world-origin lever arms:

  $$
  \frac{\partial\mathbf r_j}{\partial\boldsymbol\delta^{\mathcal B}_{j+1}} = \mathbf J_r^{-1}(\mathbf r_j), \qquad
  \frac{\partial\mathbf r_j}{\partial\boldsymbol\delta^{\mathcal B}_j} = -\mathbf J_l^{-1}(\mathbf r_j)\boldsymbol\Phi^{\mathrm L}_g, \qquad
  \frac{\partial\mathbf r_j}{\partial\delta\mathbf b_j} = -\mathbf J_l^{-1}(\mathbf r_j)\mathbf B_j, \qquad
  \frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\boldsymbol\delta^{\mathcal B}_j} = \big[-[\mathbf h_{i,j}]_\times\ \ \mathbf 0\ \ \mathbf I_3\ \ \cdots\ -\mathbf I_3\ \cdots\big].
  $$

  Storing the arrival whitener as $\tilde{\mathbf W}_0 = \mathbf W_0\mathbf S_0\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf X^{\mathrm a}}, \mathbf I_6)\mathbf S_0^\top$ also makes $\tilde{\mathbf W}_0$ invariant under working-frame translations.
- **Block-structured whitening**: Exploits sparsity in $\mathbf Q$ — Bloesch whitens via three $3\times 3$ Cholesky factors on $(p_a, v_a, b_{a,a})$, one $6\times 6$ factor on $(\theta, b_\omega)$, and scalars on feet; Hartley whitens via one $15\times 15$ base-and-bias factor and scalars $(s_{i,j}\sigma_c^2\delta t)^{-1/2}$ on feet.
- **Lyapunov series for $\mathbf Q^{\mathrm L}_j$**: Sums $\mathbf Q^{\mathrm L}_j = \sum_{q\ge 0}\frac{\delta t^{q+1}}{(q+1)!}\mathcal L^q[\mathbf Q_c]$ ($\mathcal L[\mathbf Y] = \mathbf A^{\mathrm L}\mathbf Y + \mathbf Y(\mathbf A^{\mathrm L})^\top$) in scaled coordinates until two consecutive terms fall below $10^{-17}$ (6–8 terms near rest), falling back to Van Loan exponentiation only when $\lVert\hat{\boldsymbol\omega}\rVert\delta t \ge 1$.

:::{admonition} Derivation of body-increment Jacobians in the C++ kernel
:class: note

Multiply the left-increment Jacobians of {doc}`hartley_inmhe` on the right by $\operatorname{Ad}_{\mathbf X}$:
- On $\boldsymbol\delta^{\mathcal B}_{j+1}$: $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}\operatorname{Ad}_{\pi\mathbf X_{j+1}} = \mathbf J_r^{-1}(\mathbf r_j)$.
- On $\boldsymbol\delta^{\mathcal B}_j$: Using $f_j(\mathbf X\operatorname{Exp}(\boldsymbol\delta^{\mathcal B})) = f_j(\mathbf X)\operatorname{Exp}(\boldsymbol\Phi^{\mathrm L}_g\boldsymbol\delta^{\mathcal B})$ with $\boldsymbol\Phi^{\mathrm L}_g = \operatorname{Ad}_{\mathbf F_j}^{-1}\boldsymbol\Phi_g\operatorname{Ad}_{\mathbf X_j}$ and $(\pi\mathbf X_{j+1})^{-1}\mathbf F_j = \operatorname{Exp}(-\mathbf r_j)$ gives $-\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\operatorname{Exp}(\mathbf r_j)}^{-1}\boldsymbol\Phi^{\mathrm L}_g = -\mathbf J_l^{-1}(\mathbf r_j)\boldsymbol\Phi^{\mathrm L}_g$.
- On kinematics: $[\mathbf 0\ \mathbf 0\ \mathbf R^\top \cdots -\mathbf R^\top]\operatorname{Ad}_{\mathbf X}$ yields attitude column $\mathbf R^\top[\mathbf p_b - \mathbf p_{c_i}]_\times\mathbf R = -[\mathbf h_i]_\times$ and $\pm\mathbf I_3$ on position and foot.
- On arrival: $\mathbf W_0\mathbf S_0\operatorname{Ad}_{\mathbf X_s} = (\mathbf W_0\mathbf S_0\operatorname{Ad}_{\mathbf X^{\mathrm a}})\operatorname{Ad}_{(\mathbf X^{\mathrm a})^{-1}\mathbf X_s}$; under translation $\mathbf G$, $\mathbf W_0 \mapsto \mathbf W_0\operatorname{Ad}_{\mathbf G}^{-1}$ and $\mathbf X^{\mathrm a} \mapsto \mathbf G\mathbf X^{\mathrm a}$, leaving $\tilde{\mathbf W}_0$ unchanged.
:::

---

## 4. Optimal Control Transcription (Form B) for `Fatrop` & `acados`

To compare against external OCP solvers — **`Fatrop`** {cite}`vanroye2023fatrop` (via `CasADi` {cite}`andersson2019casadi`) and **`acados`** {cite}`verschueren2022acados` (with `HPIPM` {cite}`frison2020hpipm`) — both MHE formulations are transcribed into a stagewise constrained nonlinear least-squares OCP over diagonally preconditioned increments $\mathbf z_l$ ("Form B", `src/legged_estimation/problems/symbolic.py`):

$$
\begin{aligned}
\min_{\mathbf z_{0:N},\,\mathbf v_{0:N-1}} \quad & \frac{1}{2}\sum_{l=0}^{N}\big\lVert\mathbf y_l(\mathbf z_l, \mathbf v_l)\big\rVert_2^2 \\
\text{s.t.} \quad & \mathbf z_{l+1} = \mathbf v_l, \qquad l = 0, \dots, N - 1,
\end{aligned}
\qquad
\mathbf x_{s+l} = \bar{\mathbf x}_{s+l} \boxplus \operatorname{diag}(\mathbf s_l)\,\mathbf z_l,
$$

where the linear dynamics $\mathbf z_{l+1} = \mathbf v_l$ connect consecutive stages while all arrival, transition, and kinematic residuals enter the whitened stage outputs $\mathbf y_l$ (unit weight, zero reference, unconstrained initial state).

- **Fixed dimensions for Hartley**: Every stage allocates $m$ fixed contact slots with a binary active mask; inactive slots carry zero transition/kinematic weights and a unit penalty on their own increment so inactive coordinates remain zero.
- **Curvature scaling $\mathbf s_l$**: Coordinates are scaled by the diagonal of the initial Gauss–Newton information matrix ($(\mathbf s_l)_r = (\boldsymbol\Lambda_{ll})_{rr}^{-1/2}$ per node for Hartley; median across nodes for Bloesch), normalizing solver tolerances, pivots, and inertia regularization to posterior standard-deviation units. Hartley's window is also translated to its oldest base position before calling `Fatrop` or `acados`.
- **Bloesch vs. Hartley execution**:
  - **Bloesch** is solved as a single nonlinear OCP in the chart of the warm start — `Fatrop` runs interior-point Newton with `CasADi`'s exact Hessian and filter line search (`tol = 1e-8`, max 50 iterations); `acados` runs full-step Gauss–Newton SQP (`tol = 1e-5`, max 20 iterations).
  - **Hartley** has no scalar objective and its first-estimate arrival Jacobian is chart-dependent. Both `Fatrop` and `acados` therefore run inside an outer Gauss–Newton loop (`inference/gn_loop.py`), solving one linearized QP (`Fatrop`) or one zero-tolerance SQP step (`acados`) from zero increments and zero multipliers per outer iteration under the `converged` policy.
