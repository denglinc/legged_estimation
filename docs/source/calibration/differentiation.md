# Differentiating EKF & MHE in JAX

`src/legged_estimation/differentiable/` implements `float64` `JAX` twins of both Kalman filters (`bloesch_ekf.py`, `hartley_inekf.py`) and both sliding-window MHEs (`mhe.py`, `window.py`, `bloesch_window.py`, `hartley_window.py`), tested against the `NumPy` and `C++17` implementations to floating-point rounding (`tests/differentiable/`).

---

## 1. Differentiating the EKF Twins: Forward-Mode AD (`jax.jvp`)

A rollout over Unitree B1's training trot spans 19,410 time steps, producing a residual vector $\mathbf r(\boldsymbol\phi) \in \mathbb R^m$ with $m \approx 82{,}500$ scalar entries, whereas the gauge-projected parameter vector $\boldsymbol\phi \in \mathbb R^q$ has $q = 10$ (Hartley) or $q = 12$ (Bloesch) coordinates.

### Forward-Mode vs. Reverse-Mode Complexity

Levenberg–Marquardt requires the full Jacobian $\mathbf J = \partial\mathbf r / \partial\boldsymbol\phi \in \mathbb R^{m \times q}$ rather than only the scalar gradient $\nabla L = \mathbf J^\top \mathbf r / m$:

- **Forward-mode AD (`jax.jvp`)** propagates $q$ tangent vectors alongside the primal `jax.lax.scan` loop in $O(q)$ passes and $O(1)$ memory with respect to horizon length, without storing per-step state and covariance tapes across 19,410 steps.
- **Reverse-mode AD (`jax.grad`)** would require $m \approx 82{,}500$ backward passes to assemble $\mathbf J$. Reverse mode (with `jax.checkpoint` on Hartley's scan) is used only for single-scalar diagnostics, such as checking common-scale invariance at $\boldsymbol\phi = \mathbf 0$ and comparing $\nabla L_{\mathrm{EKF}}$ against $\nabla L_{\mathrm{MHE}}$.

### Parallel Column Sharding (`JacobianPool`)

Because a single sequential scan uses one CPU core (and single-process `jax.pmap` across host CPU devices measured slower at 17 s vs. 10 s on a 20 s B1 slice), `differentiable/parallel.py` distributes Jacobian columns across `JacobianPool` with $W$ worker processes (default $W = 5$):

1. Workers launch via `multiprocessing.get_context("spawn")` (avoiding `fork` inside XLA's multithreaded runtime) and bind to disjoint CPU cores via `sched_setaffinity`.
2. The $q$ basis tangent vectors are partitioned across workers via `np.array_split` (e.g., 2 columns per worker for $q = 10, W = 5$).
3. Each worker JIT-compiles `jax.vmap(lambda v: jax.jvp(f, (phi,), (v,)), out_axes=(None, 0))`, sharing one primal rollout across its assigned tangent columns and caching XLA executables under `build/jax-cache/`.
4. Worker 0 returns $\mathbf r$ and its columns of $\mathbf J$; workers $1 \dots W-1$ return their Jacobian columns. On B1 (i7-14700K), this reduces per-evaluation EKF Jacobian wall time from `25 s` (1 process) to `8.5 s` (5 workers).

---

## 2. Differentiating the MHE Twins: Implicit Function Theorem (IFT)

Unrolling forward-mode AD through the iterative Gauss–Newton `while_loop` inside every MHE window increases memory and compile cost and couples derivatives to solver iteration count. Instead, `differentiable/window.py` defines a custom JVP rule (`@jax.custom_jvp` on `implicit_solve`) that differentiates each window's stationary point via the **Implicit Function Theorem (IFT)**.

### 2.1 Window Fixed-Point System

Parameterizing window states around the converged solution $\mathbf x^\star_{s:k}$ by increments $\mathbf x = \mathbf x^\star \boxplus \boldsymbol\delta$, every converged window satisfies the first-order stationarity condition (`window.gradient`):

$$
\mathbf F(\boldsymbol\delta, \mathbf w) = \mathbf A(\boldsymbol\delta, \mathbf w)^\top\mathbf e(\boldsymbol\delta, \mathbf w)
= \sum_{f} \left(\mathbf W_f(\mathbf w)\,\frac{\partial\mathbf r_f}{\partial\boldsymbol\delta}\right)^{\!\top}\!\mathbf W_f(\mathbf w)\,\mathbf r_f(\boldsymbol\delta) + \mathbf A_0(\boldsymbol\delta, \mathbf w)^\top \mathbf e^0(\boldsymbol\delta, \mathbf w) = \mathbf 0 \qquad \text{at } \boldsymbol\delta = \mathbf 0 ,
$$

where $\mathbf w$ collects all parameter-dependent window inputs: frozen transition whiteners $\mathbf W^{\mathrm f}_j$, kinematic whiteners $\mathbf W^{\mathrm y}_j$, arrival cost $(\mathbf x^{\mathrm a}, \mathbf W_0, \mathbf c_0)$, and working-frame origin. Differentiating $\mathbf F(\boldsymbol\delta^\star(\mathbf w), \mathbf w) = \mathbf 0$ along an input tangent $\dot{\mathbf w}$ gives the linear sensitivity system for the increment tangent vector $\dot{\boldsymbol\delta}^\star \in \mathbb R^{L\cdot d}$:

$$
\mathbf K\,\dot{\boldsymbol\delta}^\star = \mathbf b,
\qquad
\mathbf K = \frac{\partial\mathbf F}{\partial\boldsymbol\delta}\bigg|_{\boldsymbol\delta = \mathbf 0},
\qquad
\mathbf b = -\frac{\partial\mathbf F}{\partial\mathbf w}\,\dot{\mathbf w}.
$$

Mapping $\dot{\boldsymbol\delta}^\star$ through the retraction derivative $\dot{\mathbf x}^\star = \mathrm d(\mathbf x^\star \boxplus \boldsymbol\delta)/\mathrm d\boldsymbol\delta\big|_{\mathbf 0}\,\dot{\boldsymbol\delta}^\star$ yields the tangent of all window states while propagating $\dot{\mathbf w}$ forward.

### 2.2 Symmetry Structure: Bloesch vs. Hartley

| Window Family | Structure of $\mathbf K = \partial\mathbf F/\partial\boldsymbol\delta\big|_{\mathbf 0}$ | Linear Solver Requirement |
| :--- | :--- | :--- |
| **Bloesch MHE** | Exact Hessian $\nabla^2 J = \mathbf A^\top\mathbf A + \sum_l e_l\nabla^2 e_l$ | Symmetric positive definite at a strict local minimum |
| **Hartley InMHE** | Asymmetric (arrival uses fixed anchor Jacobian $\mathbf W_0\mathbf S_0$ while $\mathbf e^0$ varies with $\mathbf x_s$; chart change $\mathbf J_l^{-1}$ enters non-arrival factors) | Solver cannot assume symmetry |

### 2.3 Implicit Linear Solvers (`window.implicit_tangent`)

Because the condition number of $\mathbf K$ scales as the square of the Chain-QR factor condition number ($\kappa(\mathbf K) \approx 7\times 10^{10}$ at 200 Hz), unpreconditioned dense solves lose precision. `window.py` provides two solvers:

#### Matrix-Free QR-Preconditioned Iteration (Default)

Reuses the Chain-QR upper-triangular factor $\boldsymbol\Lambda = \mathcal R^\top\mathcal R$ already computed at $\mathbf x^\star$ as a preconditioner for fixed-point Richardson iteration without assembling the dense $(Ld)\times(Ld)$ matrix $\mathbf K$:

$$
\dot{\boldsymbol\delta}^{(t+1)} = \dot{\boldsymbol\delta}^{(t)} + \boldsymbol\Lambda^{-1}\big(\mathbf b - \mathbf K\,\dot{\boldsymbol\delta}^{(t)}\big), \qquad \dot{\boldsymbol\delta}^{(0)} = \mathbf 0 .
$$

- Each matrix–vector product $\mathbf K\,\dot{\boldsymbol\delta}^{(t)}$ is evaluated by one JVP call on `gradient(retract(w_star, delta))`.
- Applying $\boldsymbol\Lambda^{-1}$ (`window.solve_normal`) executes one $O(N)$ forward substitution through $\mathcal R^\top$ followed by one backward substitution through $\mathcal R$, avoiding normal-matrix formation.
- Writing $\mathbf K = \boldsymbol\Lambda + \mathbf E_{\mathrm{res}}$ where $\mathbf E_{\mathrm{res}}$ scales with the residuals at $\mathbf x^\star$, $\mathbf I - \boldsymbol\Lambda^{-1}\mathbf K = -\boldsymbol\Lambda^{-1}\mathbf E_{\mathrm{res}}$ is the local Gauss–Newton contraction operator; five sweeps (`iterations=5`) reach `float64` precision.

#### Direct Equilibrated LU with Iterative Refinement (Reference Check)

Assembles $\mathbf K$ densely via `jax.jacfwd` (placing $1$ on the diagonal of inactive Hartley contact slots), applies symmetric Jacobi diagonal equilibration $\mathbf D = \operatorname{diag}(|K_{ii}|^{-1/2})$, computes the LU factorization of $\widetilde{\mathbf K} = \mathbf D\mathbf K\mathbf D$, solves $\dot{\boldsymbol\delta}^{(0)} = \mathbf D\widetilde{\mathbf K}^{-1}\mathbf D\,\mathbf b$, and performs one step of iterative refinement using the JVP residual $\mathbf r^{(0)} = \mathbf b - \mathbf K\,\dot{\boldsymbol\delta}^{(0)}$:

$$
\dot{\boldsymbol\delta}^\star = \dot{\boldsymbol\delta}^{(0)} + \mathbf D\widetilde{\mathbf K}^{-1}\mathbf D\,\mathbf r^{(0)} .
$$

### 2.4 Inter-Window Tangents, Frozen Whiteners & Ghost QR Pivots

Differentiating a multi-thousand-step MHE rollout requires propagating parameter sensitivity across consecutive sliding windows:
1. Each window's arrival cost $(\mathbf x^{\mathrm a}, \mathbf W_0, \mathbf c_0)$ is produced by QR marginalization of the preceding window's solution, so $(\dot{\mathbf x}^{\mathrm a}, \dot{\mathbf W}_0, \dot{\mathbf c}_0)$ depend on all preceding windows.
2. Each transition whitener $\mathbf W^{\mathrm f}_j$ was evaluated at an earlier solved state $\mathbf x^\star_j$ (through its gyroscope bias), so $\dot{\mathbf W}^{\mathrm f}_j$ depends on both $\dot{\boldsymbol\theta}$ and $\dot{\mathbf x}^\star_j$.
3. Hartley's 30 m working-frame origin $\mathbf o$ carries its own tangent $\dot{\mathbf o}$ across working-frame translations.

`differentiable/mhe.py` propagates the complete window pytree tangent (`t_floats`) step by step inside a JIT-compiled `jax.vmap(jax.jvp)` over all $q$ parameter directions simultaneously:
- Compiling one step kernel per active window length $L \in \{1, \dots, N+1\}$ avoids unrolling 19,410 steps into a single XLA graph, and vectorizing all $q = 10$–$12$ tangents in a single worker process (`MHE_WORKERS = 1`) adds ~10% runtime over a single tangent (`47.5 ms/step` for 10 Hartley directions vs. `43.9 ms/step` for 1; `23.4 ms/step` for 12 Bloesch directions vs. `20.4 ms/step` for 1).
- **Ghost identity rows for QR differentiability (`window.chain_qr`)**: AD rules for QR divide by diagonal pivots. In Hartley's window, an untouched contact slot on node $j+1$ produces a zero pivot in node $j$'s QR. `chain_qr` appends a temporary unit row on untouched columns prior to QR (preserving all active entries orthogonally) and zeros those rows out of the carried factor afterward, keeping QR derivatives finite across contact switches.
- **Stationarity counter (`unsettled`)**: IFT requires $\mathbf F(\mathbf x^\star, \mathbf w) = \mathbf 0$. If any window hits the iteration cap or fails before reaching `policy.floor`, `mhe_columns` increments an `unsettled` counter recorded at each LM evaluation (`0` unsettled windows across all B1 calibration runs).

---

## 3. Verification & EKF–MHE Gradient Alignment

Analytical derivatives are checked against unrolled solver AD and central finite differences of the `NumPy`/`C++17` estimators (`tests/differentiable/test_mhe.py`, `test_window.py`, `test_training.py`):

- **IFT vs. unrolled forward-mode AD**: agrees within $10^{-9}$ on synthetic trajectories.
- **IFT vs. central finite differences of `NumPy` MHE** over the first 10 s of Unitree B1: loss gradient agrees within $1.7\times 10^{-8}$ (at `pretuning`) and $4.7\times 10^{-8}$ (at `calibrated`) relative to the maximum gradient entry.

### EKF vs. MHE Loss Gradients

Because an MHE's newest state estimate solves the same process, measurement, and GMO contact model over the trailing $N = 10$ steps, the EKF and MHE training losses induce closely aligned gradients in $\boldsymbol\theta$:

- **Hartley ($SE_{2+m}(3)$)**: EKF and MHE loss gradients have cosine similarity `0.99999998` at `pretuning` and `trust_imu` and `0.999` at convergence, reaching the same optimum (`loss 5.17961` vs. `5.17969`) while EKF forward-mode AD executes in `1–11 min` vs. `2.8–6.0 h` for MHE IFT.
- **Bloesch**: EKF and MHE gradients align during initial descent (`0.9999998` at `pretuning`, `0.996` at `trust_imu`) and diverge near their stationary points (`0.2%` final loss difference) because Bloesch MHE relinearizes its non-invariant model across the horizon whereas Bloesch OC-EKF fixes first-estimate linearization points.

Numerical gradient comparison tables are given in {doc}`../results/calibration`.
