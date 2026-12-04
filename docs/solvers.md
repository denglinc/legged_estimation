# The window solvers

Four back-ends solve the same windows (`problems/`, [the MHE page](contact_aided_mhe.md)): the reference Gauss-Newton in
numpy, the custom kernel in C++, and Fatrop and acados through their Python interfaces. On the robot the kernel runs;
the other three are the reference it is held to and the optimization line it is compared with. A process holds at most
one native back-end (acados ships its own BLASFEO, and CasADi's Fatrop plugin links one of the same name), which
`scripts/check.py` and `scripts/run.py` respect by running each in a process of its own.

## When a window stops

The step-by-step solvers, the reference, the kernel and the outer loop that Fatrop and acados run Hartley's window in,
share one engine (`inference/policies.py`; the kernel mirrors it comparison by comparison). $n$ is a step in the window's
metric, $\lvert\mathbf A\boldsymbol\delta\rvert$, in posterior standard deviations, the Gauss-Newton decrease being
$n^2/2$. The policies' values are `configs/estimators/policies.yaml`'s:

| policy | rule | values |
| --- | --- | --- |
| converged | stop at $n < \mathrm{tol}$, or at $n < \mathrm{floor}$ once a step no longer shrinks tenfold; at the cap, a run whose last step is not below settled goes back to the state after one step, a filter's kind of estimate | tol 1e-10, floor 1e-6, 20 steps, settled 1e-3 |
| p3 | two steps, more while the last exceeds $\tau$, at most four: a bounded latency; a pivot, a step that is not finite, or one that does not shrink at or above the floor keeps the warm start and marks the window | $\tau$ 0.03, 2 to 4 steps |
| bloesch | converged, and where a step at or above 1e-3 exceeds half the previous, a retreat along that previous full step, halving from 1/2 until the Armijo line holds: Bloesch's window has a cost, and plain Gauss-Newton does not always contract | Armijo 1e-4, 30 halvings |

p3 judges a second step that grew by the third: on a start far from the origin, the first step's small turn moves the
states metres along the lever arm, the second puts that right and may exceed the first, and the third lands at
rounding. A second step that does not shrink and does not end the run is a failure only if the third stays above
settled. A run at p3's cap has shrunk at every step and keeps its last iterate.

A failure at the first factorization raises under every policy: no iterate has a factorization, and the covariance
needs one. The Python, Fatrop and acados lines run converged (Hartley) or bloesch (Bloesch); the kernel runs either, or
p3 on the robot.

## The reference Gauss-Newton

`inference/reference_gn.py`, for both models: each step linearizes the window, factorizes it by one QR sweep along the
chain (`problems/elimination.py`), takes the full step and retracts. The newest covariance comes from a fresh sweep at
the output, $[\boldsymbol\Lambda^{-1}]_{kk}$ at the current states. Every other back-end is held to it.

## The custom kernel

`cpp/` holds the whole estimator step in C++ with nothing but Eigen: the window with its slide and working frame, the
factors in closed form, one QR sweep per Gauss-Newton step, the policies. Its buffers have fixed maximum sizes (four
contacts, `LEGGED_MAX_CONTACTS`), and nothing is allocated in its loop: the QR is Eigen's unblocked Householder
factorization in place, as its blocked one allocates from 48 reflectors and B1's node matrices reach 66 by 55. A
counter of the process's allocations (`cpp/tools/malloc_count.c`) holds the loop to none, in the tests and in the
driver, `cpp/examples/driver.cpp`, which is also the kernel's use from C++: a robot's loop with no Python, on a
synthetic trot of a quadruped and of a biped. `estimators/gn_session.py` hands it each sample from Python; the contact
rule and the kinematics' covariance stay there.

Three things differ in form from the reference, none in the solution:

- **Coordinates.** Hartley's window is solved in body-frame increments, $\boldsymbol\delta = \operatorname{Ad}_{\mathbf X}
  \mathbf d$, where the reference's left increments put the lever arm from the origin into the transition's Jacobians.
  The steps are the same to rounding, and so is the fixed point; a pivot is tested in other coordinates at the same
  threshold, 1e-10 of a node's largest.
- **Rows.** A transition's rows are whitened by blocks (Hartley's by a 15 by 15 block and one scalar on the contacts,
  $\mathbf Q^{\mathrm L}$ having no correlation with them; Bloesch's by three 3 by 3 blocks on
  $(\mathbf p_i, \mathbf v_i, \mathbf b_{a,i})$, a 6 by 6 on $(\boldsymbol\theta, \mathbf b_\omega)$ and scalars); they
  differ from the reference's whitened rows by an orthogonal factor, and $\mathbf W^\top\mathbf W$ is the same.
- **The covariance** is $\operatorname{Ad}_{\mathbf F}(\mathbf R_{kk}^\top\mathbf R_{kk})^{-1}\operatorname{Ad}_{\mathbf
  F}^\top$ of the last factorization, $\mathbf F$ its state, where the reference sweeps again at the output.

$\mathbf Q^{\mathrm L}$ runs its series until two terms lie below 1e-17 in the coordinates of each block's leading
standard deviation (6 to 8 terms at rest, 26 just below $\lvert\boldsymbol\omega\rvert\delta t = 1$), and takes Van
Loan's exponential from $\lvert\boldsymbol\omega\rvert\delta t = 1$ up; $\boldsymbol\Psi$'s series is cut by
$\lvert\boldsymbol\omega\rvert\delta t$, its truncation held against the exponential in extended precision
(`tests/inference/gn/test_blocks.py`).

A first factorization that fails raises `UndeterminedNode`; a covariance that is not positive definite raises
`LinAlgError`; a sample that is not finite, a negative interval or contact events the state cannot have are refused, and
a refused sample changes nothing. For a robot the kernel builds alone, as a static library with its headers and the
driver:

```bash
cmake -S . -B build/robot -DLEGGED_BUILD_PYTHON=OFF -DLEGGED_NATIVE_ARCH=OFF
cmake --build build/robot && cmake --install build/robot --prefix <prefix>
```

## Fatrop through CasADi

A window's stages (`problems/symbolic.py`) become one CasADi NLP for Fatrop (`inference/fatrop/ocp.py`): node $k$ holds
$\mathbf z_k$ and, below the newest, a control $\mathbf v_k$ with $\mathbf z_{k+1} = \mathbf v_k$; the cost is the sum
of the stages' $\tfrac12\lvert\mathbf y_k\rvert^2$. Fatrop is told the structure (one stage per node, $n_x = d$ at every
node, $n_u = d$ below the newest, no constraints), as its detection refuses a window of one state.

- **Bloesch's window** is one NLP over the scaled increments $\boldsymbol\delta = \mathbf s\circ\mathbf z$, $\mathbf s$
  each coordinate's curvature at the window's start: Fatrop's interior point with its filter line search, the exact
  Hessian CasADi derives and Fatrop's inertia correction, stopping by its own test on the scaled problem (tolerance
  1e-8, 50 iterations). The invariant arrival leaves no saddle point on the B1 and G1 windows.
- **Hartley's window** has no cost: its solution is the fixed point of the first-estimate Gauss-Newton steps, and an
  NLP's own iteration would stop elsewhere. The outer loop (`inference/gn_loop.py`, shared with acados) hands Fatrop one
  QP per step, the stages linearized at zero increments, $\mathbf y_0 + \mathbf J_0[\mathbf z; \mathbf v]$, the window
  moved to its oldest base and scaled by the curvature at its start; the policy decides on each step.

## acados through acados_template

The same stages as whitened least-squares costs (`NONLINEAR_LS`, $\mathbf W = \mathbb I$, $\mathbf y_{\mathrm{ref}} =
\mathbf 0$), full SQP with HPIPM, one solver per number of states (`inference/acados/stages.py`); every solve starts
from zero multipliers, with nothing of the last window.

- **Bloesch's window:** Gauss-Newton SQP with full steps, stopping on acados's residuals in scaled units (1e-5, 20
  iterations). There is no line search: a solve that does not end in success keeps its iterate if it factorizes, else
  the start, and the failure is reported.
- **Hartley's window:** the shared outer loop, each step one SQP iteration from zero increments and multipliers, its
  tolerances zero and its iteration cap its success.

## What each reaches

Every back-end is held to the reference, window by window, on B1's whole log and on the G1's walk and a take of each
ablation bag: each window within 1e-3 of a posterior standard deviation of the reference's, in its own metric
(`inference/window_metric.py`), none failing; and over B1's whole log the kernel's newest state within
$\mathbf d^\top\mathbf P^{-1}\mathbf d \le 10^{-8}$ of the Python's at every step. The times of each solver on the
whole logs are on the results pages ([B1](results_b1.md), [G1](results_g1.md)).
