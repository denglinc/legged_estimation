# Trust-Region LM, Multi-Take Training & CLI Guide

This page describes the outer-level **trust-region Levenberg–Marquardt (LM)** solver (`src/legged_estimation/differentiable/optimize.py`), multi-take batch calibration for Unitree G1 (`src/legged_estimation/differentiable/takes.py`), and the `scripts/train.py` command-line workflow.

---

## 1. Trust-Region Levenberg–Marquardt (`optimize.lm`)

Given residuals $\mathbf r(\boldsymbol\phi) \in \mathbb R^m$ and Jacobian $\mathbf J(\boldsymbol\phi) \in \mathbb R^{m\times q}$ in gauge-orthogonal log-variance coordinates, each outer iteration minimizes the Gauss–Newton quadratic model $m_k(\mathbf p)$ subject to a Euclidean trust-region bound $\lVert\mathbf p\rVert_2 \le \Delta$ {cite}`more1978levenberg`:

$$
\min_{\lVert\mathbf p\rVert_2 \le \Delta}\ \frac{1}{2m}\big\lVert\mathbf r + \mathbf J\,\mathbf p\big\rVert_2^2
\quad\Longleftrightarrow\quad
\big(\mathbf H + \lambda\mathbf I\big)\mathbf p(\lambda) = -\mathbf g,
\qquad
\lambda \ge 0,\quad \lambda\big(\lVert\mathbf p(\lambda)\rVert_2 - \Delta\big) = 0,
$$

where $\mathbf H = \mathbf J^\top\mathbf J$ and $\mathbf g = \mathbf J^\top\mathbf r$.

### Spectral Trust-Region Subproblem (`optimize.trust_step`)

Because $q \le 12$, the symmetric positive semi-definite matrix $\mathbf H \in \mathbb R^{q\times q}$ is eigendecomposed directly ($\mathbf H = \mathbf V\operatorname{diag}(\boldsymbol\mu)\mathbf V^\top$, $\mu_i \leftarrow \max(\mu_i, 0)$), giving the damped step for any $\lambda \ge 0$ in closed form:

$$
\mathbf p(\lambda) = -\mathbf V\,\operatorname{diag}\!\left(\frac{1}{\mu_i + \lambda}\right)\mathbf V^\top\mathbf g .
$$

1. **Interior Gauss–Newton step**: Evaluate $\mathbf p(\lambda_{\mathrm{floor}})$ with $\lambda_{\mathrm{floor}} = 10^{-14}\max(\mu_{\max}, 10^{-300})$. If $\lVert\mathbf p(\lambda_{\mathrm{floor}})\rVert_2 \le \Delta$, accept it with $\lambda = 0$.
2. **Boundary step**: Otherwise $\lVert\mathbf p(\lambda)\rVert_2$ is strictly decreasing for $\lambda > 0$. A 100-iteration bisection on $\log\lambda \in \big[\log\lambda_{\mathrm{floor}},\ \log(\max(\lVert\mathbf g\rVert_2/\Delta, 2\lambda_{\mathrm{floor}}))\big]$ solves the secular equation $\lVert\mathbf p(\lambda)\rVert_2 = \Delta$.

### Trust-Radius Update, Radius Bound & Stopping Criteria

At each trial point $\boldsymbol\phi + \mathbf p$, the solver evaluates the gain ratio $\rho$ of actual loss reduction to predicted quadratic decrease $\Delta L_{\mathrm{pred}} = -(\mathbf g^\top\mathbf p + \tfrac12\mathbf p^\top\mathbf H\,\mathbf p)/m$:

$$
\rho = \frac{L(\boldsymbol\phi) - L(\boldsymbol\phi + \mathbf p)}{\max(\Delta L_{\mathrm{pred}},\ 10^{-300})} .
$$

- **Non-finite or non-decreasing trial** ($L_{\mathrm{trial}} \ge L$ or `NaN`/`Inf`): Reject trial and set $\Delta \leftarrow 0.25\lVert\mathbf p\rVert_2$.
- **Low model agreement** ($\rho < 0.25$): Set $\Delta \leftarrow 0.25\lVert\mathbf p\rVert_2$.
- **Boundary agreement** ($\rho > 0.75$ and $\lVert\mathbf p\rVert_2 > 0.99\Delta$): Expand $\Delta \leftarrow \min(2\Delta,\ \Delta_{\max})$ with upper bound $\Delta_{\max} = 2.0$ (initial $\Delta_0 = 1.0$). Capping $\lVert\Delta\boldsymbol\theta\rVert_2 = \lVert\mathbf p\rVert_2 \le 2.0$ restricts each step to a factor of at most $e^2 \approx 7.4\times$ on any single variance, keeping filter and MHE covariances well-conditioned.
- **Trial-Jacobian reuse (`trial_jacobian=True`)**: On worker pools (`JacobianPool` / `MhePool`), each trial evaluates $(\mathbf r, \mathbf J)$ together so accepted steps reuse $\mathbf J_{\mathrm{trial}}$ directly without a separate Jacobian pass.
- **Termination**: Stops when relative decrease $(L - L_{\mathrm{trial}})/L < 10^{-6}$, when cumulative relative decrease is below $5\times 10^{-4}$ over 3 consecutive accepted steps (`STALL = (3, 5e-4)`), when $\Delta < 10^{-8}$, or at `max_iterations = 60` accepted steps.

:::{warning}
**Alternative Methods Not Used:**
1. **Marquardt diagonal scaling ($\mathbf D = \operatorname{diag}(\mathbf J^\top\mathbf J)$)**: Weakly identifiable parameters (such as bias random walks, with Jacobian singular values $\sim 10^{-3}\sigma_{\max}$) have small diagonal entries in $\mathbf J^\top\mathbf J$. Scaling damping by $\mathbf D$ applies minimal regularization to those directions, causing unidentifiable parameter steps to saturate the trust radius $\Delta$. Unscaled isotropic damping $\lambda\mathbf I$ regularizes weakly observable directions toward zero while taking full Gauss–Newton steps along identifiable directions.
2. **L-BFGS-B**: Unbounded quasi-Newton steps jump by `20–227` log units from poorly tuned initializations (`trust_imu`), triggering non-finite filter covariances and line-search termination; even from `pretuning`, L-BFGS-B drives weakly identifiable variances to $10^{-31}$ where MHE windows fail to converge within 20 iterations (see {doc}`../results/calibration`).
:::

---

## 2. Multi-Take Batch Calibration on Unitree G1 (`differentiable/takes.py`)

Unitree G1 motion-capture supervision spans 42 short recordings (`4–27 s` each: stationary standing followed by a `2–9 s` dynamic skill), partitioned in `configs/g1_takes.yaml` into 27 training takes and 15 held-out takes (of which 33 non-fallen takes are bundled in `datasets/g1_*/` via Git LFS and the remainder can be imported from `Dataset_beyondmimic.zip` via `scripts/import_takes.py`).

### Zero-$\delta t$ Padding for Single-Kernel `jax.vmap`

To differentiate all training takes inside a single compiled XLA `jax.vmap` kernel without recompiling for distinct sequence lengths, `takes.pad` pads every take at its tail to the maximum sequence length using exact no-op steps:

- `dt = 0.0`, `a = 0`, `w = 0` gives discrete transition $\mathbf I$ and process noise $\mathbf Q = \mathbf 0$ in both Bloesch and Hartley models;
- `stance = False`, `kin_use = False`, `correct = remove = add = False`, `in_state` held, `slip_scale = 1.0` suppresses kinematic updates and contact state changes.

Padded steps leave state means and covariances bitwise identical to the final real sample (`tests/differentiable/test_takes.py`), and `takes.residuals` slices each take's residual rows to its unpadded length $n_i$.

### Per-Take RMS Weighting & Export Gate

1. **Initialization and held parameters**: Starts from Unitree B1's calibrated noise with `sigma2_bw` and `sigma2_ba` held fixed (`TAKES_FIXED`), since short clips do not identify bias random-walk drifts.
2. **Equal initial take weighting**: At $\boldsymbol\theta_0$, each take $i$'s unweighted residual RMS $r_{0,i}$ is computed and its residual vector is scaled by $w_i = 1 / r_{0,i}$ so every take has unit cost at iteration 0.
3. **NEES scale and export gate (`export-takes`)**: After LM convergence, the scalar multiplier $c$ is solved across the concatenated training takes so combined velocity NEES equals 3. Exporting to `robots/g1_29dof/estimation.yaml` checks four conditions relative to B1's calibrated baseline:
   - Held-out median skill velocity RMSE is lower,
   - Held-out median stance velocity RMSE is no higher (unless `--waive stance` is passed and recorded in `estimation.yaml`),
   - Truth-free `g1_walk` and `g1_run` height-drift magnitudes are no larger,
   - Zero estimator failures occur across all 48 logs.

---

## 3. `scripts/train.py` CLI Workflow

Calibration outputs are saved with git and input-file SHA-256 provenance under `results/training/<commit12>/<UTC>-<tag>/` (`history.json`, `evaluation.json`, `errors.npz`, `provenance.json`). Compiled XLA binaries are cached in `build/jax-cache/`.

### Unitree B1 Workflow

```bash
# 1. Calibrate via EKF JAX twin (~1–11 min on 5 workers)
python scripts/train.py fit --family hartley --start pretuning --workers 5
python scripts/train.py fit --family hartley --start trust_imu --workers 5
python scripts/train.py fit --family bloesch --start pretuning --workers 5

# 2. (Optional) Calibrate via MHE JAX twin using Implicit Function Theorem (2.8–6.0 h)
python scripts/train.py fit-mhe --family hartley --start pretuning --workers 1
python scripts/train.py fit-mhe --family bloesch --start pretuning --workers 1

# 3. Score hand-tuned baseline and calibrated fit (applies NEES bisection scaling)
python scripts/train.py evaluate tuned --family hartley
python scripts/train.py evaluate results/training/<commit>/<fit_dir>

# 4. Compare EKF AD vs. MHE IFT gradients across starts and optima
python scripts/train.py gradients --family hartley results/training/<commit>/<ekf_fit> results/training/<commit>/<mhe_fit>

# 5. Export calibrated noise into robots/b1/estimation.yaml (requires lower held-out trot RMSE than hand_tuned)
python scripts/train.py export results/training/<commit>/<fit_eval> results/training/<commit>/<tuned_eval>
```

### Unitree G1 Multi-Take Workflow

```bash
# 1. Batch-calibrate across G1 training takes starting from B1's calibrated noise
python scripts/train.py fit-takes --family hartley --workers 5
python scripts/train.py fit-takes --family bloesch --workers 5

# 2. Score B1 baseline and G1 fit across all 42 takes + walk/run height drift (NEES-scaled)
python scripts/train.py evaluate-takes b1 --family hartley --jobs 8
python scripts/train.py evaluate-takes results/training/<commit>/<takes_fit> --jobs 8

# 3. Export into robots/g1_29dof/estimation.yaml (pass --waive stance to accept +1 mm/s stance delta)
python scripts/train.py export-takes <takes_eval> <b1_eval> --waive stance
```

### Subcommand Reference

| Subcommand | Function | Key Flags |
| :--- | :--- | :--- |
| `fit` | Trust-region LM on B1 via EKF `JAX` twin (forward-mode AD) | `--family {hartley,bloesch}`, `--start {pretuning,tuned,trust_imu}`, `--hold <names...>`, `--workers N`, `--iterations 60`, `--stall 3 5e-4` |
| `fit-mhe` | Trust-region LM on B1 via MHE `JAX` twin (IFT) | `--family`, `--start`, `--workers 1`, `--iterations 60`, `--stall` |
| `evaluate` | Bisect NEES scale $c$ and score filter + MHE on B1 train and held-out trot | `<source>` (`pretuning`/`tuned`/`trust_imu` or fit dir), `--family`, `--estimators`, `--jobs 4` |
| `export` | Write NEES-scaled B1 noise into `robots/b1/estimation.yaml` | `<fit_eval_dir> <tuned_eval_dir>` |
| `gradients` | Compare EKF reverse-mode AD vs. MHE IFT gradients (loss, cosine, max diff) | `--family`, `<fit_dirs...>`, `--workers 1` |
| `fit-takes` | Multi-take LM across 27 G1 training takes via `jax.vmap` | `--family`, `--workers`, `--iterations 60`, `--stall` |
| `evaluate-takes` | NEES-scale and score all 42 G1 takes + `g1_walk`/`g1_run` height drift | `<b1 or fit_dir>`, `--family`, `--jobs 8` |
| `export-takes` | Write G1 noise into `robots/g1_29dof/estimation.yaml` under export gates | `<eval_dir> <b1_eval_dir>`, `--waive stance` |
| `report` | Print Markdown summary tables and write JSON bundle from fit/eval directories | `<dirs...> --out <bundle.json>` |
