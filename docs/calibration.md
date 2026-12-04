# Calibration: the noise against the motion capture

The noise densities of each model are calibrated against a motion capture's truth by `scripts/train.py`, from the
filter of the model and from its MHE, each through a twin of it in JAX. The prior is not
calibrated: it is an initial condition, not a sensor's noise. Results: [calibration results](results_calibration.md).

## What is calibrated

The log-variances $\boldsymbol\theta = \log\boldsymbol\sigma^2$ of a model's noise, in the model's own structure:

- **Hartley's**, eleven: the gyro's density $\sigma_\omega^2$, the accelerometer's three axes $\boldsymbol\Sigma_a$, the
  biases' random walks $\sigma_{b_\omega}^2$ and $\sigma_{b_a}^2$, the stance slip $\sigma_c^2$ (isotropic, as the
  invariant model needs), the encoder's $\sigma_q^2$ and the kinematic model's three axes $\boldsymbol\Sigma_{\rm kin}$.
- **Bloesch's**, sixteen: the slip of stance and of swing per axis in place of $\sigma_c^2$. The swing's is held: it
  only needs to be far above what a swinging foot moves, and the loss hardly sees it.

Every covariance is linear in the variances for fixed readings and biases, the process noise
$\mathbf Q = \sum_i\sigma_i^2\mathbf Q_i$ (Hartley's Van Loan integral included, as its $\mathbf Q_c$ is linear in
them and its $\mathbf A^{\rm L}$ does not depend on them) and the kinematic noise
$\mathbf R_y = \sigma_q^2\mathbf J\mathbf J^\top + \mathbb I\otimes\boldsymbol\Sigma_{\rm kin}$; the residuals, the
contact rules and the data rules do not depend on them at all.

## The loss

The errors an estimate is scored by (`evaluation/metrics.py`), written in JAX (`differentiable/loss.py`):

$$
\begin{aligned}
\hat{\mathbf v}^{\rm band} &= \boldsymbol\kappa \star \textstyle\int\hat{\mathbf v}\,\mathrm dt,&
\mathbf e_v &= \hat{\mathbf R}^\top\hat{\mathbf v}^{\rm band} - \mathbf v_b,\\
\boldsymbol\phi_W &= \hat{\mathbf R}\operatorname{Log}(\hat{\mathbf R}^\top\mathbf R),&
\mathbf e_t &= \boldsymbol\phi_{xy} - \overline{\boldsymbol\phi_{xy}}^{\,\text{first second}},\\
\mathbf r &= (\mathbf e_v/\sigma_v,\ \mathbf e_t/\sigma_t),& L &= \tfrac12\,\overline{\lvert\mathbf r\rvert^2} .
\end{aligned}
$$

The velocity is integrated and differentiated by the truth's own derivative kernel $\boldsymbol\kappa$, so that the
estimate is scored in the truth's band (the motion capture's velocity is that kernel's fit of its position); only the
tilt enters, less its first second's mean, the truth's own misalignment; the weights are the truth's noise, 7 mm/s
and 0.1 deg. The yaw and the position are not in the loss: they are unobservable, their error a random walk the noise
cannot remove, and a loss on them would chase the drift. On B1 the run starts where every run starts, at the end of
its still window, and the loss reads the training part of the trot, [17.405, 100) s; the rest, [100, 176) s, is held
out.

## The coordinates

Every mean is unchanged when every covariance, the prior's included, is multiplied by one number: the loss is flat
along $(1, \dots, 1)$. The training moves $\boldsymbol\theta = \boldsymbol\theta_0 + \mathbf B\boldsymbol\phi$, $\mathbf
B$ an orthonormal basis of the directions orthogonal to it (and to any log-variance held), and the common scale is set
afterwards from the covariance, which does scale with it: the scale $c$ that makes the velocity's NEES over the
training part equal to its dimension, 3,

$$
\overline{\mathbf e_k^\top\big(c\,\mathbf S_k + \boldsymbol\Sigma_{\rm truth}\big)^{-1}\mathbf e_k} = 3 ,
$$

decreasing in $c$, found by bisection on $\log c$ (`loss.scale_by_nees`). The log-variances are all in one unit (a
step of one multiplies a variance by $e$), so a step's length is Euclidean in them.

## Levenberg-Marquardt

Both routes run Levenberg-Marquardt as a trust region (`differentiable/optimize.py`): each step minimizes the
Gauss-Newton model $\lvert\mathbf r + \mathbf J\boldsymbol\Delta\rvert^2$ within $\lvert\boldsymbol\Delta\rvert \le
\rho$, the radius following the ratio of the loss's decrease to the model's and never above 2, so that the filter only
runs near noise it has run with; a trial whose loss is not finite or not lower is refused. It stops when its loss falls
by less than $5\times10^{-4}$ over three steps. Marquardt's scaling $\mathbf D = \operatorname{diag}(\mathbf J^\top
\mathbf J)$ is not used: it damps least the directions the loss hardly sees (a bias's walk the run cannot resolve),
whose Gauss-Newton step, the largest, would then set every step's length.

## Two routes to one loss

- **The filter, through its twin.** `differentiable/` writes each model's filter again in JAX, equal to the numpy
  filter to rounding (`tests/differentiable/test_jax_filters.py`); the Jacobian of the residuals comes from forward
  mode, one tangent per coordinate, its columns split over worker processes (`differentiable/parallel.py`), and each
  trial step is evaluated with its Jacobian.
- **The MHE, through its twin.** `differentiable/mhe.py` writes each model's MHE again in JAX, N = 10 with the
  stopping rule of its estimator file: each sample appends a state, its transition frozen at the newest estimate, slides
  the window, moves Hartley's working frame and solves the window by the reference Gauss-Newton's sweeps, equal to the
  numpy MHE to rounding (`tests/differentiable/test_mhe.py`; on B1, `test_training.py`). Its Jacobian comes from the
  implicit function theorem at each window's solution ([The MHE's derivative](#the-mhes-derivative)), the tangents of
  every coordinate carried through the run together in one worker process (`differentiable/parallel.py` `MhePool`),
  where they cost little beside the run's own linearizations, and each trial step is evaluated with its Jacobian: over
  B1's training part a Jacobian takes 6 to 12 min and a fit 3 to 6 h ([results](results_calibration.md)).

## The MHE's derivative

Write a window's states around its solution as $\mathbf x = \mathbf x^\star \boxplus \boldsymbol\delta$ and the
condition the solution satisfies, the gradient of the Gauss-Newton model at the window's own increments, as

$$
\mathbf F(\boldsymbol\delta, \boldsymbol\theta) = \sum_f \mathbf A_f^\top\mathbf W_f^\top\mathbf W_f\,\mathbf r_f +
\mathbf A_0^\top\mathbf e^0 = \mathbf 0 ,
$$

$\mathbf A_f$ each factor's Jacobian on the increments, $\mathbf W_f$ its whitener, the only place the
log-variances enter, and $\mathbf A_0$ the arrival's Jacobian (Hartley's held at the anchor). At a solution
$\mathbf F(\mathbf 0, \boldsymbol\theta) = \mathbf 0$, and the implicit function theorem gives the solution's tangent
along a direction $\dot{\boldsymbol\theta}$ of the log-variances:

$$
\mathbf J\,\dot{\boldsymbol\delta}^\star = -\frac{\partial\mathbf F}{\partial\boldsymbol\theta}\,
\dot{\boldsymbol\theta},\qquad \mathbf J = \frac{\partial\mathbf F}{\partial\boldsymbol\delta} .
$$

- **The matrix.** For Bloesch's window $\mathbf J$ is the exact Hessian of its cost, symmetric and positive definite at
  a minimum. For Hartley's it is not symmetric: the arrival's rows keep their Jacobian at the anchor while their value
  follows the state, and the change of chart enters the other factors' Jacobians. The solve assumes no symmetry.
- **The solve.** $\dot{\boldsymbol\delta} \leftarrow \dot{\boldsymbol\delta} - \boldsymbol\Lambda^{-1}\big(\mathbf J
  \dot{\boldsymbol\delta} + \partial_{\boldsymbol\theta}\mathbf F\,\dot{\boldsymbol\theta}\big)$, preconditioned by
  the Gauss-Newton matrix $\boldsymbol\Lambda = \mathsf R^\top\mathsf R$ of the solution's own QR sweep: at a fixed
  point this is the tangent of Gauss-Newton's own iteration, it converges in a few sweeps, and $\mathbf J$ is never
  assembled.
- **Across windows.** A window's condition depends also on its arrival, the slide of the window before it at that
  window's solution, and on its transitions' whiteners, frozen at earlier estimates. The tangent of everything a
  window holds is carried forward with it, so that the derivative is the whole run's, through every arrival and
  every whitener.
- **Where it does not hold.** A window whose solve stopped before its fixed point, at the converged rule's cap or its
  guard, which the twin does not mirror, has no such derivative. A run counts those windows, and a fit records them at
  every evaluation.

The implicit derivative agrees with forward-mode differentiation through the solver's iterations to 1e-9 and with
central differences of the numpy MHE: on synthetic logs (`tests/differentiable/test_mhe.py`, `test_window.py`), and on
the first 10 s of B1's training part, where the loss's gradient agrees to 1.7e-8 and 4.7e-8 of its largest entry at
the noise before the tuning and at a calibrated one (`test_training.py`).

## The EKF's gradient and the MHE's

The MHE's newest estimate is its model's EKF's, relinearized over the last N samples: the same model, the same noise,
the same contacts. Their losses are then nearly the same function of the noise, and so are their gradients. Through the
MHE the gradient is $\mathbf J^\top\mathbf r/m$ from its twin's implicit Jacobian, through the EKF its twin's reverse
mode. For Hartley's model they agree to a cosine of 0.99999998 at both bad starts and of 0.999 at the calibrated noise,
where both are nearly zero, and the two routes reach the same noise: on B1, its MHE ends at a loss of 5.17969 and its
EKF at 5.17961 from the same start. For Bloesch's they agree at the starts (0.9999998 and 0.996), which decides the
calibration's path, but their minima lie 0.2% apart in loss, and near them each gradient points to its own: the MHE
relinearizes Bloesch's non-invariant model over its window, where the EKF keeps its first estimate's linearization
([results](results_calibration.md)).

## The G1: many short takes at once

The G1's truth is in 42 mocap takes of 4 to 27 s, each a stand and then a skill of 2 to 9 s, 27 of them for training
(configs/g1_takes.yaml). They are trained at once (`differentiable/takes.py`): each take's steps padded at its end to
the longest with steps of zero length, which move nothing, and the twin mapped over them, so that one compiled function
runs them all. Each take's run starts at its own still window's end with its own prior, its loss reads every row its
score reads, and its residuals are divided by their rms at the start: every take counts alike, and a take the filter
handles badly does not set the noise for the rest. The start is B1's calibrated noise; the biases' walks, which
seconds-long takes cannot resolve, are held there. The noise found was to be adopted only if, against B1's, the held-out
takes' median skill error is lower, their stance's no higher, and the walk's and the run's height drifts no larger; it
holds out better on the skill and the drifts and worse on the stance, by 1 mm/s, and the user adopted it
([results](results_calibration.md)).
