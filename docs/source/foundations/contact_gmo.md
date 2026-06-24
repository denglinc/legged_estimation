# Contact Front End (Generalized Momentum Observer)

The contact front end (`src/legged_estimation/data/frontend.py`, `deploy/online_core/src/torque_frontend.cpp`) is a causal, torque-only **Generalized Momentum Observer (GMO)** {cite}`deluca2005sensorless,bledt2018contact` built on `Pinocchio` that supplies contact forces, stance flags, contact probabilities, and interval slip scales to all EKF and MHE estimators.

:::{important}
**Estimation-Independent Inputs.**
The GMO reads only joint angles $\mathbf q$, joint velocities $\dot{\mathbf q}$, joint torques $\boldsymbol\tau$, and raw IMU angular rate and specific force. No floating-base state estimate, motion-capture trajectory, or foot-force sensor enters the observer; its outputs $(n_{i,k}, C_{i,k}, p_{i,k}, s_{i,k})$ are precomputed or stepped causally as sensor-level inputs shared identically across every estimator.
:::

![Torque-Only GMO Contact Front End vs Motion Capture on Unitree B1](/figures/readme/b1_contact_frontend.png)

*Causal torque-only GMO normal forces, hysteresis contact flags, and contact probabilities on Unitree B1 compared against motion-capture ground truth.*

---

## 1. Joint-Space Generalized Momentum Observer

The robot dynamics model is constructed in `Pinocchio` from the URDF augmented with each joint's reflected rotor inertia (**armature**), which standard URDFs omit.

To avoid coupling contact detection to the floating-base state estimate, the GMO evaluates only the **joint-space rows** (subscript $J$) of the floating-base equations of motion in the body frame, with base linear velocity set to zero, base angular velocity read from the gyroscope, and gravity replaced by minus the scaled IMU specific force $-\mathbf f_s$:

$$
\dot{\boldsymbol\pi} + \mathbf b - \boldsymbol\tau = \mathbf J^\top\mathbf f,
\qquad
\boldsymbol\pi = \big[\mathbf M(\mathbf q)\boldsymbol\nu\big]_J,
\qquad
\mathbf b = \mathbf M_{J,v}\,\mathbf f_s - \big[\mathbf C(\mathbf q, \boldsymbol\nu)^\top\boldsymbol\nu\big]_J ,
$$

where $\dot{\mathbf M} = \mathbf C + \mathbf C^\top$ is the passivity-preserving Coriolis factorization, $\mathbf M_{J,v}$ couples base linear acceleration into the joints, and $\mathbf J^\top \mathbf f$ maps contact forces into external joint torques $\boldsymbol\tau_{\mathrm{ext}}$. No numerical differentiation of joint acceleration $\ddot{\mathbf q}$ is required.

### Discrete Backward-Euler Residual Observer

With first-order low-pass observer gain $K > 0$ ($K = 75\ \mathrm{s}^{-1}$ on B1 and G1):

$$
\dot{\mathbf y} = K\big(\mathbf z - \mathbf y\big),
\qquad
\mathbf z = K\boldsymbol\pi + \boldsymbol\tau - \mathbf b,
\qquad
\hat{\boldsymbol\tau}_{\mathrm{ext}} = K\boldsymbol\pi - \mathbf y .
$$

Discretizing with backward Euler over the elapsed interval $h_k = (k - j)\,\delta t$ since the last fresh joint packet $j$:

$$
\bar{\mathbf y}_k = \gamma_k\,\bar{\mathbf y}_j + (1 - \gamma_k)\,\mathbf z_k,
\qquad
\gamma_k = \frac{1}{1 + K h_k},
\qquad
\hat{\boldsymbol\tau}_{\mathrm{ext},k} = K\boldsymbol\pi_k - \bar{\mathbf y}_k ,
$$

initialized at $\bar{\mathbf y}_0 = \mathbf z_0$ (so $\hat{\boldsymbol\tau}_{\mathrm{ext},0} = \mathbf b_0 - \boldsymbol\tau_0$).

- **Stale packet handling**: When a sample repeats the previous joint angles identically ($\mathrm{stale}_k$), all GMO outputs and hysteresis counters are held constant; the next fresh packet advances the observer and the specific-force filter across the full elapsed interval $h_k$.

### Contact Force Recovery & Normal Projection

Each contact force in $\mathcal B$ is recovered from $\mathbf J^\top \mathbf f = \hat{\boldsymbol\tau}_{\mathrm{ext}}$ via damped least squares:

$$
\mathbf f_k = \big(\mathbf J_k\mathbf J_k^\top + \lambda\,\mathbf I\big)^{-1}\mathbf J_k\,\hat{\boldsymbol\tau}_{\mathrm{ext},k},
\qquad
\lambda = 10^{-8}\max\operatorname{diag}(\mathbf J_k\mathbf J_k^\top).
$$

- On a 12-DoF quadruped (Unitree B1), $\mathbf J_k\mathbf J_k^\top$ decouples into one $3\times 3$ block per leg.
- On a humanoid (Unitree G1), each 6-DoF leg yields a 3D point force at the configured contact frame (exact when joint torques balance a point force without ankle moment).

The **normal contact force** $n_{i,k}$ is the projection of $\mathbf f_{i,k}$ onto the unit direction $\mathbf u_k$ of the IMU specific force low-passed at the same gain $K$:

$$
\mathbf s_k = \gamma_k\,\mathbf s_j + (1 - \gamma_k)\,\mathbf f_{s,k},
\qquad
\mathbf u_k = \frac{\mathbf s_k}{\lVert\mathbf s_k\rVert},
\qquad
n_{i,k} = \mathbf f_{i,k} \cdot \mathbf u_k .
$$

If $\lVert\mathbf s_k\rVert < 10^{-6}\ \mathrm{m/s^2}$ (e.g., during flight), the previous unit normal $\mathbf u$ is held.

---

## 2. Load-Normalized Hysteresis Flags & Contact Probabilities

From each contact's normal force $n_{i,k}$, the front end computes a binary **contact flag** $C_{i,k}$ and a continuous **contact probability** $p_{i,k}$:

1. **Asymmetric hysteresis ($C_{i,k}$)**:
   - **Enter stance**: requires $n_{i,k} \ge F_{\mathrm{enter}}$ for two consecutive fresh samples (`enter_after_s = dt`).
   - **Leave stance**: transitions to swing on the first sample with $n_{i,k} < F_{\mathrm{leave}}$ ($F_{\mathrm{leave}} < F_{\mathrm{enter}}$).
   - Delaying stance entry by one sample omits one kinematic update, whereas delaying lift-off detection anchors a moving swing foot and biases base velocity.

2. **Logistic contact probability ($p_{i,k}$)**:

   $$
   p_{i,k} = \frac{1}{1 + \exp\big(-(n_{i,k} - F_0)/s\big)} .
   $$

### Load-Share Thresholds

Rather than specifying thresholds in fixed newtons, all four force parameters are parameterized as dimensionless shares of the per-foot standing load $L$ measured over the startup still window:

$$
(F_{\mathrm{enter}},\ F_{\mathrm{leave}},\ F_0,\ s) = (0.596,\ 0.298,\ 0.893,\ 0.0893)\,L,
\qquad
L = \operatorname*{median}_{k \in \text{still}}\ \frac{1}{n_c}\sum_{i=1}^{n_c} n_{i,k} .
$$

These ratios come from Unitree B1's thresholds `(100, 50, 150, 15) N` normalized by its standing per-foot load of `167.9 N`, and are reused unchanged on Unitree G1:

:::{note}
**Effect of contact-point lever arm on Unitree G1.**
When G1's point contact is placed at the toe (`0.08 m` ahead of the sole frame `LL_FOOT`), static torque balance during flat-footed standing estimates `~89–100 N` per foot (vs. `176 N` at the sole frame for the `35.8 kg` robot). Fixed `100 N` thresholds fail the startup still-window check on 22 of 48 G1 logs, whereas load-normalized shares scale with the contact lever arm and pass startup on 48 of 48 logs (see {doc}`../results/g1`).
:::

---

## 3. Probabilistic Slip Density Scaling

Each estimator's interval stance slip density is multiplied by a factor derived from the GMO contact probabilities at both endpoints of $[t_k, t_{k+1}]$:

$$
s_{i,k} = \frac{1}{\min(p_{i,k}, p_{i,k+1}) + \epsilon}, \qquad \epsilon = 10^{-3} .
$$

This expression matches the expected precision (up to relative $O(\epsilon)$ with $\epsilon = \sigma_{\mathrm{st}}^2/\sigma_{\mathrm{sw}}^2$) of a two-component Gaussian mixture with variance $\sigma_{\mathrm{st}}^2$ under stance probability $p$ and $\sigma_{\mathrm{sw}}^2$ under swing probability $1 - p$:

$$
\frac{p}{\sigma_{\mathrm{st}}^2} + \frac{1 - p}{\sigma_{\mathrm{sw}}^2} = \frac{p + (1 - p)\epsilon}{\sigma_{\mathrm{st}}^2} \approx \frac{p + \epsilon}{\sigma_{\mathrm{st}}^2} .
$$

Taking $\min(p_{i,k}, p_{i,k+1})$ mirrors the binary interval AND rule ($i \in \mathcal C_k \cap \mathcal C_{k+1}$). The two model families apply $(C_{i,k}, s_{i,k})$ as follows:

| Family | Stance Interval ($i \in \mathcal C_k \cap \mathcal C_{k+1}$) | Swing / Transition Interval |
| :--- | :--- | :--- |
| **Bloesch** (EKF & MHE) | $s_{i,k}\,\boldsymbol\Sigma_c^{\mathrm{st}}$ (diagonal in $\mathcal B$) | $\boldsymbol\Sigma_c^{\mathrm{sw}}$ (large finite diagonal, independent of $s_{i,k}$) |
| **Hartley** (InEKF & InMHE) | $s_{i,k}\,\sigma_c^2\,\mathbf I_3$ (isotropic, keeping decoupled foot blocks in $\mathbf Q^{\mathrm L}_k$) | Foot is marginalized out of the $SE_{2+m}(3)$ state |

Setting $s_{i,k} \equiv 1$ recovers constant stance slip covariances.

---

## 4. Swing-Phase Rotor Armature Identification

Standard URDF files omit actuator rotor inertia reflected through the gearbox (**armature** $a$), which contributes $a\,\dot{\mathbf q}$ to the joint generalized momentum $\boldsymbol\pi$ and produces residual torque transients during high-acceleration leg swings.

Because $\boldsymbol\pi$ is affine in $a$, the GMO external torque estimate on a joint with armature $a$ is affine:

$$
\hat{\boldsymbol\tau}_{\mathrm{ext}}(a) = \mathbf r_0 + a\,\mathbf u ,
$$

where $\mathbf r_0$ is the GMO residual evaluated at $a = 0$ and $\mathbf u$ is the same backward-Euler observer applied to $\dot{\mathbf q}$ alone ($\mathbf b = \mathbf 0$, $\boldsymbol\tau = \mathbf 0$). On interior swing samples — excluding `ceil(4 / (K dt))` margin samples (~4 filter time constants) around every contact transition — external ground contact torque is zero. Grouping joints by kinematic chain depth $g$ (hip, thigh, calf) gives a closed-form non-negative least-squares estimate:

$$
a_g = \max\!\left(0,\ -\frac{\sum_{(k,j) \in \mathcal S_g} r_{0,k,j}\,u_{k,j}}{\sum_{(k,j) \in \mathcal S_g} u_{k,j}^2}\right).
$$

**Fixed-point iteration (`fit_armature`):**
1. Set $a^{(0)} = 0$ and run the GMO to obtain initial swing masks.
2. Fit $a^{(t+1)}$ over interior swing samples and re-evaluate GMO labels across the log.
3. Terminate when two consecutive iterations select the identical swing mask.

On Unitree B1 (`python scripts/frontend.py armature`), this iteration converges without motion capture to `thigh = 0.08738 kg·m²`, `calf = 0.15339 kg·m²`, and `hip = 0.0 kg·m²`. On Unitree G1, actuator reflected rotor inertias from the hardware specification are listed directly in `robots/g1_29dof/robot.yaml`.
