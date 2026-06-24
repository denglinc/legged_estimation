# Paper Correspondence, Errata & References

This page maps the symbols, equations, modeling conventions, and corrected misprints in `legged_estimation` to **Bloesch et al. (RSS 2012)** {cite}`bloesch2012state` and **Hartley et al. (RSS 2018, IJRR 2020)** {cite}`hartley2018contact,hartley2020contact`.

---

## 1. Bloesch et al. (RSS 2012)

| This Documentation | Bloesch et al. (2012) |
| :--- | :--- |
| ${}^{\mathcal W}\mathbf R_{\mathcal B}$ | $C^\top$ (their $C = {}^{\mathcal B}\mathbf R_{\mathcal W}$ maps world to body) |
| $\mathcal W$, $\mathcal B$ | $I$ (inertial), $B$ |
| $\mathbf x$, $\delta\mathbf x$, $\delta\boldsymbol\theta$ | Eqs. (8)–(13) |
| $\mathbf p_b$, $\mathbf v_b$, $\mathbf p_{c_i}$ | $r$, $v$, $p_i$ |
| $\mathbf q$, $\tilde{\mathbf q}$; $\mathrm{fk}_i$, $\mathbf J_{i,k}$ | $\alpha$, $\tilde\alpha$; $\mathrm{lkin}_i$, $J_{\mathrm{lkin},i}$ *(their $q$ is attitude quaternion)* |
| $\mathbf b_a$, $\mathbf b_\omega$; ${}^{\mathcal B}\tilde{\mathbf a}$, ${}^{\mathcal B}\tilde{\boldsymbol\omega}$ | $b_f$, $b_\omega$; $\tilde f$, $\tilde\omega$ *(held & scaled here)* |
| $\delta\boldsymbol\theta$ (right error on ${}^{\mathcal W}\mathbf R_{\mathcal B}$) | $\delta\phi$ (left error on JPL quaternion of $C$): identical vector |
| $\boldsymbol\Sigma_a$, $\sigma_\omega^2\mathbf I_3$, $\sigma_{b_a}^2\mathbf I_3$, $\sigma_{b_\omega}^2\mathbf I_3$, $\boldsymbol\Sigma_{c_i}$ | $Q_f$ *(isotropic in paper, diagonal here)*, $Q_\omega$, $Q_{bf}$, $Q_{b\omega}$, $Q_{p,i}$ *(scaled by $s_{i,k}$ in stance)* |
| $\mathbf y_{i,k}$, $\mathbf R_{i,k}$, $\sigma_{\mathbf q}^2\mathbf I$, $\boldsymbol\Sigma_{\mathrm{kin}}$ | $\tilde s_i$, $R_i$, $R_\alpha$, $R_s$ *(stacked into coupled $\mathbf R_{\mathbf y,k}$ here)* |
| Sensor / process / measurement models | Eqs. (1)–(7), (14)–(27) |
| $\boldsymbol\Gamma_n$; mean propagation; error dynamics | Eqs. (28)–(43) |
| $\mathbf F_k$; $\mathbf Q_k$; covariance propagation | Eq. (44); matrix below Eq. (44) with $\hat{\mathbf R}\boldsymbol\Sigma_a\hat{\mathbf R}^\top$; Eq. (45) |
| Update; $\boldsymbol\nu_k$, $\delta\hat{\mathbf x}_k$ | Eqs. (46)–(53); $y_k$ *(innovation)*, $\Delta x_k$ |
| $\mathbf U(\mathbf x)$ | Eqs. (64)–(66) & Table I *(built on $\hat{\mathbf g}$ there, $\mathbf e_z$ here)* |
| Constrained EKF (${}^{\mathcal B}\mathbf a_{k,1}^*$, ${}^{\mathcal B}\mathbf a_{k,2}^*$, $\mathbf x_k^*$) | Eqs. (69)–(79) *(with the two errata corrected below)* |

### Corrected Misprints & Modeling Differences in Bloesch (2012)

1. **Transpose in virtual accelerations (Eqs. 77–78)**: The paper prints $C_k^{*\top}$ in front of the virtual accelerations. Solving the observability constraints gives $C_k^* = ({}^{\mathcal W}\mathbf R_{\mathcal B_k}^*)^\top$; with the printed transpose, $\mathbf F^*\mathbf U = \mathbf U$ does not hold.
2. **Missing $\delta t$ in virtual angular rate (Eqs. 73, 79)**: Eqs. (73) and (79) omit the $\delta t$ divisor present in Eq. (32), producing a rotation increment $\delta t\,{}^{\mathcal B}\boldsymbol\omega_k^*$ rather than an angular rate. Because $\boldsymbol\Gamma_n$ takes an angular rate, omitting $1/\delta t$ alters the attitude row of $\mathbf F_k^*$.
3. **Evaluation point of $\mathbf Q_k$**: Unspecified for the constrained filter in the paper; evaluated at the posterior $\hat{\mathbf x}_k^+$ here (matching the standard EKF).
4. **Swing linearization point**: The paper freezes a foot's linearization point at its last foothold through swing; here swing feet are measured every sample and linearized at their current prior to avoid stride-length lever-arm errors.

---

## 2. Hartley et al. (RSS 2018 & IJRR 2020)

IJRR equation numbers refer to the `arXiv:1904.09251v2` preprint.

| This Documentation | Hartley et al. (RSS 2018) | Hartley et al. (IJRR 2020) |
| :--- | :--- | :--- |
| ${}^{\mathcal W}\mathbf R_{\mathcal B}$, $\mathbf v_b$, $\mathbf p_b$, $\mathbf p_{c_i}$ | $R_t$, $v_t$, $p_t$, $d_t$ | $\mathbf R_t$, $\mathbf v_t$, $\mathbf p_t$, $\mathbf d_t$ |
| $\mathbf b = (\mathbf b_\omega, \mathbf b_a)$, $\boldsymbol\zeta$ | $\theta_t = (b^g, b^a)$, (15)–(16) | (22)–(23) |
| $\boldsymbol\eta$, $\boldsymbol\xi$ (estimate $\times$ inverse truth) | (1), (5) | (1), (11) |
| $\mathbf q$, $\mathrm{fk}_i$, $\mathbf J_{i,k}$, $\sigma_{\mathbf q}^2\mathbf I$ | $\alpha$, $h_p$, $J_v$, $\Sigma^\alpha$, (9)–(11) | $\alpha$, $h_p$, $J_p$, $\Sigma^\alpha$, (15)–(17) |
| $\sigma_\omega^2$, $\boldsymbol\Sigma_a$, $\sigma_{b_\omega}^2$, $\sigma_{b_a}^2$, $\sigma_c^2$ | $\Sigma^g$, $\Sigma^a$, $\Sigma^{bg}$, $\Sigma^{ba}$, $\Sigma^v$ (Table I) | Same (Table 1) |
| $\boldsymbol\Gamma_n(\boldsymbol\omega, \delta t)$ | — | $\Gamma_n(\boldsymbol\omega\delta t)\,\delta t^n$, (48)–(49) |
| $SE_{2+m}(3)$, hat, $\operatorname{Ad}$, $\operatorname{Exp}$ | Sec. III-A | (6)–(7), (62)–(66) |
| Continuous model; $\mathbf A_t$; $\mathbf A^{\mathrm L}$ | (4), Sec. IV-B, IV-D | (8)–(9), (24)–(25), (28), (34) |
| Mean propagation | Sec. IV-E *(Euler)* | (50) *(exact ZOH)* |
| $\boldsymbol\Phi_k$, $\boldsymbol\Phi^{\mathrm L}_k$, $\boldsymbol\Psi_1$, $\boldsymbol\Psi_2$ | $\exp_m(\mathbf A\Delta t)$, Sec. IV-E | (54)–(60) *(signs of 56–57 corrected below)* |
| Exact $\mathbf Q_k$; papers' approximation | —; Sec. IV-E | (52); (61) |
| $\mathbf Y$, $\mathbf s_i$, $\mathbf z$, $\mathbf H$, $\bar{\mathbf N}$, update | (12)–(14) | (18)–(20), (29) |
| Removing / adding a foot | Sec. V-A, (21), Sec. V-B | (30), (31)–(32) |
| $\mathbf U$; error map $\mathbf M$ | Sec. III-D; — | Sec. 5.4; (67)–(70) |

### Corrected Misprints & Modeling Differences in Hartley (2018, 2020)

1. **Signs in closed-form $\boldsymbol\Psi_1$ and $\boldsymbol\Psi_2$ (IJRR Appendix Eqs. 56–57)**: The appendix prints `+` before every term inside the brackets. In the paper's notation ($W = [\hat{\boldsymbol\omega}]_\times$, $C = [\hat{\mathbf a}]_\times$), the $WCW$ and $W^2CW$ terms of $\boldsymbol\Psi_1$ and the $WC$, $WCW$, $WCW^2$, and $W^2CW$ terms of $\boldsymbol\Psi_2$ require `−`. The corrected closed forms match the double series implemented in `legged_estimation` (checked in `tests/models/test_hartley.py`).
2. **Observability matrix third block row**: Both papers print $-2\,\mathbf I\,\delta t^2$ in the velocity column of $\mathbf H\boldsymbol\Phi^2$; the block is $-2\,\delta t\,\mathbf I$.
3. **Van Loan process noise vs. Eq. (61)**: The IJRR experiments and upstream `C++` implementation approximate $\mathbf Q_k$ via Eq. (61), which has rank $12 + 3m$ instead of $15 + 3m$ and overestimates integrated blocks by $2\times$–$4\times$. `legged_estimation` evaluates the positive-definite Van Loan integral (Eq. 52) in scaled coordinates.
4. **Kinematic-model covariance and working coordinates**: Both Hartley InEKF and InMHE include diagonal $\boldsymbol\Sigma_{\mathrm{kin}}$, GMO slip scaling $s_{i,k}$, stale-packet deferral, relative foot coordinates $\mathbf P^{\mathrm r}$, and the 30 m working frame.
5. **$SE(3)$ Jacobian block**: $\mathbf C(\boldsymbol\phi, \boldsymbol\rho)$ corresponds to $Q(\boldsymbol\rho, \boldsymbol\phi)$ in Barfoot {cite}`barfoot2017state`, transposed to the lower-left block due to tangent ordering $(\boldsymbol\phi, \boldsymbol\rho)$.

---

## 3. Bibliography

```{bibliography}
:all:
```
