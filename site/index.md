# legged_estimation: Legged Estimation and Calibration

End-to-end differentiable noise calibration (JAX forward-mode EKF & implicit-differentiation MHE) and real-time
proprioceptive state estimation (Bloesch OC-EKF/MHE and Hartley $SE_{2+m}(3)$ InEKF/InMHE on a zero-allocation C++
Gauss-Newton kernel), sharing one torque-only contact front end across Unitree B1 and Unitree G1.

## Calibration

- [Calibration mathematics](calibration.md): bi-level noise calibration against motion capture through each filter's
  JAX twin (forward-mode AD) and each moving horizon estimator's JAX twin (implicit function theorem).
- [Calibration results](results_calibration.md): multi-start convergence from bad initializations on B1 and
  cross-robot calibration on Unitree G1's BeyondMimic mocap takes, plus gradient checks and L-BFGS-B ablations.

## State estimation

- [Contact-aided (invariant) EKF](contact_aided_ekf.md): Bloesch's observability-constrained EKF and Hartley's
  invariant EKF on $SE_{2+m}(3)$ — models, derivations, startup, and consistency.
- [Contact-aided (invariant) MHE](contact_aided_mhe.md): sliding-window MHE formulations, arrival costs, and exact
  equivalence identities with the filters.
- [Contact front end](contact.md): torque-only momentum observer for stance detection and slip densities, load-normalized
  across quadrupeds and humanoids.
- [Window solvers](solvers.md): custom zero-allocation C++ Gauss-Newton kernel, Fatrop, acados, and reference GN.

## Benchmarks

- [Unitree B1](results_b1.md): full 216 s hardware log against motion capture across every estimator and solver.
- [Unitree G1](results_g1.md): contact-point and front-end selection plus every estimator across 48 BeyondMimic logs.
