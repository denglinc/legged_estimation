"""
Float64 JAX implementations of the Bloesch and Hartley contact-aided EKFs and moving-horizon estimators for
differentiating trajectory losses with respect to noise log-variances via unrolled or implicit differentiation.
"""

import jax

jax.config.update("jax_enable_x64", True)
