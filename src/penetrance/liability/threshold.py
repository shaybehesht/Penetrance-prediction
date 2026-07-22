"""Liability-threshold primitives.

Population liability is standardised N(0, 1). Disease when L > T, with
threshold ``T = Phi^{-1}(1 - K)`` from disease prevalence ``K``. A pathogenic
variant shifts the mean by ``mu`` (monogenic effect). Marginal penetrance is
``Phi(mu - T)``; conditional penetrance given polygenic background ``g`` is
``Phi((mu - T + g) / sqrt(var_e))`` where ``var_e = 1 - var_poly``.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def prevalence_to_threshold(K: float) -> float:
    """Liability threshold implied by disease prevalence ``K``."""

    K = float(np.clip(K, 1e-6, 1 - 1e-6))
    return float(norm.ppf(1.0 - K))


def penetrance_marginal(mu: float, threshold: float) -> float:
    """Cohort-level penetrance ``Phi(mu - T)``."""

    return float(norm.cdf(mu - threshold))


def penetrance_conditional(
    mu: float, threshold: float, var_e: float, g_poly: float
) -> float:
    """Per-carrier penetrance given polygenic background ``g_poly``."""

    var_e = max(float(var_e), 1e-6)
    return float(norm.cdf((mu - threshold + g_poly) / np.sqrt(var_e)))


def mu_from_penetrance(penetrance: float, threshold: float) -> float:
    """Invert ``penetrance = Phi(mu - T)`` -> ``mu = T + Phi^{-1}(p)``."""

    p = float(np.clip(penetrance, 1e-4, 1 - 1e-4))
    return float(threshold + norm.ppf(p))
