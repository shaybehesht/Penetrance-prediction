"""Liability-component dataclass and Beta-prior mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy.stats import norm

from penetrance.gene_model.prior import BetaPrior, beta_prior_from_mean_var
from penetrance.liability.threshold import penetrance_conditional, penetrance_marginal


@dataclass(frozen=True)
class LiabilityComponents:
    """Decomposed liability for one gene (or gene x ascertainment row)."""

    mu: float
    threshold: float
    var_poly: float
    var_e: float

    def __post_init__(self):
        # Frozen dataclass: use object.__setattr__ if we needed mutation; instead
        # validate only.
        if self.var_poly < 0 or self.var_e < 0:
            raise ValueError("variance components must be non-negative")
        if abs(self.var_poly + self.var_e - 1.0) > 1e-3:
            raise ValueError("var_poly + var_e must equal 1")

    def marginal_penetrance(self) -> float:
        return penetrance_marginal(self.mu, self.threshold)

    def prior_std(self) -> float:
        """Std used for Beta-prior concentration: reducible polygenic share."""

        # Wider prior when more of the residual is polygenic (background-determined).
        base = 0.08
        return float(np.clip(base + 0.25 * self.var_poly, 0.05, 0.35))

    def to_beta_prior(self) -> BetaPrior:
        mean = float(np.clip(self.marginal_penetrance(), 1e-4, 1 - 1e-4))
        return beta_prior_from_mean_var(mean, self.prior_std() ** 2)

    def penetrance_by_polygenic_decile(self) -> Dict[str, float]:
        """Penetrance at each polygenic-liability decile mean."""

        # Decile means of N(0, var_poly): use quantile midpoints of N(0,1)
        # scaled by sqrt(var_poly).
        out: Dict[str, float] = {}
        scale = np.sqrt(max(self.var_poly, 1e-8))
        for d in range(1, 11):
            # Midpoint of the d-th decile on the standard normal.
            lo, hi = (d - 1) / 10.0, d / 10.0
            # Approximate decile mean via midpoint quantile.
            g = scale * norm.ppf(0.5 * (lo + hi))
            out[f"d{d}"] = penetrance_conditional(self.mu, self.threshold, self.var_e, g)
        return out

    def spread(self) -> float:
        """d10 - d1 penetrance range (within-gene background variance)."""

        dec = self.penetrance_by_polygenic_decile()
        return float(dec["d10"] - dec["d1"])
