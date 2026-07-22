"""Liability-threshold decomposition gene head (capstone novelty).

Total liability = monogenic mean shift (mechanism + dose) + polygenic background
+ gene-specific stochastic residual. Disease when liability crosses a
prevalence-set threshold. Penetrance is a *computed* quantity with an estimated
polygenic variance component, not a fitted scalar.
"""

from __future__ import annotations

from penetrance.liability.decompose import LiabilityComponents
from penetrance.liability.model import LiabilityGeneModel, train_liability_model
from penetrance.liability.threshold import (
    mu_from_penetrance,
    penetrance_conditional,
    penetrance_marginal,
    prevalence_to_threshold,
)

__all__ = [
    "LiabilityComponents",
    "LiabilityGeneModel",
    "train_liability_model",
    "prevalence_to_threshold",
    "penetrance_marginal",
    "penetrance_conditional",
    "mu_from_penetrance",
]
