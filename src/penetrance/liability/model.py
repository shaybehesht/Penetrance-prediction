"""LiabilityGeneModel: fit monogenic mean shift ``mu`` with a polygenic split.

Fitting target (probit offset):

    mu_target = T + Phi^{-1}(clip(p_obs))

where ``T`` comes from gene-level disease prevalence. ``mu`` is then regressed
on the mechanism-aware feature matrix under family-aware CV. The polygenic
variance ``var_poly`` is set from an external ``polygenic_signal`` column
(gene-level GWAS/PheWAS proxy), scaled so the mean signal maps to a configured
ceiling; ``var_e = 1 - var_poly``. Marginal penetrance does not depend on the
poly/stochastic split (identifiability caveat); the split determines the
per-carrier penetrance *range*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from penetrance.features.matrix import FEATURE_COLUMNS, build_feature_matrix
from penetrance.gene_model.cv import GeneFamilyKFold
from penetrance.gene_model.model import GeneModelCVResult, _make_regressor, _regression_metrics
from penetrance.gene_model.prior import BetaPrior
from penetrance.liability.decompose import LiabilityComponents
from penetrance.liability.threshold import (
    mu_from_penetrance,
    penetrance_marginal,
    prevalence_to_threshold,
)

# Default disease prevalences by gene family when a row has no phenotype_prevalence_K.
_FAMILY_PREVALENCE = {
    "hboc": 0.12,
    "fh": 0.004,
    "sarcomere": 0.002,
    "cardiomyopathy": 0.004,
    "channel": 0.0005,
    "mmr": 0.003,
    "pgl_pheo": 0.0005,
    "ird": 0.0005,
    "ird_zaslavsky": 0.0005,
    "als": 0.00005,
    "tubulin": 0.0002,
    "collagen": 0.0003,
    "fibrillin": 0.0002,
    "tumor_suppressor": 0.001,
    "iron": 0.005,
    "pkd": 0.001,
    "li_fraumeni": 0.0002,
}
_DEFAULT_K = 1e-3
_POLY_CEILING = 0.55  # max fraction of liability variance attributed to polygenic background


@dataclass
class LiabilityGeneModel:
    """Mechanism-aware liability head that emits :class:`LiabilityComponents`."""

    prior_strength: float = 12.0
    n_splits: int = 5
    random_state: int = 0
    poly_ceiling: float = _POLY_CEILING
    estimator_: object = None
    feature_columns_: List[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    cv_result_: Optional[GeneModelCVResult] = None
    backend_: str = "liability"

    def _thresholds(self, genes: pd.DataFrame) -> np.ndarray:
        if "phenotype_prevalence_K" in genes.columns:
            K = genes["phenotype_prevalence_K"].to_numpy(dtype=float)
            K = np.where(np.isnan(K), np.nan, K)
        else:
            K = np.full(len(genes), np.nan)
        out = []
        for i, fam in enumerate(genes["gene_family"]):
            k = K[i] if not np.isnan(K[i]) else _FAMILY_PREVALENCE.get(fam, _DEFAULT_K)
            out.append(prevalence_to_threshold(k))
        return np.asarray(out, dtype=float)

    def _polygenic_var(self, genes: pd.DataFrame) -> np.ndarray:
        if "polygenic_signal" in genes.columns:
            sig = genes["polygenic_signal"].to_numpy(dtype=float)
            sig = np.nan_to_num(sig, nan=0.3)
        else:
            # Heuristic: DN/GoF / developmental genes have low polygenic share;
            # cancer / cardiomyopathy / HBOC have higher share.
            high = {"hboc", "sarcomere", "cardiomyopathy", "fh", "mmr", "channel", "ird", "ird_zaslavsky", "als", "mody"}
            sig = np.array([0.55 if f in high else 0.15 for f in genes["gene_family"]], dtype=float)
        sig = np.clip(sig, 0.0, 1.0)
        return self.poly_ceiling * sig

    def fit(
        self,
        X: pd.DataFrame,
        y_penetrance: np.ndarray,
        genes: pd.DataFrame,
        sample_weight: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
        run_cv: bool = True,
    ) -> "LiabilityGeneModel":
        X = X[self.feature_columns_].astype(float)
        y_penetrance = np.asarray(y_penetrance, dtype=float)
        if sample_weight is None:
            sample_weight = np.ones(len(y_penetrance))
        sample_weight = np.asarray(sample_weight, dtype=float)

        thresholds = self._thresholds(genes)
        mu_target = np.array(
            [mu_from_penetrance(p, t) for p, t in zip(y_penetrance, thresholds)], dtype=float
        )

        if run_cv and groups is not None:
            splitter = GeneFamilyKFold(
                n_splits=self.n_splits, shuffle=True, random_state=self.random_state
            )
            oof_mu = np.full(len(mu_target), np.nan)
            for train_idx, test_idx in splitter.split(X, mu_target, groups):
                reg = _make_regressor()
                reg.fit(X.iloc[train_idx], mu_target[train_idx], sample_weight=sample_weight[train_idx])
                oof_mu[test_idx] = reg.predict(X.iloc[test_idx])
            mask = ~np.isnan(oof_mu)
            oof_pen = np.array(
                [penetrance_marginal(m, t) for m, t in zip(oof_mu[mask], thresholds[mask])]
            )
            self.cv_result_ = GeneModelCVResult(
                genes=list(np.asarray(groups)[mask]),
                families=list(np.asarray(groups)[mask]),
                y_true=y_penetrance[mask],
                y_pred=oof_pen,
                weights=sample_weight[mask],
                metrics=_regression_metrics(y_penetrance[mask], oof_pen, sample_weight[mask]),
            )

        self.estimator_ = _make_regressor()
        self.estimator_.fit(X, mu_target, sample_weight=sample_weight)
        self._thresholds_ = thresholds
        self._genes_ref_ = genes.reset_index(drop=True)
        return self

    def predict_mu(self, X: pd.DataFrame) -> np.ndarray:
        if self.estimator_ is None:
            raise RuntimeError("model is not fitted")
        return self.estimator_.predict(X[self.feature_columns_].astype(float))

    def predict(self, X: pd.DataFrame, genes: Optional[pd.DataFrame] = None) -> np.ndarray:
        """Predict marginal penetrance (pipeline-compatible)."""

        comps = self.predict_components(X, genes=genes)
        return np.asarray([c.marginal_penetrance() for c in comps], dtype=float)

    def predict_with_uncertainty(
        self, X: pd.DataFrame, genes: Optional[pd.DataFrame] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        comps = self.predict_components(X, genes=genes)
        mean = np.asarray([c.marginal_penetrance() for c in comps], dtype=float)
        std = np.asarray([c.prior_std() for c in comps], dtype=float)
        return mean, std

    def predict_components(
        self, X: pd.DataFrame, genes: Optional[pd.DataFrame] = None
    ) -> List[LiabilityComponents]:
        mu = self.predict_mu(X)
        if genes is None:
            # Fall back to a default prevalence / modest polygenic share.
            thresholds = np.full(len(X), prevalence_to_threshold(_DEFAULT_K))
            var_poly = np.full(len(X), 0.3 * self.poly_ceiling)
        else:
            thresholds = self._thresholds(genes)
            var_poly = self._polygenic_var(genes)
        out = []
        for m, t, vp in zip(mu, thresholds, var_poly):
            vp = float(np.clip(vp, 0.0, 0.9))
            out.append(
                LiabilityComponents(mu=float(m), threshold=float(t), var_poly=vp, var_e=1.0 - vp)
            )
        return out

    def beta_prior_for(
        self, X: pd.DataFrame, use_uncertainty: bool = False, genes: Optional[pd.DataFrame] = None
    ) -> List[BetaPrior]:
        return [c.to_beta_prior() for c in self.predict_components(X, genes=genes)]

    def feature_importance(self) -> pd.Series:
        if self.estimator_ is None:
            raise RuntimeError("model is not fitted")
        if hasattr(self.estimator_, "feature_importances_"):
            imp = np.asarray(self.estimator_.feature_importances_, dtype=float)
        else:
            imp = np.zeros(len(self.feature_columns_))
        return pd.Series(imp, index=self.feature_columns_).sort_values(ascending=False)


def train_liability_model(
    genes: pd.DataFrame,
    prior_strength: float = 12.0,
    n_splits: int = 5,
    random_state: int = 0,
    **kwargs,
) -> Tuple[LiabilityGeneModel, GeneModelCVResult]:
    X, meta = build_feature_matrix(genes)
    y = genes["penetrance"].to_numpy(dtype=float)
    weights = genes["label_weight"].to_numpy(dtype=float) if "label_weight" in genes else None
    groups = meta["gene_family"].to_numpy()
    model = LiabilityGeneModel(
        prior_strength=prior_strength, n_splits=n_splits, random_state=random_state
    )
    model.fit(X, y, genes=genes, sample_weight=weights, groups=groups, run_cv=True)
    return model, model.cv_result_
