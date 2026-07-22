"""Liability-threshold decomposition tests."""

from __future__ import annotations

import numpy as np
import pytest

from penetrance.labels.loader import load_labels
from penetrance.liability import (
    LiabilityComponents,
    mu_from_penetrance,
    penetrance_conditional,
    penetrance_marginal,
    prevalence_to_threshold,
    train_liability_model,
)
from penetrance.pipeline import PenetrancePipeline


def test_threshold_from_prevalence():
    t = prevalence_to_threshold(0.01)
    # Phi^{-1}(0.99) ≈ 2.33
    assert t == pytest.approx(2.326, abs=0.01)


def test_mu_penetrance_roundtrip():
    t = prevalence_to_threshold(0.001)
    for p in (0.1, 0.4, 0.8, 0.95):
        mu = mu_from_penetrance(p, t)
        assert penetrance_marginal(mu, t) == pytest.approx(p, abs=1e-3)


def test_conditional_monotone_in_polygenic_background():
    comps = LiabilityComponents(mu=1.5, threshold=2.0, var_poly=0.4, var_e=0.6)
    dec = comps.penetrance_by_polygenic_decile()
    assert dec["d10"] > dec["d1"]
    assert comps.spread() > 0


def test_var_components_sum_to_one():
    with pytest.raises(ValueError):
        LiabilityComponents(mu=1.0, threshold=2.0, var_poly=0.3, var_e=0.5)


def test_to_beta_prior_mean_matches_marginal():
    comps = LiabilityComponents(mu=2.0, threshold=2.3, var_poly=0.3, var_e=0.7)
    prior = comps.to_beta_prior()
    assert prior.mean == pytest.approx(comps.marginal_penetrance(), abs=1e-3)


def test_liability_model_trains_and_orders_mechanism():
    labels = load_labels()
    train = labels.train_genes()
    model, cv = train_liability_model(train, n_splits=5, random_state=0)
    assert cv.metrics["spearman"] > 0.25
    from penetrance.features.matrix import build_feature_matrix

    # Compare mean predicted penetrance for tubulin vs hboc rows.
    tub = train[train["gene_family"] == "tubulin"]
    hboc = train[train["gene_family"] == "hboc"]
    Xt, _ = build_feature_matrix(tub)
    Xh, _ = build_feature_matrix(hboc)
    assert model.predict(Xt, genes=tub).mean() > model.predict(Xh, genes=hboc).mean()


def test_liability_spread_higher_for_polygenic_genes():
    labels = load_labels()
    train = labels.train_genes()
    model, _ = train_liability_model(train, n_splits=5, random_state=0)
    from penetrance.features.matrix import build_feature_matrix

    def mean_spread(family):
        sub = train[train["gene_family"] == family]
        X, _ = build_feature_matrix(sub)
        comps = model.predict_components(X, genes=sub)
        return float(np.mean([c.spread() for c in comps]))

    # HBOC / sarcomere should show wider background-driven spread than tubulins.
    assert mean_spread("hboc") > mean_spread("tubulin")


def test_pipeline_liability_head():
    pipe = PenetrancePipeline(gene_head="liability").fit()
    pred = pipe.predict_gene("BRCA1")
    assert pred is not None
    assert 0 < pred.propensity < 1
    prior = pipe.gene_prior("TUBA1A")
    assert prior.mean > pipe.gene_prior("HFE").mean
