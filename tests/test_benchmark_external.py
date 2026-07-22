"""Benchmark, external-holdout, and calibration tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from penetrance.benchmark import run_benchmark
from penetrance.labels.loader import load_labels, variance_from_ci
from penetrance.pipeline import PenetrancePipeline
from penetrance.validation import external_test_calibration, write_reliability_diagram


def test_variance_from_ci():
    v = variance_from_ci(0.20, 0.40)
    # width 0.2 -> se = 0.2/3.92 -> var ≈ 0.0026
    assert v == pytest.approx((0.2 / (2 * 1.96)) ** 2)


def test_label_variance_prefers_ci():
    labels = load_labels()
    assert "penetrance_variance" in labels.genes.columns
    assert (labels.genes["variance_source"] == "ci").all()
    assert labels.genes["label_weight"].gt(0).all()


def test_train_external_split_no_family_leakage():
    labels = load_labels()
    train = labels.train_genes()
    hold = labels.external_test_genes()
    assert not hold.empty
    assert set(train["gene_family"]).isdisjoint(set(hold["gene_family"]))
    assert set(train["gene"]).isdisjoint(set(hold["gene"]))
    assert (hold["split"] == "external_test").all()
    assert (train["split"] != "external_test").all()


def test_benchmark_runs_and_reports_three_models():
    labels = load_labels()
    result = run_benchmark(labels.train_genes(), n_boot=50, random_state=0)
    assert set(result.table["model"]) == {"constraint_only", "dosage_only", "mechanism_aware"}
    # Mechanism-aware should be competitive (not necessarily win every metric on
    # every seed, but Spearman must be clearly positive).
    mech = result.table.set_index("model").loc["mechanism_aware"]
    assert mech["spearman"] > 0.3
    assert "spearman_lo" in result.table.columns


def test_pipeline_fits_on_train_only():
    pipe = PenetrancePipeline().fit()
    train_genes = set(pipe.labels.train_genes()["gene"])
    # CV result genes come from train families only.
    hold_fams = set(pipe.labels.external_test_genes()["gene_family"])
    assert hold_fams.isdisjoint(set(pipe.cv_result_.families))


def test_external_calibration_and_diagram(tmp_path):
    pipe = PenetrancePipeline().fit()
    diagram = tmp_path / "reliability.png"
    result = external_test_calibration(pipe, diagram_path=str(diagram))
    assert result["n"] >= 5
    assert 0 <= result["expected_calibration_error"] <= 1
    assert Path(result["diagram_path"]).exists()
    assert not result["reliability"].empty


def test_reliability_diagram_svg_fallback(tmp_path):
    import pandas as pd

    curve = pd.DataFrame(
        {"pred_mean": [0.2, 0.5, 0.8], "true_mean": [0.25, 0.45, 0.75], "n": [3, 3, 2]}
    )
    path = write_reliability_diagram(curve, str(tmp_path / "out.png"))
    assert Path(path).exists()
