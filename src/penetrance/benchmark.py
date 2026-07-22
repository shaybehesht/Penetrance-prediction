"""Family-held-out benchmark: mechanism-aware model vs constraint-only and dosage-only baselines.

This is the make-or-break experiment for the methods paper. All three models
share one :class:`~penetrance.gene_model.cv.GeneFamilyKFold` split so the
comparison is apples-to-apples. Metrics (Spearman / Pearson / MAE / ECE) are
reported with bootstrap confidence intervals, weighted by label variance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from penetrance.features.matrix import FEATURE_COLUMNS, build_feature_matrix
from penetrance.gene_model.cv import GeneFamilyKFold
from penetrance.gene_model.model import _make_regressor, _regression_metrics

try:  # pragma: no cover
    import lightgbm as lgb

    _HAS_LGB = True
except Exception:  # pragma: no cover
    _HAS_LGB = False


CONSTRAINT_FEATURES = ["loeuf", "pli"]
DOSAGE_FEATURES = ["phaplo", "clingen_hi"]


def _ece(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 5) -> float:
    order = np.argsort(y_pred)
    bins = np.array_split(order, n_bins)
    total = 0.0
    weight = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        total += abs(y_pred[b].mean() - y_true[b].mean()) * len(b)
        weight += len(b)
    return float(total / weight) if weight else float("nan")


def _oof_predict(
    X: pd.DataFrame,
    y: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
    feature_cols: Sequence[str],
    n_splits: int = 5,
    random_state: int = 0,
    backend: str = "gbm",
) -> np.ndarray:
    """Out-of-fold predictions under a shared family-aware split."""

    cols = [c for c in feature_cols if c in X.columns]
    Xf = X[cols].astype(float)
    splitter = GeneFamilyKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.full(len(y), np.nan)
    for train_idx, test_idx in splitter.split(Xf, y, groups):
        if backend == "linear":
            reg = LinearRegression()
            reg.fit(Xf.iloc[train_idx], y[train_idx], sample_weight=weights[train_idx])
        else:
            reg = _make_regressor()
            reg.fit(Xf.iloc[train_idx], y[train_idx], sample_weight=weights[train_idx])
        oof[test_idx] = np.clip(reg.predict(Xf.iloc[test_idx]), 0.0, 1.0)
    return oof


def _bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray,
    n_boot: int = 400,
    random_state: int = 0,
) -> Dict[str, Tuple[float, float, float]]:
    """Point estimate + percentile bootstrap CI for each metric."""

    rng = np.random.default_rng(random_state)
    base = _regression_metrics(y_true, y_pred, weights)
    base["ece"] = _ece(y_true, y_pred)
    keys = list(base.keys())
    samples = {k: [] for k in keys}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = _regression_metrics(y_true[idx], y_pred[idx], weights[idx])
        m["ece"] = _ece(y_true[idx], y_pred[idx])
        for k in keys:
            samples[k].append(m[k])
    out = {}
    for k in keys:
        arr = np.asarray(samples[k], dtype=float)
        out[k] = (base[k], float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5)))
    return out


@dataclass
class BenchmarkResult:
    table: pd.DataFrame
    oof: Dict[str, np.ndarray] = field(default_factory=dict)
    y_true: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None
    genes: Optional[List[str]] = None
    families: Optional[List[str]] = None

    def as_markdown(self) -> str:
        lines = [
            "| model | spearman | pearson | mae | ece |",
            "|---|---|---|---|---|",
        ]
        for _, row in self.table.iterrows():
            lines.append(
                f"| {row['model']} | "
                f"{row['spearman']:.3f} [{row['spearman_lo']:.3f}, {row['spearman_hi']:.3f}] | "
                f"{row['pearson']:.3f} [{row['pearson_lo']:.3f}, {row['pearson_hi']:.3f}] | "
                f"{row['mae']:.3f} [{row['mae_lo']:.3f}, {row['mae_hi']:.3f}] | "
                f"{row['ece']:.3f} [{row['ece_lo']:.3f}, {row['ece_hi']:.3f}] |"
            )
        return "\n".join(lines)


def run_benchmark(
    genes: pd.DataFrame,
    n_splits: int = 5,
    n_boot: int = 400,
    random_state: int = 0,
) -> BenchmarkResult:
    """Compare constraint-only, dosage-only, and the full mechanism-aware model."""

    X, meta = build_feature_matrix(genes)
    y = genes["penetrance"].to_numpy(dtype=float)
    weights = (
        genes["label_weight"].to_numpy(dtype=float)
        if "label_weight" in genes.columns
        else np.ones(len(genes))
    )
    groups = meta["gene_family"].to_numpy()

    specs = [
        ("constraint_only", CONSTRAINT_FEATURES, "gbm"),
        ("dosage_only", DOSAGE_FEATURES, "gbm"),
        ("mechanism_aware", FEATURE_COLUMNS, "gbm"),
    ]
    rows = []
    oof_map: Dict[str, np.ndarray] = {}
    for name, cols, backend in specs:
        oof = _oof_predict(
            X, y, weights, groups, cols, n_splits=n_splits, random_state=random_state, backend=backend
        )
        mask = ~np.isnan(oof)
        cis = _bootstrap_ci(y[mask], oof[mask], weights[mask], n_boot=n_boot, random_state=random_state)
        row = {"model": name}
        for metric, (pt, lo, hi) in cis.items():
            row[metric] = pt
            row[f"{metric}_lo"] = lo
            row[f"{metric}_hi"] = hi
        rows.append(row)
        oof_map[name] = oof

    table = pd.DataFrame(rows)
    return BenchmarkResult(
        table=table,
        oof=oof_map,
        y_true=y,
        weights=weights,
        genes=list(meta["gene"]),
        families=list(meta["gene_family"]),
    )
