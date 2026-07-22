"""Component 6 - validation that proves the point.

Three questions, matching the design:

1. Does the gene model separate high-penetrance dominant-negative/GoF genes
   (tubulins) from incomplete-penetrance haploinsufficiency genes
   (BRCA/LDLR/SDHx)? -> :func:`mechanism_separation`.
2. Does the mechanism-aware Beta prior beat a flat prior for *sparse* variants
   (few carriers)? -> :func:`sparse_prior_benefit`, a mask-and-recover
   experiment.
3. Are the gene model's cross-validated predictions calibrated? ->
   :func:`gene_model_calibration`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from penetrance.gene_model.prior import BetaPrior
from penetrance.pipeline import PenetrancePipeline
from penetrance.variant.betabinom import beta_binomial_posterior


def mechanism_separation(
    pipeline: PenetrancePipeline,
    high_penetrance_families: Sequence[str] = ("tubulin", "collagen", "fibrillin"),
    incomplete_families: Sequence[str] = ("hboc", "fh", "pgl_pheo"),
) -> Dict[str, float]:
    """Compare predicted propensity for high- vs incomplete-penetrance families."""

    genes = pipeline.labels.genes
    preds = {g: pipeline.predict_gene(g) for g in genes["gene"]}

    def _mean_for(families):
        vals = [
            preds[g].propensity
            for g, fam in zip(genes["gene"], genes["gene_family"])
            if fam in families and preds[g] is not None
        ]
        return float(np.mean(vals)) if vals else float("nan")

    high = _mean_for(set(high_penetrance_families))
    low = _mean_for(set(incomplete_families))
    return {
        "high_penetrance_mean_propensity": high,
        "incomplete_penetrance_mean_propensity": low,
        "separation": high - low,
    }


@dataclass
class SparsePriorResult:
    table: pd.DataFrame
    summary: pd.DataFrame

    def improvement(self) -> pd.Series:
        """Fractional MAE reduction of the mechanism prior over the flat prior."""

        s = self.summary
        return (s["flat_mae"] - s["mechanism_mae"]) / s["flat_mae"]


def sparse_prior_benefit(
    pipeline: PenetrancePipeline,
    subsample_sizes: Sequence[int] = (1, 2, 3, 5, 8),
    n_trials: int = 400,
    min_carriers: int = 30,
    random_state: int = 0,
) -> SparsePriorResult:
    """Mask-and-recover experiment on sparse variants.

    For each well-observed variant we treat its empirical penetrance as truth,
    draw ``k`` carriers without replacement to mimic a sparse variant, and
    estimate penetrance with (a) a flat ``Beta(1,1)`` prior and (b) the
    mechanism-aware gene prior. Lower error for (b) at small ``k`` is the whole
    justification for the gene model.
    """

    rng = np.random.default_rng(random_state)
    variants = pipeline.labels.variants
    rows: List[dict] = []

    for _, v in variants.iterrows():
        n = int(v["affected_carriers"] + v["unaffected_carriers"])
        if n < min_carriers:
            continue
        a_full = int(v["affected_carriers"])
        p_true = a_full / n
        pool = np.array([1] * a_full + [0] * (n - a_full))
        prior = pipeline.gene_prior(v["gene"], flat=False)
        flat = BetaPrior(1.0, 1.0)

        for k in subsample_sizes:
            if k > n:
                continue
            for _ in range(n_trials):
                draw = rng.choice(pool, size=k, replace=False)
                a_k = int(draw.sum())
                u_k = k - a_k
                est_flat = beta_binomial_posterior(a_k, u_k, flat.alpha, flat.beta).mean
                est_mech = beta_binomial_posterior(a_k, u_k, prior.alpha, prior.beta).mean
                rows.append(
                    {
                        "variant_id": v["variant_id"],
                        "gene": v["gene"],
                        "k": k,
                        "p_true": p_true,
                        "err_flat": abs(est_flat - p_true),
                        "err_mech": abs(est_mech - p_true),
                    }
                )

    table = pd.DataFrame(rows)
    summary = (
        table.groupby("k")
        .agg(flat_mae=("err_flat", "mean"), mechanism_mae=("err_mech", "mean"))
        .reset_index()
    )
    return SparsePriorResult(table=table, summary=summary)


def _reliability_curve(
    y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 5
) -> tuple[pd.DataFrame, float]:
    order = np.argsort(y_pred)
    bins = np.array_split(order, n_bins)
    curve = []
    for b in bins:
        if len(b) == 0:
            continue
        curve.append(
            {
                "pred_mean": float(y_pred[b].mean()),
                "true_mean": float(y_true[b].mean()),
                "n": int(len(b)),
            }
        )
    curve_df = pd.DataFrame(curve)
    if curve_df.empty:
        return curve_df, float("nan")
    ece = float(
        np.average((curve_df["pred_mean"] - curve_df["true_mean"]).abs(), weights=curve_df["n"])
    )
    return curve_df, ece


def gene_model_calibration(
    pipeline: PenetrancePipeline, n_bins: int = 5
) -> Dict[str, object]:
    """Calibration of cross-validated gene predictions vs true penetrance."""

    cv = pipeline.cv_result_
    if cv is None:
        raise RuntimeError("pipeline has no CV result; call fit() first")
    y_true = np.asarray(cv.y_true)
    y_pred = np.asarray(cv.y_pred)
    curve_df, ece = _reliability_curve(y_true, y_pred, n_bins=n_bins)
    return {"metrics": cv.metrics, "reliability": curve_df, "expected_calibration_error": ece}


def external_test_calibration(
    pipeline: PenetrancePipeline,
    n_bins: int = 5,
    diagram_path: Optional[str] = None,
) -> Dict[str, object]:
    """Held-out calibration on the reserved external-test split.

    Fits on ``split != external_test`` (already done by :meth:`PenetrancePipeline.fit`)
    and evaluates once on the external-test rows. Optionally writes a reliability
    diagram to ``diagram_path``.
    """

    from penetrance.features.matrix import build_feature_matrix
    from penetrance.gene_model.model import _regression_metrics

    holdout = pipeline.labels.external_test_genes()
    if holdout.empty:
        raise RuntimeError("no external_test rows in the label set")
    # Family-leakage guard: no external-test family may appear in training.
    train = pipeline.labels.train_genes()
    leak = set(holdout["gene_family"]) & set(train["gene_family"])
    if leak:
        raise RuntimeError(f"external-test family leakage into training: {sorted(leak)}")

    X, meta = build_feature_matrix(holdout)
    y_true = holdout["penetrance"].to_numpy(dtype=float)
    y_pred = pipeline.model.predict(X)
    weights = (
        holdout["label_weight"].to_numpy(dtype=float)
        if "label_weight" in holdout.columns
        else np.ones(len(holdout))
    )
    metrics = _regression_metrics(y_true, y_pred, weights)
    curve_df, ece = _reliability_curve(y_true, y_pred, n_bins=n_bins)
    if diagram_path is not None:
        write_reliability_diagram(curve_df, diagram_path, title="External-test reliability")
    return {
        "metrics": metrics,
        "reliability": curve_df,
        "expected_calibration_error": ece,
        "n": int(len(holdout)),
        "genes": list(meta["gene"]),
        "diagram_path": diagram_path,
    }


def write_reliability_diagram(
    reliability: pd.DataFrame, path: str, title: str = "Reliability diagram"
) -> str:
    """Write a reliability diagram (predicted vs observed bin means) to ``path``.

    Prefers matplotlib when installed; otherwise writes a minimal SVG so the
    pipeline stays dependency-light.
    """

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.plot([0, 1], [0, 1], ls="--", color="0.5", lw=1, label="perfect")
        if not reliability.empty:
            ax.plot(
                reliability["pred_mean"],
                reliability["true_mean"],
                marker="o",
                color="C0",
                label="model",
            )
            for _, row in reliability.iterrows():
                ax.annotate(
                    f"n={int(row['n'])}",
                    (row["pred_mean"], row["true_mean"]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=8,
                )
        ax.set_xlabel("Predicted penetrance")
        ax.set_ylabel("Observed penetrance")
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except ImportError:
        # Minimal SVG fallback.
        svg_path = path if path.endswith(".svg") else path.rsplit(".", 1)[0] + ".svg"
        points = ""
        if not reliability.empty:
            pts = " ".join(
                f"{50 + 300 * float(r.pred_mean):.1f},"
                f"{350 - 300 * float(r.true_mean):.1f}"
                for _, r in reliability.iterrows()
            )
            points = f'<polyline fill="none" stroke="#1f77b4" stroke-width="2" points="{pts}"/>'
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400">
  <text x="200" y="24" text-anchor="middle" font-size="14">{title}</text>
  <line x1="50" y1="350" x2="350" y2="50" stroke="#999" stroke-dasharray="4"/>
  <rect x="50" y="50" width="300" height="300" fill="none" stroke="#333"/>
  {points}
  <text x="200" y="380" text-anchor="middle" font-size="12">Predicted penetrance</text>
</svg>
"""
        Path = __import__("pathlib").Path
        Path(svg_path).write_text(svg)
        return svg_path
