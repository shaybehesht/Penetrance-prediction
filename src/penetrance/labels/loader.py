"""Loaders for the curated / live penetrance label tables.

Label variance is derived from reported confidence intervals when available:

    variance = ((ci_high - ci_low) / (2 * 1.96))**2

This replaces the coarse ``SOURCE_TYPE_VARIANCE`` map as the primary source of
sample weights. The map is retained only as a fallback when a row has no CI
(flagged via ``variance_source``).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd

# Ascertainment / source-type -> label variance. Used only when a row has no
# reported CI. Population/biobank estimates are the least ascertainment-biased;
# single-report clinical series are the noisiest. Units: probability^2.
SOURCE_TYPE_VARIANCE = {
    "population": 0.01,
    "clinical": 0.03,
    "family": 0.05,
    "single_study": 0.08,
}
_DEFAULT_VARIANCE = 0.05

GENE_FEATURE_COLUMNS = [
    "loeuf",
    "pli",
    "shet",
    "phaplo",
    "ptriplo",
    "mis_oe",
    "mis_lof_path_ratio",
    "path_af_mean",
    "path_af_max",
    "n_path",
    "hpo_breadth",
    "paralog_count",
]

# Optional live-only / extended columns (present after ``build-features``).
EXTENDED_FEATURE_COLUMNS = [
    "oe_syn",
    "mis_z",
    "lof_z",
    "clingen_hi",
]

SourceKind = Literal["curated", "live"]


@dataclass
class LabelSet:
    """Container bundling the gene-level and variant-level label tables."""

    genes: pd.DataFrame
    variants: pd.DataFrame

    def gene_row(self, gene: str) -> Optional[pd.Series]:
        hit = self.genes[self.genes["gene"] == gene]
        if hit.empty:
            return None
        # Prefer a population/biobank row when both clinical and population
        # estimates exist — matches the genotype-first prior the variant layer
        # is designed for.
        if "ascertainment" in hit.columns:
            pop = hit[hit["ascertainment"].astype(str).str.lower() == "population"]
            if not pop.empty:
                return pop.iloc[0]
        return hit.iloc[0]

    def train_genes(self) -> pd.DataFrame:
        """Rows used for fitting (excludes a reserved external-test split)."""

        if "split" not in self.genes.columns:
            return self.genes
        return self.genes[self.genes["split"] != "external_test"].reset_index(drop=True)

    def external_test_genes(self) -> pd.DataFrame:
        """Rows reserved for a one-shot external evaluation."""

        if "split" not in self.genes.columns:
            return self.genes.iloc[0:0].copy()
        return self.genes[self.genes["split"] == "external_test"].reset_index(drop=True)


def _data_path(name: str):
    return resources.files("penetrance.data").joinpath(name)


def _features_dir() -> Path:
    return Path(str(resources.files("penetrance.data"))) / "features"


def label_weight(source_type: str) -> float:
    """Regression sample weight for a label given its source/ascertainment type.

    Noisier labels (higher variance) contribute less. Used as a fallback when a
    row has no reported CI.
    """

    variance = SOURCE_TYPE_VARIANCE.get(source_type, _DEFAULT_VARIANCE)
    return 1.0 / variance


def variance_from_ci(ci_low: float, ci_high: float) -> float:
    """Convert a 95% CI into a variance via a normal approximation."""

    width = float(ci_high) - float(ci_low)
    if not np.isfinite(width) or width <= 0:
        raise ValueError(f"CI width must be positive, got [{ci_low}, {ci_high}]")
    se = width / (2.0 * 1.96)
    return float(se ** 2)


def _attach_variance(df: pd.DataFrame) -> pd.DataFrame:
    """Attach ``penetrance_variance``, ``label_weight``, ``variance_source``."""

    df = df.copy()
    has_ci = (
        "penetrance_ci_low" in df.columns
        and "penetrance_ci_high" in df.columns
        and df["penetrance_ci_low"].notna()
        & df["penetrance_ci_high"].notna()
        & (df["penetrance_ci_high"] > df["penetrance_ci_low"])
    )
    variances = []
    sources = []
    for i, row in df.iterrows():
        use_ci = bool(has_ci.loc[i]) if isinstance(has_ci, pd.Series) else False
        if use_ci:
            try:
                v = variance_from_ci(row["penetrance_ci_low"], row["penetrance_ci_high"])
                variances.append(v)
                sources.append("ci")
                continue
            except (ValueError, TypeError):
                pass
        st = row.get("penetrance_source_type", None)
        variances.append(SOURCE_TYPE_VARIANCE.get(st, _DEFAULT_VARIANCE))
        sources.append("source_type")
    df["penetrance_variance"] = variances
    df["variance_source"] = sources
    df["label_weight"] = 1.0 / np.asarray(variances, dtype=float)
    return df


def load_gene_labels(source: SourceKind = "curated") -> pd.DataFrame:
    """Load the gene-level penetrance labels + mechanism/constraint features.

    Parameters
    ----------
    source:
        ``"curated"`` (default) loads the packaged CSV so the pipeline runs
        offline. ``"live"`` overlays the materialised feature table produced by
        ``penetrance build-features`` (constraint / mechanism / AF columns
        regenerated from accessions).
    """

    with resources.as_file(_data_path("genes.csv")) as path:
        df = pd.read_csv(path)
    if source == "live":
        live_path = _features_dir() / "genes_v1.csv"
        if not live_path.exists():
            raise FileNotFoundError(
                f"live feature table not found at {live_path}; "
                "run `penetrance build-features` first"
            )
        live = pd.read_csv(live_path).set_index("gene")
        feature_cols = [
            c
            for c in GENE_FEATURE_COLUMNS + EXTENDED_FEATURE_COLUMNS
            if c in live.columns
        ]
        for col in feature_cols:
            live_vals = live.reindex(df["gene"])[col]
            if col in df.columns:
                df[col] = live_vals.combine_first(df[col]).values
            else:
                df[col] = live_vals.values
        if "feature_source" in live.columns:
            df["feature_source"] = live.reindex(df["gene"])["feature_source"].values
    return _attach_variance(df)


def load_variant_labels() -> pd.DataFrame:
    """Load variant-level carrier counts and observed penetrance."""

    with resources.as_file(_data_path("variants.csv")) as path:
        df = pd.read_csv(path)
    total = df["affected_carriers"] + df["unaffected_carriers"]
    df["n_carriers"] = total
    df["penetrance_obs"] = df["affected_carriers"] / total.where(total > 0, other=pd.NA)
    return df


def load_labels(source: SourceKind = "curated") -> LabelSet:
    """Load both label tables into a :class:`LabelSet`."""

    return LabelSet(genes=load_gene_labels(source=source), variants=load_variant_labels())
