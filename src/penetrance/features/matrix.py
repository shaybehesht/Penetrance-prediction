"""Assemble the mechanism-aware feature matrix used by the gene model."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from penetrance.features.mechanism import infer_dn_gof_score

# The ordered feature set fed to the gene model. Grouped by the three pillars of
# the thesis: mechanism, constraint, and the pathogenic allele-frequency
# spectrum, plus modifier/expressivity proxies. Live pulls add missense-Z and
# the ClinGen dosage call (the signal that alone nearly separates DN/GoF from
# haploinsufficiency poles).
FEATURE_COLUMNS: List[str] = [
    # mechanism
    "dn_gof_score",
    "mis_lof_path_ratio",
    # constraint
    "loeuf",
    "pli",
    "shet",
    "phaplo",
    "ptriplo",
    "mis_oe",
    "mis_z",
    "lof_z",
    "oe_syn",
    "clingen_hi",
    "haplo_triplo_asymmetry",
    # pathogenic allele-frequency spectrum
    "log_path_af_mean",
    "log_path_af_max",
    "af_spectrum_tail",
    "log_n_path",
    # ascertainment (clinical vs population gap is informative)
    "is_population",
    # modifiers / expressivity
    "hpo_breadth",
    "log_paralog_count",
]

_LOG_FLOOR = 1e-9

# Optional columns that may be absent from curated-only tables; filled with
# sensible defaults so the model matrix stays rectangular.
_OPTIONAL_DEFAULTS = {
    "mis_z": 0.0,
    "lof_z": 0.0,
    "oe_syn": 1.0,
    "clingen_hi": np.nan,  # filled from phaplo below
}


def _ensure_optional_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, default in _OPTIONAL_DEFAULTS.items():
        if col not in out.columns:
            out[col] = default
    if out["clingen_hi"].isna().any() and "phaplo" in out.columns:
        out["clingen_hi"] = out["clingen_hi"].fillna(out["phaplo"])
    out["clingen_hi"] = out["clingen_hi"].fillna(0.25)
    return out


def build_gene_features(genes: pd.DataFrame) -> pd.DataFrame:
    """Derive the engineered feature columns from the raw gene table.

    The input must contain the raw columns present in ``data/genes.csv`` (see
    :data:`penetrance.labels.loader.GENE_FEATURE_COLUMNS`). Returns a new frame
    indexed like the input with ``gene``, ``gene_family`` and all
    :data:`FEATURE_COLUMNS`.
    """

    df = _ensure_optional_columns(genes)
    # Fill residual missing values so the model matrix is rectangular. Live
    # pulls occasionally lack ClinVar AF or ClinGen dosage for ultra-rare genes.
    for col, fill in (
        ("phaplo", 0.25),
        ("ptriplo", 0.25),
        ("mis_lof_path_ratio", 0.5),
        ("path_af_mean", _LOG_FLOOR),
        ("path_af_max", _LOG_FLOOR),
        ("n_path", 1),
        ("hpo_breadth", 4),
        ("paralog_count", 1),
        ("shet", 0.05),
        ("loeuf", 1.0),
        ("pli", 0.0),
        ("mis_oe", 1.0),
    ):
        if col in df.columns:
            df[col] = df[col].fillna(fill)
    df["dn_gof_score"] = infer_dn_gof_score(df)
    df["haplo_triplo_asymmetry"] = df["phaplo"] - df["ptriplo"]
    if "ascertainment" in df.columns:
        df["is_population"] = (df["ascertainment"].astype(str).str.lower() == "population").astype(float)
    elif "penetrance_source_type" in df.columns:
        df["is_population"] = (
            df["penetrance_source_type"].astype(str).str.lower() == "population"
        ).astype(float)
    else:
        df["is_population"] = 0.0
    df["log_path_af_mean"] = np.log10(df["path_af_mean"].clip(lower=_LOG_FLOOR))
    df["log_path_af_max"] = np.log10(df["path_af_max"].clip(lower=_LOG_FLOOR))
    # "fat tail" signature: how much higher the most-common pathogenic allele is
    # than the average one. A large gap = a too-common pathogenic allele exists.
    df["af_spectrum_tail"] = df["log_path_af_max"] - df["log_path_af_mean"]
    df["log_n_path"] = np.log10(df["n_path"].clip(lower=1))
    df["log_paralog_count"] = np.log10(df["paralog_count"].clip(lower=1) + 1)

    keep = ["gene", "gene_family"] + FEATURE_COLUMNS
    out = df[keep].reset_index(drop=True)
    # Final NaN guard (e.g. dn_gof_score if inputs were still missing).
    out[FEATURE_COLUMNS] = out[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return out


def build_feature_matrix(genes: pd.DataFrame):
    """Return ``(X, meta)`` where ``X`` is the model matrix and ``meta`` has ids.

    ``meta`` carries ``gene`` and ``gene_family`` (the latter is the grouping key
    for family-aware CV).
    """

    feats = build_gene_features(genes)
    X = feats[FEATURE_COLUMNS].astype(float)
    meta = feats[["gene", "gene_family"]].copy()
    return X, meta
