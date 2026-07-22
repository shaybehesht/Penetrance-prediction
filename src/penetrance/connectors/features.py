"""Materialise the gene feature table from live databases.

Combines the gnomAD, ClinGen and (optionally) Open Targets connectors into the
raw feature columns the gene model expects, so the constraint / mechanism / AF
columns are pulled from accessions rather than hand-entered. Meant to be run
once as a batch (``penetrance build-features``) into a versioned artifact; model
training then reads that artifact, never the live API.

Feature provenance (see :data:`FEATURE_PROVENANCE`):

* ``loeuf, pli, mis_oe, oe_syn, mis_z, lof_z``           -> gnomAD constraint
* ``mis_lof_path_ratio, n_path, path_af_mean/max``       -> gnomAD ClinVar variants
* ``phaplo, ptriplo, clingen_hi``                        -> ClinGen dosage curation
* ``shet``                                               -> derived from gnomAD LOEUF (approximation)
* ``hpo_breadth, paralog_count``                         -> carried from curated fallback (placeholders)
"""

from __future__ import annotations

import datetime as _dt
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from penetrance.connectors.clingen import ClinGenConnector
from penetrance.connectors.gnomad import GnomadConnector
from penetrance.connectors.http import CachedHTTP

# Raw feature columns produced by the materialisation (superset of the curated
# ``GENE_FEATURE_COLUMNS`` with the new live-only signals appended).
MATERIALISED_COLUMNS: List[str] = [
    "loeuf",
    "pli",
    "shet",
    "phaplo",
    "ptriplo",
    "mis_oe",
    "oe_syn",
    "mis_z",
    "lof_z",
    "clingen_hi",
    "mis_lof_path_ratio",
    "path_af_mean",
    "path_af_max",
    "n_path",
    "hpo_breadth",
    "paralog_count",
]

FEATURE_PROVENANCE: Dict[str, str] = {
    "loeuf": "gnomAD gnomad_constraint.oe_lof_upper",
    "pli": "gnomAD gnomad_constraint.pli",
    "mis_oe": "gnomAD gnomad_constraint.oe_mis",
    "oe_syn": "gnomAD gnomad_constraint.oe_syn",
    "mis_z": "gnomAD gnomad_constraint.mis_z",
    "lof_z": "gnomAD gnomad_constraint.lof_z",
    "mis_lof_path_ratio": "gnomAD clinvar_variants (missense / (missense+LoF) over P/LP set)",
    "n_path": "gnomAD clinvar_variants (count of P/LP)",
    "path_af_mean": "gnomAD clinvar_variants (mean gnomAD AF over P/LP set)",
    "path_af_max": "gnomAD clinvar_variants (max gnomAD AF over P/LP set)",
    "phaplo": "ClinGen dosage HI call (normalized)",
    "ptriplo": "ClinGen dosage TS call (normalized)",
    "clingen_hi": "ClinGen dosage HI call (normalized)",
    "shet": "derived from gnomAD LOEUF (approximation; not GeneBayes shet)",
    "hpo_breadth": "carried from curated fallback (placeholder)",
    "paralog_count": "carried from curated fallback (placeholder)",
}


def shet_from_loeuf(loeuf: Optional[float]) -> Optional[float]:
    """Monotone LOEUF -> shet approximation (documented stand-in, not GeneBayes).

    Highly LoF-constrained genes (LOEUF -> 0) map to high shet; tolerant genes
    (LOEUF >= 1) map to a small floor. Bounded to a plausible [0.01, 0.35].
    """

    if loeuf is None or (isinstance(loeuf, float) and np.isnan(loeuf)):
        return None
    x = max(0.0, 1.0 - float(loeuf))
    return float(np.clip(0.02 + 0.30 * x ** 2, 0.01, 0.35))


def _coalesce(*values):
    for v in values:
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return v
    return None


def build_live_feature_row(
    symbol: str,
    gnomad: GnomadConnector,
    clingen: ClinGenConnector,
    fallback: Optional[pd.Series] = None,
) -> Dict[str, object]:
    """Assemble the raw feature columns for one gene from the live connectors.

    ``fallback`` is a row from the curated table used only for placeholder
    columns and to backfill fields a source could not provide.
    """

    gf = gnomad.gene_features(symbol)
    cg = clingen.lookup(symbol)

    def fb(col, default=None):
        if fallback is not None and col in fallback and not pd.isna(fallback[col]):
            return fallback[col]
        return default

    loeuf = _coalesce(gf.loeuf if gf else None, fb("loeuf"))
    row: Dict[str, object] = {
        "gene": symbol,
        "loeuf": loeuf,
        "pli": _coalesce(gf.pli if gf else None, fb("pli")),
        "mis_oe": _coalesce(gf.mis_oe if gf else None, fb("mis_oe")),
        "oe_syn": _coalesce(gf.oe_syn if gf else None, fb("oe_syn")),
        "mis_z": _coalesce(gf.mis_z if gf else None, fb("mis_z"), 0.0),
        "lof_z": _coalesce(gf.lof_z if gf else None, fb("lof_z"), 0.0),
        "mis_lof_path_ratio": _coalesce(
            gf.mis_lof_path_ratio if gf else None, fb("mis_lof_path_ratio")
        ),
        "n_path": _coalesce(gf.n_path if gf and gf.n_path else None, fb("n_path"), 0),
        "path_af_mean": _coalesce(gf.path_af_mean if gf else None, fb("path_af_mean")),
        "path_af_max": _coalesce(gf.path_af_max if gf else None, fb("path_af_max")),
        "phaplo": _coalesce(cg.hi_norm if cg else None, fb("phaplo")),
        "ptriplo": _coalesce(cg.ts_norm if cg else None, fb("ptriplo")),
        "clingen_hi": _coalesce(cg.hi_norm if cg else None, fb("phaplo"), 0.25),
        "shet": _coalesce(shet_from_loeuf(loeuf), fb("shet")),
        "hpo_breadth": fb("hpo_breadth", 4),
        "paralog_count": fb("paralog_count", 1),
        "max_gold_stars": (gf.max_gold_stars if gf else 0),
        "feature_source": "live" if gf is not None else "fallback",
    }
    return row


def materialize_features(
    symbols: Sequence[str],
    curated_fallback: Optional[pd.DataFrame] = None,
    http: Optional[CachedHTTP] = None,
    include_open_targets: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Pull features for ``symbols`` and return ``(table, manifest)``."""

    http = http or CachedHTTP()
    gnomad = GnomadConnector(http=http)
    clingen = ClinGenConnector(http=http)

    fb_index = None
    if curated_fallback is not None:
        fb_index = curated_fallback.set_index("gene")

    rows: List[Dict[str, object]] = []
    n_live = 0
    for sym in symbols:
        fallback = fb_index.loc[sym] if (fb_index is not None and sym in fb_index.index) else None
        if isinstance(fallback, pd.DataFrame):
            fallback = fallback.iloc[0]
        row = build_live_feature_row(sym, gnomad, clingen, fallback=fallback)
        if row.get("feature_source") == "live":
            n_live += 1
        rows.append(row)

    table = pd.DataFrame(rows)
    manifest = {
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "n_genes": len(symbols),
        "n_live": n_live,
        "gnomad_dataset": gnomad.dataset,
        "sources": {
            "gnomad": "https://gnomad.broadinstitute.org/api",
            "clingen_dosage": "https://search.clinicalgenome.org/kb/gene-dosage/download",
        },
        "provenance": FEATURE_PROVENANCE,
    }
    return table, manifest
