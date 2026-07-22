"""ClinGen dosage-sensitivity connector.

Downloads the ClinGen gene-dosage curation table once (cached) and exposes the
expert-curated haploinsufficiency (HI) and triplosensitivity (TS) calls. This is
a direct, expert read-out of the dosage axis the ``dn_gof_score`` proxy tries to
reconstruct: "Sufficient Evidence for Haploinsufficiency" on BRCA1/LDLR/SDHB,
"No Evidence" on TUBA1A. We expose it both as a normalized feature
(``clingen_hi``) and as the raw ClinGen dosage score for supervision.

Endpoint: ``https://search.clinicalgenome.org/kb/gene-dosage/download`` (CSV).
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import Dict, Optional

from penetrance.connectors.http import CachedHTTP

_DOSAGE_CSV = "https://search.clinicalgenome.org/kb/gene-dosage/download"


def _score_from_text(text: str) -> Optional[int]:
    """Map a ClinGen dosage phrase to its standard numeric score."""

    t = (text or "").lower()
    if "sufficient evidence" in t:
        return 3
    if "some evidence" in t:
        return 2
    if "little evidence" in t or "minimal evidence" in t:
        return 1
    if "no evidence" in t:
        return 0
    if "autosomal recessive" in t:
        return 30
    if "unlikely" in t:
        return 40
    return None


# Normalized dosage-sensitivity feature (higher = more dosage sensitive /
# haploinsufficient). Score 0 ("No Evidence") is absence of evidence, not
# evidence of dosage insensitivity, so it maps above the explicit "Unlikely"/AR
# categories but below any positive evidence.
_HI_NORM = {3: 1.0, 2: 0.75, 1: 0.5, 0: 0.25, 30: 0.1, 40: 0.0}


@dataclass
class ClinGenDosage:
    symbol: str
    hgnc_id: Optional[str]
    hi_score: Optional[int]
    ts_score: Optional[int]
    hi_norm: Optional[float]
    ts_norm: Optional[float]


class ClinGenConnector:
    def __init__(self, http: Optional[CachedHTTP] = None):
        self.http = http or CachedHTTP()
        self._table: Optional[Dict[str, ClinGenDosage]] = None

    def _load(self) -> Dict[str, ClinGenDosage]:
        if self._table is not None:
            return self._table
        text = self.http.get_text(_DOSAGE_CSV)
        table: Dict[str, ClinGenDosage] = {}
        reader = csv.reader(io.StringIO(text))
        for row in reader:
            if len(row) < 4:
                continue
            symbol = row[0].strip()
            # Skip the banner / separator / header rows.
            if not symbol or symbol.upper() in {"GENE SYMBOL"} or symbol.startswith("+") or " " in symbol.strip()[:1]:
                continue
            if symbol.startswith("CLINGEN") or symbol.startswith("FILE") or symbol.startswith("WEBPAGE"):
                continue
            hi = _score_from_text(row[2])
            ts = _score_from_text(row[3])
            table[symbol] = ClinGenDosage(
                symbol=symbol,
                hgnc_id=row[1].strip() or None,
                hi_score=hi,
                ts_score=ts,
                hi_norm=_HI_NORM.get(hi) if hi is not None else None,
                ts_norm=_HI_NORM.get(ts) if ts is not None else None,
            )
        self._table = table
        return table

    def lookup(self, symbol: str) -> Optional[ClinGenDosage]:
        return self._load().get(symbol)
