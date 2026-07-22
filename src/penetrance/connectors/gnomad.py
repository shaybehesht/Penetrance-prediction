"""gnomAD connector: gene constraint + ClinVar-derived mechanism/AF features.

A single GraphQL call per gene returns:

* ``gnomad_constraint`` -> ``pli``, ``oe_lof_upper`` (LOEUF), ``oe_mis`` (missense
  o/e), ``oe_syn``, ``mis_z``, ``lof_z``, ``syn_z`` -- the constraint columns,
  including the missense-Z signal the curated table did not carry.
* ``clinvar_variants`` -> from ``major_consequence`` + ``clinical_significance``
  we derive the pathogenic missense:LoF ratio, the pathogenic-variant count, and
  (from the gnomAD allele counts) the measured pathogenic allele-frequency
  spectrum. This turns the hand-curated ``path_af_*`` and ``mis_lof_path_ratio``
  columns into measured quantities.

Endpoint: ``https://gnomad.broadinstitute.org/api`` (public, shared, rate-limited
-- drive via a batched pull, not per training call).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from penetrance.connectors.http import CachedHTTP

_GNOMAD_API = "https://gnomad.broadinstitute.org/api"

_PATH_SIGNIFICANCE = {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"}
_LOF_CONSEQUENCES = {
    "frameshift_variant",
    "stop_gained",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "start_lost",
    "stop_lost",
}
_MISSENSE_CONSEQUENCES = {"missense_variant", "inframe_deletion", "inframe_insertion"}

_GENE_QUERY = """
query Gene($symbol: String!) {
  gene(gene_symbol: $symbol, reference_genome: GRCh38) {
    gene_id
    symbol
    gnomad_constraint {
      pli
      oe_lof
      oe_lof_upper
      oe_mis
      oe_syn
      mis_z
      lof_z
      syn_z
    }
    clinvar_variants {
      clinical_significance
      gold_stars
      major_consequence
      gnomad { exome { ac an } genome { ac an } }
    }
  }
}
"""


@dataclass
class GnomadGeneFeatures:
    symbol: str
    gene_id: Optional[str]
    # constraint
    pli: Optional[float]
    loeuf: Optional[float]
    mis_oe: Optional[float]
    oe_syn: Optional[float]
    mis_z: Optional[float]
    lof_z: Optional[float]
    # clinvar-derived
    mis_lof_path_ratio: Optional[float]
    n_path: int
    path_af_mean: Optional[float]
    path_af_max: Optional[float]
    max_gold_stars: int = 0
    raw: Dict = field(default_factory=dict)


def _variant_af(cv: Dict) -> Optional[float]:
    """Best (max) allele frequency across exome/genome for a ClinVar variant."""

    best = None
    g = cv.get("gnomad") or {}
    for src in ("exome", "genome"):
        d = g.get(src)
        if not d:
            continue
        ac, an = d.get("ac"), d.get("an")
        if ac and an:
            af = ac / an
            best = af if best is None else max(best, af)
    return best


class GnomadConnector:
    def __init__(self, http: Optional[CachedHTTP] = None, dataset: str = "gnomad_r4"):
        self.http = http or CachedHTTP()
        self.dataset = dataset

    def _gene(self, symbol: str) -> Optional[Dict]:
        payload = {
            "query": _GENE_QUERY,
            "variables": {"symbol": symbol},
        }
        resp = self.http.post_json(_GNOMAD_API, payload)
        return (resp.get("data") or {}).get("gene")

    def gene_features(self, symbol: str) -> Optional[GnomadGeneFeatures]:
        gene = self._gene(symbol)
        if gene is None:
            return None
        constraint = gene.get("gnomad_constraint") or {}
        cvs = gene.get("clinvar_variants") or []

        n_mis = n_lof = 0
        afs: List[float] = []
        n_path = 0
        max_stars = 0
        for cv in cvs:
            sig = (cv.get("clinical_significance") or "").lower()
            if sig not in _PATH_SIGNIFICANCE:
                continue
            n_path += 1
            max_stars = max(max_stars, int(cv.get("gold_stars") or 0))
            cons = cv.get("major_consequence") or ""
            if cons in _MISSENSE_CONSEQUENCES:
                n_mis += 1
            elif cons in _LOF_CONSEQUENCES:
                n_lof += 1
            af = _variant_af(cv)
            if af and af > 0:
                afs.append(af)

        ratio = (n_mis / (n_mis + n_lof)) if (n_mis + n_lof) > 0 else None
        path_af_mean = (sum(afs) / len(afs)) if afs else None
        path_af_max = max(afs) if afs else None

        return GnomadGeneFeatures(
            symbol=gene.get("symbol", symbol),
            gene_id=gene.get("gene_id"),
            pli=constraint.get("pli"),
            loeuf=constraint.get("oe_lof_upper"),
            mis_oe=constraint.get("oe_mis"),
            oe_syn=constraint.get("oe_syn"),
            mis_z=constraint.get("mis_z"),
            lof_z=constraint.get("lof_z"),
            mis_lof_path_ratio=ratio,
            n_path=n_path,
            path_af_mean=path_af_mean,
            path_af_max=path_af_max,
            max_gold_stars=max_stars,
        )
