"""Open Targets connector (orthogonal constraint + genetic-association signal).

Provides an orthogonal read of genetic constraint and a gene/disease
genetic-association score. The genetic-association datatype score is used later
as a gene-level proxy for how much common-variant (polygenic) signal sits on a
gene for its disease.

Endpoint: ``https://api.platform.opentargets.org/api/v4/graphql``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from penetrance.connectors.http import CachedHTTP

_OT_API = "https://api.platform.opentargets.org/api/v4/graphql"

_SEARCH_QUERY = """
query Search($q: String!) {
  search(queryString: $q, entityNames: ["target"]) {
    hits { id entity name }
  }
}
"""

_TARGET_QUERY = """
query Target($ id: String!) {
  target(ensemblId: $id) {
    approvedSymbol
    geneticConstraint { constraintType score }
    associatedDiseases(page: {index: 0, size: 5}) {
      rows { score datatypeScores { id score } disease { name } }
    }
  }
}
"""


@dataclass
class OpenTargetsGene:
    symbol: str
    ensembl_id: Optional[str]
    constraint: Dict[str, float] = field(default_factory=dict)
    top_genetic_association: Optional[float] = None
    top_overall_association: Optional[float] = None


class OpenTargetsConnector:
    def __init__(self, http: Optional[CachedHTTP] = None):
        self.http = http or CachedHTTP()

    def resolve_ensembl_id(self, symbol: str) -> Optional[str]:
        resp = self.http.post_json(_OT_API, {"query": _SEARCH_QUERY, "variables": {"q": symbol}})
        hits = (((resp.get("data") or {}).get("search") or {}).get("hits")) or []
        for h in hits:
            if h.get("name", "").upper() == symbol.upper() or h.get("entity") == "target":
                return h.get("id")
        return None

    def gene(self, symbol: str, ensembl_id: Optional[str] = None) -> Optional[OpenTargetsGene]:
        ensembl_id = ensembl_id or self.resolve_ensembl_id(symbol)
        if not ensembl_id:
            return None
        resp = self.http.post_json(_OT_API, {"query": _TARGET_QUERY, "variables": {"id": ensembl_id}})
        target = (resp.get("data") or {}).get("target")
        if not target:
            return None
        constraint = {c["constraintType"]: c["score"] for c in (target.get("geneticConstraint") or [])}
        rows = ((target.get("associatedDiseases") or {}).get("rows")) or []
        top_ga = None
        top_overall = rows[0]["score"] if rows else None
        for r in rows:
            for d in r.get("datatypeScores", []):
                if d.get("id") == "genetic_association":
                    top_ga = d["score"] if top_ga is None else max(top_ga, d["score"])
        return OpenTargetsGene(
            symbol=target.get("approvedSymbol", symbol),
            ensembl_id=ensembl_id,
            constraint=constraint,
            top_genetic_association=top_ga,
            top_overall_association=top_overall,
        )
