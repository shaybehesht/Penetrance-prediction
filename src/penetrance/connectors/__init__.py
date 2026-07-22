"""Live-database connectors (Component 5b).

Batched, cached fetchers that materialise the gene feature table from public
APIs (gnomAD, ClinVar via gnomAD, ClinGen dosage, Open Targets) so the
constraint / mechanism / allele-frequency columns are reproducible from
accessions rather than hand-curated. Drive these via ``penetrance
build-features`` (a one-time batch pull into a versioned artifact), not per-row
inside training.
"""

from __future__ import annotations

from penetrance.connectors.clingen import ClinGenConnector, ClinGenDosage
from penetrance.connectors.features import (
    FEATURE_PROVENANCE,
    MATERIALISED_COLUMNS,
    materialize_features,
)
from penetrance.connectors.gnomad import GnomadConnector, GnomadGeneFeatures
from penetrance.connectors.http import CachedHTTP
from penetrance.connectors.opentargets import OpenTargetsConnector

__all__ = [
    "CachedHTTP",
    "GnomadConnector",
    "GnomadGeneFeatures",
    "ClinGenConnector",
    "ClinGenDosage",
    "OpenTargetsConnector",
    "materialize_features",
    "MATERIALISED_COLUMNS",
    "FEATURE_PROVENANCE",
]
