"""Tests for live-database connectors (offline via recorded fixtures)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from penetrance.connectors.clingen import ClinGenConnector, _score_from_text
from penetrance.connectors.features import shet_from_loeuf
from penetrance.connectors.gnomad import GnomadConnector, _variant_af
from penetrance.connectors.http import CachedHTTP


FIXTURES = Path(__file__).parent / "fixtures"


def test_clingen_score_mapping():
    assert _score_from_text("Sufficient Evidence for Haploinsufficiency") == 3
    assert _score_from_text("No Evidence for Haploinsufficiency") == 0
    assert _score_from_text("Gene Associated with Autosomal Recessive Phenotype") == 30


def test_shet_from_loeuf_monotone():
    assert shet_from_loeuf(0.1) > shet_from_loeuf(0.9)
    assert 0.01 <= shet_from_loeuf(0.5) <= 0.35


def test_variant_af_prefers_max():
    cv = {"gnomad": {"exome": {"ac": 10, "an": 1000}, "genome": {"ac": 5, "an": 100}}}
    assert _variant_af(cv) == pytest.approx(0.05)


def test_cached_http_roundtrip(tmp_path):
    http = CachedHTTP(cache_dir=tmp_path, use_cache=True)
    # Seed the cache directly.
    key = "GET https://example.test/x"
    http._write_cache(key, {"ok": True})
    assert http._read_cache(key) == {"ok": True}


def test_gnomad_fixture_parity():
    """Recorded gnomAD responses match the review's probe-gene crosswalk."""

    fixture = FIXTURES / "gnomad_probe_genes.json"
    if not fixture.exists():
        pytest.skip("fixture not recorded")
    data = json.loads(fixture.read_text())
    # TUBA1A: high mis-Z, low mis_oe, high pLI, ClinGen HI=0
    t = data["TUBA1A"]
    assert t["pli"] > 0.9
    assert t["loeuf"] < 0.5
    assert t["mis_z"] > 8
    assert t["mis_oe"] < 0.1
    # BRCA1: low pLI, high LOEUF, low mis-Z relative to tubulin
    b = data["BRCA1"]
    assert b["pli"] < 0.1
    assert b["loeuf"] > 0.7
    assert b["mis_z"] < t["mis_z"]


def test_live_feature_table_exists_and_covers_probes():
    from importlib import resources

    path = Path(str(resources.files("penetrance.data"))) / "features" / "genes_v1.csv"
    if not path.exists():
        pytest.skip("live feature table not materialised")
    import pandas as pd

    live = pd.read_csv(path).set_index("gene")
    for gene in ("TUBA1A", "BRCA1", "LDLR", "HFE", "SDHB"):
        assert gene in live.index
    # Crosswalk signature: TUBA1A extraordinarily missense-intolerant.
    assert live.loc["TUBA1A", "mis_z"] > 8
    assert live.loc["BRCA1", "pli"] < 0.1
    assert live.loc["TUBA1A", "clingen_hi"] < live.loc["BRCA1", "clingen_hi"]
