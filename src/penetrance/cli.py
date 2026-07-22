"""Command-line interface for the penetrance tool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from penetrance.pipeline import PenetrancePipeline
from penetrance.validation import (
    external_test_calibration,
    gene_model_calibration,
    mechanism_separation,
    sparse_prior_benefit,
)


def _build_pipeline(model: str = "gbm", source: str = "curated") -> PenetrancePipeline:
    pipe = PenetrancePipeline(source=source, gene_head=model)
    pipe.fit()
    return pipe


def _cmd_train(args) -> int:
    pipe = _build_pipeline(model=args.model, source=args.source)
    cv = pipe.cv_result_
    print(f"Gene model backend: {getattr(pipe.model, 'backend_', args.model)}")
    train = pipe.labels.train_genes()
    print(
        f"Trained on {len(train)} rows / {train['gene'].nunique()} genes across "
        f"{train['gene_family'].nunique()} families "
        f"(held out {len(pipe.labels.external_test_genes())} external-test rows)."
    )
    print("\nFamily-aware CV metrics (out-of-fold):")
    for k, v in cv.metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    print("\nTop feature importances:")
    print(pipe.model.feature_importance().head(8).to_string())
    return 0


def _cmd_gene(args) -> int:
    pipe = _build_pipeline(model=args.model, source=args.source)
    for gene in args.gene:
        pred = pipe.predict_gene(gene)
        if pred is None:
            print(f"{gene}: not found in label set")
            continue
        prior = pred.prior
        print(
            f"{gene}: propensity={pred.propensity:.3f} (+/-{pred.std:.3f})  "
            f"Beta prior=({prior.alpha:.2f}, {prior.beta:.2f}), "
            f"prior mean={prior.mean:.3f}, strength={prior.strength:.1f}"
        )
        if args.model == "liability" and hasattr(pipe.model, "predict_components"):
            row = pipe.labels.gene_row(gene)
            from penetrance.features.matrix import build_feature_matrix

            X, _ = build_feature_matrix(pd.DataFrame([row]))
            comps = pipe.model.predict_components(X, genes=pd.DataFrame([row]))[0]
            print(
                f"  liability: mu={comps.mu:.3f} T={comps.threshold:.3f} "
                f"var_poly={comps.var_poly:.3f} var_e={comps.var_e:.3f} "
                f"spread(d10-d1)={comps.spread():.3f}"
            )
            dec = comps.penetrance_by_polygenic_decile()
            print(
                "  penetrance by polygenic decile: "
                + ", ".join(f"{k}={v:.2f}" for k, v in dec.items())
            )
    return 0


def _cmd_variant(args) -> int:
    pipe = _build_pipeline(model=args.model, source=args.source)
    for vid in args.variant_id:
        counts = pipe.carrier_counts(vid)
        mech = pipe.estimate_variant(vid, use_gene_prior=True)
        flat = pipe.estimate_variant(vid, use_gene_prior=False)
        if mech is None:
            print(f"{vid}: not found")
            continue
        print(f"\n=== {vid} ===")
        if counts is not None:
            print(
                f"  carriers: affected={counts.affected:g}, unaffected={counts.unaffected:g}, "
                f"source={counts.source}"
            )
        print(
            f"  mechanism prior: p={mech.point_estimate:.3f} "
            f"[{mech.ci_low:.3f}, {mech.ci_high:.3f}] tier={mech.confidence_tier}"
        )
        print(
            f"  flat prior     : p={flat.point_estimate:.3f} "
            f"[{flat.ci_low:.3f}, {flat.ci_high:.3f}] tier={flat.confidence_tier}"
        )
        if mech.af_upper_bound is not None:
            print(f"  Whiffin/Ware max-credible-AF penetrance bound: {mech.af_upper_bound:.3f}")
        if args.provenance and counts is not None:
            for p in counts.provenance:
                print(f"    - {p}")
    return 0


def _cmd_validate(args) -> int:
    pipe = _build_pipeline(model=args.model, source=args.source)
    pd.set_option("display.width", 120)

    print("== Gene-model CV calibration (train split) ==")
    calib = gene_model_calibration(pipe)
    for k, v in calib["metrics"].items():
        print(f"  {k:10s}: {v:.4f}")
    print(f"  expected calibration error: {calib['expected_calibration_error']:.4f}")
    print(calib["reliability"].to_string(index=False))

    if args.external:
        print("\n== External-test calibration (held-out biobank study) ==")
        diagram = args.diagram or "external_reliability.png"
        ext = external_test_calibration(pipe, diagram_path=diagram)
        for k, v in ext["metrics"].items():
            print(f"  {k:10s}: {v:.4f}")
        print(f"  expected calibration error: {ext['expected_calibration_error']:.4f}")
        print(f"  n={ext['n']} genes: {', '.join(ext['genes'])}")
        print(ext["reliability"].to_string(index=False))
        print(f"  reliability diagram: {ext['diagram_path']}")

    print("\n== Mechanism separation (tubulin/collagen/fibrillin vs hboc/fh/pgl) ==")
    sep = mechanism_separation(pipe)
    for k, v in sep.items():
        print(f"  {k}: {v:.3f}")

    print("\n== Sparse-variant prior benefit (flat vs mechanism) ==")
    res = sparse_prior_benefit(pipe, n_trials=args.trials)
    summary = res.summary.copy()
    summary["mae_reduction"] = res.improvement().values
    print(summary.to_string(index=False))
    return 0


def _cmd_benchmark(args) -> int:
    from penetrance.benchmark import run_benchmark
    from penetrance.labels.loader import load_labels

    labels = load_labels(source=args.source)
    genes = labels.train_genes()
    print(
        f"Benchmarking on {len(genes)} train rows / {genes['gene'].nunique()} genes "
        f"(family-held-out CV, n_boot={args.boot})."
    )
    result = run_benchmark(genes, n_boot=args.boot, random_state=0)
    print(result.as_markdown())
    print("\nRaw table:")
    cols = ["model", "spearman", "pearson", "mae", "ece"]
    print(result.table[cols].to_string(index=False))
    return 0


def _cmd_build_features(args) -> int:
    from penetrance.connectors.features import FEATURE_PROVENANCE, materialize_features
    from penetrance.labels.loader import load_gene_labels

    genes = load_gene_labels(source="curated")
    symbols = sorted(genes["gene"].unique()) if not args.genes else args.genes
    print(f"Pulling live features for {len(symbols)} genes...")
    table, manifest = materialize_features(symbols, curated_fallback=genes.drop_duplicates("gene"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "genes_v1.csv", index=False)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    pd.DataFrame(
        [{"feature": k, "source": v} for k, v in FEATURE_PROVENANCE.items()]
    ).to_csv(out_dir / "connector_feature_crosswalk.csv", index=False)
    print(f"Wrote {out_dir / 'genes_v1.csv'} ({manifest['n_live']}/{manifest['n_genes']} live)")
    print(f"Manifest: {out_dir / 'manifest.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="penetrance",
        description="Mechanism-aware penetrance prediction (gene prior + per-variant Bayesian layer).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument(
            "--model",
            choices=["gbm", "liability"],
            default="gbm",
            help="Gene head: scalar GBM (default) or liability-threshold decomposition.",
        )
        p.add_argument(
            "--source",
            choices=["curated", "live"],
            default="curated",
            help="Feature source: packaged CSV or materialised live pull.",
        )

    p_train = sub.add_parser("train", help="Train the gene model and report CV metrics.")
    add_common(p_train)
    p_train.set_defaults(func=_cmd_train)

    p_gene = sub.add_parser("gene", help="Predict a gene's penetrance propensity + Beta prior.")
    p_gene.add_argument("gene", nargs="+", help="Gene symbol(s).")
    add_common(p_gene)
    p_gene.set_defaults(func=_cmd_gene)

    p_var = sub.add_parser("variant", help="Estimate penetrance for a variant.")
    p_var.add_argument("variant_id", nargs="+", help="Variant id(s) from the label set.")
    p_var.add_argument("--provenance", action="store_true", help="Print carrier-count provenance.")
    add_common(p_var)
    p_var.set_defaults(func=_cmd_variant)

    p_val = sub.add_parser("validate", help="Run the validation experiments.")
    p_val.add_argument("--trials", type=int, default=300, help="Monte-Carlo trials for the sparse experiment.")
    p_val.add_argument("--external", action="store_true", help="Also evaluate the held-out external-test split.")
    p_val.add_argument("--diagram", default=None, help="Path for the external-test reliability diagram.")
    add_common(p_val)
    p_val.set_defaults(func=_cmd_validate)

    p_bench = sub.add_parser("benchmark", help="Family-held-out baseline comparison.")
    p_bench.add_argument("--boot", type=int, default=400, help="Bootstrap replicates for CIs.")
    p_bench.add_argument("--source", choices=["curated", "live"], default="curated")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_feat = sub.add_parser("build-features", help="Batch-pull live features into a versioned table.")
    p_feat.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "data" / "features"),
        help="Output directory for genes_v1.csv + manifest.",
    )
    p_feat.add_argument("--genes", nargs="*", default=None, help="Optional gene subset.")
    p_feat.set_defaults(func=_cmd_build_features)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
