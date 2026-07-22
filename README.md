# Mechanism-Aware Penetrance Prediction

A tool that predicts a gene's (and its variants') **tendency toward incomplete
vs. full penetrance** from **mechanism + constraint + the pathogenic
allele-frequency spectrum**, and uses that learned gene-level prediction as the
**Beta prior** for an off-the-shelf per-variant Bayesian layer.

The center of gravity is the part the literature flags as unsolved: constraint
metrics (pLI, LOEUF, `shet`) measure selection against heterozygous loss of
function, which is repeatedly warned to be **not** penetrance (Fuller et al.).
No published model predicts, from a gene, *how incompletely penetrant its
pathogenic variants tend to be*, grounded in mechanism. That is the
tubulin-vs-BRCA question:

- **Tubulins** (`TUBA1A`, `TUBB`, `TUBB3`): pathogenic variants act by
  **dominant-negative / gain-of-function** on the microtubule lattice → large,
  near-deterministic effect → **high penetrance**.
- **Haploinsufficiency / dosage genes** (`BRCA1/2`, `LDLR`, `SDHx`, sarcomere,
  channelopathies): a single hit leaves a functioning allele → effect modifiable
  by background, environment and age → **incomplete / age-dependent penetrance**.

## What is novel vs. reused

| Layer | Status | Source |
|---|---|---|
| Per-variant Beta-Binomial posterior | **reused** | CalPen / Kroncke, PLoS Genet 2020 |
| Case/control + prevalence Bayes | **reused** | ADpenetrance (Wright/KCL) |
| Max credible allele-frequency bound | **reused** | Whiffin/Ware, Genet Med 2017 |
| LLM literature mining of carrier counts | **reused** (optional adapter) | GeneVariantFetcher |
| **Learned, mechanism-aware gene penetrance-propensity model that supplies the Beta prior** | **new** | this repo |
| **Liability-threshold decomposition (monogenic + polygenic + stochastic)** | **new** (optional `--model liability`) | this repo |

## Architecture

```
Gene-level inputs                         Per-variant layer (off the shelf)
  mechanism (LoF/HI vs DN/GoF, inferred)     carrier counts (ClinVar/gnomAD
  constraint (LOEUF, pLI, shet, pHaplo,        or optional literature adapter)
    pTriplo, missense o/e, missense-Z)        Whiffin/Ware max-credible-AF bound
  pathogenic allele-frequency spectrum
  ascertainment (clinical vs population)
             │                                        │
             ▼                                        ▼
   Gene incomplete-penetrance   ──►  Beta prior  ──►  Beta-Binomial posterior
   propensity model (GBM)            (alpha, beta)          │
   or liability decomposition                               ▼
                             penetrance: point estimate + credible interval + tier
```

## Package layout

```
src/penetrance/
  labels/       Component 1 - biobank-anchored penetrance ground truth (CI → variance)
  features/     Component 2 - mechanism inference + mechanism-aware feature matrix
  gene_model/   Component 3 - GBM regression, family-aware CV, calibration, Beta-prior mapping
  liability/    Capstone - liability-threshold decomposition gene head
  variant/      Component 4 - Beta-Binomial posterior, case/control Bayes, Whiffin/Ware bound
  adapters/     Component 5 - pluggable carrier-count sources
  connectors/   Component 5b - live gnomAD / ClinVar / ClinGen / Open Targets fetchers
  benchmark.py  family-held-out baseline comparison (constraint-only, dosage-only, full)
  pipeline.py   end-to-end orchestration (gene prior -> per-variant posterior)
  validation.py Component 6 - mechanism separation, sparse-prior benefit, held-out calibration
  cli.py        command-line interface
data/ (packaged) genes.csv, variants.csv, features/genes_v1.csv
tests/          unit + integration tests
```

## Install

```bash
pip install -e .           # core (numpy/pandas/scipy/scikit-learn)
pip install -e ".[dev]"    # adds lightgbm + shap + matplotlib + pytest
```

LightGBM is used for the gene model when available; otherwise the package falls
back to scikit-learn's `HistGradientBoostingRegressor` automatically.

## Usage

```bash
# Train the gene model and report gene-family-aware cross-validation metrics
penetrance train

# Predict a gene's penetrance propensity and the Beta prior it induces
penetrance gene TUBA1A BRCA1 LDLR HFE

# Liability-threshold decomposition (monogenic + polygenic + stochastic)
penetrance gene --model liability TUBA1A BRCA1 HFE

# Estimate a variant's penetrance with the mechanism prior vs a flat prior
penetrance variant HFE:p.Cys282Tyr SDHB:p.Ile127Ser --provenance

# Family-held-out baseline comparison (the make-or-break experiment)
penetrance benchmark

# Validation + held-out external-test calibration + reliability diagram
penetrance validate --external --diagram external_reliability.png

# One-time batched live feature pull (gnomAD + ClinGen → versioned artifact)
penetrance build-features --out src/penetrance/data/features
```

Programmatically:

```python
from penetrance.pipeline import PenetrancePipeline

pipe = PenetrancePipeline().fit()
pipe.predict_gene("BRCA1")                       # propensity + Beta prior
est = pipe.estimate_variant("SDHB:p.Ile127Ser")  # posterior + credible interval + tier
print(est.point_estimate, (est.ci_low, est.ci_high), est.confidence_tier)

# Liability head
pipe_l = PenetrancePipeline(gene_head="liability").fit()
pipe_l.predict_gene("BRCA1")
```

## Label set (Step 1)

`data/genes.csv` is rebuilt from biobank re-estimation studies with reported
confidence intervals. Label variance is derived as

```
variance = ((ci_high - ci_low) / (2 * 1.96))**2
```

with sample weight `1 / variance`. The coarse `SOURCE_TYPE_VARIANCE` map is
retained only as a fallback when a row has no CI (flagged via `variance_source`).

Current packaged set: **~156 rows / ~140 genes**, including dual
clinical+population rows for genes where both exist (ascertainment is also a
model feature). Sources include Forrest 2022 (JAMA), Kuchenbaecker 2017,
Lorenzini/Ho 2020, McGurk 2023 / Circulation HCM meta, Gagliardi 2026 (SOD1),
Wright 2024, Zaslavsky 2025 (IRD; reserved as `external_test`), and classic
clinical series for high-penetrance DN/GoF anchors.

A reserved **external-test** split (`split=external_test`) holds out the
Zaslavsky 2025 IRD gene set; those families never appear in training.

## Live features (Step 2)

Constraint / mechanism / AF columns can be regenerated from public APIs:

| Feature | Source |
|---|---|
| `pli`, `loeuf`, `mis_oe`, `oe_syn`, `mis_z`, `lof_z` | gnomAD GraphQL `gnomad_constraint` |
| `mis_lof_path_ratio`, `n_path`, `path_af_mean/max` | gnomAD `clinvar_variants` (P/LP set) |
| `phaplo`, `ptriplo`, `clingen_hi` | ClinGen dosage-sensitivity CSV |
| `shet` | derived from LOEUF (documented approximation) |

`penetrance build-features` materialises `data/features/genes_v1.csv` +
`manifest.json` + `connector_feature_crosswalk.csv`. Training reads the
artifact (`--source live`), never the live API. Endpoints are public HTTP
(gnomAD, ClinGen); no MCP connectors are required.

## Benchmark (Step 3)

Family-held-out comparison under one shared `GeneFamilyKFold`:

| model | spearman | pearson | mae | ece |
|---|---|---|---|---|
| constraint_only | ~0.55 | ~0.36 | ~0.29 | ~0.12 |
| dosage_only | ~0.05 | ~0.03 | ~0.33 | ~0.13 |
| **mechanism_aware** | **~0.67** | **~0.71** | **~0.22** | **~0.05** |

(Numbers from `penetrance benchmark` on the packaged train split; bootstrap CIs
are printed by the CLI.)

## External test + calibration (Steps 4–5)

`penetrance validate --external` evaluates once on the held-out Zaslavsky 2025
IRD genes and writes a reliability diagram. Train-split ECE is ~0.06; the
external-test set is small (n=8) and currently challenging for DN/GoF-looking
IRD genes — reported honestly rather than tuned away.

## Liability decomposition (capstone)

`--model liability` fits a monogenic mean shift `mu` on the liability scale
(probit offset by prevalence-derived threshold `T`) and partitions residual
variance into polygenic (`var_poly`, from a gene-level GWAS/PheWAS proxy) and
stochastic (`var_e`) components. Marginal penetrance is `Phi(mu - T)`;
within-gene penetrance-by-polygenic-decile spread is wider for HBOC/HCM than
for tubulins — the polygenic-modifier claim operationalised inside the Bayesian
prior.

Identifiability caveat: with total liability variance fixed to 1, the
poly/stochastic split does not change marginal penetrance; it sets the
per-carrier range. The split is therefore taken from the external polygenic
signal, not identified from population penetrance alone.

## Validation results (packaged label set)

Running `penetrance validate` on the train split:

- **Gene model (gene-family-aware CV, out-of-fold):** Spearman ≈ 0.67,
  Pearson ≈ 0.71, MAE ≈ 0.22, ECE ≈ 0.05. Dominant drivers include mechanism
  (`dn_gof_score`, missense:LoF ratio), constraint (pLI, LOEUF, missense o/e),
  and the pathogenic AF spectrum.
- **Mechanism separation:** mean predicted propensity ≈ 0.88 for high-penetrance
  DN/GoF families vs ≈ 0.43 for incomplete-penetrance families.
- **Sparse-variant prior benefit:** mechanism prior cuts MAE vs flat `Beta(1,1)`
  by ≈ **29%** with a single observed carrier, tapering as carrier counts grow.

## Data provenance and honesty

- Labels cite the biobank / clinical paper in each row's `source` field; CIs are
  literature-reported where available, otherwise derived from the source-type
  variance map and flagged.
- Feature columns in `data/features/genes_v1.csv` are live pulls; curated
  fallbacks remain for placeholder fields (`hpo_breadth`, `paralog_count`).
- Adapters (`FrequencyCountAdapter`, `LiteratureCountAdapter`) remain the seam
  for per-variant carrier counts.

## Key references

- Wright et al., *Guidance for estimating penetrance ... population cohorts*, Nat Genet 2024.
- Forrest, Huang et al., *Using large-scale population-based data ...*, Nat Genet 2025; Forrest et al. JAMA 2022.
- Zaslavsky et al., *Low population penetrance of IRD variants*, AJHG 2025.
- Gagliardi et al., *High prevalence of SOD1 PVs in UK Biobank*, Ann Neurol 2026.
- McGurk et al., cardiomyopathy penetrance for secondary findings, AJHG 2023.
- CalPen (PLOS); ADpenetrance (Wright/KCL); Kroncke Bayesian, PLoS Genet 2020.
- Fuller et al., *Measuring intolerance to mutation*; GeneBayes `shet` (constraint ≠ penetrance).
- Whiffin/Ware, *maximum credible allele frequency*, Genet Med 2017.
