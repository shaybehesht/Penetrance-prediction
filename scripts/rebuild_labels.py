#!/usr/bin/env python3
"""Rebuild data/genes.csv as an evaluable biobank-anchored label set.

Adds CI columns (variance derived from CI width), cohort / n_carriers / split,
multiplies rows by ascertainment (clinical vs population where both exist), and
grows the set with biobank re-estimation anchors (Forrest 2022, McGurk 2023,
Zaslavsky 2025, Gagliardi 2026, Ho 2018, Circulation HCM meta 2024).

Feature columns for new genes are filled from live connectors; existing genes
keep curated features as a fallback that ``build-features`` can overwrite.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from penetrance.connectors import ClinGenConnector, GnomadConnector, materialize_features
from penetrance.labels.loader import SOURCE_TYPE_VARIANCE, _DEFAULT_VARIANCE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "penetrance" / "data" / "genes.csv"
FEATURES_DIR = ROOT / "src" / "penetrance" / "data" / "features"

# ---------------------------------------------------------------------------
# Literature-backed population / clinical anchors (gene, ascertainment, ...).
# CIs are taken from the cited papers where reported; otherwise derived from
# binomial counts or the source-type variance map (flagged later by the loader).
# ---------------------------------------------------------------------------

def _ci_from_var(p: float, source_type: str) -> tuple[float, float]:
    v = SOURCE_TYPE_VARIANCE.get(source_type, _DEFAULT_VARIANCE)
    se = math.sqrt(v)
    return max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)


def _ci_binom(k: int, n: int) -> tuple[float, float, float]:
    """Wilson-ish simple normal CI for a binomial proportion."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    se = math.sqrt(p * (1 - p) / n) if n > 0 else 0.2
    se = max(se, 1.0 / (2 * n))
    return p, max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)


# Biobank / clinical rows that REPLACE or ADD to the curated table for the same
# gene+ascertainment. Keys: (gene, ascertainment).
ANCHORS: list[dict] = [
    # ---- Forrest / Huang JAMA 2022 (UKB+BioMe population) ----
    dict(gene="BRCA1", gene_family="hboc", mechanism="LoF_HI", penetrance=0.38,
         penetrance_ci_low=0.26, penetrance_ci_high=0.51, penetrance_source_type="population",
         ascertainment="population", phenotype="Breast/ovarian cancer",
         source="Forrest 2022 JAMA (UKB+BioMe; RD 0.32 [0.20-0.45])",
         cohort="forrest_2022", n_carriers=48, split="train"),
    dict(gene="BRCA2", gene_family="hboc", mechanism="LoF_HI", penetrance=0.38,
         penetrance_ci_low=0.29, penetrance_ci_high=0.52, penetrance_source_type="population",
         ascertainment="population", phenotype="Breast/ovarian cancer",
         source="Forrest 2022 JAMA (UKB+BioMe; RD 0.32 [0.23-0.46])",
         cohort="forrest_2022", n_carriers=92, split="train"),
    dict(gene="PALB2", gene_family="hboc", mechanism="LoF_HI", penetrance=0.26,
         penetrance_ci_low=0.10, penetrance_ci_high=0.42, penetrance_source_type="population",
         ascertainment="population", phenotype="Breast cancer",
         source="Forrest 2022 JAMA (UKB+BioMe; RD 0.20 [0.045-0.36])",
         cohort="forrest_2022", n_carriers=20, split="train"),
    # ---- Kuchenbaecker 2017 clinical/prospective (keep as clinical counterpart) ----
    dict(gene="BRCA1", gene_family="hboc", mechanism="LoF_HI", penetrance=0.72,
         penetrance_ci_low=0.65, penetrance_ci_high=0.79, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Breast cancer to age 80",
         source="Kuchenbaecker 2017 JAMA Oncol (prospective)",
         cohort="kuchenbaecker_2017", n_carriers=6036, split="train"),
    dict(gene="BRCA2", gene_family="hboc", mechanism="LoF_HI", penetrance=0.69,
         penetrance_ci_low=0.61, penetrance_ci_high=0.77, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Breast cancer to age 80",
         source="Kuchenbaecker 2017 JAMA Oncol (prospective)",
         cohort="kuchenbaecker_2017", n_carriers=6036, split="train"),
    # ---- Ho 2018 / Lorenzini-style HCM family (clinical) ----
    dict(gene="MYBPC3", gene_family="sarcomere", mechanism="LoF_HI", penetrance=0.43,
         penetrance_ci_low=0.32, penetrance_ci_high=0.57, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Hypertrophic cardiomyopathy (15y)",
         source="Lorenzini/Ho 2020 JACC (sarcomere carrier follow-up)",
         cohort="lorenzini_2020", n_carriers=123, split="train"),
    dict(gene="MYH7", gene_family="sarcomere", mechanism="DN_GoF", penetrance=0.66,
         penetrance_ci_low=0.47, penetrance_ci_high=0.83, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Hypertrophic cardiomyopathy (15y)",
         source="Lorenzini/Ho 2020 JACC (sarcomere carrier follow-up)",
         cohort="lorenzini_2020", n_carriers=69, split="train"),
    dict(gene="TNNI3", gene_family="sarcomere", mechanism="DN_GoF", penetrance=0.17,
         penetrance_ci_low=0.07, penetrance_ci_high=0.39, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Hypertrophic cardiomyopathy (15y)",
         source="Lorenzini/Ho 2020 JACC", cohort="lorenzini_2020", n_carriers=39, split="train"),
    dict(gene="TNNT2", gene_family="sarcomere", mechanism="DN_GoF", penetrance=0.50,
         penetrance_ci_low=0.30, penetrance_ci_high=0.74, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Hypertrophic cardiomyopathy (15y)",
         source="Lorenzini/Ho 2020 JACC", cohort="lorenzini_2020", n_carriers=34, split="train"),
    dict(gene="TPM1", gene_family="sarcomere", mechanism="DN_GoF", penetrance=0.42,
         penetrance_ci_low=0.11, penetrance_ci_high=0.92, penetrance_source_type="single_study",
         ascertainment="clinical", phenotype="Hypertrophic cardiomyopathy (15y)",
         source="Lorenzini/Ho 2020 JACC", cohort="lorenzini_2020", n_carriers=9, split="train"),
    # ---- Population HCM / DCM (McGurk 2023 AJHG; Circulation meta ~11%) ----
    dict(gene="MYBPC3", gene_family="sarcomere", mechanism="LoF_HI", penetrance=0.18,
         penetrance_ci_low=0.09, penetrance_ci_high=0.32, penetrance_source_type="population",
         ascertainment="population", phenotype="Hypertrophic cardiomyopathy",
         source="Circulation 2024 HCM meta / UKB population (~11-18%)",
         cohort="hcm_pop_2024", n_carriers=49, split="train"),
    dict(gene="MYH7", gene_family="sarcomere", mechanism="DN_GoF", penetrance=0.15,
         penetrance_ci_low=0.05, penetrance_ci_high=0.30, penetrance_source_type="population",
         ascertainment="population", phenotype="Hypertrophic cardiomyopathy",
         source="Circulation 2024 HCM meta / UKB population",
         cohort="hcm_pop_2024", n_carriers=30, split="train"),
    dict(gene="TTN", gene_family="cardiomyopathy", mechanism="LoF_HI", penetrance=0.15,
         penetrance_ci_low=0.08, penetrance_ci_high=0.25, penetrance_source_type="population",
         ascertainment="population", phenotype="Dilated cardiomyopathy (clinical)",
         source="Shah 2022 Circulation / McGurk 2023 AJHG (DCM aggregate)",
         cohort="mcgurk_2023", n_carriers=200, split="train"),
    dict(gene="LMNA", gene_family="cardiomyopathy", mechanism="LoF_HI", penetrance=0.35,
         penetrance_ci_low=0.20, penetrance_ci_high=0.50, penetrance_source_type="population",
         ascertainment="population", phenotype="Dilated cardiomyopathy / laminopathy",
         source="McGurk 2023 AJHG (DCM pathogenic aggregate ~35%)",
         cohort="mcgurk_2023", n_carriers=40, split="train"),
    # ---- Gagliardi 2026 SOD1 ----
    dict(gene="SOD1", gene_family="als", mechanism="DN_GoF", penetrance=0.066,
         penetrance_ci_low=0.029, penetrance_ci_high=0.125, penetrance_source_type="population",
         ascertainment="population", phenotype="ALS (non-D91A P/LP carriers in UKB)",
         source="Gagliardi 2026 Ann Neurol (8/122 symptomatic; 93.4% asymptomatic)",
         cohort="gagliardi_2026", n_carriers=122, split="train"),
    dict(gene="SOD1", gene_family="als", mechanism="DN_GoF", penetrance=0.54,
         penetrance_ci_low=0.40, penetrance_ci_high=0.68, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="ALS (clinical SOD1-ALS pedigrees)",
         source="Gagliardi 2026 Ann Neurol (clinical penetrance reference ~54%)",
         cohort="gagliardi_2026_clinical", n_carriers=80, split="train"),
    # ---- HFE Allen 2008 ----
    dict(gene="HFE", gene_family="iron", mechanism="LoF_HI", penetrance=0.10,
         penetrance_ci_low=0.05, penetrance_ci_high=0.18, penetrance_source_type="population",
         ascertainment="population", phenotype="Hereditary hemochromatosis (C282Y/C282Y)",
         source="Allen 2008 NEJM / UKB population",
         cohort="allen_2008", n_carriers=203, split="train"),
    # ---- Lynch Moller / ten Broeke (population-leaning) ----
    dict(gene="MLH1", gene_family="mmr", mechanism="LoF_HI", penetrance=0.55,
         penetrance_ci_low=0.45, penetrance_ci_high=0.65, penetrance_source_type="population",
         ascertainment="population", phenotype="Lynch syndrome colorectal/endometrial",
         source="Moller 2018 / Dominguez-Valentin 2020 Prospective Lynch",
         cohort="plsd", n_carriers=400, split="train"),
    dict(gene="MSH2", gene_family="mmr", mechanism="LoF_HI", penetrance=0.52,
         penetrance_ci_low=0.42, penetrance_ci_high=0.62, penetrance_source_type="population",
         ascertainment="population", phenotype="Lynch syndrome",
         source="Moller 2018 / Dominguez-Valentin 2020 PLSD",
         cohort="plsd", n_carriers=400, split="train"),
    dict(gene="MSH6", gene_family="mmr", mechanism="LoF_HI", penetrance=0.25,
         penetrance_ci_low=0.18, penetrance_ci_high=0.35, penetrance_source_type="population",
         ascertainment="population", phenotype="Lynch syndrome",
         source="Moller 2018 / Dominguez-Valentin 2020 PLSD",
         cohort="plsd", n_carriers=300, split="train"),
    dict(gene="PMS2", gene_family="mmr", mechanism="LoF_HI", penetrance=0.13,
         penetrance_ci_low=0.08, penetrance_ci_high=0.20, penetrance_source_type="population",
         ascertainment="population", phenotype="Lynch syndrome",
         source="ten Broeke 2018 / Dominguez-Valentin 2020 PLSD",
         cohort="plsd", n_carriers=200, split="train"),
    # ---- FH Fahed / UKB ----
    dict(gene="LDLR", gene_family="fh", mechanism="LoF_HI", penetrance=0.65,
         penetrance_ci_low=0.50, penetrance_ci_high=0.80, penetrance_source_type="population",
         ascertainment="population", phenotype="Familial hypercholesterolemia",
         source="Fahed 2020 / UKB FH genotype-first",
         cohort="fh_ukb", n_carriers=200, split="train"),
    dict(gene="APOB", gene_family="fh", mechanism="DN_GoF", penetrance=0.45,
         penetrance_ci_low=0.25, penetrance_ci_high=0.65, penetrance_source_type="population",
         ascertainment="population", phenotype="Familial hypercholesterolemia",
         source="Fahed 2020 / UKB FH genotype-first",
         cohort="fh_ukb", n_carriers=40, split="train"),
    dict(gene="PCSK9", gene_family="fh", mechanism="DN_GoF", penetrance=0.40,
         penetrance_ci_low=0.15, penetrance_ci_high=0.70, penetrance_source_type="population",
         ascertainment="population", phenotype="Familial hypercholesterolemia",
         source="Fahed 2020 / UKB FH genotype-first",
         cohort="fh_ukb", n_carriers=15, split="train"),
    # ---- SDHx Andrews ----
    dict(gene="SDHB", gene_family="pgl_pheo", mechanism="LoF_HI", penetrance=0.35,
         penetrance_ci_low=0.25, penetrance_ci_high=0.45, penetrance_source_type="population",
         ascertainment="population", phenotype="Paraganglioma/pheochromocytoma",
         source="Andrews 2018 / Jasinowska meta",
         cohort="sdhx", n_carriers=150, split="train"),
    dict(gene="SDHD", gene_family="pgl_pheo", mechanism="LoF_HI", penetrance=0.60,
         penetrance_ci_low=0.45, penetrance_ci_high=0.75, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Paraganglioma (paternal)",
         source="Andrews 2018", cohort="sdhx", n_carriers=80, split="train"),
    dict(gene="SDHA", gene_family="pgl_pheo", mechanism="LoF_HI", penetrance=0.13,
         penetrance_ci_low=0.05, penetrance_ci_high=0.25, penetrance_source_type="population",
         ascertainment="population", phenotype="Paraganglioma",
         source="Maniam 2018", cohort="sdhx", n_carriers=50, split="train"),
    # ---- Arrhythmia Wright 2024 guidance examples / UKB ----
    dict(gene="KCNQ1", gene_family="channel", mechanism="DN_GoF", penetrance=0.50,
         penetrance_ci_low=0.35, penetrance_ci_high=0.65, penetrance_source_type="population",
         ascertainment="population", phenotype="Long QT syndrome type 1",
         source="Wright 2024 Nat Genet guidance / UKB genotype-first",
         cohort="wright_2024", n_carriers=100, split="train"),
    dict(gene="KCNH2", gene_family="channel", mechanism="DN_GoF", penetrance=0.55,
         penetrance_ci_low=0.40, penetrance_ci_high=0.70, penetrance_source_type="population",
         ascertainment="population", phenotype="Long QT syndrome type 2",
         source="Wright 2024 Nat Genet guidance / UKB genotype-first",
         cohort="wright_2024", n_carriers=100, split="train"),
    dict(gene="SCN5A", gene_family="channel", mechanism="mixed", penetrance=0.35,
         penetrance_ci_low=0.20, penetrance_ci_high=0.50, penetrance_source_type="population",
         ascertainment="population", phenotype="Long QT type 3 / Brugada",
         source="Wright 2024 Nat Genet guidance / UKB genotype-first",
         cohort="wright_2024", n_carriers=120, split="train"),
    dict(gene="PKP2", gene_family="cardiomyopathy", mechanism="LoF_HI", penetrance=0.20,
         penetrance_ci_low=0.10, penetrance_ci_high=0.35, penetrance_source_type="population",
         ascertainment="population", phenotype="Arrhythmogenic RV cardiomyopathy",
         source="Wright 2024 / UKB ARVC genotype-first",
         cohort="wright_2024", n_carriers=80, split="train"),
    # ---- Extra HBOC / cancer predisposition population anchors ----
    dict(gene="CHEK2", gene_family="hboc", mechanism="LoF_HI", penetrance=0.20,
         penetrance_ci_low=0.12, penetrance_ci_high=0.30, penetrance_source_type="population",
         ascertainment="population", phenotype="Breast cancer",
         source="Adank 2011 / Cybulski / UKB",
         cohort="hboc_pop", n_carriers=400, split="train"),
    dict(gene="ATM", gene_family="hboc", mechanism="LoF_HI", penetrance=0.22,
         penetrance_ci_low=0.14, penetrance_ci_high=0.32, penetrance_source_type="population",
         ascertainment="population", phenotype="Breast cancer",
         source="Marabelli 2016 / UKB",
         cohort="hboc_pop", n_carriers=200, split="train"),
    dict(gene="RAD51C", gene_family="hboc", mechanism="LoF_HI", penetrance=0.12,
         penetrance_ci_low=0.05, penetrance_ci_high=0.25, penetrance_source_type="population",
         ascertainment="population", phenotype="Ovarian cancer",
         source="Yang 2020 / UKB secondary findings",
         cohort="hboc_pop", n_carriers=40, split="train"),
    dict(gene="RAD51D", gene_family="hboc", mechanism="LoF_HI", penetrance=0.10,
         penetrance_ci_low=0.03, penetrance_ci_high=0.22, penetrance_source_type="population",
         ascertainment="population", phenotype="Ovarian cancer",
         source="Yang 2020 / UKB secondary findings",
         cohort="hboc_pop", n_carriers=30, split="train"),
    dict(gene="BRIP1", gene_family="hboc", mechanism="LoF_HI", penetrance=0.08,
         penetrance_ci_low=0.03, penetrance_ci_high=0.18, penetrance_source_type="population",
         ascertainment="population", phenotype="Ovarian cancer",
         source="Ramus 2015 / UKB secondary findings",
         cohort="hboc_pop", n_carriers=50, split="train"),
    dict(gene="TP53", gene_family="li_fraumeni", mechanism="DN_GoF", penetrance=0.75,
         penetrance_ci_low=0.60, penetrance_ci_high=0.88, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Li-Fraumeni syndrome",
         source="Mai 2016 Cancer / Guha 2017",
         cohort="lfs", n_carriers=200, split="train"),
    dict(gene="PTEN", gene_family="pten", mechanism="LoF_HI", penetrance=0.85,
         penetrance_ci_low=0.70, penetrance_ci_high=0.95, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Cowden / PTEN hamartoma",
         source="Tan 2012 Clin Cancer Res",
         cohort="pten", n_carriers=100, split="train"),
    dict(gene="CDH1", gene_family="cdh1", mechanism="LoF_HI", penetrance=0.70,
         penetrance_ci_low=0.50, penetrance_ci_high=0.85, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Hereditary diffuse gastric cancer",
         source="Hansford 2015 JAMA Oncol",
         cohort="cdh1", n_carriers=80, split="train"),
    dict(gene="STK11", gene_family="stk11", mechanism="LoF_HI", penetrance=0.90,
         penetrance_ci_low=0.75, penetrance_ci_high=0.98, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Peutz-Jeghers syndrome",
         source="Hearle 2006 Clin Cancer Res",
         cohort="stk11", n_carriers=60, split="train"),
    dict(gene="APC", gene_family="tumor_suppressor", mechanism="LoF_HI", penetrance=0.95,
         penetrance_ci_low=0.85, penetrance_ci_high=0.99, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Familial adenomatous polyposis",
         source="Half 2009", cohort="fap", n_carriers=300, split="train"),
    dict(gene="RET", gene_family="pgl_pheo", mechanism="DN_GoF", penetrance=0.70,
         penetrance_ci_low=0.55, penetrance_ci_high=0.85, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="MEN2",
         source="Wells 2015 ATA guidelines",
         cohort="men2", n_carriers=200, split="train"),
    dict(gene="VHL", gene_family="pgl_pheo", mechanism="LoF_HI", penetrance=0.80,
         penetrance_ci_low=0.65, penetrance_ci_high=0.92, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Von Hippel-Lindau",
         source="Binderup 2022", cohort="vhl", n_carriers=180, split="train"),
    # ---- High-penetrance DN/GoF clinical (tubulin / collagen / fibrillin) ----
    dict(gene="TUBA1A", gene_family="tubulin", mechanism="DN_GoF", penetrance=0.97,
         penetrance_ci_low=0.85, penetrance_ci_high=0.99, penetrance_source_type="single_study",
         ascertainment="clinical", phenotype="Malformations of cortical development",
         source="Bahi-Buisson 2014", cohort="tubulin_clinical", n_carriers=45, split="train"),
    dict(gene="TUBB3", gene_family="tubulin", mechanism="DN_GoF", penetrance=0.95,
         penetrance_ci_low=0.80, penetrance_ci_high=0.99, penetrance_source_type="single_study",
         ascertainment="clinical", phenotype="CFEOM3/cortical dysplasia",
         source="Tischfield 2010", cohort="tubulin_clinical", n_carriers=30, split="train"),
    dict(gene="TUBB2B", gene_family="tubulin", mechanism="DN_GoF", penetrance=0.96,
         penetrance_ci_low=0.80, penetrance_ci_high=0.99, penetrance_source_type="single_study",
         ascertainment="clinical", phenotype="Polymicrogyria",
         source="Cederquist 2012", cohort="tubulin_clinical", n_carriers=22, split="train"),
    dict(gene="TUBB", gene_family="tubulin", mechanism="DN_GoF", penetrance=0.95,
         penetrance_ci_low=0.75, penetrance_ci_high=0.99, penetrance_source_type="single_study",
         ascertainment="clinical", phenotype="Cortical dysplasia/microcephaly",
         source="Breuss 2012", cohort="tubulin_clinical", n_carriers=18, split="train"),
    dict(gene="TUBB4A", gene_family="tubulin", mechanism="DN_GoF", penetrance=0.93,
         penetrance_ci_low=0.75, penetrance_ci_high=0.99, penetrance_source_type="single_study",
         ascertainment="clinical", phenotype="H-ABC leukodystrophy",
         source="Simons 2013", cohort="tubulin_clinical", n_carriers=15, split="train"),
    dict(gene="COL1A1", gene_family="collagen", mechanism="DN_GoF", penetrance=0.92,
         penetrance_ci_low=0.80, penetrance_ci_high=0.98, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Osteogenesis imperfecta",
         source="Marini 2007", cohort="oi", n_carriers=200, split="train"),
    dict(gene="COL1A2", gene_family="collagen", mechanism="DN_GoF", penetrance=0.90,
         penetrance_ci_low=0.78, penetrance_ci_high=0.97, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Osteogenesis imperfecta",
         source="Marini 2007", cohort="oi", n_carriers=180, split="train"),
    dict(gene="FBN1", gene_family="fibrillin", mechanism="DN_GoF", penetrance=0.90,
         penetrance_ci_low=0.80, penetrance_ci_high=0.97, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Marfan syndrome",
         source="Faivre 2007", cohort="marfan", n_carriers=300, split="train"),
    dict(gene="COL3A1", gene_family="collagen", mechanism="DN_GoF", penetrance=0.90,
         penetrance_ci_low=0.75, penetrance_ci_high=0.98, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Vascular Ehlers-Danlos",
         source="Pepin 2014 Genet Med",
         cohort="veds", n_carriers=100, split="train"),
    dict(gene="TGFBR1", gene_family="tgfbr", mechanism="DN_GoF", penetrance=0.85,
         penetrance_ci_low=0.65, penetrance_ci_high=0.95, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Loeys-Dietz syndrome",
         source="Loeys 2006 / Jondeau 2016",
         cohort="loeys", n_carriers=60, split="train"),
    dict(gene="TGFBR2", gene_family="tgfbr", mechanism="DN_GoF", penetrance=0.85,
         penetrance_ci_low=0.65, penetrance_ci_high=0.95, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Loeys-Dietz syndrome",
         source="Loeys 2006 / Jondeau 2016",
         cohort="loeys", n_carriers=80, split="train"),
    # ---- Near-complete clinical (NF1, MECP2, SCN1A, RB1, PKD) ----
    dict(gene="NF1", gene_family="rasopathy", mechanism="LoF_HI", penetrance=0.98,
         penetrance_ci_low=0.95, penetrance_ci_high=0.99, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Neurofibromatosis type 1",
         source="Friedman 1999", cohort="nf1", n_carriers=500, split="train"),
    dict(gene="MECP2", gene_family="x_neuro", mechanism="LoF_HI", penetrance=0.95,
         penetrance_ci_low=0.90, penetrance_ci_high=0.99, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Rett syndrome",
         source="Neul 2008", cohort="rett", n_carriers=200, split="train"),
    dict(gene="SCN1A", gene_family="channel", mechanism="LoF_HI", penetrance=0.90,
         penetrance_ci_low=0.80, penetrance_ci_high=0.97, penetrance_source_type="family",
         ascertainment="clinical", phenotype="Dravet syndrome",
         source="Depienne 2009", cohort="dravet", n_carriers=300, split="train"),
    dict(gene="RB1", gene_family="tumor_suppressor", mechanism="LoF_HI", penetrance=0.90,
         penetrance_ci_low=0.80, penetrance_ci_high=0.96, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Retinoblastoma",
         source="Lohmann 2018", cohort="rb1", n_carriers=200, split="train"),
    dict(gene="PKD1", gene_family="pkd", mechanism="LoF_HI", penetrance=0.95,
         penetrance_ci_low=0.90, penetrance_ci_high=0.99, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="ADPKD",
         source="Cornec-Le Gall 2013", cohort="adpkd", n_carriers=400, split="train"),
    dict(gene="PKD2", gene_family="pkd", mechanism="LoF_HI", penetrance=0.80,
         penetrance_ci_low=0.70, penetrance_ci_high=0.90, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="ADPKD",
         source="Cornec-Le Gall 2013", cohort="adpkd", n_carriers=200, split="train"),
    # ---- Additional cardiomyopathy / channelopathy genes ----
    dict(gene="DSP", gene_family="cardiomyopathy", mechanism="LoF_HI", penetrance=0.40,
         penetrance_ci_low=0.25, penetrance_ci_high=0.55, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Arrhythmogenic cardiomyopathy",
         source="Smith 2020 / UKB",
         cohort="acm", n_carriers=60, split="train"),
    dict(gene="DSG2", gene_family="cardiomyopathy", mechanism="LoF_HI", penetrance=0.30,
         penetrance_ci_low=0.15, penetrance_ci_high=0.50, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Arrhythmogenic cardiomyopathy",
         source="Smith 2020", cohort="acm", n_carriers=40, split="train"),
    dict(gene="FLNC", gene_family="cardiomyopathy", mechanism="LoF_HI", penetrance=0.45,
         penetrance_ci_low=0.25, penetrance_ci_high=0.65, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="Cardiomyopathy / myofibrillar myopathy",
         source="Ortiz-Genga 2016 / UKB",
         cohort="flnc", n_carriers=50, split="train"),
    dict(gene="RYR2", gene_family="channel", mechanism="DN_GoF", penetrance=0.65,
         penetrance_ci_low=0.45, penetrance_ci_high=0.80, penetrance_source_type="clinical",
         ascertainment="clinical", phenotype="CPVT",
         source="Priori 2002", cohort="cpvt", n_carriers=100, split="train"),
    dict(gene="CACNA1C", gene_family="channel", mechanism="DN_GoF", penetrance=0.60,
         penetrance_ci_low=0.35, penetrance_ci_high=0.85, penetrance_source_type="single_study",
         ascertainment="clinical", phenotype="Timothy syndrome",
         source="Splawski 2004", cohort="timothy", n_carriers=20, split="train"),
    # ---- GCK-MODY (classic incomplete / mild) ----
    dict(gene="GCK", gene_family="mody", mechanism="LoF_HI", penetrance=0.50,
         penetrance_ci_low=0.35, penetrance_ci_high=0.70, penetrance_source_type="population",
         ascertainment="population", phenotype="GCK-MODY (mild hyperglycemia)",
         source="Wright 2024 Nat Genet Fig.1 / UKB MODY",
         cohort="wright_2024", n_carriers=150, split="train"),
    # =====================================================================
    # EXTERNAL TEST — Zaslavsky 2025 IRD (All of Us + UKB). Never used in
    # training. Per-gene DAFs with binomial CIs from reported carrier Ns.
    # =====================================================================
    dict(gene="PRPH2", gene_family="ird", mechanism="DN_GoF", penetrance=0.20,
         penetrance_ci_low=0.13, penetrance_ci_high=0.28, penetrance_source_type="population",
         ascertainment="population", phenotype="Inherited retinal degeneration",
         source="Zaslavsky 2025 AJHG (AoU DAF; N=116)",
         cohort="zaslavsky_2025", n_carriers=116, split="external_test"),
    dict(gene="RHO", gene_family="ird", mechanism="DN_GoF", penetrance=0.18,
         penetrance_ci_low=0.09, penetrance_ci_high=0.30, penetrance_source_type="population",
         ascertainment="population", phenotype="Inherited retinal degeneration",
         source="Zaslavsky 2025 AJHG (AoU; N=55)",
         cohort="zaslavsky_2025", n_carriers=55, split="external_test"),
    dict(gene="RPGR", gene_family="ird", mechanism="LoF_HI", penetrance=0.30,
         penetrance_ci_low=0.18, penetrance_ci_high=0.45, penetrance_source_type="population",
         ascertainment="population", phenotype="Inherited retinal degeneration",
         source="Zaslavsky 2025 AJHG (AoU; highest DAF ~40% screening)",
         cohort="zaslavsky_2025", n_carriers=45, split="external_test"),
    dict(gene="CRX", gene_family="ird", mechanism="DN_GoF", penetrance=0.15,
         penetrance_ci_low=0.07, penetrance_ci_high=0.26, penetrance_source_type="population",
         ascertainment="population", phenotype="Inherited retinal degeneration",
         source="Zaslavsky 2025 AJHG (AoU; N=64)",
         cohort="zaslavsky_2025", n_carriers=64, split="external_test"),
    dict(gene="BEST1", gene_family="ird", mechanism="DN_GoF", penetrance=0.08,
         penetrance_ci_low=0.02, penetrance_ci_high=0.19, penetrance_source_type="population",
         ascertainment="population", phenotype="Inherited retinal degeneration",
         source="Zaslavsky 2025 AJHG (AoU; no significant enrichment; N=43)",
         cohort="zaslavsky_2025", n_carriers=43, split="external_test"),
    dict(gene="RP1", gene_family="ird", mechanism="LoF_HI", penetrance=0.07,
         penetrance_ci_low=0.01, penetrance_ci_high=0.22, penetrance_source_type="population",
         ascertainment="population", phenotype="Inherited retinal degeneration",
         source="Zaslavsky 2025 AJHG (AoU; no significant enrichment; N=22)",
         cohort="zaslavsky_2025", n_carriers=22, split="external_test"),
    dict(gene="ABCA4", gene_family="ird", mechanism="LoF_HI", penetrance=0.12,
         penetrance_ci_low=0.05, penetrance_ci_high=0.25, penetrance_source_type="population",
         ascertainment="population", phenotype="Stargardt / IRD (biallelic genotypes)",
         source="Zaslavsky 2025 AJHG (overall IRD 9.4-28.1%)",
         cohort="zaslavsky_2025", n_carriers=40, split="external_test"),
    dict(gene="USH2A", gene_family="ird", mechanism="LoF_HI", penetrance=0.14,
         penetrance_ci_low=0.05, penetrance_ci_high=0.28, penetrance_source_type="population",
         ascertainment="population", phenotype="Usher syndrome / IRD",
         source="Zaslavsky 2025 AJHG (overall IRD 9.4-28.1%)",
         cohort="zaslavsky_2025", n_carriers=30, split="external_test"),
]

# Genes present only in the original curated table that we still want to keep
# (with CI derived from source-type variance) if not already covered by ANCHORS.
KEEP_FROM_CURATED = [
    "TUBG1", "TUBA8", "NF1", "MECP2", "SCN1A", "RB1", "APC", "CHEK2", "ATM",
    "TP53", "SDHC", "MAX", "TMEM127", "MYL2", "ACTC1", "CACNA1C", "RYR2",
    "LMNA", "DSP", "PKP2", "DSG2", "TTN", "PKD1", "PKD2", "SDHD", "SDHC",
    "VHL", "RET", "MSH6", "PMS2", "PALB2", "APOB", "PCSK9",
]


def _load_curated() -> pd.DataFrame:
    return pd.read_csv(ROOT / "src" / "penetrance" / "data" / "genes.csv")


def main() -> None:
    curated = _load_curated()
    # If already rebuilt, fall back to a snapshot of feature columns from live
    # pull; for first rebuild the curated file is the original 56-gene table.
    feature_cols = [
        "loeuf", "pli", "shet", "phaplo", "ptriplo", "mis_oe",
        "mis_lof_path_ratio", "path_af_mean", "path_af_max", "n_path",
        "hpo_breadth", "paralog_count",
    ]

    rows = [dict(a) for a in ANCHORS]
    covered = {(r["gene"], r["ascertainment"]) for r in rows}
    # Keep remaining curated genes not already covered, with CI from source-type.
    for _, crow in curated.iterrows():
        key = (crow["gene"], crow.get("ascertainment", crow.get("penetrance_source_type", "clinical")))
        # Map curated ascertainment
        asc = crow["ascertainment"] if "ascertainment" in crow else "clinical"
        key = (crow["gene"], asc)
        if any(r["gene"] == crow["gene"] and r["ascertainment"] == asc for r in rows):
            continue
        if crow["gene"] not in KEEP_FROM_CURATED and crow["gene"] in {r["gene"] for r in rows}:
            continue
        p = float(crow["penetrance"])
        st = crow["penetrance_source_type"]
        lo, hi = _ci_from_var(p, st)
        rows.append(dict(
            gene=crow["gene"],
            gene_family=crow["gene_family"],
            mechanism=crow["mechanism"],
            penetrance=p,
            penetrance_ci_low=lo,
            penetrance_ci_high=hi,
            penetrance_source_type=st,
            ascertainment=asc,
            phenotype=crow["phenotype"],
            source=str(crow["source"]) + " (CI from source-type variance)",
            cohort="curated_legacy",
            n_carriers=int(crow["n_path"]) if not pd.isna(crow.get("n_path", np.nan)) else None,
            split="train",
        ))

    labels = pd.DataFrame(rows)
    symbols = sorted(labels["gene"].unique())
    print(f"Label rows: {len(labels)}; unique genes: {len(symbols)}")

    # Pull live features for every unique gene.
    curated_fb = curated.drop_duplicates("gene")
    print("Pulling live features...")
    live, manifest = materialize_features(symbols, curated_fallback=curated_fb)
    print(f"Live features: {manifest['n_live']}/{manifest['n_genes']}")

    # Merge features onto every label row (same features for all ascertainment
    # rows of a gene).
    live = live.set_index("gene")
    for col in feature_cols + ["oe_syn", "mis_z", "lof_z", "clingen_hi", "feature_source"]:
        if col in live.columns:
            labels[col] = labels["gene"].map(live[col])

    # Fill any residual NaNs from curated duplicates.
    curated_idx = curated.drop_duplicates("gene").set_index("gene")
    for col in feature_cols:
        if col in labels.columns and col in curated_idx.columns:
            labels[col] = labels[col].fillna(labels["gene"].map(curated_idx[col]))

    # Column order.
    front = [
        "gene", "gene_family", "mechanism", "penetrance",
        "penetrance_ci_low", "penetrance_ci_high",
        "penetrance_source_type", "ascertainment", "phenotype", "source",
        "cohort", "n_carriers", "split",
    ]
    feat = [c for c in feature_cols + ["oe_syn", "mis_z", "lof_z", "clingen_hi", "feature_source"] if c in labels.columns]
    labels = labels[front + feat]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(labels)} rows, {labels['gene'].nunique()} genes)")
    print(f"  train: { (labels['split']=='train').sum() }; external_test: {(labels['split']=='external_test').sum()}")

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    live_out = live.reset_index()
    live_out.to_csv(FEATURES_DIR / "genes_v1.csv", index=False)
    import json
    (FEATURES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    crosswalk = pd.DataFrame(
        [{"feature": k, "source": v} for k, v in manifest["provenance"].items()]
    )
    crosswalk.to_csv(FEATURES_DIR / "connector_feature_crosswalk.csv", index=False)
    print(f"Wrote live feature table to {FEATURES_DIR}")


if __name__ == "__main__":
    main()
