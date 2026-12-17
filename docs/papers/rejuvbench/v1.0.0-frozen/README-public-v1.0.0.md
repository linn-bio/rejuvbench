# RejuvBench v1.0.0 — Reproducible Evaluation Bundle

> **Status:** Curated `v1.0.0` public release (`https://github.com/linn-bio/rejuvbench`, release tag **`v1.0.0`**, Zenodo archive DOI **`https://doi.org/10.5281/zenodo.25309912`**).
> **License:** Evaluation code is licensed under [Apache License 2.0](LICENSE); manuscript and documentation are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-docs). Third-party datasets, embeddings, and reference clocks retain their respective upstream licenses (see [NOTICE](NOTICE)), and `third_party/` (including GPL-2 `rnaagecalc_pin` and MSigDB genesets) is excluded from this Apache-2.0 bundle.
> **Figure Provenance:** Author-signed written confirmation (2026-12-03) confirms all six vector SVGs (`Figures 1–2` and `Figures S1–S4`) are deterministically generated from `data/manifests/` and `runs/` with zero generative-AI imagery.

## Overview

RejuvBench is a leakage-audited, calibrated evaluation protocol and five-donor empirical benchmark (`GSE325735`, male-only `n = 5` independent donor clusters `D2–D6`, aged 55–79, 80 donor × perturbation conditions across 9 shared interventions) for donor-held-out leave-one-donor-out (LODO) transcriptomic perturbation-response prediction in primary human dermal fibroblasts.

This curated evaluation bundle contains **only** public-data evaluation code, bundled `data/geo/GSE325735_sample_meta.tsv` + download helper `scripts/fetch_gse325735.py`, committed manifest tables (including `data/manifests/t1a_d14/strict_inner_isolation/` with strict `S0/S1` stratification and weighting/matching sensitivity), clean numeric run audit tables (`runs/`), deterministic figure regeneration scripts, the six vector SVG figures, and the `v1.0.0` manuscript, supplementary material, and frozen PDF artifacts. Proprietary models, wet-lab screening data, and restricted checkpoints are excluded. Exported release / blind-review bundles copy this document to root `README.md` and rewrite markdown figure links (`../figures/*.svg` → `figures/*.svg`).

## Repository Layout

- `code/` — RejuvBench Python evaluation package (`rejuvbench`), CLI (`eval/run_eval.py`), preflight submission validator (`rejuvbench/submission/validate.py`), and unit + Layer 1 negative-control tests (`tests/`, with `skipif` guards on optional `third_party/` tests)
- `data/geo/GSE325735_sample_meta.tsv` — Public GEO sample metadata paired with `scripts/fetch_gse325735.py`
- `data/manifests/` — Committed LODO split manifests, per-condition metrics, `strict_inner_isolation/` Before-vs-After and `S0/S1` audit manifests (`ridge_delta = 0.1899`, `additive = 0.2020`, `mean = 0.2449`, `control = 0.3564`), sensitivity grids, and checksum manifests
- `runs/` — Clean numeric audit tables (`runs/2026-11-09-leak-isolation/`, `runs/2026-11-09-i1-label-controls/`, canonical `runs/2026-11-09-i1-label-controls-c2b-fix/summary.tsv` with `C2b_train_shuffle_ridge_delta = 0.3542`, `runs/2026-11-13-s3a-drf/`, `runs/2026-11-13-s3b-power/`, `runs/2026-11-13-s3c-104m-rescore/`, `runs/2026-11-16-s3e-dual-clock/`)
- `scripts/fetch_gse325735.py` — Downloads the ~26 MB public `GSE325735_human_raw_counts.txt.gz` count matrix over HTTPS from NCBI GEO and verifies its SHA-256 checksum
- `scripts/reproduce_t1a_tables.py` — Fail-closed three-layer reproduction CLI (`--verify-manifests-only`, `--core-only`, and full Layer 3)
- `scripts/regenerate_figures.py` — Deterministically regenerates and verifies all six SVG figures solely from `data/manifests/` and `runs/` (`6/6 PASS`)
- `docs/papers/rejuvbench/figures/` — Six committed vector SVG figures (`Figures 1–2` main; `Figures S1–S4` supplementary)
- `docs/papers/rejuvbench/v1.0/` — Manuscript (`draft-v1.0.md`) and Supplementary Material (`supplementary-v1.0.md`) for `v1.0.0`
- `docs/papers/rejuvbench/v1.0.0-frozen/` — Frozen `v1.0.0` PDFs, public README, and SHA-256 verification ledger (`SHA256SUMS_v1.0.0.txt`)

## Three-Layer Clean Reproduction

### Layer 1: Strictly Zero-Network Offline Verification (Zero Download, Zero `third_party/`)

```bash
python3 scripts/regenerate_figures.py --check
PYTHONPATH=code pytest code/tests
PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --verify-manifests-only
```

Runs offline with **no network access**: verifies all 6 deterministic SVGs byte-for-byte, runs unit + fail-closed Layer 1 negative-control + validator tests, and enforces strict & legacy manifest verification (`80` unique conditions per method with full `{s0,s1,s2}` seed coverage for random families, unconditional finiteness and empty/`NaN` `control` `Pearson(Δ)` / `mean` `DRF` checks, `51/80 = 0.6375` positive DRF, `ridge vs mean` `D6` share `67.6%` / `p = 0.1875`, `ridge vs additive` `3/5` donors / `mean_diff = −0.005236` / `p = 0.6250`, strict 12-method `S0/S1` recomputed `1..12` ranks in `.tsv` and `.json`, and `runs/2026-11-13-s3*` + `c2b-fix` supporting tables).

### Layer 2: Raw GEO Core-Baseline Rerun (26 MB HTTPS GEO Download + Offline CPU Compute)

```bash
python3 scripts/fetch_gse325735.py
PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --core-only
```

**Network notice:** `scripts/fetch_gse325735.py` downloads the public `26 MB` `GSE325735_human_raw_counts.txt.gz` file over HTTPS from NCBI GEO (unless already cached in `data/geo/` matching SHA-256 `8f1d726665a18a0f92285d790014077953be1e0733c93efc92939a1c4090046d`). Thereafter, `--core-only` executes offline CPU-only recomputation of `control`, `mean`, `additive`, and `ridge_delta` under strict nested inner-fold isolation (`inner_train`-only HVG & cross-perturbation contrast weights), with `--core-only --legacy-shared-inner-cv` checking against `v0.8.0` manifests.

### Layer 3: Optional Extensions (Requires `third_party/` Pinned Assets)

```bash
PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --atol-pasta 5e-3 --atol-stochastic 1e-2
```

Adds `embed_gene2vec`, `embed_geneformer_v1`, shuffle/random ablations, `mlp_residual_pca`, `rff_residual_pca` (`--atol-stochastic 1e-2` accounting for `macOS arm64` vs. `Linux x86_64` BLAS SVD sign sensitivity), and `Pasta` (`--atol-pasta 5e-3` accounting for cross-platform rank-tie differences up to `2.79e-4`).

## Preflight External Submission Validator

```bash
PYTHONPATH=code python3 -m rejuvbench.submission.validate path/to/submission.json
```

Enforces format and numerical integrity (rejects booleans, `NaN`, and `Inf`; enforces exact 80-condition `(test_donor, cell_line, genotype, treatment)` coverage matching `D2=9, D3=19, D4=10, D5=18, D6=24` and `1e-6` consistency with recomputed donor medians). Passing preflight is a formatting prerequisite only and does not imply scientific leaderboard acceptance.
