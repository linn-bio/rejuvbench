# RejuvBench v1.0.0 — Supplementary Material

**Chuan Yu**
ORCID: 0000-0001-6269-064X
Linn Bio, Guiyang, China
Correspondence: angelo@linn.bio

Detailed methodology notes, full unrounded tables, offloaded ablation/audit records, deterministic supplementary figures (**Figures S1–S4**), and three-layer reproduction documentation accompanying the **RejuvBench v1.0.0** manuscript (`https://github.com/linn-bio/rejuvbench`, release tag `v1.0.0`, Zenodo DOI `https://doi.org/10.5281/zenodo.25309912`).

* * *

## Supplementary Note 1. Protocol Milestone Summary (`v0.8.0` → `v1.0.0`)

RejuvBench `v1.0.0` consolidates the Phase-1 donor-held-out evaluation protocol (`T1a`: `GSE325735`, `n = 5` male donors `D2–D6`, 80 shared perturbation conditions) with full end-to-end leakage isolation and review-driven precision and auditor hardening:

- **Outer-fold leakage removal & weight naming (`B1`):** Switched HVG selection (`top-5000`), **cross-perturbation standardized contrast weights** (legacy internal `_welch_t`, normalized via squared min-max `|z|`, computed against remaining training perturbation means without target within-perturbation variance), and nested CV ridge `α` tuning strictly to training-fold donors (superseding pooled-HVG / test-weighted boards in Note 5). Because `mean` has no inner hyperparameters (`G1=G2`, `G3=G4`, `G5=G6`, `G7=G8`), test-profile weight leakage inflates `mean` error (`4.67×–5.27×`) and HVG scope shifts its magnitude, whereas inner `α` criteria affect only tuned models (`ridge_delta`).
- **Strict inner-fold HVG & PCA isolation (`v1.0.0` default):** Refits inner CV `select_genes`, contrast weights, and `_fit_pca` inside each 3-donor `inner_train` split (`strict_inner_isolation=True` in `code/rejuvbench/t1a_board_d14.py`), making continuous strict results primary (`Table 1`, `Table 4`, Figure 1B) while archiving shared inner-CV `v0.8.0` results for comparison (Note 10, Table S12).
- **Seed-aggregation & fail-closed reproduction (`B3`/`B5`):** Extended condition-first 3-seed median aggregation in `_summarize_per_condition` to `drf_deg_vs_mean` and `drf_mse_vs_mean`, corrected `ridge_delta` positive DRF share (`51/80 = 0.6375`), hardened Layer 1 to verify finiteness unconditionally on non-structural metrics, complete 80-condition/3-seed coverage, unconditional empty/`NaN` assertions on `control` `Pearson(Δ)` and `mean` `DRF`, and recomputed `1..12` rank permutations in `S0_S1_d14_strict_summary.{tsv,json}` alongside supporting `runs/` tables, and aligned `Figure S1`, `Figure S3`, and `Figure 2B` SVG layouts (`6/6 PASS`).

* * *

## Supplementary Note 2. Unrounded Values, Aggregation Scopes, and Figure S1

Under `v1.0.0` `strict_inner_isolation=True` (`data/manifests/t1a_d14/strict_inner_isolation/t1a_d14_strict_summary.tsv`), full-precision pooled-80 medians, macro-donor averages, uniform MSE, `Pearson(Δ)`, and condition-first `DRF` vs. `mean` follow ascending unrounded error:

- `ridge_delta`: pooled `DEG-WMSE = 0.189924`, macro `0.196865`, uniform `MSE = 0.165089`, `Pearson(Δ) = 0.254795`, `DRF = +0.264088` (`51/80 = 0.6375` positive), `D6` improvement share `67.64%`, descriptive `2^5` sign-flip vs. `mean` `p = 0.1875` (`mean_diff = −0.047677`), and vs. `additive` `3/5` donors (`D2`, `D4`, `D5`), `mean_diff = −0.005236`, Webb WCB 95% CI `[−0.0211, +0.0106]`, sign-flip `p = 0.6250`.
- `additive`: pooled `0.201969`, macro `0.202101`, uniform `MSE = 0.172368`, `Pearson(Δ) = 0.254795`, `DRF = +0.217416` (`52/80 = 0.6500` positive), `D6` share `80.93%`, `p = 0.25`.
- `mean` (`Uses test basal = No`): pooled `0.244888`, macro `0.244542`, uniform `MSE = 0.199610`, `Pearson(Δ) = 0.530049`, `DRF = 0.000000`.
- `embed_gene2vec`: pooled `0.316558`, macro `0.361398`, uniform `MSE = 0.182841`, `Pearson(Δ) = 0.209863`, `DRF = −0.392034`.
- `embed_geneformer_v1`: pooled `0.325460`, macro `0.360142`, uniform `MSE = 0.186098`, `Pearson(Δ) = 0.205738`, `DRF = −0.407199`.
- `rff_residual_pca`: pooled `0.329902`, macro `0.408362`, uniform `MSE = 0.232266`, `Pearson(Δ) = 0.231687`, `DRF = −0.443776`.
- `shuffle_gene2vec` / `shuffle_geneformer_v1`: pooled `0.333945` / `0.343080`, macro `0.385885` / `0.395395`.
- `random_gene2vec` / `random_geneformer_v1` (condition-first median across 3 seeds, then across 80 conditions for all metrics including DRF): pooled `DEG-WMSE = 0.344198 / 0.348302`, macro `0.394148 / 0.399324`, `DRF = −0.394097 / −0.390472` (`MSE DRF = +0.015822 / −0.001447`).
- `control` (`Uses test basal = Yes`): pooled `0.356449`, macro `0.425327`, uniform `MSE = 0.183455`, `DRF = −0.444273`.
- `C1_global_mean_delta` (`Uses test basal = Yes`, `runs/2026-11-09-i1-label-controls/`): pooled `0.360940`, macro `0.386751`, uniform `MSE = 0.201223`, `Pearson(Δ) = 0.170283`, `DRF = −0.503928`.
- `mlp_residual_pca`: pooled `0.453481`, macro `0.396870`, uniform `MSE = 0.406238`, `Pearson(Δ) = 0.317169`, `DRF = −0.567482`.

**Aggregation distinctions & sensitivity.** Pooled-80 medians treat all `80` `(cell_line × genotype × treatment)` condition rows equally (`D2=9, D3=19, D4=10, D5=18, D6=24`), whereas **donor macro-average** takes the unweighted mean of the five per-donor medians (`D2–D6`), and **five-/four-fold median-of-fold-medians** takes the median across donor medians (`0.224482` / `0.227186` for `mean`). Sensitivity checks (`mean_weighting_and_d6_ctrl_sensitivity.tsv`) confirm that switching `train_mean_by_genotype` from row-weighting to donor-equal weighting shifts `mean` pooled `0.244888 → 0.246571` (canonical weights) or `0.239681` (donor-equal weights) while preserving `ridge_delta < additive < mean` across canonical and donor-equal weighting under pooled training controls (`0.1899–0.1921 < 0.1945–0.2051 < 0.2397–0.2466`; note `prefer_line_in_train` was evaluated for `mean`/`additive`, not `ridge_delta`). B5 within-condition interpolated-duplicate calibration (`median_wmse_id = 0.038887`, `mean = 0.600`, `DRF = 0.927`, beats `mean` on `77/80 = 96.25%` conditions) uses a within-condition replicate target rather than LODO donor transfer.

![Figure S1. Held-out donor-level median DEG-WMSE scatter and within-donor IQR (Q25–Q75) under strict inner-fold isolation (ridge_delta and additive vs. mean baseline; full min–max ranges tabulated at right).](../figures/fig_t1a_donor_wmse_scatter.svg)

* * *

## Supplementary Note 3. `Geneformer V2-104M + LoRA` Full Cross-Run Audit

Table S1 contrasts the formal GPU `Geneformer V2-104M + LoRA` fine-tune (`d0c5ffb`) and same-seed reproduction (`e1574f7`, both `seed = 0`, evaluated on the shared outer-train HVG inner-CV mask) against deterministic linear references under identical condition aggregations (`runs/2026-11-13-s3c-104m-rescore/{summary,per_donor,direction}.tsv`).

**Table S1.** Multi-aggregation comparison of `Geneformer V2-104M + LoRA` runs (`n = 5` male donors; unranked historical GPU reference).

| Aggregation scope | 104M Formal (`d0c5ffb`) | 104M Rerun (`e1574f7`) | `mean` | `ridge_delta` (`v0.8.0`) | `additive` |
|---|---:|---:|---:|---:|---:|
| Pooled-80 median (`n = 80`) | 0.254207 | 0.236123 | 0.244888 | 0.194368 | 0.201969 |
| Donor macro-average (`D2–D6`) | 0.2320 | 0.2291 | 0.244542 | 0.201882 | 0.202101 |
| Five-fold median-of-medians | 0.213096 | 0.209370 | 0.224482 | 0.186141 | 0.191313 |
| Four-fold excl. D2 median-of-medians | 0.235473 | 0.220479 | 0.227186 | 0.201210 | 0.211068 |
| Pooled-80 median DRF vs. `mean` | +0.0379 | +0.0324 | 0.0000 | +0.2335 | +0.2174 |

*Audit findings:* (1) Cross-run rank vs. `mean` flips on pooled-80 (`0.2542 > 0.2449` vs. `0.2361 < 0.2449`) and diverges across commits/GPU nondeterminism on hyperparameter tuples (`rank, lr, epochs`) for D4/D5/D6; (2) D2 experienced a smoke run finishing 17:00 CST before the four-fold excl. D2 sensitivity rule was recorded, motivating four-fold co-reporting; (3) `Geneformer V2-104M` trails `ridge_delta` and `additive` across every matched aggregation; (4) `tokenize_profile` truncates after `max_len = 1024` in-vocab genes, omitting `60.3–63.3%` of DEG weight mass across folds (`0.1782` in-window vs. `0.2430` truncated four-fold excl. D2 WMSE); and (5) excluding `OSKM` (`n = 65` non-OSKM conditions in four-fold excl. D2) yields `104M = 0.2288`, `mean = 0.2278`, `ridge_delta = 0.1967`, `additive = 0.1996`.

* * *

## Supplementary Note 4. Historical DRF Gate (`τ=0.50, φ=0.90`), Replicate Check (`S3-A`), Power Simulation (`S3-B`), Clock/Identity Audits (`S3-D`), and File Index

### Historical gate, replicate reference (`S3-A`), and post-hoc grid (Figure S2)

Before removing test-profile DEG-weight leakage, a gate of `median DRF ≥ τ_DRF = 0.50` and `frac(DRF > 0) ≥ φ_DRF = 0.90` was frozen while leaky linear DRFs sat near `~0.80`. On the leak-free board, no tested LODO model reaches `τ=0.50 / φ=0.90` (strict `ridge_delta`: `0.2641 / 0.6375` (`51/80`); `additive`: `0.2174 / 0.6500` (`52/80`); `control`: `−0.4443 / 0.3500` (`28/80`)). To check whether `τ=0.50, φ=0.90` is attainable within `GSE325735`, audit **S3-A** (`runs/2026-11-13-s3a-drf/{summary,per_donor,gate_b_calibration}.tsv`) scored same-condition split pseudoreplicates (`76/80` with `n=2` libraries, `77/80` within one batch) under train-only HVG/DEG weights (Table S2). Because pseudoreplicate within-batch noise is artificially small, pseudoreplicates clear `0.94+` DRF on every donor, leaving `τ=0.50, φ=0.90` uninformative for discriminating cross-donor model performance. Note also that exploratory thresholds (`τ = 0.20, φ = 0.60`, highlighted by blue circles in Figure S2) were inspected strictly post-hoc and must not be used for pass/fail claims.

**Table S2.** Same-protocol pseudoreplicate reference (`REP`, S3-A) vs. LODO linear baselines (`v0.8.0` shared inner CV / `v1.0.0` strict inner isolation) per-donor median DRF and positive DRF fraction (`frac`).

| Donor | `n` | `REP` (within-condition split) | `additive` DRF | `ridge_delta` DRF (`v0.8.0`) | `ridge_delta` DRF (`v1.0.0` strict) |
|---|---:|---:|---:|---:|---:|
| `D2` | 9 | 0.9498 | +0.0836 | +0.1557 | +0.1557 |
| `D3` | 19 | 0.9521 | −0.3146 | −0.1888 | −0.1888 |
| `D4` | 10 | 0.9676 | −0.0589 | −0.0845 | −0.0845 |
| `D5` | 18 | 0.9637 | +0.1536 | +0.1560 | +0.2603 |
| `D6` | 24 | 0.9742 | +0.4850 | +0.4367 | +0.4367 |
| **Pooled (n=80)** | **80** | **0.9618 (frac 0.9875)** | **+0.2174 (frac 0.6500)** | **+0.2335 (frac 0.6125)** | **+0.2641 (frac 0.6375, 51/80)** |

![Figure S2. DRF pass-grid sensitivity across (τ, φ) on leak-free T1a scores, showing frozen historical gate (black square) and exploratory post-hoc grid (blue circle).](../figures/fig_drf_tau_phi_grid.svg)

### Donor-level design-power simulation (`S3-B`)

Using the empirical five-donor standard deviation of `ridge_delta − mean` (`σ = 0.073785`, `5,000` draws per sample size `N`, seed `0`; `runs/2026-11-13-s3b-power/{n_min,sigma_inputs,effective_n}.tsv`), design-power simulation **S3-B** evaluated sample sizes needed to achieve `80%` two-sided sign-flip / cluster power at `α = 0.05` (Table S3):

**Table S3.** Summary of donor-level design-power simulation (`S3-B`; `n = 5` floor is `2/32 = 0.0625`, `0%` power at `α = 0.05`).

| Target effect size `δ*` | Noise distribution | `N` for `≥80%` power | Achieved power | Notes |
|---|---|---:|---:|---|
| `δ* = 0.0245` (10% of `0.2445` mean) | Gaussian (`1×σ`) | 73 | 0.8056 | Reviewer-specified conservative target |
| `δ* = 0.0245` | Scaled `t_3` (`1×σ`) | 65 | 0.8030 | Heavy-tailed donor variance |
| `δ* = 0.0245` | Gaussian (`1.5×σ`) | 163 | ≥0.80 | Inflated heterogeneity check (`2×σ` > 200) |
| `δ* = 0.0427` (observed `v0.8.0` delta) | Gaussian / `t_3` | 25 / 21 | ≥0.80 | Optimistic empirical effect size |

### Pasta (`α=1.0`), RNAAgeCalc, identity gates, and OSKM check (`S3-D`)

Table S4 collects secondary transcriptomic-clock, public identity/senescence gate, and OSKM gate-validation (`S3-D`) metrics summarized outside the main tables. Note Pasta's fixed-`α = 1.0` LODO board uses train-donor basal mean as `control`, so its `control` row (`21.485`) is not comparable to Table 1 `control` (`Uses test basal = Yes`).

**Table S4.** Secondary transcriptomic clock (`Pasta` / `RNAAgeCalc`) and descriptive `GENESET-CANDIDATE` identity-gate / OSKM `S3-D` audit metrics (`n = 5` male donors, `80` conditions).

| Endpoint / Check | `mean` | `control` | `additive` | `ridge_delta` | Notes & Donor Inference |
|---|---:|---:|---:|---:|---|
| **Pasta** median `abs(Δage err)` (`α=1.0`, obs `−3.897`) | 17.323 | 21.485 | 12.443 | 11.878 | `additive−mean` WCB 95% CI `[−19.11, +4.27]`, `p=0.375`; `ridge−mean` `[−19.85, +4.46]`, `p=0.375` (`gene2vec`: `12.382`, CI `[−17.82, −0.44]`, `p=0.25`; `geneformer_v1`: `12.589`, CI `[−15.70, +0.66]`, `p=0.25`) |
| **Pasta** sign concordance | 0.725 | 0.688 | 0.675 | 0.675 | Agreement vs. observed `Δage` direction |
| **RNAAgeCalc** proxy median `abs(Δage err)` (obs `+2.080`) | 13.98 | 11.34 | 13.24 | 12.11 | Official counts check vs. CPM proxy (`n=24`): `r = 0.931`, `max abs(Δ) = 32.22 y`; both `additive/ridge` WCB CIs include `0` (`[−7.69, 7.25]` / `[−8.77, 6.35]`); `ctrl` sign concord `0.563` vs `add/ridge` `0.338` |
| **MSigDB C8** ID pass rate (obs `0.575`) | 0.550 | 0.763 | 0.663 | 0.663 | Pred-vs-obs ID MCC: `add/ridge ≈ 0.62`, `mean = 0.646`, `control = 0.174` (degenerate basal proximity) |
| **SenMayo** SEN-UP rate (obs `0.450`) | — | — | 0.300 | 0.300 | SEN-UP MCC `≈ 0.29` |
| **S3-D** OSKM ID-gate audit (observed profiles) | — | — | — | — | Sens `0.6098` (CI `0.445–0.758` < `0.80`), Spec `0.7692` (CI `0.607–0.889` < `0.90`), LOO ctrl FPR `0.400` (`8/20 > 0.05` cap); all 7 OSKM call ID-FAIL; descriptive only |

*Manifest index:* Core `v1.0.0` outputs reside in `data/manifests/t1a_d14/strict_inner_isolation/` (`t1a_d14_strict_summary.tsv`, `t1a_d14_strict_per_condition.tsv`, `strict_inner_isolation_compare.tsv`, `strict_inner_isolation_compare.json`, `S0_S1_d14_strict_summary.{tsv,json}`, `mean_weighting_and_d6_ctrl_sensitivity.tsv`, `t1a_d14_strict_bundle.json`), auxiliary audits in `runs/` (`2026-11-09-leak-isolation/`, `2026-11-09-i1-label-controls/`, `2026-11-09-i1-label-controls-c2b-fix/summary.tsv`, `2026-11-13-s3a-drf/`, `2026-11-13-s3b-power/`, `2026-11-13-s3c-104m-rescore/`, `2026-11-16-s3e-dual-clock/`), and `SHA256SUMS_v1.0.0.txt` under `docs/papers/rejuvbench/v1.0.0-frozen/`.

* * *

## Supplementary Note 5. Legacy (Superseded) Boards

Pre-leak-free pooled-HVG and test-weighted results are archived solely as a provenance audit trail and must never be compared quantitatively against `v1.0.0` LODO metrics (`Table S5`).

**Table S5.** Legacy pre-leak-free pooled-HVG / fixed-`α` and legacy `S0`/`S1` audit rows (superseded by `v1.0.0`).

| Recipe / Table | `mean` | `control` | `additive` | `ridge_delta` | `embed_gene2vec` | `embed_geneformer_v1` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Legacy pooled-HVG nested CV | 1.361 | — | 0.287 | 0.289 | 0.291 | 0.291 | Cell G1/G2; test-profile DEG weights inflate `mean` |
| Legacy fixed-`α` pooled-HVG | 1.361 | 1.588 | 0.287 | 0.276 | 0.294 | 0.291 | Non-nested `α` |
| Legacy `S0` (`n=80`) / `S1` (`n=71`) | 1.361 / 1.417 | 1.588 / 1.657 | 0.287 / 0.269 | 0.276 / 0.269 | 0.294 / 0.286 | 0.291 / 0.287 | Superseded; clean `S0`/`S1` is in main `Table 4` |

* * *

## Supplementary Note 6. License Tracking, Excluded Models, and External `T3` Sengstack Panel

**Table S6.** Licensing posture and scope disposition for third-party perturbation models (`Not run` models never had weights downloaded or executed in-house).

| Model | License / Agreement | Disposition in `v1.0.0` | Technical / Scope Reason |
|---|---|---|---|
| `Gene2vec`[^gene2vec] / `Geneformer V1`[^geneformer] | Permissive (`MIT` / `Apache-2.0`) | Evaluated (Table 1) | Frozen gene embeddings + linear ridge decoder |
| `Geneformer V2-104M`[^geneformer-v2] | Permissive (`Apache-2.0`) | Historical LoRA fine-tune (`Table S1`) | Unstable vs. `mean`, `max_len=1024` truncates 60–63% DEG mass |
| `scGPT`[^scgpt] / `UCE`[^uce] / `scFoundation`[^scfoundation] | Unspecified / `CC-BY-NC-ND` / Non-commercial `MODEL_LICENSE` | Cite-only (not run) | Weights not downloaded absent commercial clearance |
| `Arc State`[^state] | `MODEL_LICENSE` Non-Commercial | Cite-only (not run) | Eligible via blinded self-submission using `validate.py` |
| `GEARS`[^gears] / `PRnet`[^prnet] / `CPA`[^cpa] | `MIT` / `Apache-2.0` / `BSD-3` | Not integrated | `GEARS` single-cell low-n incompatible; `PRnet` chemical-only; `CPA` underdetermined at `n = 56–71` outer bulk means |

**External `T3` Sengstack Perturb-seq panel & exploratory `T2-L` longitudinal biopsy pairs (`Table S7`):** Evaluation rules for Sengstack Perturb-seq (`CC BY 4.0`, `doi:10.6084/m9.figshare.30898748`, `exp3_merged_not_normalized.h5ad`)—`C1` (hit median Pearson vs. rejuvenation axis `> 0` and non-targeting control `≤ 0`) and `C2` (empirical fraction of random signatures beating hit `≤ 0.05`)—were locked prior to download (`d610f3d`). Observed hit median correlation is **0.291**, passing `C1` literally but failing `C2` (`frac(random ≥ hit) ≈ 0.34`, far short of 95% clearance), rendering `T3` **inconclusive** (single neonatal donor; Phase-2 requires joint `C1 ∧ C2`). Factors cited serve strictly as methodological controls (`WO2024073370` / `US20260092258A1`).

**Table S7.** External `T3` Sengstack Perturb-seq control metrics and exploratory `T2-L` longitudinal biopsy pair status.

| Panel / Pair | Scope & Identifiers | Metric / Result | Disposition |
|---|---|---|---|
| `T3` Sengstack Perturb-seq (`C1` / `C2`) | `figshare 30898748`, neonatal donor | `EZH2_CRA +0.458`, `E2F3_CRA +0.554`, `STAT3_CRI +0.124`, `ZFX_CRI −0.313` (hit med `+0.291`, NT `−0.198`) | `C1` literal pass, `C2` fail (`p ≈ 0.34`) → **inconclusive** |
| `T2-L` `D6` longitudinal biopsy pair | `AG06294A` (`65 y`) vs. `AG09697` (`67 y`) | Observed shared-pert Pasta `Δage` median `−9.73 y` | Reflects perturbation effect, not biopsy aging (not scored) |
| `T2-L` `D2–D5` & `GSE113957` pairs | Sister basal biopsies / 5 Fleischer pairs | Basal pairs confounded by culture history; Fleischer outside T1a | Future validation-only work (not run) |

* * *

## Supplementary Note 7. Post-Hoc DRF Sensitivity Thresholds

As shown in **Figure S2** (`data/manifests/t1a_d14/drf_tau_phi_pass_grid.tsv`), selecting `τ = 0.20, φ = 0.60` after inspecting leak-free scores separates `ridge_delta` and `additive` from `control`, `embed_gene2vec`, and `mlp_residual_pca`. Because those thresholds were chosen post-hoc (`d15-drf-posthoc-sensitivity-v0.1.md`), `v1.0.0` treats them strictly as non-confirmatory sensitivity exploration.

* * *

## Supplementary Note 8. Three-Layer Independent Reproduction Log

Verification is organized cleanly into three public layers (`README-public-v1.0.0.md`):

1. **Layer 1 (Strictly Zero-Network Offline, Zero `third_party/`):**
   - `python3 scripts/regenerate_figures.py --check` verifies `6/6` deterministic SVG SHA-256 checksums (`fig_t1a_donor_wmse_scatter.svg` caption refreshed for `v1.0.0`; `fig_t1b_eta2_pc1.svg` and `fig_main2_donor_and_metric_divergence.svg` updated in `v0.9.1`; all 6 remain 100% pure-stdlib deterministic).
   - `PYTHONPATH=code pytest code/tests` executes all core, condition-first multi-seed DRF, fail-closed Layer 1 negative-control (including fake `S0/S1` rank match, missing seed row, and non-finite metric checks), and submission-validator tests (`third_party/`-dependent tests skip cleanly via `pytest.mark.skipif`).
   - `PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --verify-manifests-only` executes fail-closed checks on `strict_inner_isolation/` (all 12 methods × 80 conditions, full 3-seed coverage, macro-averages, `51/80 = 0.6375` positive DRF share, `ridge vs mean` `p = 0.1875`, `ridge vs additive` `3/5` donors / `mean_diff = −0.005236` / `p = 0.6250`, strict 12-method `S0/S1` recomputed `1..12` ranks in both `.tsv` and `.json`), legacy `v0.8.0` manifests, both preflight validator self-checks, and supporting `runs/` tables (`S3-A`, `S3-B`, `S3-C`, `c2b-fix`).
2. **Layer 2 (HTTPS Raw GEO Fetch + Offline CPU Recompute):**
   - `python3 scripts/fetch_gse325735.py` explicitly downloads `GSE325735_human_raw_counts.txt.gz` (~26 MB over HTTPS from NCBI GEO) and verifies its SHA-256 (`8f1d726665a18a0f92285d790014077953be1e0733c93efc92939a1c4090046d`) alongside bundled `data/geo/GSE325735_sample_meta.tsv`.
   - `PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --core-only` deterministically recomputes `control`, `mean`, `additive`, and `ridge_delta` from raw counts under `strict_inner_isolation=True` (`atol = 1e-6`, no `third_party/` assets required); `--core-only --legacy-shared-inner-cv` checks against `v0.8.0` manifests.
3. **Layer 3 (Optional Third-Party Assets):**
   - With pinned upstream assets supplied under `third_party/`, `PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --atol-pasta 5e-3 --atol-stochastic 1e-2` reproduces embeddings, shuffles/random seeds, PCA-residual baselines (`rff_residual_pca` exhibits known `macOS arm64` vs. `Linux x86_64` BLAS SVD sign variance), and frozen `Pasta` deltas (`macOS arm64` vs. `Linux x86_64` float32 rank-tie tolerance `5e-3`, measured diff `≤ 2.79e-4`). Single-threaded BLAS env pins (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`) are applied by default.

* * *

## Supplementary Note 9. Extended Positioning Matrix, Donor Census, Label Controls, Exploratory Tasks (`T1b`, `T2*`, `T2-L`), and Mathematical Definitions

**Table S8.** Positioning of RejuvBench relative to recent cellular perturbation and aging-rejuvenation benchmarks.

| Benchmark / Study | Holdout Axis | Age Readout | Identity Gate | Public Fibroblast Rejuvenation Panels |
|---|---|---|---|---|
| Shift NBT 2026[^shift-nbt] | Genes / panels in-context | No | No | No |
| Arc VCC 2026[^vcc2026] | Cell lines across tissues (CRISPRi) | No | No | No |
| PerturBench[^perturbench] | Gene / combination | No | No | No |
| HyperMap[^hypermap] | iPSC donor LODO (test donor supplies few perturbed seeds) | No | No | No |
| scArchon[^scarchon] | Patient holdout (drug perturbations) | No | No | No |
| CellFlow PBMC[^cellflow] | Cross-donor PBMC cytokines | No | No | No |
| VCBench[^vcbench] | Unseen lines/donors, novel perts, cross-study | No | No | No |
| **RejuvBench v1.0.0** | **Human dermal fibroblast donor LODO (basal-only test input)** | **Pasta + RNAAgeCalc dual clock** | **Descriptive C8 / SenMayo** | **Yes (`GSE325735`, `GSE165180`, `GSE297234`, Sengstack); linear + embed baselines** |

**Table S9.** Primary **T1a** `GSE325735` donor cluster census (`D2–D6`; all expression-called male; total `80` `(cell_line × genotype × treatment)` shared-panel conditions across `HDAC1` `8`, `OGT` `9`, `OSKM` `7`, `PPP1CB` `9`, `RNASEL` `8`, `SIRT1` `9`, `SLC2A13` `9`, `SRSF1` `12`, `WDTC1` `9`; median replicates per condition `2`, range `2–6`).

| Donor Cluster | Coriell Line(s) | Chronological Age (y) | Expr. Sex | Total Libs | Shared-Panel Libs | Ctrl Libs | Shared Conditions (`n`) |
|---|---|---:|---|---:|---:|---:|---:|
| `D2` | `AG12587` | 69 | M | 23 | 18 | 5 | 9 |
| `D3` | `AG12657` | 55 | M | 273 | 74 | 33 | 19 |
| `D4` | `AG13369` | 68 | M | 35 | 24 | 9 | 10 |
| `D5` | `AG16359` | 79 | M | 271 | 68 | 37 | 18 |
| `D6` | `AG06294A`, `AG09697` | 65–67 | M | 169 | 48 | 15 | 24 |

**Table S10.** Perturbation-identity (`C1`, `C4`, `C3`, `D1`, `C2a/C2b` 20-seed medians; `runs/2026-11-09-i1-label-controls/` and canonical `runs/2026-11-09-i1-label-controls-c2b-fix/summary.tsv` for `C2b`) and strict inner-isolation per-donor `DEG-WMSE` (`t1a_d14_strict_per_condition.tsv`).

| Method | Pooled DEG-WMSE | Four-Fold (excl. D2) | Macro DEG-WMSE | Pearson(Δ) | `D2` / `D3` / `D4` / `D5` / `D6` Median DEG-WMSE |
|---|---:|---:|---:|---:|---|
| `ridge_delta` (strict) | 0.1899 | — | 0.1969 | 0.2548 | `0.1724 / 0.2694 / 0.2163 / 0.1611 / 0.1652` |
| `additive` (strict) | 0.2020 | 0.2111 | 0.2021 | 0.2548 | `0.1858 / 0.2479 / 0.2308 / 0.1913 / 0.1547` |
| `mean` (no test basal) | 0.2449 | 0.2272 | 0.2445 | 0.5300 | `0.2245 / 0.2351 / 0.2193 / 0.2174 / 0.3264` |
| `control` (test basal only) | 0.3564 | — | 0.4253 | — | `0.4173 / 0.5057 / 0.6871 / 0.3289 / 0.1876` |
| `C1_global_mean_delta` | 0.3609 | 0.3916 | 0.3868 | 0.1703 | `0.3596 / 0.4462 / 0.5610 / 0.3370 / 0.2299` |
| `C4_scaled_global_delta` | 0.3673 | 0.3856 | 0.3860 | 0.1703 | — |
| `C3_covariate_only` | 0.3800 | 0.3882 | 0.3998 | 0.1754 | — |
| `D1_basal_shift_only` | 0.4555 | 0.5420 | 0.5598 | 0.3073 | — (`Pearson(Δ)` D2–D6: `0.386/0.399/0.608/0.184/0.291`) |
| `C2a_test_shuffle` (`add / ridge / 104M`) | `0.4300 / 0.4312 / 0.3695` | `0.4183 / 0.4068 / 0.3597` | `0.4698 / 0.4472 / 0.3746` | `0.1064 / 0.1064 / 0.1240` | Degrades `5/5` donors & `20/20` seeds vs. unpermuted |
| `C2b_train_shuffle` (`add / ridge`) | `0.3606 / 0.3542` | `0.3853 / 0.3813` | `0.3588 / 0.3924` | `0.1583 / 0.1583` | Degrades `5/5` donors & `20/20` seeds vs. unpermuted (`c2b-fix`) |

*Metric definitions & implementation nuances:* For condition `c` over outer train-fold top-5000 HVG genes `G`, `DEG-WMSE_c = sum_{g in G} w_g (y_hat_{c,g} − y_{c,g})^2 / sum_{g in G} w_g`, where `w_g` is the squared min-max-normalized absolute **cross-perturbation standardized contrast score** \(z_{p,g} = (\bar{x}_{p,g} - \mu_{-p,g}) / \max(s_{-p,g} / \sqrt{n_{-p}}, 10^{-8})\) computed exclusively from outer training donors (`_welch_t` legacy internal helper in `code/rejuvbench/{t1a_eval,leak_free}.py`, excluding target within-perturbation variance rather than a classical two-sample Welch's t-test; `_fit_pca` uses inner-train only inside `inner_train`). Gene-wise ridge multiplies each perturbation's training mean delta vector `Δ_bar(p)` by `n_p / (n_p + α)`. Two minor implementation conventions are quantified in `mean_weighting_and_d6_ctrl_sensitivity.tsv`: (i) `train_mean_by_genotype` row-weights conditions rather than donor-equal weighting (`mean` shifts `0.244888 → 0.246571` under canonical weights or `0.239681` under donor-equal weights, preserving `ridge_delta < additive < mean` across the tested weighting variants under pooled training controls); and (ii) `_mean_delta` / `_build_xy` call `_match_ctrl(df, donor)` without `prefer_line` (pooling `D6` controls `AG06294A`/`AG09697`, RMS diff `0.2141–0.4283` vs. per-line controls) while test scoring passes `prefer_line` (recomputing `additive` with `prefer_line_in_train` shifts row-weighted `additive` `0.201969 → 0.194518`, remaining above canonical pooled-control `ridge_delta = 0.189924`; `mean` uses no training controls, and `ridge_delta` was not rerun under `prefer_line_in_train`).

### Exploratory tasks (`T1b`, `T2*`, `T2-L`) and Figures S3–S4

In Gill `GSE165180` (`T1b` / `T2c`, `Log2_RPM`, `214` samples across `35,719` intersected genes, Figures S3–S4), `PC1` captures `96.5%` of total expression variance (`PC2 = 1.9%`), driven predominantly by reprogramming arm (`η²(arm) = 0.712`, `R² = 0.712`) rather than biological donor variance (`η²(donor) = 0.411` marginal; within-arm `η²(donor|Sendai) = 0.046`, `η²(donor|MPTR) = 0.007`), with only `3` `MPTR` donors and non-aligned timelines vs. `T1a`. `T2a` (`D5` aged 79 held out) and `T2b` (`≥90` rapamycin bin) remain single-donor test splits; `T2-L` longitudinal biopsy pairs (`Table S7`) remain un-scored future work.

![Figure S3. T1b Gill Log2_RPM PC1 variance decomposition (η² by arm vs. within-arm donor), supporting exploratory demotion.](../figures/fig_t1b_eta2_pc1.svg)

![Figure S4. T1b Gill Log2_RPM PCA projection (PC1 vs. PC2) colored by reprogramming arm (Sendai n=124 vs. MPTR n=90).](../figures/fig_t1b_pca_pc1_pc2.svg)

* * *

## Supplementary Note 10. Complete `2×2×2` Leakage Ablation and Strict Inner-Fold Isolation Comparison

**Table S11.** Complete `2×2×2` leakage factorial crossing HVG scope (`H`), outer weighting (`W`), and inner-CV `α` selection (`A`) on `T1a` (`runs/2026-11-09-leak-isolation/summary.tsv`, `n = 80` conditions). Ranks list `mean / additive / ridge_delta` (`1` = lowest error).

| Cell | HVG Scope (`H`) | Weight Source (`W`) | Inner `α` Criterion (`A`) | Pooled DEG-WMSE (`mean / add / ridge`) | Ranks (`mean / add / ridge`) | Uniform MSE (`mean / add / ridge`) |
|---|---|---|---|---|---|---|
| `G1` | pooled | test | uniform MSE | 1.3609 / 0.2867 / 0.2894 | 3 / 1 / 2 | 0.2134 / 0.1758 / 0.1743 |
| `G2` | pooled | test | DEG-WMSE | 1.3609 / 0.2867 / 0.2770 | 3 / 2 / 1 | 0.2134 / 0.1758 / 0.1670 |
| `G3` | pooled | train | uniform MSE | 0.2584 / 0.2094 / 0.2599 | 2 / 1 / 3 | 0.2134 / 0.1758 / 0.1743 |
| `G4` | pooled | train | DEG-WMSE | 0.2584 / 0.2094 / 0.2000 | 3 / 2 / 1 | 0.2134 / 0.1758 / 0.1670 |
| `G5` | per-fold | test | uniform MSE | 1.1441 / 0.2590 / 0.2850 | 3 / 1 / 2 | 0.1996 / 0.1724 / 0.1757 |
| `G6` | per-fold | test | DEG-WMSE | 1.1441 / 0.2590 / 0.2541 | 3 / 2 / 1 | 0.1996 / 0.1724 / 0.1658 |
| `G7` | per-fold | train | uniform MSE | 0.2449 / 0.2020 / 0.2871 | 2 / 1 / 3 | 0.1996 / 0.1724 / 0.1757 |
| `G8` | per-fold | train | DEG-WMSE | **0.2449 / 0.2020 / 0.1944** | 3 / 2 / 1 | 0.1996 / 0.1724 / 0.1658 |

**Table S12.** Full 12-method strict inner-fold isolation Before-vs.-After audit (`data/manifests/t1a_d14/strict_inner_isolation/strict_inner_isolation_compare.tsv`; `macOS arm64`, Python 3.14.9 / NumPy 2.5.5, single-threaded BLAS, seed 0).

| Method | `v0.8.0` Pooled (Rank) | Shared Inner-CV Before (Rank) | Strict Inner-Fold After (Rank) | Before / After Macro DEG-WMSE | Strict Pearson(Δ) | Mechanism / Hyperparameter Shift |
|---|---:|---:|---:|---|---:|---|
| `ridge_delta` | 0.194368 (1) | 0.194368 (1) | **0.189924 (1)** | 0.201882 / **0.196865** | 0.254795 | Fold `D5` inner `α: 0.1 → 1.0`; D6 share `75.6% → 67.6%`; `p = 0.1875` |
| `additive` | 0.201969 (2) | 0.201969 (2) | **0.201969 (2)** | 0.202101 / 0.202101 | 0.254795 | Deterministic; no inner HP or PCA |
| `mean` | 0.244888 (3) | 0.244888 (3) | **0.244888 (3)** | 0.244542 / 0.244542 | 0.530049 | Deterministic; no inner HP or PCA |
| `embed_gene2vec` | 0.316558 (4) | 0.316558 (4) | **0.316558 (4)** | 0.361716 / 0.361398 | 0.209863 | Inner `α` shifts on `D2` (`10→0.1`) & `D6` (`10→1.0`) |
| `embed_geneformer_v1` | 0.325460 (5) | 0.325460 (5) | **0.325460 (5)** | 0.359522 / 0.360142 | 0.205738 | Inner `α` shifts on `D2` (`10→0.1`) & `D6` (`10→1.0`) |
| `rff_residual_pca` | 0.436019 (12) | 0.370507 (12) | **0.329902 (6)** | 0.452315 / 0.408362 | 0.231687 | Joint inner HVG/PCA shift alters RFF HP across `D2–D5` |
| `shuffle_gene2vec` | 0.333945 (6) | 0.333945 (6) | **0.333945 (7)** | 0.385643 / 0.385885 | 0.159385 | `D2` inner `α` shifts |
| `shuffle_geneformer_v1` | 0.343080 (7) | 0.343080 (8) | **0.343080 (8)** | 0.395191 / 0.395395 | 0.126042 | `D2` inner `α: 1.0→0.01` |
| `random_gene2vec` | 0.344198 (8) | 0.344198 (9) | **0.344198 (9)** | 0.392701 / 0.394148 | 0.140827 | 3-seed condition-first median |
| `random_geneformer_v1` | 0.348301 (9) | 0.348302 (10) | **0.348302 (10)** | 0.395245 / 0.399324 | 0.129020 | 3-seed condition-first median |
| `control` | 0.356449 (10) | 0.356449 (11) | **0.356449 (11)** | 0.425327 / 0.425327 | — | Deterministic baseline |
| `mlp_residual_pca` | 0.435965 (11) | 0.340699 (7) | **0.453481 (12)** | 0.315862 / 0.396870 | 0.317169 | Joint inner HVG/PCA shift + `80`/`200` epoch sensitivity |

* * *

## Supplementary Note 11. AI-Assisted Research Workflow Disclosure

This note documents the human-led multi-agent research and auditing workflow referenced in Methods §7.5. **Author authority and non-authorship:** Consistent with ICMJE and bioRxiv/medRxiv AI policies, no AI tool is listed as an author; Chuan Yu set the scientific direction, approved every experimental split, inspected figures, audited citations, and accepts sole responsibility for releases and manuscript claims.

**Table S13.** Functional agent separation, oversight constraints, and key recorded methodology cases (October–December 2026).

| Role / Tool | Assigned Function & Oversight Constraint | Recorded Process Verification & Methodology Lessons |
|---|---|---|
| Human author (Chuan Yu) | Sole decision maker for merges, splits, releases, compute spend, and manuscript claims | Signed deterministic zero-generative-AI figure confirmation (2026-12-03); approved strict inner-fold isolation, continuous `v0.9.0` reporting, `v0.9.1` major-revision hardening, `v0.9.2` precision/auditor hardening, and `v1.0.0` public release (`NaN` empty-field assertions + `prefer_line` phrasing cleanup + clean public repo & Zenodo DOI) |
| Coordination & modeling agents (`Antigravity CLI` / `Claude Code CLI`) | Branch-isolated task execution, manifest generation, deterministic SVG code (`regenerate_figures.py`) | Never authorized to self-merge, modify evaluation mirrors unilaterally, or fabricate missing metadata; numbers verified from disk rather than chat |
| Read-only audit reviewers (`Codex CLI` `gpt-6.1-sol` + `Gemini`) | Independent leakage, license, and math audits (`codex exec --sandbox read-only`) | Detected original test-profile DEG-weight leak (triggering `2×2×2` audit), Cellosaurus duplicate line consolidation (`D6 = AG06294A + AG09697`), C2b inner-loop scoring fix (`c2b-fix`), bootstrap row-vs-entity leakage (`PR #38`), and `v0.8.1` nested inner-fold HVG/PCA isolation (`strict_inner_isolation=True`) |

**Deterministic figure provenance:** All six figures (`Figures 1–2` and `Figures S1–S4`) are generated programmatically in standard-library Python (`scripts/regenerate_figures.py`) directly from committed `data/manifests/` and `runs/` TSV/JSON files with zero generative-AI tooling.

* * *

## References

[^ahlmann2025]: Ahlmann-Eltze C, Huber W, Anders S. *Nat Methods.* 2025;22(8):1657–1661. doi:10.1038/s41592-025-02772-6
[^shift-nbt]: Miller HE, et al. *Nat Biotechnol.* 2026. doi:10.1038/s41587-026-03307-w
[^gene2vec]: Du J, et al. *BMC Genomics.* 2019;20(Suppl 1):82. doi:10.1186/s12864-018-5370-x
[^geneformer]: Theodoris CV, et al. *Nature.* 2023;618(7965):616–624. doi:10.1038/s41586-023-06139-9
[^geneformer-v2]: Chen H, Venkatesh MS, et al. *Nat Comput Sci.* 2026;6(5):450–463. doi:10.1038/s43588-026-00972-4
[^cpa]: Lotfollahi M, et al. *Mol Syst Biol.* 2023;19(6):MSB202211517. doi:10.15252/msb.202211517
[^gears]: Roohani Y, Huang K, Leskovec J. *Nat Biotechnol.* 2024;42(6):927–935. doi:10.1038/s41587-023-01905-6
[^scgpt]: Cui H, et al. *Nat Methods.* 2024;21(8):1470–1480. doi:10.1038/s41592-024-02201-0
[^uce]: Rosen Y, et al. *Nature.* 2026;656(8126):183–191. doi:10.1038/s41586-026-10689-z
[^scfoundation]: Hao M, et al. *Nat Methods.* 2024;21(8):1481–1491. doi:10.1038/s41592-024-02305-7
[^prnet]: Qi X, et al. *Nat Commun.* 2024;15(1):9256. doi:10.1038/s41467-024-53457-1
[^vcc2026]: Adduri A, et al. *Cell.* 2026;189(19):5827–5830. doi:10.1016/j.cell.2026.08.004
[^state]: Adduri AK, et al. *Cell.* 2026;189(19):5914–5931.e20. doi:10.1016/j.cell.2026.07.052
[^perturbench]: Wu Y, et al. *Adv Neural Inf Process Syst* 38 (NeurIPS 2025):106937–106977. doi:10.52202/085713-3225
[^hypermap]: Dhaka B, Gao J, Ideker T. bioRxiv 2026. doi:10.64898/2026.04.23.720505
[^scarchon]: Radig J, et al. *Genome Biol.* 2026;27(1):162. doi:10.1186/s13059-026-04104-z
[^cellflow]: CellFlow PBMC documentation. https://cellflow.readthedocs.io/en/stable/notebooks/100_pbmc.html
[^vcbench]: Mao X, et al. *arXiv:2604.27646* v2 (2026). https://arxiv.org/abs/2604.27646
