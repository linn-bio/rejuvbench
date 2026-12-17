# RejuvBench: A Leakage-Audited, Donor-Held-Out Perturbation Benchmark for Transcriptomic Rejuvenation Modeling

**Chuan Yu**
ORCID: 0000-0001-6269-064X
Linn Bio, Guiyang, China
Correspondence: angelo@linn.bio

## Abstract

Predicting how genetic perturbations reshape the transcriptome of an unseen human donor is central to computational cellular rejuvenation, yet open primary human dermal fibroblast benchmarks have lacked donor-held-out leakage audits, calibrated negative references, and reproducible baselines. We introduce **RejuvBench v1.0.0**, a leakage-audited evaluation protocol and five-donor (**n = 5** male donors, aged 55–79; **80** shared perturbation conditions across 9 overexpression interventions including OSKM and SRSF1) benchmark on public *Homo sapiens* GSE325735 RNA-seq profiles. Our 2×2×2 factorial audit separates these effects cleanly: holding HVG scope fixed, test-profile weight leakage inflates `mean` error **4.67×–5.27×** (1.1441 to 0.2449 per-fold; 1.3609 to 0.2584 pooled), switching from pooled to per-fold HVGs accounts for the remaining magnitude drop in `mean` (0.2584 to 0.2449), and inner hyperparameter criteria affect only tuned models such as `ridge_delta`. Under `v1.0.0` strict nested inner-fold isolation, `ridge_delta` achieves pooled median contrast-weighted MSE (DEG-WMSE) **0.1899** (donor macro-average **0.1969**; **DRF = +0.264** vs. training `mean`), followed by `additive` (**0.2020**; macro **0.2021**; **DRF = +0.217**), basal-free training `mean` (**0.2449**; macro **0.2445**; **Pearson(Δ) = 0.530** vs. **0.255**), test-basal `control` (**0.3564**; macro **0.4253**), and `C1_global_mean_delta` (**0.3609**). Frozen embeddings (**0.3166–0.3255**), L2-regularized PCA predictors (**0.3299–0.4535**), and a Geneformer V2-104M LoRA fine-tune fail to reliably beat linear references. Across donors, `ridge_delta` beats `mean` in **4/5** donors (`D6`: **67.6%** of gain; exact two-sided sign-flip **p = 0.1875**) and `additive` in **3/5** (`mean_diff = −0.0052`, **p = 0.6250**), establishing a conservative exploratory methodological baseline.

**Keywords:** donor-held-out perturbation prediction; leave-one-donor-out; leakage audit; transcriptomic rejuvenation; dermal fibroblasts; calibrated baselines; reproducibility

* * *

## 1. Introduction

Computational cellular rejuvenation aims to predict how genetic or chemical perturbations shift aged primary human cells toward a youthful transcriptional state while preserving cell-type identity. Recent empirical studies have mapped candidate reprogramming interventions—including transient maturation-phase reprogramming, partial OSKM expression, and single-factor screens—in human dermal fibroblasts and other somatic lineages[^plesa][^sengstack][^lu][^gill]. At the same time, perturbation-response benchmarking in general cell biology has demonstrated that deep generative or transformer predictors frequently fail to beat simple linear or mean baselines under standard error metrics[^ahlmann2025], while calibrated dynamic-range metrics can reveal signal hidden by poorly scaled comparisons[^shift-nbt][^mejia]. Large virtual-cell challenges such as the Arc Virtual Cell Challenge 2026 emphasize zero-shot generalization across immortalized or multi-tissue cell lines[^vcc2026], leaving **donor-held-out** generalization in primary human aging cells comparatively under-specified.

Three methodological gaps motivate **RejuvBench**:

1. **Unseen human donor transfer with leakage control.** Holding out random perturbations or genes within an isogenic line tests a different inductive problem from predicting an unseen primary donor's response from its unperturbed baseline alone[^hypermap][^scarchon][^cellflow][^vcbench]. Without strict isolation of gene selection, differentially expressed gene (DEG) weighting, and inner cross-validation (CV) projections, target leakage can invert rankings.
2. **Continuous multi-metric calibration and test-basal accounting.** Single metrics obscure failure modes: uniform MSE dilutes perturbation-responsive genes, `Pearson(Δ)` correlates spuriously with baseline shift, and predictors reading a test donor's basal profile (`control`, `C1_global_mean_delta`, `additive`, `ridge_delta`) operate under a different contract than basal-free training `mean`.
3. **Transparent biological endpoints and reproducible workflows.** Aging clocks such as Pasta[^pasta] and RNAAgeCalc[^rnaage] provide model-independent biological readouts[^computage], yet cross-cohort clocks yield divergent rankings[^kwon][^trace]. Benchmark claims require deterministic, verifiable workflows rather than unpinned scripts.

RejuvBench provides a **leakage-audited protocol and cautionary five-donor study** built solely on public RNA-seq data:

- **Leakage and inner-fold isolation audit.** We decompose a leaky legacy protocol versus leak-free leave-one-donor-out (LODO) evaluation via a 2×2×2 factorial ablation (HVG scope × DEG contrast weight source × inner α criterion) and enforce strict inner-fold HVG/PCA isolation (`strict_inner_isolation=True` default in `v1.0.0`; Figure 1, Table 2).
- **Donor-held-out T1a evaluation with asymmetric negative references.** Under strict LODO on *Homo sapiens* GSE325735 (`n = 5` male donors, 80 conditions), we benchmark 12 core methods alongside basal-free `mean`, test-basal `control`, `C1_global_mean_delta`, label permutations, and a Geneformer V2-104M LoRA fine-tune across pooled, macro-donor, and metric-divergent views (Table 1, Figure 2).
- **Open three-layer deterministic reproducibility.** We provide pure-stdlib SVG scripts (`6/6` byte-exact), preflight validation, offline manifest/raw-count recomputation, dual-clock discordance audits (Table 3), and contamination stratification (`S0` vs. `S1`, Table 4).

* * *

## 2. Related Work

### 2.1 Perturbation benchmarks, baselines, and metric calibration

Ahlmann-Eltze, Huber & Anders[^ahlmann2025] showed that deep perturbation models often fail to beat simple linear or additive baselines, motivating `additive` and regularized linear predictors (`ridge_delta`) as primary contenders. Miller, Mejia, et al.[^shift-nbt] introduced dynamic range fraction (DRF) calibration anchored between a negative baseline and an interpolated-duplicate positive control, while Mejia et al.[^mejia] formalized DEG-weighted error (`DEG-WMSE`) and weighted `R²_Δ` to emphasize responsive transcripts. PerturBench[^perturbench] and Systema[^systema] likewise show uncalibrated Euclidean metrics reward mean-shift shortcuts over perturbation specificity. RejuvBench adopts calibrated `DEG-WMSE` and continuous DRF for primary fibroblasts, deferring rank-based retrieval metrics pending IP/licensing review.

### 2.2 Virtual-cell models and cross-context generalization

Single-cell foundation models—Geneformer (V1[^geneformer], V2-104M[^geneformer-v2]), scGPT[^scgpt], UCE[^uce], scFoundation[^scfoundation], and Arc State[^state]—and perturbation generators CPA[^cpa], GEARS[^gears], and PRnet[^prnet] target cross-context generalization. Recent benchmarks including Arc Virtual Cell Challenge 2026[^vcc2026][^vcc2026-wrapup], scArchon[^scarchon], VCBench[^vcbench], HyperMap[^hypermap], Huang et al.[^huang], and CellFlow PBMC[^cellflow] examine cell-line, drug, or immune-donor transfer under distinct contracts (e.g., HyperMap uses few held-out donor perturbed cells). Here, RejuvBench tests bulk *Homo sapiens* dermal fibroblast overexpression where **all perturbations appear in training** and the **held-out donor supplies only its unperturbed baseline** (Table S8; §3.2). Restricted checkpoints (`scGPT`, `UCE`, `scFoundation`, `State`) were excluded absent commercial clearance and remain eligible via external self-submission.

### 2.3 Fibroblast rejuvenation screens and transcriptomic aging clocks

Experimental aging screens in primary fibroblasts provide the empirical substrate for Phase 1: Plesa et al.[^plesa] profiled cDNA overexpression perturbations across donor lines (GSE325735), identifying `SRSF1` and related regulators; Gill et al.[^gill] characterized maturation-phase transient reprogramming (`GSE165180`); Lu et al.[^lu] assayed partial OSKM mesenchymal-drift reversal (`GSE297234`); and Sengstack et al.[^sengstack] screened transcription-factor hits using Perturb-seq. Computational meta-analyses such as REVIVE[^revive], Kwon's passage-vs-age reanalysis of Sengstack[^kwon], and TRACE[^trace] demonstrate that inferred rejuvenation rankings depend heavily on clock definitions, cohorts, and proliferation signals. RejuvBench incorporates two frozen, third-party clocks—Pasta[^pasta] (MIT license) and RNAAgeCalc[^rnaage] (skin/DESeq2, GPL-2)—aligned with ComputAgeBench's stance[^computage] that aging clocks must be audited as noisy instruments rather than biological ground truth.

* * *

## 3. Evaluation Design

### 3.1 Task scope and data curation

Phase-1 **RejuvBench v1.0.0** restricts all primary scoring to public *Homo sapiens* dermal fibroblast RNA-seq (proprietary models and wet-lab screens are excluded). Following NCBI GEO organism verification on **GSE325735** (Plesa et al.[^plesa]), all *Mus musculus* libraries are excluded. Five independent Coriell donor clusters (**D2–D6**, aged 55–79 years; Table S9) form the primary **T1a (donor-held-out, shared 9-perturbation panel)** evaluation board (`HDAC1`, `OGT`, `OSKM`, `PPP1CB`, `RNASEL`, `SRSF1`, `SIRT1`, `SLC2A13`, `WDTC1`, plus unperturbed controls). Grouping by `(cell_line × genotype × treatment)` after library CPM normalization (`log1p(CPM)`) yields **n = 80** shared-panel test condition means across D2 (`9`), D3 (`19`), D4 (`10`), D5 (`18`), and D6 (`24`; D6 merges two Coriell accessions of the same individual, `AG06294A` at age 65 and `AG09697` at age 67, contributing separate cell-line rows). All five T1a perturbation donor clusters call expression **male** by `XIST`/MSY checks (Supplementary Note 4; `AG07141` is an expression-female isogenic/reference line excluded from T1a scoring).

Secondary public datasets play strictly delimited exploratory or audit roles:
- **T1b / T2c (Gill `GSE165180` / Lu `GSE297234` OSKM cross-study):** Demoted to exploratory after unified PCA revealed `PC1 = 96.5%` of total variance dominated by protocol/arm (`η²(arm) = 0.712`, vs. within-arm donor `η² = 0.046` Sendai / `0.007` MPTR across 214 samples and 35,719 shared genes; `MPTR` has only 3 donors; Figures S3–S4, Supplementary Note 9).
- **T2a / T2b (chronological age holdouts):** Exploratory because the `≥70` (`D5`, T2a) and `≥90` (rapamycin, T2b) test bins each contain only one donor cluster, violating the minimum two-donor bin rule.
- **T3 (Sengstack Perturb-seq):** Methodological positive-control check only (single neonatal donor; details moved to Supplementary Note 6).
- **Fleischer `GSE113957`[^fleischer]:** Used strictly for pretraining contamination audit (`D2` overlaps Fleischer, motivating `S0` vs. `S1` stratification) and metadata cross-checks.

### 3.2 Information contract, baselines, and strict inner-fold isolation

Under the T1a unseen-donor contract, training folds use **4 donors** and test folds evaluate the **1 held-out donor**. Every scored perturbation appears in training; at test time, a predictor receives only the perturbation identity and, where permitted, the held-out donor's **unperturbed basal profile** `x_ctrl(d)`. Crucial asymmetry governs the reference comparators:

- **`mean` (`Uses test basal = No`):** Predicts the held-out perturbed state directly as the average perturbed expression profile of that perturbation across the 4 training donors, ignoring `x_ctrl(d)`. Because it requires zero test-donor expression measurements, `mean` serves as RejuvBench's **strict primary DRF negative reference**.
- **`control` (`Uses test basal = Yes`):** Predicts zero perturbation response (`y_hat = x_ctrl(d)`, `Δ_hat = 0`), quantifying baseline donor displacement.
- **`C1_global_mean_delta` (`Uses test basal = Yes`):** Adds the identity-free training-set average delta `Δ_bar` onto `x_ctrl(d)` (evaluating whether perturbation identity adds value beyond a generic overexpression shift anchored to the test donor's baseline).
- **`additive` & `ridge_delta` (`Uses test basal = Yes`):** Add the training mean perturbation delta (`additive`) or a ridge-shrunk multi-output linear delta (`ridge_delta`) onto `x_ctrl(d)`.

To prevent any held-out or inner-validation leakage, `v1.0.0` enforces a two-tier feature-isolation boundary (`strict_inner_isolation=True`, default in `code/rejuvbench/t1a_board_d14.py`):
1. **Outer fold:** Gene universe filtering (`mean log1p(CPM) ≥ 0.5` and top `5,000` high-variance genes), train-only **cross-perturbation standardized contrast weights** (\(z_{p,g} = (\bar{x}_{p,g} - \mu_{-p,g}) / \max(s_{-p,g} / \sqrt{n_{-p}}, 10^{-8})\), normalized via squared min-max `|z|`[^shift-degw]; legacy internal function `_welch_t` in `code/rejuvbench/{t1a_eval,leak_free}.py`, computed against the other training perturbation means without target within-perturbation variance rather than a classical two-sample Welch's t-test), and model parameters are computed exclusively on the 4 outer training donors.
2. **Inner CV (`v1.0.0` default):** Inside outer training, ridge `α` (or embedding/MLP/RFF hyperparameters) is tuned by nested 4-fold LODO CV over 3-donor `inner_train` splits where `select_genes` (HVG mask + contrast weights) and `_fit_pca` (used by `mlp_residual_pca` and `rff_residual_pca`) are refit strictly inside each 3-donor `inner_train` fold rather than shared across the outer fold (Figure 1B, Table 2).

### 3.3 Continuous evaluation metrics and small-sample inference

Primary reconstruction error is **DEG-weighted MSE (`DEG-WMSE`)** over the outer train-fold top-5000 HVG space weighted by train-only squared min-max cross-perturbation standardized contrast scores (`code/rejuvbench/leak_free.py`), alongside **uniform MSE** and perturbation delta **Pearson correlation (`Pearson(Δ)`)**. Continuous calibration against `mean` is quantified via condition-wise **Dynamic Range Fraction**:

$$\mathrm{DRF}_c(m) = \frac{M_c(m) - M_c(\text{mean})}{0 - M_c(\text{mean}) + \epsilon}$$

which reduces to \(1 - M_c(m)/M_c(\text{mean})\) as \(\epsilon \to 0\) (implemented with `M_perfect = 0` and `ε = 10^-8` in `code/rejuvbench/metrics.py`[^shift-nbt]). `DRF = 1` indicates zero error, `DRF = 0` matches `mean`, and negative values indicate worse-than-`mean` error. In Methods (§7.3) and Supplementary Note 4 (Figure S2), we archive a historical pass/fail gate (`τ_DRF = 0.50`, `φ_DRF = 0.90`) frozen before leakage removal; because it lacks empirical discrimination on the leak-free board (Supplementary Note 4), `v1.0.0` reports **continuous distributions directly**.

Because conditions cluster within **n = 5** independent donors, condition-level p-values constitute pseudo-replication. Donor comparisons therefore aggregate each method's condition errors to five per-donor medians (`D2–D6`) and apply a `2^5 = 32` donor sign-flip check (`two-sided p_min = 0.0625`). Because LODO training folds overlap heavily across splits (`3/4` shared training donors), sign-flip exchangeability is only approximate, making conventional `α = 0.05` rejection impossible and rendering donor sign-flip checks and Webb 6-point wild cluster bootstrap intervals[^webb] **strictly descriptive** alongside macro-averages and pooled medians.

* * *

## 4. Results

### 4.1 Primary T1a LODO performance under strict inner-fold isolation

Table 1 reports the complete `v1.0.0` T1a LODO leaderboard under default `strict_inner_isolation=True` across all 12 core methods (`data/manifests/t1a_d14/strict_inner_isolation/t1a_d14_strict_summary.tsv`) plus `C1_global_mean_delta` (`runs/2026-11-09-i1-label-controls/`) and `Geneformer V2-104M LoRA` (`runs/2026-11-13-s3c-104m-rescore/`, shared inner-CV mask; Table S1).

**Table 1.** T1a primary LODO leaderboard (`n = 5` male donors, 80 shared perturbation conditions) under `v1.0.0` strict inner-fold isolation (`strict_inner_isolation=True`; random seed families aggregated condition-first before pooled medians). Ranks (`1–12`) follow unrounded `t1a_d14_strict_summary.tsv`; `C1_global_mean_delta` and `Geneformer V2-104M LoRA` are unranked contrast rows.

| Method | Uses test basal | Pooled DEG-WMSE | Macro DEG-WMSE | Rank (DEG) | Uniform MSE | Rank (MSE) | Pearson(Δ) | Median DRF vs. `mean` |
|---|---|---|---|---|---|---|---|---|
| `ridge_delta` | Yes | **0.1899** | **0.1969** | 1 | **0.1651** | 1 | 0.2548 | **+0.2641** |
| `additive` | Yes | **0.2020** | **0.2021** | 2 | **0.1724** | 2 | 0.2548 | **+0.2174** |
| `mean` (primary DRF ref) | **No** | **0.2449** | **0.2445** | 3 | 0.1996 | 10 | **0.5300** | 0.0000 |
| `embed_gene2vec` | Yes | 0.3166 | 0.3614 | 4 | 0.1828 | 3 | 0.2099 | −0.3920 |
| `embed_geneformer_v1` | Yes | 0.3255 | 0.3601 | 5 | 0.1861 | 7 | 0.2057 | −0.4072 |
| `rff_residual_pca` | Yes | 0.3299 | 0.4084 | 6 | 0.2323 | 11 | 0.2317 | −0.4438 |
| `shuffle_gene2vec` | Yes | 0.3339 | 0.3859 | 7 | 0.1894 | 8 | 0.1594 | −0.4078 |
| `shuffle_geneformer_v1` | Yes | 0.3431 | 0.3954 | 8 | 0.1909 | 9 | 0.1260 | −0.4370 |
| `random_gene2vec` | Yes | 0.3442 | 0.3941 | 9 | 0.1833 | 4 | 0.1408 | −0.3941 |
| `random_geneformer_v1` | Yes | 0.3483 | 0.3993 | 10 | 0.1833 | 5 | 0.1290 | −0.3905 |
| `control` (no perturbation) | Yes | 0.3564 | **0.4253** | 11 | 0.1835 | 6 | — | −0.4443 |
| `mlp_residual_pca` | Yes | 0.4535 | 0.3969 | 12 | 0.4062 | 12 | 0.3172 | −0.5675 |
| `C1_global_mean_delta` (aux) | Yes | 0.3609 | 0.3868 | — | 0.2012 | — | 0.1703 | −0.5039 |
| `geneformer_v2_104m_lora` (formal / rerun; shared inner CV) | Yes | 0.2542 / 0.2361 | 0.2320 / 0.2291 | — | — | — | — | +0.0379 / +0.0324 |

Three quantitative patterns emerge cleanly from Table 1:

1. **Simple linear delta baselines lead `DEG-WMSE` and uniform `MSE`.** `ridge_delta` achieves pooled median `DEG-WMSE = 0.1899` (macro `0.1969`, uniform `MSE = 0.1651`, median `DRF = +0.2641`), closely followed by `additive` (`0.2020`, macro `0.2021`, `DRF = +0.2174`), closing roughly 22–26% of the error gap between basal-free training `mean` (`0.2449`) and a zero-error predictor. Both substantially outperform `control` (`0.3564`, macro `0.4253`) and `C1_global_mean_delta` (`0.3609`, macro `0.3868`).
2. **Test-basal access alone does not beat `mean`.** Every comparator using `x_ctrl(d)` without linear perturbation-specific shrinkage—including `C1_global_mean_delta` (`0.3609`), `control` (`0.3564`), all frozen gene-embedding ridge decoders (`0.3166–0.3255`), and PCA-residual models (`0.3299–0.4535`)—scores worse than `mean` (`0.2449`, `No` test basal) on both pooled and macro `DEG-WMSE`. Perturbation-label permutation controls (`C2a` test shuffle and `C2b` train shuffle across 20 fixed seeds; Table S10, Supplementary Note 9) confirm that `additive` and `ridge_delta` depend genuinely on perturbation identity: permuting test labels raises pooled `DEG-WMSE` to `0.4300–0.4312` (`+112.9%` to `+121.8%`), degrading every donor `5/5`. Meanwhile, `embed_gene2vec` (`0.3166`) and `embed_geneformer_v1` (`0.3255`) beat their matched shuffled/random controls (`0.3339–0.3483`) by only `0.017–0.028` because gene-embedding lookup covers only `77.8%` (`gene2vec`) and `82.6%` (`geneformer_v1`) of the 5,000 HVG genes—leaving `~17–22%` missing HVG genes to fall back to gene-wise ridge—while linearly projecting each training factor's mean delta via ridge regression onto the frozen target-gene embedding matrix `E` (`delta ≈ E @ v`, `code/rejuvbench/gene_embeddings.py`).
3. **Unstable fine-tuned 104M performance.** Across two GPU runs sharing seed `0` under different commits (Table S1), `Geneformer V2-104M + LoRA` flips around `mean` on pooled `DEG-WMSE` (`0.2542` formal vs. `0.2361` rerun against `mean = 0.2449`), improves modestly on macro-average (`0.2320 / 0.2291` vs. `0.2445`), trails `ridge_delta` (`0.1899`) and `additive` (`0.2020`), and truncates genes carrying `60–63%` of contrast-weight mass (`max_len = 1024`; §6).

### 4.2 Leakage factorial and strict inner-fold isolation audits

To verify that benchmark rankings do not stem from evaluation artifacts, Figure 1 visualizes our `2×2×2` leakage factorial (`runs/2026-11-09-leak-isolation/summary.tsv`, cells `G1–G8`; Table S11) and `v1.0.0` strict inner-fold isolation (`strict_inner_isolation_compare.tsv`; Table S12).

![Figure 1. Audit of HVG selection, DEG contrast-weight source, inner-CV criterion (2x2x2 factorial, Panel A), and strict inner-fold HVG/PCA isolation (Panel B) on T1a.](../figures/fig_main1_leak_and_inner_audit.svg)

Moving from the legacy leaky board (`G1`: pooled HVG, test-profile contrast weights, uniform-MSE `α`) to the clean outer-fold setting (`G8`: per-fold train-only HVG, train-only contrast weights, `DEG-WMSE` `α`) alters three factors jointly (Figure 1A). Because `mean` has no inner hyperparameters (`G1 = G2 = 1.3609`, `G3 = G4 = 0.2584`, `G5 = G6 = 1.1441`, `G7 = G8 = 0.2449`), its `5.56×` total reduction (`1.3609 → 0.2449`) decomposes orthogonally: holding HVG scope fixed, test-profile weight leakage inflates `mean` error **5.27×** (`G1→G3`: `1.3609 → 0.2584`) and **4.67×** (`G5→G7`: `1.1441 → 0.2449`), whereas switching from pooled to per-fold HVG selection accounts for the remaining magnitude reduction (`1.3609 → 1.1441` and `0.2584 → 0.2449`). By contrast, inner `α` selection affects only tuned models such as `ridge_delta` and relative rankings: holding per-fold HVG fixed, switching from test weights to train weights under uniform `α` swaps `mean` and `ridge_delta` (`G5→G7`: `ridge_delta` `0.2850 → 0.2871`, trailing `mean = 0.2449`), whereas `DEG-WMSE` tuning stabilizes `ridge_delta` at rank `1` (`G8`: `0.1944`).

Table 2 compares `strict_inner_isolation=True` (refitting inner `select_genes`, contrast weights, and `_fit_pca` inside each 3-donor `inner_train` fold) against the `v0.8.0` shared outer-train inner-CV implementation.

**Table 2.** Effect of `v1.0.0` strict inner-fold HVG and PCA isolation versus `v0.8.0` shared outer-train inner CV (`data/manifests/t1a_d14/strict_inner_isolation/strict_inner_isolation_compare.tsv`).

| Method | `v0.8.0` Shared Inner CV (Rank, Pooled / Macro) | `v1.0.0` Strict Inner Isolation (Rank, Pooled / Macro) | Δ Pooled (`After − Before`) | Key Audit Driver |
|---|---|---|---|---|
| `ridge_delta` | 1, **0.1944** / **0.2019** | 1, **0.1899** / **0.1969** | −0.0044 | Fold `D5` inner `α`: `0.1 → 1.0` |
| `additive` | 2, **0.2020** / **0.2021** | 2, **0.2020** / **0.2021** | `0.0000` | No inner HP or PCA |
| `mean` | 3, **0.2449** / **0.2445** | 3, **0.2449** / **0.2445** | `0.0000` | No inner HP or PCA |
| `embed_gene2vec` | 4, 0.3166 / 0.3617 | 4, 0.3166 / 0.3614 | `<1e-12` | Fold `D2/D6` `α` shift; median unchanged |
| `embed_geneformer_v1` | 5, 0.3255 / 0.3595 | 5, 0.3255 / 0.3601 | `<1e-11` | Fold `D2/D6` `α` shift; median unchanged |
| `rff_residual_pca` | 12, 0.3705 / 0.4523 | 6, 0.3299 / 0.4084 | **−0.0406** | Joint inner HVG/PCA shift alters RFF HP |
| `mlp_residual_pca` | 7, 0.3407 / 0.3159 | 12, 0.4535 / 0.3969 | **+0.1128** | Joint inner HVG/PCA shift alters MLP fit |
| `control` | 11, 0.3564 / **0.4253** | 11, 0.3564 / **0.4253** | `0.0000` | No inner HP or PCA |

Strict inner-fold isolation keeps the top-5 ranking invariant (`ridge_delta < additive < mean < embed_gene2vec < embed_geneformer_v1`), shifts fold-`D5` inner `α` in `ridge_delta` from `0.1` to `1.0` (pooled `DEG-WMSE` `0.1944 → 0.1899`; observed empirically without claiming the prior selection was optimistic), and reveals strong sensitivity in the two PCA-projected nonlinear models (`mlp_residual_pca`, `rff_residual_pca`). In `code/rejuvbench/t1a_nonlinear_baselines.py`, both fit full `PCA(delta)` targets (rather than residuals relative to `additive`) with `L2` regularization (`1e-2`/`1e-3`, `80` inner / `200` outer epochs for MLP; RFF ridge regularization) and inverse-PCA reconstruction of `x_ctrl(d)`. Because strict isolation updates HVG selection and PCA together and shifts `rff_residual_pca` (`−0.0406`) and `mlp_residual_pca` (`+0.1128`) in opposite directions, existing evidence establishes high sensitivity to inner-fold representation and hyperparameter instability rather than isolating PCA-only overfitting (Figure 1B, Supplementary Note 10).

### 4.3 Donor heterogeneity, concentration in D6, and metric divergence

Figure 2 presents the paired per-donor error profile across all five held-out donors (`D2–D6`, Panel A) alongside the cross-metric comparison between `DEG-WMSE` and `Pearson(Δ)` (Panel B).

![Figure 2. Per-donor median DEG-WMSE heterogeneity across D2–D6 (Panel A) and metric ranking divergence between DEG-WMSE and Pearson(Δ) (Panel B) under strict inner-fold isolation.](../figures/fig_main2_donor_and_metric_divergence.svg)

Across held-out donors (Figure 2A), `ridge_delta` lowers median `DEG-WMSE` relative to `mean` in **4/5 donors** (`D2`: `0.1724` vs. `0.2245`; `D4`: `0.2163` vs. `0.2193`; `D5`: `0.1611` vs. `0.2174`; `D6`: `0.1652` vs. `0.3264`) and loses on **D3** (`0.2694` vs. `0.2351`), whereas `additive` wins **3/5** (`D2`, `D5`, `D6`; losing on `D3` `0.2479` and `D4` `0.2308`). Critically, **D6 (`0.3264 → 0.1652`, `Δ = −0.1613`) contributes 67.6% of `ridge_delta`'s net five-donor improvement** (`mean donor Δ = −0.0477`, descriptive sign-flip **p = 0.1875**; `additive` `D6` share `80.9%`, `p = 0.25`). Directly contrasting the two top `test basal = Yes` models, **`ridge_delta` improves over `additive` in only 3/5 donors (`D2`, `D4`, `D5`; losing on `D3` `0.2694` vs. `0.2479` and `D6` `0.1652` vs. `0.1547`), with `mean_diff = −0.005236` (Webb 95% CI `[−0.0211, +0.0106]`, sign-flip `p = 0.6250`)**—showing that `n = 5` donors are insufficient to establish a cross-donor statistical advantage of `ridge_delta` over `additive`. Meanwhile, `control` (`0.1876–0.6871`) and `C1_global_mean_delta` (`0.2299–0.5610`) closely track donor basal shift, confirming why per-donor reporting prevents one high-shift donor from masking uneven transfer.

Figure 2B illustrates a striking **metric ranking inversion** between reconstruction accuracy and delta correlation: `mean` leads every predictor on pooled median `Pearson(Δ)` (**0.5300**) despite ranking third on `DEG-WMSE` (`0.2449`) and tenth on uniform `MSE` (`0.1996`). Conversely, `ridge_delta` and `additive` share identical `Pearson(Δ) = 0.2548` because within-genotype ridge shrinkage multiplies the `additive` mean delta vector by a uniform positive scalar `(n/(n+α))` per gene group, leaving Pearson correlation invariant while improving amplitude calibration (`DEG-WMSE` `0.2020 → 0.1899`). Strikingly, the pure basal-shift control `D1` (lacking perturbation identity; `runs/2026-11-09-i1-label-controls/`) achieves `Pearson(Δ) = 0.3073` despite `DEG-WMSE = 0.4555`, and `mlp_residual_pca` hits `Pearson(Δ) = 0.3172` with the worst `DEG-WMSE` (`0.4535`). Because predicted and observed deltas both subtract `x_ctrl(d)` (`y − x_ctrl(d)`), a shared baseline noise/offset component inflates `Pearson(Δ)` even without perturbation specificity. Therefore, `Pearson(Δ)` alone cannot demonstrate biological delta recovery.

### 4.4 Dual-clock age concordance and pretraining contamination sensitivity

**Transcriptomic age clocks (`Pasta` and `RNAAgeCalc`).** In a secondary clock evaluation on LODO predictions (`α = 1.0` fixed protocol, not directly comparable to nested-CV Table 1), `ridge_delta` reduces median condition `|Δage_hat − Δage_obs|` on frozen **Pasta** (`11.88` vs. `mean 17.32`), while sign concordance favors `mean` (`72.5%` vs. `67.5%`). Crucially, donor-level Webb wild cluster bootstrap 95% confidence intervals for `ridge_delta − mean` (`[−19.85, +4.46]`, `p = 0.375`) and `additive − mean` (`[−19.11, +4.27]`, `p = 0.375`) span zero, providing **no detectable donor-level age-prediction advantage at `n = 5`** (Supplementary Note 4). On **RNAAgeCalc** (`log2(CPM+1)` sensitivity proxy), error ordering reverses completely (`control` `11.34` < `ridge_delta` `12.11` < `additive` `13.24` < `mean` `13.98`, both donor CIs spanning zero).

More fundamentally, directly scoring observed **GSE325735** perturbations (`y_pert − x_ctrl`) through Pasta (all `8,113` signature genes covered) and the official counts-input RNAAgeCalc pipeline (`590/659` genes = `89.5%` coverage, mean-imputed remainder) exposes **substantial dual-clock sign disagreement** (Table 3).

**Table 3.** Descriptive observed `Δage` sign concordance between frozen Pasta and official-counts RNAAgeCalc across the 80 within-donor clustered T1a conditions (`n = 5` male donors; `runs/2026-11-16-s3e-dual-clock/sens_nearzero.tsv`).

| Evaluation slice | Conditions (`n`) | Same sign | Concordance | Expected (`p_e`) | Cohen's `κ` | Within-donor Spearman `ρ` median (range) |
|---|---|---|---|---|---|---|
| All T1a conditions (primary descriptive) | 80 | 35 | **0.4375** | 0.4775 | **−0.077** | 0.193 (−0.119 to +0.717) |
| Drop if either clock near-zero (`abs(Δ) ≤ 2×MAD`) | 8 | 6 | 0.750 | 0.500 | +0.500 | 0.250 (−0.500 to +1.000) |
| Drop if both clocks near-zero (appendix) | 51 | 26 | 0.510 | 0.478 | +0.062 | 0.389 (−0.250 to +0.714) |

Across these **80 within-donor clustered conditions** from `n = 5` donors, the two clocks agree on age-shift sign in only **35/80 (`43.8%`)**, below chance (`p_e = 0.4775`, `κ = −0.077`; per-donor agreement `D2 = 0.667`, `D3 = 0.368`, `D4 = 0.400`, `D5 = 0.389`, `D6 = 0.458`). Because most observed perturbation shifts fall within at least one clock's leave-one-out control noise band (`2×MAD`: `12.67` Pasta units; `6.84` RNAAgeCalc years), filtering near-zero shifts on either clock leaves `8/80` conditions. This descriptive observation confirms that single-clock `Δage` direction calls are unreliable here. Fibroblast identity (`MSigDB C8` / `SenMayo`), OSKM identity-gate checks (`sensitivity = 0.610`, `specificity = 0.769`, control LOO FPR `0.400`), and external `T3` Sengstack positive-control results (`C1` literal pass / `C2` fail `frac(random ≥ hit) ≈ 0.34`, inconclusive) are archived in Supplementary Notes 4 and 6 (Tables S4 and S7).

**Contamination stratification (`S0` vs. `S1`).** Among T1a donors `D2–D6`, only **D2** (`AG12587`, `9/80` conditions) overlaps Fleischer's `GSE113957` aging-fibroblast atlas. Re-aggregating the `v1.0.0` `strict_inner_isolation=True` predictions after dropping `D2` (`S1`, `n = 71`; Table 4, `data/manifests/t1a_d14/strict_inner_isolation/S0_S1_d14_strict_summary.tsv`) shifts median `DEG-WMSE` by at most `0.0175` across all 12 methods (`ridge_delta`: `0.1899 → 0.1933`; `additive`: `0.2020 → 0.2051`; `embed_gene2vec`: `0.3166 → 0.2991`; `rff_residual_pca`: `0.3299 → 0.3295`), with **all 12/12 method ranks strictly invariant** between `S0` and `S1`.

**Table 4.** Pretraining-contamination sensitivity (`S0` all `n = 80` vs. `S1` dropping Fleischer-overlapping donor `D2`, `n = 71`) computed directly on `v1.0.0` `strict_inner_isolation=True` LODO errors (`S0_S1_d14_strict_summary.tsv`; condition-first 3-seed medians for `random_*` families).

| Model | `S0` (`n = 80`) | `S1` (`n = 71`) | `Δ (S0 − S1)` | Rank (`S0 → S1`) |
|---|---|---|---|---|
| `ridge_delta` | 0.1899 | 0.1933 | −0.0034 | `1 → 1` |
| `additive` | 0.2020 | 0.2051 | −0.0032 | `2 → 2` |
| `mean` | 0.2449 | 0.2546 | −0.0097 | `3 → 3` |
| `embed_gene2vec` | 0.3166 | 0.2991 | +0.0175 | `4 → 4` |
| `embed_geneformer_v1` | 0.3255 | 0.3114 | +0.0141 | `5 → 5` |
| `rff_residual_pca` | 0.3299 | 0.3295 | +0.0005 | `6 → 6` |
| `shuffle_gene2vec` | 0.3339 | 0.3305 | +0.0035 | `7 → 7` |
| `shuffle_geneformer_v1` | 0.3431 | 0.3369 | +0.0062 | `8 → 8` |
| `random_gene2vec` | 0.3442 | 0.3388 | +0.0054 | `9 → 9` |
| `random_geneformer_v1` | 0.3483 | 0.3416 | +0.0067 | `10 → 10` |
| `control` | 0.3564 | 0.3529 | +0.0035 | `11 → 11` |
| `mlp_residual_pca` | 0.4535 | 0.4631 | −0.0096 | `12 → 12` |

* * *

## 5. Discussion

Across the five male donors in RejuvBench's `T1a` LODO evaluation, our central lesson is methodological: **under strict leak isolation and `n = 5`, simple linear shifts (`ridge_delta`, `additive`) outperform every tested nonlinear PCA model and frozen gene-embedding decoder—and also beat the historical shared-inner-CV Geneformer V2-104M LoRA fine-tune across matched condition aggregations—yet fail to establish reliable cross-donor superiority.** Three mechanisms explain this behavior. First, 4-donor training sets (`56–71` condition means across 9 factors: `80 − 24 = 56` excluding `D6` up to `80 − 9 = 71` excluding `D2`) make `L2`-regularized PCA predictors (`mlp_residual_pca`, `rff_residual_pca`, fitting full `PCA(delta)` targets and reconstructing via `x_ctrl(d)`) highly sensitive to inner-fold HVG/PCA updates and hyperparameters, shifting `RFF` (`−0.0406`) and `MLP` (`+0.1128`) in opposite directions when strict isolation is enforced (`v1.0.0`). Second, frozen gene-embedding decoders (`ridge_embed_delta`) leave `~17–22%` HVG coverage to per-gene ridge fallback and project each factor's training mean delta linearly via ridge regression onto the frozen gene-embedding matrix `E` (`delta ≈ E @ v`), erasing advantages over shuffled or random controls. Third, `ridge_delta` (`−22.4%` below `mean` pooled) depends heavily on donor `D6` (`67.6%` of mean donor gain) while losing on `D3` (`0.2694` vs. `0.2351`), yielding descriptive `p = 0.1875` vs. `mean` and `p = 0.6250` (`3/5` donors, `mean_diff = −0.0052`) vs. `additive`. Our design-power simulation (Supplementary Note 4; `runs/2026-11-13-s3b-power/`) indicates that detecting a `10%` donor improvement (`δ* = 0.0245`) at `80%` power requires `N ≈ 65–73` independent donors, confirming `n = 5` is strictly exploratory.

Benchmark choices also reshape conclusions. As noted in cell-line perturbation studies[^ahlmann2025][^vcbench], rankings diverge sharply across metrics and baseline information contracts: `mean` uses zero test-donor measurements yet leads `Pearson(Δ)` (`0.5300`), while identity-free `D1` basal-shift reaches `Pearson(Δ) = 0.3073`. Anchoring `additive` and `ridge_delta` to `x_ctrl(d)` helps only when paired with true perturbation identity (confirmed by `C2a/C2b` shuffles and `C1_global_mean_delta = 0.3609`), showing test-basal access alone cannot solve LODO prediction. Dual-clock discordance (`κ = −0.077` on `80` clustered conditions) likewise cautions against claiming rejuvenation from any single transcriptomic clock.

**Phase-2 outlook.** Advancing RejuvBench to a confirmatory benchmark requires: (i) multi-donor **female and male** cohorts spanning young and old strata (`≥2` donors per test bin for T2a/T2b); (ii) harmonized `GSE165180`/`GSE297234` (`T1b`) protocols and joint `C1 ∧ C2` validation on external Perturb-seq controls (`T3`); and (iii) blinded `validate.py` submissions for commercial-restriction models (`State`, `scGPT`, `UCE`, `scFoundation`).

* * *

## 6. Limitations

1. **Small, unbalanced five-donor sample (`n = 5`).** Although GSE325735 lists 17 Coriell accessions, Coriell pedigree consolidation yields only 9 donor clusters, of which 5 (`D2–D6`) enter the shared-panel T1a LODO board (`D6` merges two lines/biopsies from the same person). Condition counts are uneven (`D2 = 9, D3 = 19, D4 = 10, D5 = 18, D6 = 24`), and with `n = 5` the minimum two-sided donor sign-flip p-value is `2/32 = 0.0625`.
2. **All-male primary T1a cohort and metadata anomalies.** All five T1a donors call expression **male** (female line `AG07141` is an unperturbed/reference line misannotated as `"M66"` in GEO; Fleischer `GM01650`/`GM09918` exhibit suspected label swap). Sex generalization lies outside scope until multi-donor female primary cohorts enter primary LODO splits.
3. **Age and modality ceilings.** T1a donors span 55–79 years; young adult non-OSKM primary perturbations are absent, exploratory age holdouts (`T2a ≥70`, `T2b ≥90`) violate the two-donor minimum, `T1b` (`GSE165180` lacks public raw counts; `η²(arm) = 0.712`), and cDNA overexpression, Perturb-seq[^sengstack][^kwon], and Sendai/mRNA OSKM remain non-interchangeable.
4. **Low replicate depth and culture confounding.** Most GSE325735 conditions have `n = 2` technical/same-passage replicates (`77/80` single-batch), preventing reliable within-condition variance estimation and inflating replicate-reference DRF checks (`S3-A`). Passage histories are unrecorded in GEO.
5. **Clock discordance and proxy endpoints.** Pasta and official-counts RNAAgeCalc agree on sign in only `35/80` conditions (`κ = −0.077`), with no epigenetic or wet-lab aging endpoint; clocks remain noisy proxies[^computage].
6. **Non-confirmatory identity and T3 positive controls.** Public `GENESET-CANDIDATE` identity/senescence gates (`MSigDB C8` / `SenMayo`) fall below sensitivity (`0.610 < 0.80`) and specificity (`0.769 < 0.90`) targets on OSKM checks with a `0.400` LOO false-positive rate (`control` hits `0.763` pass rate trivially via basal proximity, `MCC = 0.174`). External `T3` Sengstack Perturb-seq fails criterion `C2` (`frac(random ≥ hit) ≈ 0.34`), leaving Phase-1 `T3` inconclusive.
7. **License-restricted and incompatible third-party models.** Restricted weights (`scGPT`, `UCE`, `scFoundation`, `State`) were never downloaded or run absent commercial licensing; `GEARS` (single-cell multi-replicate design) and `PRnet` (chemical perturbations) lie outside T1a bulk genetic LODO scope, and `CPA` was deferred given `n = 56–71` outer-train bulk means.
8. **Transformer truncation and GPU nondeterminism.** `Geneformer V2-104M + LoRA` truncates sequences to `max_len = 1024`, dropping genes carrying `60–63%` of DEG weight mass across folds (`0.178` in-window vs. `0.243` truncated four-fold WMSE), while cross-commit/GPU variability (`0.254` vs. `0.236` pooled median) prevents stable ranking against `mean`.
9. **Residual contamination uncertainty and proprietary exclusion.** Only `D2` overlaps Fleischer at accession resolution, yet anonymization across public atlases precludes full donor-level de-duplication (note `S0–S1` re-aggregates without retraining). Proprietary Linn models and closed-loop wet-lab screens remain excluded.

* * *

## 7. Methods

### 7.1 Preprocessing, donor clustering, and split construction

GSE325735 raw *Homo sapiens* gene counts are normalized per library to counts per million and transformed via `log1p(CPM)`. Libraries sharing a Coriell individual identifier merge into one donor cluster (`D6` merges `AG06294A` and `AG09697`) verified via `XIST`/MSY expression sex calling (`AG07141` median `XIST = 219.76`, excluded from T1a). Within each 5-fold LODO split (`train` = 4 donors, `test` = 1 held-out donor), genes are filtered to outer-train `mean log1p(CPM) ≥ 0.5` and restricted to the top `5,000` outer-train high-variance genes (`select_genes`). Condition profiles aggregate replicate libraries per `(cell_line × genotype × treatment)`.

### 7.2 Strict nested inner-fold isolation and baseline formulations

Under `v1.0.0` default `strict_inner_isolation=True` (`code/rejuvbench/t1a_board_d14.py`), nested 4-fold LODO CV tunes `α` (`{0.01, 0.1, 1.0, 10.0, 100.0}`) or MLP/RFF hyperparameters on `DEG-WMSE` where each 3-donor `inner_train` fold independently fits its own top-5000 HVG mask, cross-perturbation contrast weights (`_welch_t` legacy internal helper), and PCA (`_fit_pca`). Notice two implementation details disclosed with disk-backed sensitivity (`mean_weighting_and_d6_ctrl_sensitivity.tsv`, Supplementary Note 9): (i) `train_mean_by_genotype` averages condition rows rather than weighting donors equally (donor-equal `mean` shifts pooled `0.2449 → 0.2466` / `0.2397` under canonical / donor-equal weights, preserving `ridge_delta < additive < mean` across the tested weighting variants under canonical pooled training controls); and (ii) `_mean_delta` / `_build_xy` match training controls via `_match_ctrl(df, donor)` without `prefer_line` (pooling `AG06294A`/`AG09697` on `D6`), whereas test prediction passes `prefer_line=r["cell_line"]` (recomputing `additive` with `prefer_line_in_train` shifts row-weighted `additive` from `0.2020 → 0.194518`, remaining above canonical pooled-control `ridge_delta = 0.189924`; `mean` uses no training controls, and `ridge_delta` was not re-evaluated under `prefer_line_in_train`). Historical pre-leak gate `τ_DRF = 0.50, φ_DRF = 0.90` (Note 4, Figure S2) is retained only for manifest archival and excluded from model ranking.

### 7.3 Transcriptomic clocks, statistics, and contamination checks

Frozen Pasta[^pasta] (`8,113` genes) and RNAAgeCalc[^rnaage] (skin/DESeq2; both proxy `log2(CPM+1)` and official Bioconductor `1.22.0` raw counts `590/659` coverage) evaluate `Δage` relative to matched within-donor controls. Descriptive `2^5` donor sign-flip counts and Webb 6-point wild cluster bootstrap 95% intervals[^webb] (`B = 10,000`, `seed = 0`) summarize donor uncertainty while noting approximate exchangeability across overlapping LODO folds; singular MixedLM fits (`Group Var = 0`) are excluded. Pretraining contamination (`S0` vs. `S1`) drops `D2` (`n = 80 → 71`) from strict condition aggregation without retraining.

### 7.4 Deterministic reproducibility and cross-platform tolerances

RejuvBench separates verification into three explicit tiers (`README-public-v1.0.0.md`, `scripts/reproduce_t1a_tables.py`):
- **Layer 1 (strictly zero-network offline):** Verifies all six SVG figures (`python3 scripts/regenerate_figures.py --check`, `6/6 PASS`), runs unit, fail-closed Layer 1, and validator tests (`pytest code/tests`), and enforces strict + legacy manifest/supporting-table checks (`--verify-manifests-only`, including asserting empty/`NaN` `control` `Pearson(Δ)` and `mean` `DRF` fields).
- **Layer 2 (HTTPS raw GEO fetch + offline CPU compute):** Downloads `GSE325735_human_raw_counts.txt.gz` (`26 MB`, SHA-256 `8f1d726665a18a0f92285d790014077953be1e0733c93efc92939a1c4090046d`) via `scripts/fetch_gse325735.py` and recomputes `control`, `mean`, `additive`, and `ridge_delta` under `strict_inner_isolation=True` (`--core-only`, `atol = 1e-6`), with `--legacy-shared-inner-cv` checking `v0.8.0` manifests.
- **Layer 3 (optional third-party assets):** Evaluates frozen embeddings, PCA predictors (`atol = 1e-2` for cross-platform `macOS arm64` / `Linux x86_64` BLAS SVD sign variance), and frozen clocks (`atol = 5e-3` for Pasta floating-point tie order) when `third_party/` assets are supplied. Preflight validation (`validate.py`) checks finite values, 80-condition coverage, and `1e-6` donor-median consistency.

### 7.5 AI-assisted research workflow and figure provenance

Between October and December 2026, the author orchestrated searches, code implementation, audits, and manuscript editing using LLM agents (`Codex CLI` read-only audit, `Claude Code CLI`, `Gemini` via Antigravity CLI) under branch separation and independent numerical recomputation. Per the author's confirmation (3 December 2026), all six figures are code-plotted from manifests with zero generative AI (`python3 scripts/regenerate_figures.py --check`: `6/6` byte-exact in `v1.0.0`; Note 11).

* * *

## Data and Code Availability

The RejuvBench `v1.0.0` manuscript, supplementary material, and curated public evaluation bundle are archived at `https://github.com/linn-bio/rejuvbench` (**pinned release tag `v1.0.0`**; persistent Zenodo archive DOI: `https://doi.org/10.5281/zenodo.25309912`). Public GEO and figshare accessions are as cited (`GSE325735`, `GSE113957`, `GSE165180`, `GSE297234`, `figshare 30898748`). The bundle provides metadata, donor mappings, LODO and `strict_inner_isolation/` manifests, clean public audit tables (`runs/`), deterministic SVG scripts (`scripts/regenerate_figures.py`), three-layer verification scripts (`scripts/reproduce_t1a_tables.py`), and `code/rejuvbench/submission/validate.py`. Code uses Apache-2.0 (`LICENSE`) and documentation CC BY 4.0 (`LICENSE-docs`); optional `third_party/` weights/clocks remain excluded under upstream licenses (`NOTICE`).

## Acknowledgements

The author thanks the contributors of all cited public RNA-seq cohorts, clocks, and benchmark codebases, and acknowledges LLM-based coding and review tools used under human supervision for literature screening, code verification, and editing; all scientific decisions and interpretations are the author's own.

## Competing Interests

The author is the founder of Linn Bio and intends to commercialize cellular rejuvenation therapeutics and predictive modeling outside the scope of this public evaluation benchmark. Licensing summaries herein are descriptive and do not constitute legal advice.

## Supplementary Material

A companion file (`RejuvBench-v1.0.0-supplementary.pdf` / `supplementary-v1.0.md`) provides **Supplementary Notes 1–11**, **Supplementary Tables S1–S13**, and **Supplementary Figures S1–S4** covering protocol milestones, unrounded metric/sensitivity tables, the `2×2×2` leakage ablation (`G1–G8`), strict inner-fold diffs, `Geneformer V2-104M` audit, historical DRF gate and S3-A/S3-B/S3-D audits, `T3` Sengstack checks, licenses, three-layer logs, and AI workflow disclosure.

* * *

## References

[^ahlmann2025]: Ahlmann-Eltze C, Huber W, Anders S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nat Methods.* 2025;22(8):1657–1661. doi:10.1038/s41592-025-02772-6

[^shift-degw]: Shift Bioscience. DEG weighting implementation (`_precompute_deg_weights` / `rank_genes_groups`), commit `15361ae` in `shiftbioscience/Perturbation-Models-Outperform-Baselines`. RejuvBench computes these weights exclusively from training-fold donors.

[^shift-nbt]: Miller HE, Mejia GM, Leblanc FJA, Swain B, Wang B, Camillo LPL. Deep learning perturbation models can outperform baselines on calibrated metrics. *Nat Biotechnol.* 2026 (preprint bioRxiv `10.1101/2025.10.20.683304`, 2025). doi:10.1038/s41587-026-03307-w

[^mejia]: Mejia GM, Miller HE, Leblanc FJA, Wang B, Swain B, Camillo LPL. Diversity by Design: Addressing Mode Collapse Improves scRNA-seq Perturbation Modeling on Well-Calibrated Metrics. *arXiv:2506.22641* [q-bio.GN]. 2025. https://arxiv.org/abs/2506.22641

[^perturbench]: Wu Y, Wershof E, Schmon SM, Nassar M, Osiński B, Eksi R, Yan Z, Stark R, Zhang K, Graepel T. PerturBench: Benchmarking Machine Learning Models for Cellular Perturbation Analysis. *Adv Neural Inf Process Syst* 38 (NeurIPS 2025):106937–106977. doi:10.52202/085713-3225 ; arXiv:2408.10609.

[^gene2vec]: Du J, Jia P, Dai Y, Tao C, Zhao Z, Zhi D. Gene2vec: distributed representation of genes based on co-expression. *BMC Genomics.* 2019;20(Suppl 1):82. doi:10.1186/s12864-018-5370-x

[^geneformer]: Theodoris CV, Xiao L, Chopra A, Chaffin MD, Al Sayed ZR, Hill MC, Mantineo H, Brydon EM, et al. Transfer learning enables predictions in network biology. *Nature.* 2023;618(7965):616–624. doi:10.1038/s41586-023-06139-9

[^geneformer-v2]: Chen H, Venkatesh MS, et al. Scaling and quantization of large-scale foundation model enables resource-efficient predictions in network biology. *Nat Comput Sci.* 2026;6(5):450–463. doi:10.1038/s43588-026-00972-4

[^cpa]: Lotfollahi M, Klimovskaia Susmelj A, De Donno C, et al. Predicting cellular responses to complex perturbations in high-throughput screens. *Mol Syst Biol.* 2023;19(6):MSB202211517. doi:10.15252/msb.202211517

[^systema]: Viñas Torné R, Wiatrak M, Piran Z, et al. Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation. *Nat Biotechnol.* 2026;44(6):1050–1059 (published online 25 August 2025). doi:10.1038/s41587-025-02777-8

[^senmayo]: Saul D, Kosinsky RL, Atkinson EJ, Doolittle ML, Zhang X, LeBrasseur NK, Pignolo RJ, Robbins PD, et al. A new gene set identifies senescent cells and predicts senescence-associated pathways across tissues. *Nat Commun.* 2022;13(1):4827. doi:10.1038/s41467-022-32552-1

[^gears]: Roohani Y, Huang K, Leskovec J. Predicting transcriptional outcomes of novel multigene perturbations with GEARS. *Nat Biotechnol.* 2024;42(6):927–935 (published online August 2023). doi:10.1038/s41587-023-01905-6

[^scgpt]: Cui H, Wang C, Maan H, Pang K, Luo F, Duan N, Wang B. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nat Methods.* 2024;21(8):1470–1480. doi:10.1038/s41592-024-02201-0

[^uce]: Rosen Y, Roohani Y, Agrawal A, Samotorčan L, Tabula Sapiens Consortium, Quake SR, Leskovec J. Universal cell embedding provides a foundation model for cell biology. *Nature.* 2026;656(8126):183–191. doi:10.1038/s41586-026-10689-z

[^scfoundation]: Hao M, Gong J, Zeng X, Liu C, Guo Y, Cheng X, Wang T, Ma J, et al. Large-scale foundation model on single-cell transcriptomics. *Nat Methods.* 2024;21(8):1481–1491. doi:10.1038/s41592-024-02305-7

[^prnet]: Qi X, Zhao L, Tian C, Li Y, Chen ZL, Huo P, Chen R, Liu X, Wan B, Yang S, Zhao Y. Predicting transcriptional responses to novel chemical perturbations using deep generative model for drug discovery. *Nat Commun.* 2024;15(1):9256. doi:10.1038/s41467-024-53457-1

[^vcc2026]: Adduri A, Burke D, Caputo J, Datlinger P, Dobin A, Eraslan B, Gilbert LA, Hsu P, et al.; Goodarzi H. Virtual Cell Challenge 2026: Benchmarking zero-shot generalization across cellular contexts. *Cell.* 2026;189(19):5827–5830. doi:10.1016/j.cell.2026.08.004

[^vcc2026-wrapup]: Arc Institute. Virtual Cell Challenge 2026: Winners and Wrap-Up (announcement, 19 November 2026). https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up

[^trace]: Kawsar M, Dip SA, Paul BK, Noman AA, Zhang L, Moni MA. Rejuvenation rankings from CRISPRi screens change with the aging cohort and track cell growth programs. bioRxiv preprint (posted 13 November 2026; not peer-reviewed). doi:10.64898/2026.11.11.766060

[^state]: Adduri AK, et al. Predicting cellular responses to perturbation across diverse contexts with State. *Cell.* 2026;189(19):5914–5931.e20. doi:10.1016/j.cell.2026.07.052

[^plesa]: Plesa AM, Jung S, Wang HH, et al. Transcriptomic reprogramming screen identifies SRSF1 as a regulator of aging. *Nat Aging.* 2026;6(10):2057–2073. doi:10.1038/s43587-026-01234-8 . Data: GSE325735.

[^sengstack]: Sengstack J, Zheng J, Aghayev T, et al. Systematic identification of single transcription factor perturbations that drive cellular and tissue rejuvenation. *Proc Natl Acad Sci USA.* 2026;123(2):e2515183123. doi:10.1073/pnas.2515183123

[^lu]: Lu JY, et al. Prevalent mesenchymal drift in aging and disease is reversed by partial reprogramming. *Cell.* 2025;188(21):5895–5911.e17. doi:10.1016/j.cell.2025.07.031 . Data: GSE297234.

[^gill]: Gill D, et al. Multi-omic rejuvenation of human cells by maturation phase transient reprogramming. *eLife.* 2022;11:e71624. doi:10.7554/eLife.71624 . Data: GSE165180.

[^pasta]: Salignon J, Tsiokou M, Marqués P, et al. Pasta, a Versatile Transcriptomic Clock, Maps the Chemical and Genetic Determinants of Aging and Rejuvenation. *Adv Sci.* 2026;13(57):e76740. doi:10.1002/advs.76740

[^rnaage]: Ren X, Kuan PF. RNAAgeCalc: A multi-tissue transcriptional age calculator. *PLoS One.* 2020;15(8):e0237006. doi:10.1371/journal.pone.0237006

[^fleischer]: Fleischer JG, Schulte R, Tsai HH, Tyagi S, Ibarra A, Shokhirev MN, Huang L, Hetzer MW, Navlakha S. Predicting age from the transcriptome of human dermal fibroblasts. *Genome Biol.* 2018;19(1):221. doi:10.1186/s13059-018-1599-6 . Data: GSE113957.

[^webb]: Webb MD. Reworking wild bootstrap-based inference for clustered errors. *Can J Econ.* 2023;56(3):839–858. doi:10.1111/caje.12661

[^computage]: Kriukov D, Efimov E, Kuzmina E, Dudkovskaia A, Khrameeva EE, Dylov DV. ComputAgeBench: Epigenetic Aging Clocks Benchmark. bioRxiv 2024 (doi:10.1101/2024.06.06.597715); *Proc 31st ACM SIGKDD Conf Knowl Discov Data Min (KDD 2025)*. 2025;2:5560–5570. doi:10.1145/3711896.3737382

[^revive]: Jung S, Arcos Hodar J, Badam TVS, del Sol A. REVIVE: a computational platform for systematically identifying rejuvenating chemical and genetic perturbations. *Aging (Albany NY).* 2025;17(11):2844–2858. doi:10.18632/aging.206342

[^kwon]: Kwon R. Two definitions of young give opposite answers in a fibroblast rejuvenation screen. Zenodo preprint v2, 2026. doi:10.5281/zenodo.23660179

[^huang]: Huang Y, Wang H, Li C, Wilson P. The recoverable resolution of cellular perturbation-response prediction. bioRxiv preprint, 2026. doi:10.64898/2026.09.30.755756

[^hypermap]: Dhaka B, Gao J, Ideker T. HyperMap: An Efficient Framework for Transferring Perturbation Responses Across Diverse Biological Contexts. bioRxiv preprint (posted 27 April 2026). doi:10.64898/2026.04.23.720505

[^scarchon]: Radig J, Droit R, Doncevic D, Li A, Bui DT, Herfurth L, Kühn T, Herrmann C. scArchon: a scalable benchmarking framework for assessing single-cell perturbation models. *Genome Biol.* 2026;27(1):162. doi:10.1186/s13059-026-04104-z

[^cellflow]: Predicting donor-specific cytokine effects on PBMCs. CellFlow documentation. https://cellflow.readthedocs.io/en/stable/notebooks/100_pbmc.html

[^vcbench]: Mao X, Zhang S, Wen Q, Wen X, Jin K, Xu S, Wu H, Yu L, Li Y, Bai L, Liu Q, Ding N, Sun S, Gao Z, Chen S. VCBench: Benchmarking virtual cell models for in-the-wild perturbation response. arXiv:2604.27646 [q-bio.CB] (v2, 23 November 2026). https://arxiv.org/abs/2604.27646
