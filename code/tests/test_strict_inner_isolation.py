import numpy as np
import pandas as pd

from rejuvbench.data_io import CONTROLS, SHARED_PERTS, T1A_LINES, cpm_log1p
from rejuvbench.donors import LINE_TO_DONOR, T1A_DONORS
from rejuvbench.t1a_board_d14 import (
    MLP_GRID,
    RFF_GRID,
    _build_inner_fold_context,
    _fit_inner_pca,
    _select_alpha_from_inner_contexts,
    _select_inner_hvg_and_df,
    _select_mlp_hp_from_contexts,
    _select_rff_hp_from_contexts,
    _ridge_predict_recs,
)
from rejuvbench.t1a_embed_ablation import ALPHA_GRID


def _make_synthetic_panel(seed: int = 42, n_genes: int = 80, spike_inner_test: bool = False, spike_outer_test: bool = False):
    """Build deterministic synthetic 5-donor counts + meta matching T1A_DONORS schema."""
    rng = np.random.default_rng(seed)
    genes = [f"ENSG{10000000000 + i}" for i in range(n_genes)]
    rows_meta = []
    cols_counts = []
    lib_idx = 0

    # Baseline counts: genes 0..39 moderately high; genes 40..79 silent (0) in train
    for line in T1A_LINES[:5]:  # one line per donor D2..D6
        donor = LINE_TO_DONOR[line]
        for geno in ("mTagBFP2",) + SHARED_PERTS[:3]:
            for rep in range(2):
                lib = f"LIB_{lib_idx}"
                lib_idx += 1
                rows_meta.append(
                    {
                        "library": lib,
                        "organism": "Homo sapiens",
                        "cell_line": line,
                        "genotype": geno,
                        "treatment": "3days",
                    }
                )
                vec = np.zeros(n_genes, dtype=np.float32)
                vec[:40] = rng.integers(100, 1500, size=40).astype(np.float32)
                # Make genotype differences deterministic and smooth on first 20 genes
                if geno != "mTagBFP2":
                    g_idx = SHARED_PERTS.index(geno)
                    vec[g_idx * 3 : g_idx * 3 + 5] += 400.0
                if spike_inner_test and donor == "D3":
                    # Inject huge variance into silent genes 40..79 and huge shift in 0..39
                    vec[40:] = 1e6 if rep == 0 else 0.0
                    vec[:10] += 5e5 if rep == 0 else 10.0
                if spike_outer_test and donor == "D2":
                    vec[40:] = 1e6 if rep == 0 else 0.0
                    vec[:10] += 5e5 if rep == 0 else 10.0
                cols_counts.append(vec)

    counts = np.column_stack(cols_counts)
    meta = pd.DataFrame(rows_meta)
    libs = meta["library"].tolist()
    lib_index = {lib: i for i, lib in enumerate(libs)}
    expr = cpm_log1p(counts)
    return genes, libs, lib_index, meta, expr


def test_inner_hvg_and_pca_strictly_exclude_inner_and_outer_test():
    genes, _, lib_index, meta, expr_clean = _make_synthetic_panel(seed=7)
    _, _, _, _, expr_spike_inner = _make_synthetic_panel(seed=7, spike_inner_test=True)
    _, _, _, _, expr_spike_outer = _make_synthetic_panel(seed=7, spike_outer_test=True)

    # Outer test = D2; inner test = D3; inner_train = [D4, D5, D6]
    inner_train = ["D4", "D5", "D6"]

    gmask_clean, gids_clean, df_clean = _select_inner_hvg_and_df(
        expr_clean, genes, meta, lib_index, inner_train, min_mean=0.5, top_var=20
    )
    gmask_si, gids_si, df_si = _select_inner_hvg_and_df(
        expr_spike_inner, genes, meta, lib_index, inner_train, min_mean=0.5, top_var=20
    )
    gmask_so, gids_so, df_so = _select_inner_hvg_and_df(
        expr_spike_outer, genes, meta, lib_index, inner_train, min_mean=0.5, top_var=20
    )

    # Non-vacuous check: clean genes selected only from 0..39, never spiked silent 40..79
    assert gids_clean == gids_si == gids_so
    assert np.array_equal(gmask_clean, gmask_si)
    assert np.array_equal(gmask_clean, gmask_so)
    assert all(genes.index(g) < 40 for g in gids_clean)

    # Inner PCA must be bit-identical regardless of extreme perturbations to inner_test (D3) or outer_test (D2)
    mu_clean, comps_clean, _ = _fit_inner_pca(df_clean, inner_train, k=8)
    mu_si, comps_si, _ = _fit_inner_pca(df_si, inner_train, k=8)
    mu_so, comps_so, _ = _fit_inner_pca(df_so, inner_train, k=8)

    np.testing.assert_array_equal(mu_clean, mu_si)
    np.testing.assert_array_equal(comps_clean, comps_si)
    np.testing.assert_array_equal(mu_clean, mu_so)
    np.testing.assert_array_equal(comps_clean, comps_so)


def test_inner_context_and_hp_selection_isolated_from_outer_test():
    genes, _, lib_index, meta, expr_clean = _make_synthetic_panel(seed=11)
    _, _, _, _, expr_spike_outer = _make_synthetic_panel(seed=11, spike_outer_test=True)

    train_donors = [d for d in T1A_DONORS if d != "D2"]

    def build_ctxs(expr_arr):
        ctxs = {}
        for itest in train_donors:
            itrain = [d for d in train_donors if d != itest]
            ctx = _build_inner_fold_context(
                expr=expr_arr,
                genes=genes,
                meta=meta,
                lib_index=lib_index,
                inner_train=itrain,
                min_mean=0.5,
                top_var=20,
                shuffle_seed=0,
                core_only=True,
            )
            mu_i, comps_i, _ = _fit_inner_pca(ctx["df"], itrain, k=8)
            ctx["mu_pca"] = mu_i
            ctx["comps"] = comps_i
            ctxs[itest] = ctx
        return ctxs

    ctx_clean = build_ctxs(expr_clean)
    ctx_outer = build_ctxs(expr_spike_outer)

    a_clean, info_clean = _select_alpha_from_inner_contexts(
        ctx_clean,
        lambda c, tr, te, a: _ridge_predict_recs(c["df"], tr, te, a),
        ALPHA_GRID,
    )
    a_outer, info_outer = _select_alpha_from_inner_contexts(
        ctx_outer,
        lambda c, tr, te, a: _ridge_predict_recs(c["df"], tr, te, a),
        ALPHA_GRID,
    )
    assert a_clean == a_outer
    assert info_clean == info_outer

    mlp_clean, med_clean = _select_mlp_hp_from_contexts(ctx_clean)
    mlp_outer, med_outer = _select_mlp_hp_from_contexts(ctx_outer)
    assert mlp_clean == mlp_outer
    assert med_clean == med_outer

    rff_clean = _select_rff_hp_from_contexts(ctx_clean)
    rff_outer = _select_rff_hp_from_contexts(ctx_outer)
    assert rff_clean == rff_outer


def test_multiseed_drf_aggregates_per_condition_before_pooled_median():
    """Condition-first 3-seed median must govern both error and DRF metrics."""
    from rejuvbench.t1a_board_d14 import _summarize_per_condition

    # Condition 1: condition median DRF = 0.0 (seeds: -1.0, 0.0, +0.9)
    # Condition 2: condition median DRF = 0.2 (seeds: -0.9, 0.2, +0.9)
    # Condition 3: condition median DRF = 0.4 (seeds: -0.8, 0.4, +0.9)
    # Condition-first median DRF = median([0.0, 0.2, 0.4]) = 0.2.
    # Raw 9-row median DRF = median([-1.0, -0.9, -0.8, 0.0, 0.2, 0.4, 0.9, 0.9, 0.9]) = 0.2?
    # Choose skewed outliers so raw median differs strictly from condition-first median:
    # Seeds per condition:
    #   C1: [-0.90, 0.00, 0.05] -> med = 0.00
    #   C2: [-0.80, 0.20, 0.25] -> med = 0.20
    #   C3: [ 0.30, 0.40, 0.90] -> med = 0.40
    # Sorted raw 9 rows: [-0.90, -0.80, 0.00, 0.05, 0.20, 0.25, 0.30, 0.40, 0.90] -> wait, raw=0.20 too;
    # Make C3 = [-0.70, 0.40, 0.50]:
    # Sorted raw 9 rows: [-0.90, -0.80, -0.70, 0.00, 0.05, 0.20, 0.25, 0.40, 0.50] -> raw med = 0.05 != 0.20!
    seed_drf_deg = {
        ("D2", "L1", "P1", "T1"): [-0.90, 0.00, 0.05],
        ("D3", "L2", "P2", "T1"): [-0.80, 0.20, 0.25],
        ("D4", "L3", "P3", "T1"): [-0.70, 0.40, 0.50],
    }
    seed_drf_mse = {
        ("D2", "L1", "P1", "T1"): [-0.50, -0.10, -0.05],
        ("D3", "L2", "P2", "T1"): [-0.40, 0.10, 0.12],
        ("D4", "L3", "P3", "T1"): [-0.30, 0.30, 0.35],
    }
    rows = []
    for (d, l, g, t), vals_deg in seed_drf_deg.items():
        vals_mse = seed_drf_mse[(d, l, g, t)]
        for s_idx, (vd, vm) in enumerate(zip(vals_deg, vals_mse)):
            rows.append(
                {
                    "method": f"random_gene2vec_s{s_idx}",
                    "test_donor": d,
                    "cell_line": l,
                    "genotype": g,
                    "treatment": t,
                    "deg_wmse": 0.30 - 0.10 * vd,
                    "mse_uniform": 0.20 - 0.05 * vm,
                    "pearson_delta": 0.15 + 0.01 * s_idx,
                    "drf_deg_vs_mean": vd,
                    "drf_mse_vs_mean": vm,
                }
            )
    rows.append(
        {
            "method": "mean",
            "test_donor": "D2",
            "cell_line": "L1",
            "genotype": "P1",
            "treatment": "T1",
            "deg_wmse": 0.25,
            "mse_uniform": 0.19,
            "pearson_delta": 0.50,
            "drf_deg_vs_mean": None,
            "drf_mse_vs_mean": None,
        }
    )
    summary = _summarize_per_condition(pd.DataFrame(rows))
    rg = summary.loc[summary["method"] == "random_gene2vec"].iloc[0]
    assert int(rg["n"]) == 3
    assert np.isclose(float(rg["median_drf_deg_vs_mean"]), 0.20, atol=1e-12)
    assert np.isclose(float(rg["median_drf_mse_vs_mean"]), 0.10, atol=1e-12)
    assert np.isclose(float(rg["median_pearson_delta"]), 0.16, atol=1e-12)
