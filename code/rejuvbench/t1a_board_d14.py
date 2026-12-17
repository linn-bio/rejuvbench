"""D14 leak-free T1a primary board (with strict nested inner-fold isolation).

Per outer LODO fold:
  - Outer HVG top-5000, DEG weights, and PCA fit use outer train_donors only
  - Nested CV selects α / MLP / RFF HPs using inner_train-only HVG,
    inner_train-only DEG weights, and inner_train-only PCA (never inner_test)
  - Score deg_wmse (primary), mse_uniform + pearson_delta (secondary)

Methods (full): mean, control, additive, ridge_delta, embed_gene2vec,
embed_geneformer_v1, shuffle_*, random_* (seeds 0–2), mlp_residual_pca,
rff_residual_pca.
Methods (core_only=True): control, mean, additive, ridge_delta (zero third_party/).
"""
from __future__ import annotations

import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import mean_baseline
from .data_io import (
    SHARED_PERTS,
    cpm_log1p,
    load_counts_matrix,
    load_sample_meta,
    select_genes,
)
from .donors import T1A_DONORS
from .gene_embeddings import align_embeddings, ridge_embed_delta
from .leak_free import (
    deg_weights_train_only,
    nested_cv_alpha_deg,
    score_condition,
    train_mean_by_genotype,
    uniform_weights,
)
from .metrics import drf, wmse
from .t1a_embed_ablation import (
    ALPHA_GRID,
    make_random_E,
    make_shuffled_E,
)
from .t1a_eval import _match_ctrl, _ridge_fit_deltas, collect_condition_means
from .t1a_nonlinear_baselines import (
    PCA_K,
    _MLP,
    _build_xy,
    _fit_pca,
    _predict_delta_mlp,
    _predict_delta_rff,
    _ridge_multi,
    _rff_map,
)
from .t1a_perfold_hvg_deg import _donor_libs, _mean_delta

RANDOM_SEEDS = [0, 1, 2]  # three seeds for random-emb controls
METHODS_LINEAR = ("mean", "additive", "ridge_delta")
METHODS_EMBED = (
    "embed_gene2vec",
    "embed_geneformer_v1",
    "shuffle_gene2vec",
    "shuffle_geneformer_v1",
)
MLP_GRID = [(32, 1e-2), (64, 1e-3), (64, 1e-2)]
RFF_GRID = [(64, 1.0, 1.0), (128, 10.0, 1.0), (128, 1.0, 2.0)]


def _ridge_predict_recs(df, inner_train, inner_test, alpha):
    ridge = _ridge_fit_deltas(df, set(inner_train), list(SHARED_PERTS), alpha)
    rows = df[(df["donor"] == inner_test) & (df["genotype"].isin(SHARED_PERTS))]
    out = []
    for _, r in rows.iterrows():
        ctrl = _match_ctrl(df, inner_test, prefer_line=r["cell_line"])
        if ctrl is None or r["genotype"] not in ridge:
            continue
        out.append(
            {
                "y": r["profile"],
                "yhat": ctrl + ridge[r["genotype"]],
                "genotype": r["genotype"],
                "ctrl": ctrl,
            }
        )
    return out


def _embed_predict_recs(df, inner_train, inner_test, alpha, E):
    out = []
    train = set(inner_train)
    ridge = _ridge_fit_deltas(df, train, list(SHARED_PERTS), alpha)
    rows = df[(df["donor"] == inner_test) & (df["genotype"].isin(SHARED_PERTS))]
    for _, r in rows.iterrows():
        y = r["profile"]
        g = r["genotype"]
        ctrl = _match_ctrl(df, inner_test, prefer_line=r["cell_line"])
        mu_d = _mean_delta(df, train, g)
        if ctrl is None or mu_d is None:
            continue
        fb = ridge.get(g, (1.0 / (1.0 + alpha)) * mu_d)
        dhat = ridge_embed_delta(E, mu_d, alpha=alpha, fallback_delta=fb)
        out.append({"y": y, "yhat": ctrl + dhat, "genotype": g, "ctrl": ctrl})
    return out


def _build_emb_map(gene_ids: list[str], shuffle_seed: int) -> dict[str, np.ndarray]:
    E_g2v, _ = align_embeddings(gene_ids, "gene2vec")
    E_gf, _ = align_embeddings(gene_ids, "geneformer_v1")
    emb_map = {
        "embed_gene2vec": E_g2v,
        "embed_geneformer_v1": E_gf,
        "shuffle_gene2vec": make_shuffled_E(E_g2v, shuffle_seed),
        "shuffle_geneformer_v1": make_shuffled_E(E_gf, shuffle_seed),
    }
    for s in RANDOM_SEEDS:
        emb_map[f"random_gene2vec_s{s}"] = make_random_E(E_g2v, 10_000 + s)
        emb_map[f"random_geneformer_v1_s{s}"] = make_random_E(E_gf, 20_000 + s)
    return emb_map


def _select_inner_hvg_and_df(
    expr: np.ndarray,
    genes: list[str],
    meta: pd.DataFrame,
    lib_index: dict[str, int],
    inner_train: list[str] | set[str],
    min_mean: float = 0.5,
    top_var: int = 5000,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Select HVG strictly on inner_train donors and build inner condition means."""
    inner_train_idx = _donor_libs(meta, lib_index, set(inner_train))
    inner_gmask = select_genes(expr[:, inner_train_idx], min_mean=min_mean, top_var=top_var)
    inner_gene_ids = [g for g, m in zip(genes, inner_gmask) if m]
    inner_df = collect_condition_means(expr, inner_gmask, meta, lib_index)
    return inner_gmask, inner_gene_ids, inner_df


def _fit_inner_pca(
    inner_df: pd.DataFrame,
    inner_train: list[str] | set[str],
    k: int = PCA_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit PCA strictly on inner_train condition profiles (never inner_test)."""
    sub = inner_df[inner_df["donor"].isin(set(inner_train))]
    train_profiles = np.vstack(sub["profile"].to_list())
    return _fit_pca(train_profiles, k)


def _score_recs_deg(
    recs: list[dict],
    tm_inner: dict[str, np.ndarray],
) -> list[float]:
    vals: list[float] = []
    for r in recs:
        w = deg_weights_train_only(tm_inner, r["genotype"])
        if w is None:
            w = uniform_weights(r["y"].size)
        vals.append(wmse(r["y"], r["yhat"], w))
    return vals


def _select_alpha_from_inner_contexts(
    inner_contexts: dict[str, dict],
    predict_recs_fn,
    alpha_grid,
) -> tuple[float, dict]:
    scores = {float(a): [] for a in alpha_grid}
    for inner_test, ctx in inner_contexts.items():
        inner_train = ctx["inner_train"]
        tm_i = ctx["tm"]
        for a in alpha_grid:
            recs = predict_recs_fn(ctx, inner_train, inner_test, float(a))
            if not recs:
                continue
            vals = _score_recs_deg(recs, tm_i)
            if vals:
                scores[float(a)].append(float(np.median(vals)))
    med = {a: (float(np.median(v)) if v else float("inf")) for a, v in scores.items()}
    best = min(med, key=med.get)
    return best, {"inner_median_deg_wmse_by_alpha": med, "n_train": len(inner_contexts)}


def _build_inner_fold_context(
    expr: np.ndarray,
    genes: list[str],
    meta: pd.DataFrame,
    lib_index: dict[str, int],
    inner_train: list[str],
    min_mean: float,
    top_var: int,
    shuffle_seed: int,
    core_only: bool,
) -> dict:
    inner_gmask, inner_gene_ids, inner_df = _select_inner_hvg_and_df(
        expr, genes, meta, lib_index, inner_train, min_mean=min_mean, top_var=top_var
    )
    tm_i = train_mean_by_genotype(inner_df, inner_train)
    ctx: dict = {
        "inner_train": list(inner_train),
        "gmask": inner_gmask,
        "gene_ids": inner_gene_ids,
        "df": inner_df,
        "tm": tm_i,
    }
    if not core_only:
        ctx["emb_map"] = _build_emb_map(inner_gene_ids, shuffle_seed)
        mu_pca_i, comps_i, _ = _fit_inner_pca(inner_df, inner_train, PCA_K)
        ctx["mu_pca"] = mu_pca_i
        ctx["comps"] = comps_i
    return ctx


def _mlp_inner_recs(df_i, inner_train, inner_test, hp_tuple, mu_pca_i, comps_i):
    hidden, l2 = hp_tuple
    X, Y, _ = _build_xy(df_i, inner_train, mu_pca_i, comps_i)
    if X is None:
        return []
    mlp = _MLP(X.shape[1], hidden, Y.shape[1], seed=0)
    mlp.fit(X, Y, l2=l2, lr=1e-2, n_epochs=80, batch=32, seed=0)
    rows = df_i[(df_i["donor"] == inner_test) & (df_i["genotype"].isin(SHARED_PERTS))]
    out = []
    for _, r in rows.iterrows():
        ctrl = _match_ctrl(df_i, inner_test, prefer_line=r["cell_line"])
        if ctrl is None:
            continue
        dhat = _predict_delta_mlp(mlp, ctrl, r["genotype"], mu_pca_i, comps_i)
        out.append(
            {
                "y": r["profile"],
                "yhat": ctrl + dhat,
                "genotype": r["genotype"],
                "ctrl": ctrl,
            }
        )
    return out


def _select_mlp_hp_from_contexts(
    inner_contexts: dict[str, dict],
) -> tuple[tuple[int, float], dict[str, float]]:
    mlp_scores = {i: [] for i in range(len(MLP_GRID))}
    for inner_test, ctx in inner_contexts.items():
        inner_train = ctx["inner_train"]
        df_i = ctx["df"]
        tm_i = ctx["tm"]
        mu_pca_i = ctx["mu_pca"]
        comps_i = ctx["comps"]
        for i, hp in enumerate(MLP_GRID):
            recs = _mlp_inner_recs(df_i, inner_train, inner_test, hp, mu_pca_i, comps_i)
            vals = _score_recs_deg(recs, tm_i)
            if vals:
                mlp_scores[i].append(float(np.median(vals)))
    mlp_inner_med = {
        str(MLP_GRID[i]): (float(np.median(v)) if v else float("inf"))
        for i, v in mlp_scores.items()
    }
    best_i = min(
        range(len(MLP_GRID)),
        key=lambda i: (float(np.median(mlp_scores[i])) if mlp_scores[i] else float("inf")),
    )
    return MLP_GRID[best_i], mlp_inner_med


def _select_rff_hp_from_contexts(
    inner_contexts: dict[str, dict],
) -> tuple[int, float, float]:
    rff_scores = {i: [] for i in range(len(RFF_GRID))}
    for inner_test, ctx in inner_contexts.items():
        inner_train = ctx["inner_train"]
        df_i = ctx["df"]
        tm_i = ctx["tm"]
        mu_pca_i = ctx["mu_pca"]
        comps_i = ctx["comps"]
        X_i, Y_i, _ = _build_xy(df_i, inner_train, mu_pca_i, comps_i)
        if X_i is None:
            continue
        rows = df_i[(df_i["donor"] == inner_test) & (df_i["genotype"].isin(SHARED_PERTS))]
        for i, (nf, al, ls) in enumerate(RFF_GRID):
            phi, W, b = _rff_map(X_i, nf, seed=7, lengthscale=ls)
            coef = _ridge_multi(phi, Y_i, al)
            vals = []
            for _, r in rows.iterrows():
                ctrl = _match_ctrl(df_i, inner_test, prefer_line=r["cell_line"])
                if ctrl is None:
                    continue
                dhat = _predict_delta_rff(coef, W, b, ctrl, r["genotype"], mu_pca_i, comps_i)
                w = deg_weights_train_only(tm_i, r["genotype"])
                if w is None:
                    w = uniform_weights(r["profile"].size)
                vals.append(wmse(r["profile"], ctrl + dhat, w))
            if vals:
                rff_scores[i].append(float(np.median(vals)))
    rff_med = {
        i: (float(np.median(v)) if v else float("inf"))
        for i, v in rff_scores.items()
    }
    best_i = min(rff_med, key=rff_med.get)
    return RFF_GRID[best_i]


def load_mlp_hp_pin_from_bundle(bundle_path: Path) -> dict[str, dict]:
    """Load per-fold mlp_residual_pca {hidden, l2} from a committed D14 bundle.

    Returns mapping test_donor -> {"hidden": int, "l2": float}.
    """
    bundle = json.loads(Path(bundle_path).read_text())
    out: dict[str, dict] = {}
    for row in bundle.get("hp_log", []):
        if row.get("method") != "mlp_residual_pca":
            continue
        hp = row.get("hp") or {}
        if "hidden" not in hp or "l2" not in hp:
            raise ValueError(f"mlp pin row missing hidden/l2: {row}")
        out[str(row["test_donor"])] = {
            "hidden": int(hp["hidden"]),
            "l2": float(hp["l2"]),
        }
    if not out:
        raise ValueError(f"no mlp_residual_pca hp_log entries in {bundle_path}")
    return out


def _sanitize_json(obj):
    """Recursively convert non-finite floats (NaN/Inf) and NumPy scalars to strict JSON."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return _sanitize_json(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _method_family(method: str) -> str:
    if method.startswith("random_gene2vec"):
        return "random_gene2vec"
    if method.startswith("random_geneformer"):
        return "random_geneformer_v1"
    return method


def _summarize_per_condition(pdf: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-condition D14 metrics cleanly across seed families."""
    df = pdf.copy()
    df["family"] = df["method"].map(_method_family)
    gcols = ["test_donor", "cell_line", "genotype", "treatment"]
    agg_cols = [
        "deg_wmse",
        "mse_uniform",
        "pearson_delta",
        "drf_deg_vs_mean",
        "drf_mse_vs_mean",
    ]
    summary_rows = []
    for fam, sub in df.groupby("family"):
        if sub["method"].nunique() > 1:
            agg = sub.groupby(gcols)[agg_cols].median().reset_index()
        else:
            agg = sub
        summary_rows.append(
            {
                "method": fam,
                "median_deg_wmse": float(agg["deg_wmse"].median()),
                "mean_deg_wmse": float(agg["deg_wmse"].mean()),
                "median_mse_uniform": float(agg["mse_uniform"].median()),
                "mean_mse_uniform": float(agg["mse_uniform"].mean()),
                "median_pearson_delta": float(agg["pearson_delta"].median()),
                "median_drf_deg_vs_mean": float(agg["drf_deg_vs_mean"].median())
                if fam != "mean"
                else None,
                "median_drf_mse_vs_mean": float(agg["drf_mse_vs_mean"].median())
                if fam != "mean"
                else None,
                "n": int(len(agg)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values("median_deg_wmse")
    summary["rank_deg_wmse"] = range(1, len(summary) + 1)
    summary = summary.sort_values("median_mse_uniform")
    summary["rank_mse_uniform"] = range(1, len(summary) + 1)
    summary = summary.sort_values("median_deg_wmse").reset_index(drop=True)
    return summary


def run_board(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    top_var: int = 5000,
    min_mean: float = 0.5,
    shuffle_seed: int = 0,
    mlp_hp_by_donor: dict | None = None,
    core_only: bool = False,
    strict_inner_isolation: bool = True,
) -> dict:
    """Run D14 leak-free board.

    mlp_hp_by_donor: optional per-fold pin test_donor -> {hidden, l2}.
    core_only: if True, run only control/mean/additive/ridge_delta with zero third_party/.
    strict_inner_isolation: if True (default), compute inner HVG + inner PCA strictly
      within each inner_train fold so inner_test never enters inner feature selection or PCA.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)
    expr = cpm_log1p(counts)

    per_cond = []
    hp_log = []
    fold_stats = []

    for test_donor in T1A_DONORS:
        print(f"fold {test_donor} ...", flush=True)
        train_donors = [d for d in T1A_DONORS if d != test_donor]
        train_idx = _donor_libs(meta, lib_index, set(train_donors))
        gmask = select_genes(expr[:, train_idx], min_mean=min_mean, top_var=top_var)
        gene_ids = [g for g, m in zip(genes, gmask) if m]
        df = collect_condition_means(expr, gmask, meta, lib_index)
        fold_stats.append(
            {
                "test_donor": test_donor,
                "n_genes": int(gmask.sum()),
                "n_train_libs": len(train_idx),
            }
        )

        # Outer-fold final fit parameters (strictly on all outer train_donors).
        tm = train_mean_by_genotype(df, train_donors)
        emb_map: dict[str, np.ndarray] = {}
        mu_pca = comps = None
        if not core_only:
            emb_map = _build_emb_map(gene_ids, shuffle_seed)
            train_profiles = np.vstack(
                df[df["donor"].isin(train_donors)]["profile"].to_list()
            )
            mu_pca, comps, _ = _fit_pca(train_profiles, PCA_K)

        # Nested CV hyperparameter selection.
        if strict_inner_isolation:
            inner_contexts = {
                inner_test: _build_inner_fold_context(
                    expr=expr,
                    genes=genes,
                    meta=meta,
                    lib_index=lib_index,
                    inner_train=[d for d in train_donors if d != inner_test],
                    min_mean=min_mean,
                    top_var=top_var,
                    shuffle_seed=shuffle_seed,
                    core_only=core_only,
                )
                for inner_test in train_donors
            }
        else:
            inner_contexts = {
                inner_test: {
                    "inner_train": [d for d in train_donors if d != inner_test],
                    "gmask": gmask,
                    "gene_ids": gene_ids,
                    "df": df,
                    "tm": train_mean_by_genotype(
                        df, [d for d in train_donors if d != inner_test]
                    ),
                    "emb_map": emb_map,
                    "mu_pca": mu_pca,
                    "comps": comps,
                }
                for inner_test in train_donors
            }

        a_ridge, info_r = _select_alpha_from_inner_contexts(
            inner_contexts,
            lambda ctx, itrain, itest, a: _ridge_predict_recs(ctx["df"], itrain, itest, a),
            ALPHA_GRID,
        )
        hp_log.append(
            {
                "test_donor": test_donor,
                "method": "ridge_delta",
                "alpha": a_ridge,
                "cv": info_r,
            }
        )

        alpha_emb: dict[str, float] = {}
        if not core_only:
            for name in emb_map:
                a, info = _select_alpha_from_inner_contexts(
                    inner_contexts,
                    lambda ctx, itrain, itest, a, _name=name: _embed_predict_recs(
                        ctx["df"], itrain, itest, a, ctx["emb_map"][_name]
                    ),
                    ALPHA_GRID,
                )
                alpha_emb[name] = a
                hp_log.append(
                    {
                        "test_donor": test_donor,
                        "method": name,
                        "alpha": a,
                        "cv": info,
                    }
                )

        # Final linear fit on outer train_donors
        ridge = _ridge_fit_deltas(df, set(train_donors), list(SHARED_PERTS), a_ridge)

        mlp = rff_coef = W_rff = b_rff = None
        if not core_only:
            assert mu_pca is not None and comps is not None
            mlp_inner_med = None
            mlp_hp_source = "nested_cv"
            if mlp_hp_by_donor is not None:
                if test_donor not in mlp_hp_by_donor:
                    raise KeyError(
                        f"mlp_hp_by_donor missing test_donor={test_donor}; "
                        f"have {sorted(mlp_hp_by_donor)}"
                    )
                pin = mlp_hp_by_donor[test_donor]
                mlp_hp = (int(pin["hidden"]), float(pin["l2"]))
                mlp_hp_source = "pinned_bundle"
            else:
                mlp_hp, mlp_inner_med = _select_mlp_hp_from_contexts(inner_contexts)

            X, Y, _ = _build_xy(df, train_donors, mu_pca, comps)
            mlp = _MLP(X.shape[1], mlp_hp[0], Y.shape[1], seed=0)
            mlp.fit(X, Y, l2=mlp_hp[1], lr=1e-2, n_epochs=200, batch=32, seed=0)

            rff_hp = _select_rff_hp_from_contexts(inner_contexts)
            phi, W_rff, b_rff = _rff_map(X, rff_hp[0], seed=7, lengthscale=rff_hp[2])
            rff_coef = _ridge_multi(phi, Y, rff_hp[1])

            mlp_log_row = {
                "test_donor": test_donor,
                "method": "mlp_residual_pca",
                "hp": {"hidden": mlp_hp[0], "l2": mlp_hp[1]},
                "hp_source": mlp_hp_source,
            }
            if mlp_inner_med is not None:
                mlp_log_row["mlp_inner_med"] = mlp_inner_med
            hp_log.append(mlp_log_row)
            hp_log.append(
                {
                    "test_donor": test_donor,
                    "method": "rff_residual_pca",
                    "hp": {
                        "n_feat": rff_hp[0],
                        "alpha": rff_hp[1],
                        "ls": rff_hp[2],
                    },
                }
            )

        # Score test conditions
        test_rows = df[(df["donor"] == test_donor) & (df["genotype"].isin(SHARED_PERTS))]
        for _, r in test_rows.iterrows():
            y = r["profile"]
            g = r["genotype"]
            ctrl = _match_ctrl(df, test_donor, prefer_line=r["cell_line"])
            mu_d = _mean_delta(df, set(train_donors), g)
            if ctrl is None or mu_d is None or g not in tm:
                continue
            w = deg_weights_train_only(tm, g)
            if w is None:
                w = uniform_weights(y.size)

            preds = {
                "mean": tm[g],
                "control": ctrl,  # basal / negative baseline
                "additive": ctrl + mu_d,
                "ridge_delta": ctrl + ridge.get(g, (1.0 / (1.0 + a_ridge)) * mu_d),
            }
            if not core_only:
                assert mlp is not None and mu_pca is not None and comps is not None
                preds["mlp_residual_pca"] = ctrl + _predict_delta_mlp(
                    mlp, ctrl, g, mu_pca, comps
                )
                preds["rff_residual_pca"] = ctrl + _predict_delta_rff(
                    rff_coef, W_rff, b_rff, ctrl, g, mu_pca, comps
                )
                for name, E in emb_map.items():
                    a = alpha_emb[name]
                    fb = ridge.get(g, (1.0 / (1.0 + a)) * mu_d)
                    dhat = ridge_embed_delta(E, mu_d, alpha=a, fallback_delta=fb)
                    preds[name] = ctrl + dhat

            sc_mean = score_condition(y, preds["mean"], ctrl, w)
            for name, yhat in preds.items():
                sc = score_condition(y, yhat, ctrl, w)
                per_cond.append(
                    {
                        "method": name,
                        "test_donor": test_donor,
                        "cell_line": r["cell_line"],
                        "genotype": g,
                        "treatment": r["treatment"],
                        "deg_wmse": sc["deg_wmse"],
                        "mse_uniform": sc["mse_uniform"],
                        "pearson_delta": sc["pearson_delta"],
                        "drf_deg_vs_mean": drf(
                            sc["deg_wmse"], sc_mean["deg_wmse"], 0.0
                        )
                        if name != "mean"
                        else None,
                        "drf_mse_vs_mean": drf(
                            sc["mse_uniform"], sc_mean["mse_uniform"], 0.0
                        )
                        if name != "mean"
                        else None,
                        "alpha_ridge": a_ridge,
                        "n_genes": int(gmask.sum()),
                        "weight_policy": "train_fold_DEG_only",
                        "alpha_policy": "nested_CV_DEG_WMSE",
                    }
                )

    pdf = pd.DataFrame(per_cond)
    pdf.to_csv(out_dir / "t1a_d14_per_condition.tsv", sep="\t", index=False)

    summary = _summarize_per_condition(pdf)
    summary.to_csv(out_dir / "t1a_d14_summary.tsv", sep="\t", index=False)

    bundle = {
        "task": "T1a_D14_leak_free_board",
        "primary_metric": "deg_wmse_train_fold_weights",
        "secondary_metrics": ["mse_uniform", "pearson_delta"],
        "leak_contract": (
            "no outer_test or inner_test in HVG, DEG weights, PCA, or hyperparams; "
            "nested CV uses strict inner_train HVG, PCA, and DEG WMSE"
            if strict_inner_isolation
            else "no y_test in outer weights, HVG, or hyperparams; nested CV uses DEG WMSE"
        ),
        "strict_inner_isolation": strict_inner_isolation,
        "core_only": core_only,
        "fold_stats": fold_stats,
        "hp_log": hp_log,
        "summary": summary.to_dict(orient="records"),
        "mlp_hp_pin": (
            {k: dict(v) for k, v in mlp_hp_by_donor.items()}
            if mlp_hp_by_donor is not None
            else None
        ),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "t1a_d14_bundle.json").write_text(
        json.dumps(_sanitize_json(bundle), indent=2, allow_nan=False) + "\n"
    )
    (out_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "task": "T1a_D14_board",
                "n_rows": int(len(pdf)),
                "strict_inner_isolation": strict_inner_isolation,
                "core_only": core_only,
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "platform": platform.platform(),
                "timestamp_utc": bundle["timestamp_utc"],
            },
            indent=2,
        )
        + "\n"
    )
    return {"summary": summary, "per_cond": pdf, "bundle": bundle}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = run_board(
        root / "data/geo/GSE325735_human_raw_counts.txt.gz",
        root / "data/geo/GSE325735_sample_meta.tsv",
        root / "data/geo/runs/t1a_d14",
    )
    print(out["summary"].to_string(index=False))
