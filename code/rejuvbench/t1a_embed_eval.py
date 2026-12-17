"""T1a embedding eval + Pasta track (LEGACY pooled-HVG on WMSE track).

D15.4: WMSE gene mask is pooled across T1a libs. Do not cite as primary.
Primary: `t1a_board_d14.run_board`.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import mean_baseline
from .data_io import (
    SHARED_PERTS,
    T1A_LINES,
    cpm_log1p,
    load_counts_matrix,
    load_sample_meta,
    select_genes,
)
from .donors import T1A_DONORS
from .gene_embeddings import align_embeddings, ridge_embed_delta
from .metrics import deg_weights_from_t, drf, mse, wmse
from .pasta_score import load_pasta_model, pin_manifest, score_profiles
from .stats_lodo import (
    donor_aggregate_diffs,
    donor_level_effect_and_ci,
    exact_donor_signflip,
    wild_cluster_bootstrap_mean_diff,
)
from .t1a_eval import (
    _match_ctrl,
    _ridge_fit_deltas,
    _welch_t,
    collect_condition_means,
)
from .t1a_pasta_eval import collect_condition_profiles

EMBED_KINDS = ("gene2vec", "geneformer_v1")


def _mean_delta(df, train_donors, genotype):
    deltas = []
    for donor in train_donors:
        perts = df[(df["donor"] == donor) & (df["genotype"] == genotype)]
        ctrl = _match_ctrl(df, donor)
        if ctrl is None or perts.empty:
            continue
        for _, r in perts.iterrows():
            deltas.append(r["profile"] - ctrl)
    if not deltas:
        return None
    return mean_baseline(np.vstack(deltas))


def _predict_all(df, test_donor, E_by_kind, ridge_alpha):
    train_donors = set(T1A_DONORS) - {test_donor}
    test_rows = df[(df["donor"] == test_donor) & (df["genotype"].isin(SHARED_PERTS))]
    train_mean = {}
    for g in SHARED_PERTS:
        sub = df[(df["donor"].isin(train_donors)) & (df["genotype"] == g)]
        if not sub.empty:
            train_mean[g] = mean_baseline(np.vstack(sub["profile"].to_list()))
    ridge = _ridge_fit_deltas(df, train_donors, list(SHARED_PERTS), ridge_alpha)
    rest = list(train_mean.values())
    rest_arr = np.vstack(rest) if rest else None
    out = []
    for _, r in test_rows.iterrows():
        y = r["profile"]
        g = r["genotype"]
        ctrl = _match_ctrl(df, test_donor, prefer_line=r["cell_line"])
        if ctrl is None or g not in train_mean:
            continue
        mu_d = _mean_delta(df, train_donors, g)
        if mu_d is None:
            continue
        fb = ridge.get(g)
        if fb is None:
            n = 1
            fb = (n / (n + ridge_alpha)) * mu_d
        preds = {
            "mean": train_mean[g],
            "additive": ctrl + mu_d,
            "ridge_delta": ctrl + fb,
        }
        for kind, E in E_by_kind.items():
            dhat = ridge_embed_delta(E, mu_d, alpha=ridge_alpha, fallback_delta=fb)
            preds[f"embed_{kind}"] = ctrl + dhat
        # D14: train-fold DEG only — never y_test
        from .leak_free import deg_weights_train_only, uniform_weights

        w = deg_weights_train_only(train_mean, g)
        if w is None:
            w = uniform_weights(y.size)
        out.append(
            {
                "test_donor": test_donor,
                "cell_line": r["cell_line"],
                "genotype": g,
                "treatment": r["treatment"],
                "n_rep": int(r["n_rep"]),
                "y": y,
                "ctrl": ctrl,
                "preds": preds,
                "w": w,
            }
        )
    return out


def _wmse_frame(recs):
    rows = []
    for r in recs:
        row = {
            "test_donor": r["test_donor"],
            "cell_line": r["cell_line"],
            "genotype": r["genotype"],
            "treatment": r["treatment"],
            "n_rep": r["n_rep"],
        }
        for name, yhat in r["preds"].items():
            row[f"mse_{name}"] = mse(r["y"], yhat)
            row[f"wmse_{name}"] = wmse(r["y"], yhat, r["w"])
        for name in r["preds"]:
            if name == "mean":
                continue
            row[f"drf_wmse_{name}_vs_mean"] = drf(
                row[f"wmse_{name}"], row["wmse_mean"], 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _pasta_frame(recs, gene_ids, pasta_model):
    rows = []
    for r in recs:
        y = r["y"][None, :]
        c = r["ctrl"][None, :]
        obs_s = float(score_profiles(gene_ids, y, pasta_model)[0])
        ctrl_s = float(score_profiles(gene_ids, c, pasta_model)[0])
        delta_obs = obs_s - ctrl_s
        row = {
            "test_donor": r["test_donor"],
            "cell_line": r["cell_line"],
            "genotype": r["genotype"],
            "treatment": r["treatment"],
            "delta_obs": delta_obs,
        }
        for name, yhat in r["preds"].items():
            pred_s = float(score_profiles(gene_ids, yhat[None, :], pasta_model)[0])
            dhat = pred_s - ctrl_s
            row[f"delta_hat_{name}"] = dhat
            row[f"abs_err_{name}"] = abs(dhat - delta_obs)
        rows.append(row)
    return pd.DataFrame(rows)


def _donor_inf(df, prefix, models, seeds):
    out = {}
    for m in models:
        if m == "mean":
            continue
        a, b = f"{prefix}{m}", f"{prefix}mean"
        if a not in df.columns:
            continue
        agg = donor_aggregate_diffs(df, a, b, donor_col="test_donor", how="median")
        diffs = agg["diff"].to_numpy(dtype=float)
        sf = exact_donor_signflip(diffs, statistic="mean")
        sf["cols"] = [a, b]
        sf["donor_diffs"] = agg.to_dict(orient="records")
        out[m] = {
            "metric": f"median({a}) - median({b}) per donor",
            "exact_signflip": sf,
            "effect_ci_per_seed": [
                donor_level_effect_and_ci(diffs, n_boot=2000, seed=s) for s in seeds
            ],
            "wild_cluster_bootstrap_per_seed": [
                wild_cluster_bootstrap_mean_diff(diffs, n_boot=9999, seed=s) for s in seeds
            ],
            "point": {
                "mean_donor_diff": float(np.mean(diffs)),
                "median_donor_diff": float(np.median(diffs)),
                "per_donor": agg.to_dict(orient="records"),
            },
        }
    return out


def run_t1a_embed(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    ridge_alpha: float = 1.0,
    seeds: list[int] | None = None,
    top_var: int = 5000,
    min_mean: float = 0.5,
) -> dict:
    seeds = seeds or [0, 1, 2, 3, 4]
    out_dir.mkdir(parents=True, exist_ok=True)
    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)
    expr = cpm_log1p(counts)

    # --- WMSE track: top-var genes ---
    t1a_libs = [
        lib
        for lib in lib_index
        if meta.loc[meta["library"] == lib, "cell_line"].isin(T1A_LINES).any()
    ]
    t1a_idx = [lib_index[l] for l in t1a_libs]
    # LEGACY (D15.4): pooled HVG over all T1a libs (includes test donors).
    # Not used for any primary / main-table claim. Primary board is
    # `t1a_board_d14.run_board` (per-fold train-only HVG).
    gmask = select_genes(expr[:, t1a_idx], min_mean=min_mean, top_var=top_var)  # LEGACY pooled HVG
    gene_ids = [g for g, m in zip(genes, gmask) if m]
    df_wmse = collect_condition_means(expr, gmask, meta, lib_index)
    E_wmse, stats_wmse = {}, {}
    for kind in EMBED_KINDS:
        E, st = align_embeddings(gene_ids, kind)
        E_wmse[kind] = E
        stats_wmse[kind] = st
    recs_w = []
    for donor in T1A_DONORS:
        recs_w.extend(_predict_all(df_wmse, donor, E_wmse, ridge_alpha))
    wmse_df = _wmse_frame(recs_w)
    wmse_df.to_csv(out_dir / "t1a_embed_wmse_per_condition.tsv", sep="\t", index=False)

    # --- Pasta track: pasta gene universe ---
    pasta_model = load_pasta_model()
    pasta_set = set(pasta_model["genes"])
    stripped = [g.split(".")[0] for g in genes]
    pmask = np.array([g in pasta_set for g in stripped], dtype=bool)
    pasta_gene_ids = [g for g, m in zip(stripped, pmask) if m]
    df_pasta = collect_condition_profiles(expr[pmask], pasta_gene_ids, meta, lib_index)
    # rename donor col already set
    E_pasta, stats_pasta = {}, {}
    for kind in EMBED_KINDS:
        E, st = align_embeddings(pasta_gene_ids, kind)
        E_pasta[kind] = E
        stats_pasta[kind] = {**st, "track": "pasta_genes"}
    recs_p = []
    for donor in T1A_DONORS:
        recs_p.extend(_predict_all(df_pasta, donor, E_pasta, ridge_alpha))
    pasta_df = _pasta_frame(recs_p, pasta_gene_ids, pasta_model)
    pasta_df.to_csv(out_dir / "t1a_embed_pasta_per_condition.tsv", sep="\t", index=False)

    models = ["mean", "additive", "ridge_delta"] + [f"embed_{k}" for k in EMBED_KINDS]

    wmse_sum = pd.DataFrame(
        [
            {
                "model": m,
                "n": int(wmse_df[f"wmse_{m}"].size),
                "median_wmse": float(wmse_df[f"wmse_{m}"].median()),
                "mean_wmse": float(wmse_df[f"wmse_{m}"].mean()),
            }
            for m in models
            if f"wmse_{m}" in wmse_df
        ]
    )
    wmse_sum.to_csv(out_dir / "t1a_embed_wmse_summary.tsv", sep="\t", index=False)

    pasta_sum = pd.DataFrame(
        [
            {
                "model": m,
                "n": int(pasta_df[f"abs_err_{m}"].size),
                "median_abs_err": float(pasta_df[f"abs_err_{m}"].median()),
                "mean_abs_err": float(pasta_df[f"abs_err_{m}"].mean()),
            }
            for m in models
            if f"abs_err_{m}" in pasta_df
        ]
    )
    pasta_sum.to_csv(out_dir / "t1a_embed_pasta_summary.tsv", sep="\t", index=False)

    inference = {
        "embedding_stats_wmse_genes": stats_wmse,
        "embedding_stats_pasta_genes": stats_pasta,
        "pasta_pin": pin_manifest(pasta_model),
        "wmse_donor_level": _donor_inf(wmse_df, "wmse_", models, seeds),
        "pasta_donor_level": _donor_inf(pasta_df, "abs_err_", models, seeds),
        "ridge_alpha": ridge_alpha,
        "seeds": seeds,
    }
    # make JSON-safe
    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(x) for x in o]
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    inference = _clean(inference)
    (out_dir / "t1a_embed_inference.json").write_text(json.dumps(inference, indent=2) + "\n")

    manifest = {
        "task": "T1a_embed_ridge",
        "accession": "GSE325735",
        "protocol": "LODO; frozen gene emb + ridge decoder; WMSE on top-var genes; Pasta on pasta-gene universe",
        "models": models,
        "embedding_stats_wmse_genes": stats_wmse,
        "embedding_stats_pasta_genes": stats_pasta,
        "n_conditions_wmse": int(len(wmse_df)),
        "n_conditions_pasta": int(len(pasta_df)),
        "n_genes_wmse": len(gene_ids),
        "n_genes_pasta": len(pasta_gene_ids),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "wmse_summary": wmse_sum,
        "pasta_summary": pasta_sum,
        "inference": inference,
        "manifest": manifest,
    }
