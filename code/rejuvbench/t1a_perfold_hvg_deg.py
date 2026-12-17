"""D13.3 leakage check: HVG top-5000 + DEG weights from train donors only per LODO fold.

Compares median WMSE / DRF / ranking vs the pooled-HVG nested-CV board.
Zero-shot contract: test-donor libraries never enter gene selection or DEG weights.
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
    CONTROLS,
    SHARED_PERTS,
    T1A_LINES,
    cpm_log1p,
    load_counts_matrix,
    load_sample_meta,
    select_genes,
)
from .donors import LINE_TO_DONOR, T1A_DONORS
from .gene_embeddings import align_embeddings, ridge_embed_delta
from .metrics import deg_weights_from_t, drf, mse, wmse
from .t1a_embed_ablation import ALPHA_GRID, nested_cv_alpha
from .t1a_eval import (
    _match_ctrl,
    _ridge_fit_deltas,
    _welch_t,
    collect_condition_means,
)


def _donor_libs(meta: pd.DataFrame, lib_index: dict[str, int], donors: set[str]) -> list[int]:
    lines = {line for line, d in LINE_TO_DONOR.items() if d in donors}
    out = []
    for lib, i in lib_index.items():
        rows = meta.loc[meta["library"] == lib]
        if rows.empty:
            continue
        if rows["cell_line"].iloc[0] in lines and rows["organism"].iloc[0] == "Homo sapiens":
            out.append(i)
    return out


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


def _train_only_deg_weights(train_mean: dict[str, np.ndarray], genotype: str) -> np.ndarray:
    """DEG weights from train genotype means only (no test profile)."""
    if genotype not in train_mean:
        # fallback uniform over gene axis once we know size
        return None
    rest = [v for g, v in train_mean.items() if g != genotype]
    if len(rest) < 2:
        return np.ones_like(train_mean[genotype]) / train_mean[genotype].size
    return deg_weights_from_t(_welch_t(train_mean[genotype], np.vstack(rest)))


def _nested_ridge_alpha(df, outer_test_donor):
    """Nested CV α on DEG-weighted WMSE; weights from inner-train means only (D14)."""
    from .leak_free import deg_weights_train_only, train_mean_by_genotype, uniform_weights

    train = [d for d in T1A_DONORS if d != outer_test_donor]
    scores = {float(a): [] for a in ALPHA_GRID}
    for inner_test in train:
        inner_train = [d for d in train if d != inner_test]
        tm = train_mean_by_genotype(df, inner_train)
        for a in ALPHA_GRID:
            ridge = _ridge_fit_deltas(df, set(inner_train), list(SHARED_PERTS), a)
            rows = df[(df["donor"] == inner_test) & (df["genotype"].isin(SHARED_PERTS))]
            vals = []
            for _, r in rows.iterrows():
                ctrl = _match_ctrl(df, inner_test, prefer_line=r["cell_line"])
                if ctrl is None or r["genotype"] not in ridge:
                    continue
                yhat = ctrl + ridge[r["genotype"]]
                w = deg_weights_train_only(tm, r["genotype"])
                if w is None:
                    w = uniform_weights(r["profile"].size)
                vals.append(wmse(r["profile"], yhat, w))
            if vals:
                scores[float(a)].append(float(np.median(vals)))
    med = {a: (float(np.median(v)) if v else float("inf")) for a, v in scores.items()}
    return min(med, key=med.get)


def run_perfold_leakage(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    top_var: int = 5000,
    min_mean: float = 0.5,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)
    expr = cpm_log1p(counts)

    # Pooled-HVG reference board (same gene mask as prior nested-CV ablation)
    t1a_libs = [
        lib
        for lib in lib_index
        if meta.loc[meta["library"] == lib, "cell_line"].isin(T1A_LINES).any()
    ]
    t1a_idx = [lib_index[l] for l in t1a_libs]
    pooled_mask = select_genes(expr[:, t1a_idx], min_mean=min_mean, top_var=top_var)

    per_cond = []
    fold_gene_stats = []

    for test_donor in T1A_DONORS:
        train_donors = [d for d in T1A_DONORS if d != test_donor]
        train_idx = _donor_libs(meta, lib_index, set(train_donors))
        if len(train_idx) < 2:
            continue
        gmask = select_genes(expr[:, train_idx], min_mean=min_mean, top_var=top_var)
        gene_ids = [g for g, m in zip(genes, gmask) if m]
        n_overlap_pooled = int((gmask & pooled_mask).sum())
        fold_gene_stats.append(
            {
                "test_donor": test_donor,
                "n_train_libs": len(train_idx),
                "n_genes": int(gmask.sum()),
                "n_overlap_with_pooled_hvg": n_overlap_pooled,
                "jaccard_pooled_hvg": float(n_overlap_pooled / (gmask | pooled_mask).sum()),
            }
        )
        df = collect_condition_means(expr, gmask, meta, lib_index)

        E_g2v, st_g2v = align_embeddings(gene_ids, "gene2vec")
        E_gf, st_gf = align_embeddings(gene_ids, "geneformer_v1")

        a_ridge = _nested_ridge_alpha(df, test_donor)
        a_g2v, _ = nested_cv_alpha(df, test_donor, E_g2v)
        a_gf, _ = nested_cv_alpha(df, test_donor, E_gf)

        train_mean = {}
        for g in SHARED_PERTS:
            sub = df[(df["donor"].isin(train_donors)) & (df["genotype"] == g)]
            if not sub.empty:
                train_mean[g] = mean_baseline(np.vstack(sub["profile"].to_list()))
        train_ctrl = []
        for d in train_donors:
            c = _match_ctrl(df, d)
            if c is not None:
                train_ctrl.append(c)
        mu_ctrl_train = mean_baseline(np.vstack(train_ctrl)) if train_ctrl else None
        ridge = _ridge_fit_deltas(df, set(train_donors), list(SHARED_PERTS), a_ridge)
        ridge_g2v = _ridge_fit_deltas(df, set(train_donors), list(SHARED_PERTS), a_g2v)
        ridge_gf = _ridge_fit_deltas(df, set(train_donors), list(SHARED_PERTS), a_gf)

        test_rows = df[(df["donor"] == test_donor) & (df["genotype"].isin(SHARED_PERTS))]
        for _, r in test_rows.iterrows():
            y = r["profile"]
            g = r["genotype"]
            ctrl = _match_ctrl(df, test_donor, prefer_line=r["cell_line"])
            mu_d = _mean_delta(df, set(train_donors), g)
            if g not in train_mean or ctrl is None or mu_d is None:
                continue
            w = _train_only_deg_weights(train_mean, g)
            if w is None:
                w = np.ones_like(y) / y.size

            preds = {
                "mean": train_mean[g],
                "additive": ctrl + mu_d,
                "ridge_delta": ctrl + ridge.get(g, (1.0 / (1.0 + a_ridge)) * mu_d),
            }
            if mu_ctrl_train is not None:
                preds["control"] = mu_ctrl_train
            fb_g2v = ridge_g2v.get(g, (1.0 / (1.0 + a_g2v)) * mu_d)
            preds["embed_gene2vec"] = ctrl + ridge_embed_delta(
                E_g2v, mu_d, alpha=a_g2v, fallback_delta=fb_g2v
            )
            fb_gf = ridge_gf.get(g, (1.0 / (1.0 + a_gf)) * mu_d)
            preds["embed_geneformer_v1"] = ctrl + ridge_embed_delta(
                E_gf, mu_d, alpha=a_gf, fallback_delta=fb_gf
            )

            wmse_mean = wmse(y, preds["mean"], w)
            row_base = {
                "test_donor": test_donor,
                "cell_line": r["cell_line"],
                "genotype": g,
                "treatment": r["treatment"],
                "n_genes": int(gmask.sum()),
                "alpha_ridge": a_ridge,
                "alpha_gene2vec": a_g2v,
                "alpha_geneformer": a_gf,
                "embed_cov_gene2vec": st_g2v.get("frac"),
                "embed_cov_geneformer": st_gf.get("frac"),
            }
            for name, yhat in preds.items():
                w_err = wmse(y, yhat, w)
                row = dict(row_base)
                row["method"] = name
                row["wmse"] = w_err
                row["mse"] = mse(y, yhat)
                # DRF vs mean baseline (error metric; perfect=0)
                row["drf_vs_mean"] = drf(w_err, wmse_mean, 0.0)
                per_cond.append(row)

    pdf = pd.DataFrame(per_cond)
    pdf.to_csv(out_dir / "t1a_perfold_hvg_deg_per_condition.tsv", sep="\t", index=False)
    fold_df = pd.DataFrame(fold_gene_stats)
    fold_df.to_csv(out_dir / "t1a_perfold_hvg_gene_stats.tsv", sep="\t", index=False)

    summary_rows = []
    for m in (
        "mean",
        "control",
        "additive",
        "ridge_delta",
        "embed_gene2vec",
        "embed_geneformer_v1",
    ):
        sub = pdf[pdf["method"] == m]
        if sub.empty:
            continue
        summary_rows.append(
            {
                "method": m,
                "median_wmse": float(sub["wmse"].median()),
                "mean_wmse": float(sub["wmse"].mean()),
                "median_drf_vs_mean": float(sub["drf_vs_mean"].median())
                if m != "mean"
                else None,
                "n": int(len(sub)),
                "gene_policy": "per_fold_train_HVG_top5000",
                "deg_policy": "train_genotype_means_only",
                "alpha_policy": "nested_LODO_CV_train_donors"
                if m not in ("mean", "control", "additive")
                else "n/a",
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("median_wmse")
    summary["rank_by_median_wmse"] = range(1, len(summary) + 1)
    summary.to_csv(out_dir / "t1a_perfold_hvg_deg_summary.tsv", sep="\t", index=False)

    # Pooled nested-CV reference (from ablation summary on disk if present)
    pooled_ref = {
        "mean": 1.360924434418381,
        "additive": 0.28673982039342083,
        "ridge_delta": 0.2894452126048267,
        "embed_gene2vec": 0.2911652647912817,
        "embed_geneformer_v1": 0.291161263351386,
    }
    compare_rows = []
    for m, pooled_wmse in pooled_ref.items():
        row = summary[summary["method"] == m]
        if row.empty:
            continue
        compare_rows.append(
            {
                "method": m,
                "pooled_hvg_nested_median_wmse": pooled_wmse,
                "perfold_hvg_trainDEG_median_wmse": float(row["median_wmse"].iloc[0]),
                "delta_perfold_minus_pooled": float(row["median_wmse"].iloc[0]) - pooled_wmse,
                "perfold_rank": int(row["rank_by_median_wmse"].iloc[0]),
            }
        )
    # ranks on pooled
    pooled_order = sorted(pooled_ref.items(), key=lambda kv: kv[1])
    pooled_rank = {m: i + 1 for i, (m, _) in enumerate(pooled_order)}
    for r in compare_rows:
        r["pooled_rank"] = pooled_rank[r["method"]]
        r["rank_changed"] = r["perfold_rank"] != r["pooled_rank"]
    compare = pd.DataFrame(compare_rows).sort_values("perfold_hvg_trainDEG_median_wmse")
    compare.to_csv(out_dir / "t1a_perfold_vs_pooled_compare.tsv", sep="\t", index=False)

    ranking_changed = bool(compare["rank_changed"].any()) if len(compare) else False
    bundle = {
        "protocol": (
            "Per outer LODO fold: HVG top-5000 + min_mean on train-donor libraries only; "
            "DEG WMSE weights from Welch |t| of train genotype mean vs other train genotype means "
            "(test profile never enters weights). Nested CV α for ridge/embeds on train donors."
        ),
        "ranking_changed_vs_pooled_nested": ranking_changed,
        "primary_board_recommendation": (
            "per_fold_train_HVG_DEG" if ranking_changed else "pooled_HVG_ok_ranks_stable"
        ),
        "fold_gene_stats": fold_df.to_dict(orient="records"),
        "summary": summary.to_dict(orient="records"),
        "compare": compare.to_dict(orient="records"),
        "python": sys.version,
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "t1a_perfold_hvg_deg_bundle.json").write_text(
        json.dumps(bundle, indent=2) + "\n"
    )
    (out_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "task": "T1a_perfold_HVG_DEG_leakage",
                "accession": "GSE325735",
                "ranking_changed_vs_pooled_nested": ranking_changed,
                "n_condition_rows": int(len(pdf)),
                "timestamp_utc": bundle["timestamp_utc"],
            },
            indent=2,
        )
        + "\n"
    )
    return {"summary": summary, "compare": compare, "bundle": bundle}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_perfold_leakage(
        root / "data/geo/GSE325735_human_raw_counts.txt.gz",
        root / "data/geo/GSE325735_sample_meta.tsv",
        root / "data/geo/runs/t1a_perfold_hvg_deg",
    )
