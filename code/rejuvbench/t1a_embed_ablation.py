"""T1a embedding ablation (LEGACY pooled-HVG path).

D15.4: `run_ablation` selects HVG on all T1a libraries (pooled). Do not
cite in main tables. Primary: `t1a_board_d14.run_board`.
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
from .metrics import deg_weights_from_t, mse, wmse
from .stats_lodo import (
    donor_aggregate_diffs,
    exact_donor_signflip,
    wild_cluster_bootstrap_mean_diff,
)
from .t1a_eval import _match_ctrl, _ridge_fit_deltas, _welch_t, collect_condition_means

ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
RANDOM_SEEDS = [0, 1, 2, 3, 4]


def make_random_E(E_template: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(E_template, axis=1)
    mask = norms > 0
    d = E_template.shape[1]
    E = np.zeros_like(E_template)
    if mask.any():
        R = rng.standard_normal((int(mask.sum()), d), dtype=np.float64)
        R /= np.sqrt(d)
        E[mask] = R.astype(np.float32)
    return E


def make_shuffled_E(E_template: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(E_template, axis=1)
    mask = norms > 0
    E = E_template.copy()
    idx = np.where(mask)[0]
    if idx.size > 1:
        perm = rng.permutation(idx.size)
        E[idx] = E_template[idx][perm]
    return E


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


def _predict_with_train(df, test_donor, train_donors, E, alpha):
    train_donors = set(train_donors)
    test_rows = df[(df["donor"] == test_donor) & (df["genotype"].isin(SHARED_PERTS))]
    ridge = _ridge_fit_deltas(df, train_donors, list(SHARED_PERTS), alpha)
    out = []
    for _, r in test_rows.iterrows():
        y = r["profile"]
        g = r["genotype"]
        ctrl = _match_ctrl(df, test_donor, prefer_line=r["cell_line"])
        mu_d = _mean_delta(df, train_donors, g)
        if ctrl is None or mu_d is None:
            continue
        fb = ridge.get(g)
        if fb is None:
            fb = (1.0 / (1.0 + alpha)) * mu_d
        dhat = ridge_embed_delta(E, mu_d, alpha=alpha, fallback_delta=fb)
        out.append({"y": y, "yhat": ctrl + dhat})
    return out


def nested_cv_alpha(df, outer_test_donor, E, alpha_grid=None):
    """Nested CV α on DEG-weighted WMSE; weights from inner-train means only (D14)."""
    from .leak_free import deg_weights_train_only, train_mean_by_genotype, uniform_weights

    alpha_grid = alpha_grid or ALPHA_GRID
    train = [d for d in T1A_DONORS if d != outer_test_donor]
    if len(train) < 2:
        return 1.0, {"fallback": True, "n_train": len(train)}
    scores = {float(a): [] for a in alpha_grid}
    for inner_test in train:
        inner_train = [d for d in train if d != inner_test]
        tm = train_mean_by_genotype(df, inner_train)
        for a in alpha_grid:
            recs = _predict_with_train(df, inner_test, inner_train, E, a)
            if not recs:
                continue
            # Rebuild genotype labels via same loop as _predict_with_train consumers:
            # _predict_with_train returns only y/yhat — recover genotype from parallel walk.
            vals = []
            rows = df[(df["donor"] == inner_test) & (df["genotype"].isin(SHARED_PERTS))]
            # Prefer pairing by order: _predict_with_train iterates same filter
            if len(recs) == len(rows):
                for rec, (_, r) in zip(recs, rows.iterrows()):
                    w = deg_weights_train_only(tm, r["genotype"])
                    if w is None:
                        w = uniform_weights(rec["y"].size)
                    vals.append(wmse(rec["y"], rec["yhat"], w))
            else:
                for rec in recs:
                    w = uniform_weights(rec["y"].size)
                    vals.append(wmse(rec["y"], rec["yhat"], w))
            if vals:
                scores[float(a)].append(float(np.median(vals)))
    med = {a: (float(np.median(v)) if v else float("inf")) for a, v in scores.items()}
    best = min(med, key=med.get)
    return best, {"inner_median_deg_wmse_by_alpha": med, "n_train": len(train)}


def run_ablation(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    top_var: int = 5000,
    min_mean: float = 0.5,
    random_seeds: list[int] | None = None,
    shuffle_seed: int = 0,
) -> dict:
    random_seeds = random_seeds or RANDOM_SEEDS
    out_dir.mkdir(parents=True, exist_ok=True)
    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)
    expr = cpm_log1p(counts)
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
    df = collect_condition_means(expr, gmask, meta, lib_index)

    E_real = {}
    stats = {}
    for kind in ("gene2vec", "geneformer_v1"):
        E, st = align_embeddings(gene_ids, kind)
        E_real[kind] = E
        stats[kind] = st

    # Method registry: name -> E (built before α selection so controls get own nested CV)
    methods: dict[str, np.ndarray] = {
        "embed_gene2vec": E_real["gene2vec"],
        "embed_geneformer_v1": E_real["geneformer_v1"],
        "shuffle_gene2vec": make_shuffled_E(E_real["gene2vec"], shuffle_seed),
        "shuffle_geneformer_v1": make_shuffled_E(E_real["geneformer_v1"], shuffle_seed),
    }
    for s in random_seeds:
        methods[f"random_gene2vec_s{s}"] = make_random_E(E_real["gene2vec"], 10_000 + s)
        methods[f"random_geneformer_v1_s{s}"] = make_random_E(
            E_real["geneformer_v1"], 20_000 + s
        )

    # Nested-CV α per outer fold for EVERY method (incl. shuffle/random) + ridge_delta
    alpha_by_fold: dict[str, dict] = {"ridge_delta": {}}
    cv_log = []
    for test_donor in T1A_DONORS:
        for method, E in methods.items():
            a, info = nested_cv_alpha(df, test_donor, E)
            alpha_by_fold.setdefault(method, {})[test_donor] = a
            cv_log.append(
                {"family": method, "test_donor": test_donor, "alpha": a, "cv": info}
            )
        # ridge_delta: gene-wise shrink via same grid on additive deltas (no E)
        train = [d for d in T1A_DONORS if d != test_donor]
        scores = {float(a): [] for a in ALPHA_GRID}
        from .leak_free import deg_weights_train_only, train_mean_by_genotype, uniform_weights

        for inner_test in train:
            inner_train = [d for d in train if d != inner_test]
            tm_i = train_mean_by_genotype(df, inner_train)
            for a in ALPHA_GRID:
                ridge = _ridge_fit_deltas(df, set(inner_train), list(SHARED_PERTS), a)
                rows = df[(df["donor"] == inner_test) & (df["genotype"].isin(SHARED_PERTS))]
                vals = []
                for _, r in rows.iterrows():
                    ctrl = _match_ctrl(df, inner_test, prefer_line=r["cell_line"])
                    if ctrl is None or r["genotype"] not in ridge:
                        continue
                    yhat = ctrl + ridge[r["genotype"]]
                    w = deg_weights_train_only(tm_i, r["genotype"])
                    if w is None:
                        w = uniform_weights(r["profile"].size)
                    vals.append(wmse(r["profile"], yhat, w))
                if vals:
                    scores[float(a)].append(float(np.median(vals)))
        med = {a: (float(np.median(v)) if v else float("inf")) for a, v in scores.items()}
        best = min(med, key=med.get)
        alpha_by_fold["ridge_delta"][test_donor] = best
        cv_log.append(
            {
                "family": "ridge_delta",
                "test_donor": test_donor,
                "alpha": best,
                "cv": {"inner_median_wmse_by_alpha": med},
            }
        )

    per_cond_rows = []
    delta_store: dict[str, dict[str, np.ndarray]] = {}

    for test_donor in T1A_DONORS:
        train = [d for d in T1A_DONORS if d != test_donor]
        train_mean = {}
        for g in SHARED_PERTS:
            sub = df[(df["donor"].isin(train)) & (df["genotype"] == g)]
            if not sub.empty:
                train_mean[g] = mean_baseline(np.vstack(sub["profile"].to_list()))
        rest_arr = np.vstack(list(train_mean.values())) if train_mean else None
        a_ridge = alpha_by_fold["ridge_delta"][test_donor]
        ridge = _ridge_fit_deltas(df, set(train), list(SHARED_PERTS), a_ridge)
        test_rows = df[(df["donor"] == test_donor) & (df["genotype"].isin(SHARED_PERTS))]
        for _, r in test_rows.iterrows():
            y = r["profile"]
            g = r["genotype"]
            ctrl = _match_ctrl(df, test_donor, prefer_line=r["cell_line"])
            mu_d = _mean_delta(df, set(train), g)
            if ctrl is None or mu_d is None or g not in train_mean:
                continue
            # D14: train-fold DEG only — never y_test
            from .leak_free import deg_weights_train_only, uniform_weights

            w = deg_weights_train_only(train_mean, g)
            if w is None:
                w = uniform_weights(y.size)
            key = f"{test_donor}|{r['cell_line']}|{g}|{r['treatment']}"
            fb = ridge.get(g, (1.0 / (1.0 + a_ridge)) * mu_d)
            delta_store.setdefault(key, {})
            delta_store[key]["additive"] = mu_d
            delta_store[key]["ridge_delta"] = fb
            # baselines as rows once
            per_cond_rows.append(
                {
                    "method": "mean",
                    "test_donor": test_donor,
                    "cell_line": r["cell_line"],
                    "genotype": g,
                    "treatment": r["treatment"],
                    "alpha": None,
                    "wmse": wmse(y, train_mean[g], w),
                    "mse": mse(y, train_mean[g]),
                }
            )
            per_cond_rows.append(
                {
                    "method": "additive",
                    "test_donor": test_donor,
                    "cell_line": r["cell_line"],
                    "genotype": g,
                    "treatment": r["treatment"],
                    "alpha": None,
                    "wmse": wmse(y, ctrl + mu_d, w),
                    "mse": mse(y, ctrl + mu_d),
                }
            )
            per_cond_rows.append(
                {
                    "method": "ridge_delta",
                    "test_donor": test_donor,
                    "cell_line": r["cell_line"],
                    "genotype": g,
                    "treatment": r["treatment"],
                    "alpha": a_ridge,
                    "wmse": wmse(y, ctrl + fb, w),
                    "mse": mse(y, ctrl + fb),
                }
            )
            for method, E in methods.items():
                a = alpha_by_fold[method][test_donor]
                # use ridge fallback at same α for missing genes
                ridge_m = _ridge_fit_deltas(df, set(train), list(SHARED_PERTS), a)
                fb_m = ridge_m.get(g, (1.0 / (1.0 + a)) * mu_d)
                dhat = ridge_embed_delta(E, mu_d, alpha=a, fallback_delta=fb_m)
                yhat = ctrl + dhat
                delta_store[key][method] = dhat
                per_cond_rows.append(
                    {
                        "method": method,
                        "test_donor": test_donor,
                        "cell_line": r["cell_line"],
                        "genotype": g,
                        "treatment": r["treatment"],
                        "alpha": a,
                        "wmse": wmse(y, yhat, w),
                        "mse": mse(y, yhat),
                    }
                )

    pdf = pd.DataFrame(per_cond_rows)
    pdf.to_csv(out_dir / "t1a_embed_ablation_per_condition.tsv", sep="\t", index=False)

    def med_wmse(method):
        sub = pdf[pdf["method"] == method]
        return float(sub["wmse"].median()), float(sub["wmse"].mean()), int(len(sub))

    summary_rows = []
    for m in ("mean", "additive", "ridge_delta", "embed_gene2vec", "embed_geneformer_v1",
              "shuffle_gene2vec", "shuffle_geneformer_v1"):
        med, mean, n = med_wmse(m)
        alphas = pdf.loc[pdf["method"] == m, "alpha"].dropna()
        summary_rows.append(
            {
                "method": m,
                "median_wmse": med,
                "mean_wmse": mean,
                "n": n,
                "alpha_policy": "nested_LODO_CV_train_donors"
                if m not in ("mean", "additive")
                else "n/a",
                "alpha_mode": float(alphas.mode().iloc[0]) if len(alphas) else None,
                "kind": "baseline"
                if m in ("mean", "additive", "ridge_delta")
                else ("ablation" if m.startswith("shuffle") else "embed"),
            }
        )
    for family in ("gene2vec", "geneformer_v1"):
        meds = []
        means = []
        for s in random_seeds:
            med, mean, n = med_wmse(f"random_{family}_s{s}")
            meds.append(med)
            means.append(mean)
        summary_rows.append(
            {
                "method": f"random_{family}",
                "median_wmse": float(np.mean(meds)),
                "median_wmse_sd_across_seeds": float(np.std(meds, ddof=1)),
                "mean_wmse": float(np.mean(means)),
                "n": n,
                "n_seeds": len(random_seeds),
                "alpha_policy": "nested_LODO_CV_own_embedding",
                "kind": "ablation",
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "t1a_embed_ablation_summary.tsv", sep="\t", index=False)

    def donor_inf(method):
        sub = pdf[pdf["method"] == method][["test_donor", "wmse"]].rename(
            columns={"wmse": "wmse_model"}
        )
        base = pdf[pdf["method"] == "mean"][["test_donor", "cell_line", "genotype", "treatment", "wmse"]].rename(
            columns={"wmse": "wmse_mean"}
        )
        # align on donor+condition via merge keys from method rows
        full = pdf[pdf["method"] == method][
            ["test_donor", "cell_line", "genotype", "treatment", "wmse"]
        ].rename(columns={"wmse": "wmse_model"})
        b = pdf[pdf["method"] == "mean"][
            ["test_donor", "cell_line", "genotype", "treatment", "wmse"]
        ].rename(columns={"wmse": "wmse_mean"})
        merged = full.merge(b, on=["test_donor", "cell_line", "genotype", "treatment"])
        agg = donor_aggregate_diffs(
            merged, "wmse_model", "wmse_mean", donor_col="test_donor", how="median"
        )
        diffs = agg["diff"].to_numpy(dtype=float)
        return {
            "point_mean_donor_diff": float(np.mean(diffs)),
            "exact_signflip": exact_donor_signflip(diffs, statistic="mean"),
            "wcb_seed0": wild_cluster_bootstrap_mean_diff(diffs, n_boot=9999, seed=0),
            "per_donor": agg.to_dict(orient="records"),
        }

    inference = {
        m: donor_inf(m)
        for m in (
            "additive",
            "ridge_delta",
            "embed_gene2vec",
            "embed_geneformer_v1",
            "shuffle_gene2vec",
            "shuffle_geneformer_v1",
        )
    }
    for family in ("gene2vec", "geneformer_v1"):
        inference[f"random_{family}_per_seed"] = [
            donor_inf(f"random_{family}_s{s}") for s in random_seeds
        ]

    corr_methods = [
        "additive",
        "ridge_delta",
        "embed_gene2vec",
        "embed_geneformer_v1",
        "shuffle_gene2vec",
        "shuffle_geneformer_v1",
        "random_gene2vec_s0",
        "random_geneformer_v1_s0",
    ]
    corr_rows = []
    keys = list(delta_store.keys())
    for i, a in enumerate(corr_methods):
        for b in corr_methods[i:]:
            rs = []
            for k in keys:
                if a not in delta_store[k] or b not in delta_store[k]:
                    continue
                x, yv = delta_store[k][a], delta_store[k][b]
                if np.std(x) < 1e-12 or np.std(yv) < 1e-12:
                    continue
                rs.append(float(np.corrcoef(x, yv)[0, 1]))
            corr_rows.append(
                {
                    "method_a": a,
                    "method_b": b,
                    "median_pearson_delta": float(np.median(rs)) if rs else None,
                    "mean_pearson_delta": float(np.mean(rs)) if rs else None,
                    "n_conditions": len(rs),
                }
            )
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(out_dir / "t1a_embed_ablation_pred_corr.tsv", sep="\t", index=False)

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

    bundle = {
        "embedding_stats": stats,
        "alpha_grid": ALPHA_GRID,
        "alpha_by_fold": alpha_by_fold,
        "cv_log": cv_log,
        "random_seeds": random_seeds,
        "shuffle_seed": shuffle_seed,
        "inference": inference,
        "summary": summary.to_dict(orient="records"),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": (
            "Nested LODO CV for ridge α on train donors only (per outer fold). "
            "D13.2: real / shuffle / random each select α on their own embedding. "
            "Random: N(0,1)/sqrt(d) on same coverage mask. "
            "Shuffle: permute emb rows among covered genes."
        ),
    }
    (out_dir / "t1a_embed_ablation_inference.json").write_text(
        json.dumps(_clean(bundle), indent=2) + "\n"
    )
    (out_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "task": "T1a_embed_ablation",
                "accession": "GSE325735",
                "n_genes": len(gene_ids),
                "n_condition_rows": int(len(pdf)),
                "methods": sorted(pdf["method"].unique().tolist()),
                "timestamp_utc": bundle["timestamp_utc"],
                "python": sys.version,
                "platform": platform.platform(),
            },
            indent=2,
        )
        + "\n"
    )
    return {"summary": summary, "corr": corr_df, "bundle": bundle}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_ablation(
        root / "data/geo/GSE325735_human_raw_counts.txt.gz",
        root / "data/geo/GSE325735_sample_meta.tsv",
        root / "data/geo/runs/t1a_embed_ablation",
    )
