"""T1a LODO baselines (LEGACY pooled-HVG path).

D15.4: `run_t1a` selects HVG on all T1a libraries (pooled). Do not cite
its medians in main tables. Primary: `t1a_board_d14.run_board`.
"""
from __future__ import annotations

import json
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import mean_baseline
from .data_io import (
    CONTROLS,
    MAIN_TREAT_HINTS,
    SHARED_PERTS,
    T1A_LINES,
    cpm_log1p,
    load_counts_matrix,
    load_sample_meta,
    select_genes,
)
from .donors import LINE_TO_DONOR, T1A_DONORS
from .metrics import deg_weights_from_t, drf, mse, weighted_r2_delta, wmse


def _is_main_treat(t: str) -> bool:
    return any(h in str(t) for h in MAIN_TREAT_HINTS) and "OFF" not in str(t)


def _welch_t(td: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """Compute cross-perturbation standardized contrast score relative to remaining train means.

    Note: Legacy internal name `_welch_t` computes the cross-perturbation mean
    contrast SE ratio `(td - mu_rest) / max(sd_rest / sqrt(n_rest), 1e-8)`
    against the remaining training perturbation means, excluding target
    within-perturbation variance (not a classical two-sample Welch's t-test).
    """
    mu = rest.mean(axis=0)
    sd = rest.std(axis=0, ddof=1)
    se = np.maximum(sd / np.sqrt(max(rest.shape[0], 1)), 1e-8)
    return ((td - mu) / se).astype(float)


def collect_condition_means(
    expr: np.ndarray,
    genes_mask: np.ndarray,
    meta: pd.DataFrame,
    lib_index: dict[str, int],
) -> pd.DataFrame:
    """Return long table of condition means (one row per line×genotype×treat)."""
    rows = []
    human = meta[meta["organism"] == "Homo sapiens"].copy()
    human = human[human["cell_line"].isin(T1A_LINES)]
    human = human[human["library"].isin(lib_index)]
    groups = human.groupby(["cell_line", "genotype", "treatment"], sort=True)
    for (line, geno, treat), g in groups:
        if geno not in SHARED_PERTS and geno not in CONTROLS:
            continue
        if geno in SHARED_PERTS and not _is_main_treat(treat):
            continue
        if geno in CONTROLS and not (_is_main_treat(treat) or treat == "NT"):
            continue
        idxs = [lib_index[lib] for lib in g["library"] if lib in lib_index]
        if len(idxs) < 1:
            continue
        mat = expr[genes_mask][:, idxs]
        mu = mat.mean(axis=1)
        donor = LINE_TO_DONOR[line]
        rows.append(
            {
                "donor": donor,
                "cell_line": line,
                "genotype": geno,
                "treatment": treat,
                "n_rep": len(idxs),
                "profile": mu,
            }
        )
    return pd.DataFrame(rows)


def _match_ctrl(df: pd.DataFrame, donor: str, prefer_line: str | None = None) -> np.ndarray | None:
    sub = df[(df["donor"] == donor) & (df["genotype"].isin(CONTROLS))]
    if sub.empty:
        return None
    # prefer mTagBFP2 main treat on same line
    if prefer_line is not None:
        same = sub[sub["cell_line"] == prefer_line]
        if not same.empty:
            sub = same
    mt = sub[sub["genotype"] == "mTagBFP2"]
    if not mt.empty:
        sub = mt
    main = sub[sub["treatment"].map(_is_main_treat)]
    if not main.empty:
        sub = main
    return mean_baseline(np.vstack(sub["profile"].to_list()))


def _train_pert_delta(
    df: pd.DataFrame, train_donors: set[str], genotype: str
) -> np.ndarray | None:
    deltas = []
    for donor in train_donors:
        perts = df[(df["donor"] == donor) & (df["genotype"] == genotype)]
        if perts.empty:
            continue
        ctrl = _match_ctrl(df, donor)
        if ctrl is None:
            continue
        for _, r in perts.iterrows():
            deltas.append(r["profile"] - ctrl)
    if not deltas:
        return None
    return mean_baseline(np.vstack(deltas))


def _ridge_fit_deltas(
    df: pd.DataFrame, train_donors: set[str], genotypes: list[str], alpha: float
) -> dict[str, np.ndarray]:
    """Gene-wise ridge: for each genotype, shrink delta toward 0 with alpha.

    Equivalent to per-gene: delta_hat = (n/(n+alpha)) * mean_delta when one group.
    With multiple genotypes we fit independently (one-hot groups).
    """
    out = {}
    for g in genotypes:
        deltas = []
        for donor in train_donors:
            perts = df[(df["donor"] == donor) & (df["genotype"] == g)]
            ctrl = _match_ctrl(df, donor)
            if ctrl is None or perts.empty:
                continue
            for _, r in perts.iterrows():
                deltas.append(r["profile"] - ctrl)
        if not deltas:
            continue
        X = np.vstack(deltas)  # n x genes
        n = X.shape[0]
        mu = X.mean(axis=0)
        # ridge toward 0: (n / (n + alpha)) * mu
        out[g] = (n / (n + alpha)) * mu
    return out


def predict_baselines(
    df: pd.DataFrame,
    test_donor: str,
    ridge_alpha: float,
) -> list[dict]:
    train_donors = set(T1A_DONORS) - {test_donor}
    test_rows = df[(df["donor"] == test_donor) & (df["genotype"].isin(SHARED_PERTS))]
    # train mean profiles per genotype
    train_mean = {}
    for g in SHARED_PERTS:
        sub = df[(df["donor"].isin(train_donors)) & (df["genotype"] == g)]
        if sub.empty:
            continue
        train_mean[g] = mean_baseline(np.vstack(sub["profile"].to_list()))
    train_ctrl_profiles = []
    for d in train_donors:
        c = _match_ctrl(df, d)
        if c is not None:
            train_ctrl_profiles.append(c)
    mu_ctrl_train = (
        mean_baseline(np.vstack(train_ctrl_profiles)) if train_ctrl_profiles else None
    )
    ridge = _ridge_fit_deltas(df, train_donors, list(SHARED_PERTS), ridge_alpha)

    records = []
    # rest means for DEG weights: all train pert means
    rest = []
    for g, mu in train_mean.items():
        rest.append(mu)
    rest_arr = np.vstack(rest) if rest else None

    for _, r in test_rows.iterrows():
        y = r["profile"]
        g = r["genotype"]
        ctrl_test = _match_ctrl(df, test_donor, prefer_line=r["cell_line"])
        preds = {}
        if g in train_mean:
            preds["mean"] = train_mean[g]
        if mu_ctrl_train is not None:
            preds["control"] = mu_ctrl_train
        delta = _train_pert_delta(df, train_donors, g)
        if delta is not None and ctrl_test is not None:
            preds["additive"] = ctrl_test + delta
        if g in ridge and ctrl_test is not None:
            preds["ridge_delta"] = ctrl_test + ridge[g]
        if not preds:
            continue
        # DEG weights from |t| of truth vs train rest (diagnostic; not for training leakage of labels into model)
        # D14: train-fold DEG only — never y_test / test profile in weights
        from .leak_free import deg_weights_train_only, uniform_weights

        w = deg_weights_train_only(train_mean, g)
        if w is None:
            w = uniform_weights(y.size)
        mu_all = train_mean.get(g, mu_ctrl_train if mu_ctrl_train is not None else y * 0)
        row = {
            "test_donor": test_donor,
            "cell_line": r["cell_line"],
            "genotype": g,
            "treatment": r["treatment"],
            "n_rep": int(r["n_rep"]),
        }
        for name, yhat in preds.items():
            row[f"mse_{name}"] = mse(y, yhat)
            row[f"wmse_{name}"] = wmse(y, yhat, w)
            row[f"wr2_{name}"] = weighted_r2_delta(y, yhat, mu_all, w)
        # DRF of each model vs mean and control baselines (error metric, perfect=0)
        if "mean" in preds:
            for name in preds:
                if name == "mean":
                    continue
                row[f"drf_wmse_{name}_vs_mean"] = drf(
                    row[f"wmse_{name}"], row["wmse_mean"], 0.0
                )
                row[f"drf_mse_{name}_vs_mean"] = drf(
                    row[f"mse_{name}"], row["mse_mean"], 0.0
                )
        if "control" in preds:
            for name in preds:
                if name == "control":
                    continue
                row[f"drf_wmse_{name}_vs_control"] = drf(
                    row[f"wmse_{name}"], row["wmse_control"], 0.0
                )
        records.append(row)
    return records


def run_t1a(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    seeds: list[int],
    ridge_alpha: float = 1.0,
    top_var: int = 5000,
    min_mean: float = 0.5,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)
    # expression for all libs
    expr = cpm_log1p(counts)
    # gene select on T1a subset libs
    t1a_libs = [
        lib
        for lib, i in lib_index.items()
        if meta.loc[meta["library"] == lib, "cell_line"].isin(T1A_LINES).any()
    ]
    t1a_idx = [lib_index[l] for l in t1a_libs]
    # LEGACY (D15.4): pooled HVG over all T1a libs (includes test donors).
    # Not used for any primary / main-table claim. Primary board is
    # `t1a_board_d14.run_board` (per-fold train-only HVG). Keep this path
    # only for --legacy-fixed-alpha reproduce / appendix diagnostics.
    gmask = select_genes(expr[:, t1a_idx], min_mean=min_mean, top_var=top_var)  # LEGACY pooled HVG
    gene_ids = [g for g, m in zip(genes, gmask) if m]
    df = collect_condition_means(expr, gmask, meta, lib_index)

    all_records = []
    # ridge_alpha is deterministic given data; seed used for bootstrap later & for alpha grid tag
    for seed in seeds:
        # slight seed-dependent ridge alpha jitter disabled — keep alpha fixed; seed tags run
        for donor in T1A_DONORS:
            recs = predict_baselines(df, donor, ridge_alpha=ridge_alpha)
            for r in recs:
                r["seed"] = seed
                r["ridge_alpha"] = ridge_alpha
                all_records.append(r)

    res = pd.DataFrame(all_records)
    res_path = out_dir / "t1a_per_condition.tsv"
    res.to_csv(res_path, sep="\t", index=False)

    # aggregate per seed × model
    models = ["mean", "control", "additive", "ridge_delta"]
    summary_rows = []
    for seed in seeds:
        sub = res[res["seed"] == seed]
        for m in models:
            col = f"wmse_{m}"
            if col not in sub.columns:
                continue
            vals = sub[col].dropna()
            summary_rows.append(
                {
                    "seed": seed,
                    "model": m,
                    "n": int(vals.size),
                    "median_wmse": float(vals.median()) if len(vals) else float("nan"),
                    "mean_wmse": float(vals.mean()) if len(vals) else float("nan"),
                    "median_mse": float(sub[f"mse_{m}"].median())
                    if f"mse_{m}" in sub
                    else float("nan"),
                }
            )
            if m not in ("mean", "control") and f"drf_wmse_{m}_vs_mean" in sub:
                d = sub[f"drf_wmse_{m}_vs_mean"].dropna()
                summary_rows[-1]["median_drf_wmse_vs_mean"] = float(d.median()) if len(d) else float("nan")
                summary_rows[-1]["frac_drf_wmse_vs_mean_gt_0"] = float((d > 0).mean()) if len(d) else float("nan")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "t1a_summary_by_seed.tsv", sep="\t", index=False)

    # LODO fold table: median WMSE per test donor (seed=first)
    fold = (
        res[res["seed"] == seeds[0]]
        .groupby(["test_donor"])
        .agg(
            n=("genotype", "size"),
            median_wmse_mean=("wmse_mean", "median"),
            median_wmse_control=("wmse_control", "median"),
            median_wmse_additive=("wmse_additive", "median"),
            median_wmse_ridge=("wmse_ridge_delta", "median"),
            median_drf_additive=("drf_wmse_additive_vs_mean", "median"),
            median_drf_ridge=("drf_wmse_ridge_delta_vs_mean", "median"),
        )
        .reset_index()
    )
    fold.to_csv(out_dir / "t1a_lodo_folds_seed0.tsv", sep="\t", index=False)

    manifest = {
        "task": "T1a",
        "accession": "GSE325735",
        "organism": "Homo sapiens only",
        "seeds": seeds,
        "ridge_alpha": ridge_alpha,
        "n_genes": int(gmask.sum()),
        "n_condition_rows": int(len(res) // max(len(seeds), 1)),
        "models": {
            "mean": "LODO train-donor same-genotype mean (no external weights)",
            "control": "LODO train-donor mTagBFP2/WT mean",
            "additive": "test-donor control + train mean(pert-ctrl) [local linear]",
            "ridge_delta": f"test-donor control + ridge-shrunk train delta (alpha={ridge_alpha})",
            "gears": "NOT RUN — MIT code license OK but bulk adaptation + heavy deps; see license matrix",
        },
        "gene_ids_head": gene_ids[:5],
        "n_gene_ids": len(gene_ids),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "gene_universe.txt").write_text("\n".join(gene_ids) + "\n")
    fold_summary = {
        "n_donors": len(T1A_DONORS),
        "n_conditions_per_seed": int((res["seed"] == seeds[0]).sum()),
        "median_wmse_by_model_seed0": {
            m: float(summary[(summary.seed == seeds[0]) & (summary.model == m)]["median_wmse"].iloc[0])
            for m in models
            if not summary[(summary.seed == seeds[0]) & (summary.model == m)].empty
        },
        "lodo_folds_seed0": fold.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(fold_summary, indent=2) + "\n")
    return {"manifest": manifest, "summary": fold_summary, "results": res, "summary_df": summary}
