"""T1a Pasta Δage under LODO protocol + donor-level exact sign-flip / Webb WCB.

Scores observed and baseline-predicted profiles with frozen Pasta coefficients.
Does not fine-tune Pasta. No fabricated numbers.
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
    MAIN_TREAT_HINTS,
    SHARED_PERTS,
    T1A_LINES,
    cpm_log1p,
    load_counts_matrix,
    load_sample_meta,
)
from .donors import LINE_TO_DONOR, T1A_DONORS
from .pasta_score import load_pasta_model, pin_manifest, score_profiles
from .stats_lodo import (
    donor_aggregate_diffs,
    donor_level_effect_and_ci,
    exact_donor_signflip,
    wild_cluster_bootstrap_mean_diff,
)
from .t1a_eval import _is_main_treat, _match_ctrl, _ridge_fit_deltas, _train_pert_delta


def _gene_mask_for_pasta(gene_ids: list[str], pasta_genes: list[str]) -> tuple[np.ndarray, list[str]]:
    """Return boolean mask over matrix rows + ordered pasta gene list present in matrix."""
    stripped = [g.split(".")[0] for g in gene_ids]
    # Prefer keeping all pasta genes via full-matrix scoring; mask unused rows for speed
    want = set(pasta_genes)
    mask = np.array([g in want for g in stripped], dtype=bool)
    kept = [g for g, m in zip(stripped, mask) if m]
    return mask, kept


def collect_condition_profiles(
    expr: np.ndarray,
    genes_kept_ids: list[str],
    meta: pd.DataFrame,
    lib_index: dict[str, int],
) -> pd.DataFrame:
    """expr already subset to pasta-overlapping genes (genes x libs)."""
    rows = []
    human = meta[meta["organism"] == "Homo sapiens"].copy()
    human = human[human["cell_line"].isin(T1A_LINES)]
    human = human[human["library"].isin(lib_index)]
    for (line, geno, treat), g in human.groupby(["cell_line", "genotype", "treatment"], sort=True):
        if geno not in SHARED_PERTS and geno not in CONTROLS:
            continue
        if geno in SHARED_PERTS and not _is_main_treat(treat):
            continue
        if geno in CONTROLS and not (_is_main_treat(treat) or treat == "NT"):
            continue
        idxs = [lib_index[lib] for lib in g["library"] if lib in lib_index]
        if not idxs:
            continue
        mu = expr[:, idxs].mean(axis=1)
        rows.append(
            {
                "donor": LINE_TO_DONOR[line],
                "cell_line": line,
                "genotype": geno,
                "treatment": treat,
                "n_rep": len(idxs),
                "profile": mu,
            }
        )
    return pd.DataFrame(rows)


def _predict_lodo_profiles(df: pd.DataFrame, test_donor: str, ridge_alpha: float) -> list[dict]:
    train_donors = set(T1A_DONORS) - {test_donor}
    test_rows = df[(df["donor"] == test_donor) & (df["genotype"].isin(SHARED_PERTS))]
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
    gene_ids = None  # filled by caller via profile length only
    records = []
    for _, r in test_rows.iterrows():
        y = r["profile"]
        g = r["genotype"]
        ctrl_test = _match_ctrl(df, test_donor, prefer_line=r["cell_line"])
        if ctrl_test is None:
            continue
        preds = {}
        if g in train_mean:
            preds["mean"] = train_mean[g]
        if mu_ctrl_train is not None:
            preds["control"] = mu_ctrl_train
        delta = _train_pert_delta(df, train_donors, g)
        if delta is not None:
            preds["additive"] = ctrl_test + delta
        if g in ridge:
            preds["ridge_delta"] = ctrl_test + ridge[g]
        records.append(
            {
                "test_donor": test_donor,
                "cell_line": r["cell_line"],
                "genotype": g,
                "treatment": r["treatment"],
                "n_rep": int(r["n_rep"]),
                "y": y,
                "ctrl": ctrl_test,
                "preds": preds,
            }
        )
    return records


def run_t1a_pasta(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    ridge_alpha: float = 1.0,
    seeds: list[int] | None = None,
) -> dict:
    seeds = seeds or [0, 1, 2, 3, 4]
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_pasta_model()
    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)

    # Restrict to T1a libraries for CPM, then pasta gene rows
    t1a_libs = [
        lib
        for lib, i in lib_index.items()
        if meta.loc[meta["library"] == lib, "cell_line"].isin(T1A_LINES).any()
    ]
    t1a_idx = [lib_index[l] for l in t1a_libs]
    expr_all = cpm_log1p(counts[:, t1a_idx])
    remap = {old: new for new, old in enumerate(t1a_idx)}
    lib_index_t1a = {lib: remap[lib_index[lib]] for lib in t1a_libs}

    mask, kept_ids = _gene_mask_for_pasta(genes, model["genes"])
    expr = expr_all[mask]
    df = collect_condition_profiles(expr, kept_ids, meta, lib_index_t1a)

    rows = []
    for donor in T1A_DONORS:
        for rec in _predict_lodo_profiles(df, donor, ridge_alpha):
            # stack observed + ctrl + preds for one pasta call batch
            names = ["obs", "ctrl"] + list(rec["preds"].keys())
            mats = [rec["y"], rec["ctrl"]] + [rec["preds"][k] for k in rec["preds"]]
            P = np.vstack(mats)
            scores = score_profiles(kept_ids, P, model)
            sc = dict(zip(names, scores))
            d_obs = float(sc["obs"] - sc["ctrl"])
            row = {
                "test_donor": rec["test_donor"],
                "cell_line": rec["cell_line"],
                "genotype": rec["genotype"],
                "treatment": rec["treatment"],
                "n_rep": rec["n_rep"],
                "pasta_obs": float(sc["obs"]),
                "pasta_ctrl": float(sc["ctrl"]),
                "delta_obs": d_obs,
            }
            for name in rec["preds"]:
                d_hat = float(sc[name] - sc["ctrl"])
                row[f"delta_{name}"] = d_hat
                row[f"abs_err_{name}"] = abs(d_hat - d_obs)
                row[f"sign_concord_{name}"] = float(np.sign(d_hat) == np.sign(d_obs)) if d_obs != 0 else float(d_hat == 0)
            rows.append(row)

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "t1a_pasta_per_condition.tsv", sep="\t", index=False)

    models = ["mean", "control", "additive", "ridge_delta"]
    summary = []
    for m in models:
        if f"abs_err_{m}" not in res:
            continue
        summary.append(
            {
                "model": m,
                "n": int(res[f"abs_err_{m}"].notna().sum()),
                "median_abs_err": float(res[f"abs_err_{m}"].median()),
                "mean_abs_err": float(res[f"abs_err_{m}"].mean()),
                "sign_concord_rate": float(res[f"sign_concord_{m}"].mean()),
                "median_delta_pred": float(res[f"delta_{m}"].median()),
                "median_delta_obs": float(res["delta_obs"].median()),
            }
        )
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_dir / "t1a_pasta_summary.tsv", sep="\t", index=False)

    # Donor-level inference: MAE(additive) - MAE(mean)  (negative = additive better)
    inference = {"pasta_pin": pin_manifest(model), "donor_level": {}}
    for m in ["additive", "ridge_delta"]:
        if f"abs_err_{m}" not in res.columns or "abs_err_mean" not in res.columns:
            continue
        agg = donor_aggregate_diffs(res, f"abs_err_{m}", "abs_err_mean", donor_col="test_donor", how="median")
        # rename for clarity: diff = MAE_m - MAE_mean
        diffs = agg["diff"].to_numpy(dtype=float)
        exact = exact_donor_signflip(diffs, statistic="mean")
        exact["cols"] = [f"abs_err_{m}", "abs_err_mean"]
        exact["donor_diffs"] = agg.to_dict(orient="records")
        effect_multi = [donor_level_effect_and_ci(diffs, n_boot=2000, seed=s) for s in seeds]
        wcb_multi = [
            wild_cluster_bootstrap_mean_diff(diffs, n_boot=9999, seed=s) for s in seeds
        ]
        inference["donor_level"][m] = {
            "metric": "median_abs_err(model) - median_abs_err(mean) per donor",
            "exact_signflip": exact,
            "effect_ci_per_seed": effect_multi,
            "wild_cluster_bootstrap_per_seed": wcb_multi,
            "point": {
                "mean_donor_diff": float(np.mean(diffs)),
                "median_donor_diff": float(np.median(diffs)),
                "per_donor": agg.to_dict(orient="records"),
            },
        }

    # Observed Δage descriptive by donor
    obs_fold = (
        res.groupby("test_donor")
        .agg(
            n=("genotype", "size"),
            median_delta_obs=("delta_obs", "median"),
            mean_delta_obs=("delta_obs", "mean"),
        )
        .reset_index()
    )
    obs_fold.to_csv(out_dir / "t1a_pasta_obs_by_donor.tsv", sep="\t", index=False)

    (out_dir / "t1a_pasta_inference.json").write_text(json.dumps(inference, indent=2) + "\n")
    manifest = {
        "task": "T1a_Pasta_delta_age",
        "accession": "GSE325735",
        "protocol": "LODO; Pasta on log1p(CPM)→rank; Δage = Pasta(x)-Pasta(within-donor ctrl)",
        "ridge_alpha": ridge_alpha,
        "n_conditions": int(len(res)),
        "n_pasta_genes_present": int(mask.sum()),
        "pasta_pin": pin_manifest(model),
        "summary": summary,
        "python": sys.version,
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"manifest": manifest, "results": res, "summary": summary_df, "inference": inference}
