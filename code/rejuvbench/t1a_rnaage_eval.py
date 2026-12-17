"""T1a RNAAgeCalc (skin/DESeq2) Δage under LODO + donor-level inference.

Sensitivity clock; GPL-2 coefficient pin. CPM used as FPKM proxy.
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
    load_counts_matrix,
    load_sample_meta,
)
from .donors import LINE_TO_DONOR, T1A_DONORS
from .genesets import load_ensembl_to_symbol
from .rnaage_score import load_rnaage_model, pin_manifest, score_cpm_profiles_symbols
from .stats_lodo import (
    donor_aggregate_diffs,
    donor_level_effect_and_ci,
    exact_donor_signflip,
    wild_cluster_bootstrap_mean_diff,
)
from .t1a_eval import _match_ctrl, _ridge_fit_deltas, _train_pert_delta
from .t1a_pasta_eval import _predict_lodo_profiles, collect_condition_profiles


def _cpm(counts: np.ndarray) -> np.ndarray:
    lib = np.maximum(counts.sum(axis=0), 1.0)
    return (counts / lib * 1e6).astype(np.float32)


def run_t1a_rnaage(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    ridge_alpha: float = 1.0,
    seeds: list[int] | None = None,
) -> dict:
    seeds = seeds or [0, 1, 2, 3, 4]
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_rnaage_model()
    eid2sym = load_ensembl_to_symbol()

    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)

    t1a_libs = [
        lib
        for lib in lib_index
        if meta.loc[meta["library"] == lib, "cell_line"].isin(T1A_LINES).any()
    ]
    t1a_idx = [lib_index[l] for l in t1a_libs]
    cpm = _cpm(counts[:, t1a_idx])
    remap = {old: new for new, old in enumerate(t1a_idx)}
    lib_index_t1a = {lib: remap[lib_index[lib]] for lib in t1a_libs}

    # Map ensembl → symbol; keep genes that have symbols (for scoring overlap)
    symbols = [eid2sym.get(g, "") for g in genes]
    want = {g.upper() for g in model["genes"]}
    mask = np.array([s.upper() in want for s in symbols], dtype=bool)
    kept_syms = [symbols[i] for i, m in enumerate(mask) if m]
    expr = cpm[mask]
    n_matched = int(mask.sum())

    df = collect_condition_profiles(expr, [genes[i] for i, m in enumerate(mask) if m], meta, lib_index_t1a)

    rows = []
    for donor in T1A_DONORS:
        for rec in _predict_lodo_profiles(df, donor, ridge_alpha):
            names = ["obs", "ctrl"] + list(rec["preds"].keys())
            mats = [rec["y"], rec["ctrl"]] + [rec["preds"][k] for k in rec["preds"]]
            P = np.vstack(mats)
            # clip negative preds from additive/ridge at 0 for log2(x+1)
            P = np.maximum(P, 0.0)
            scores = score_cpm_profiles_symbols(kept_syms, P, model)
            sc = dict(zip(names, scores))
            d_obs = float(sc["obs"] - sc["ctrl"])
            row = {
                "test_donor": rec["test_donor"],
                "cell_line": rec["cell_line"],
                "genotype": rec["genotype"],
                "treatment": rec["treatment"],
                "n_rep": rec["n_rep"],
                "rnaage_obs": float(sc["obs"]),
                "rnaage_ctrl": float(sc["ctrl"]),
                "delta_obs": d_obs,
            }
            for name in rec["preds"]:
                d_hat = float(sc[name] - sc["ctrl"])
                row[f"delta_{name}"] = d_hat
                row[f"abs_err_{name}"] = abs(d_hat - d_obs)
                row[f"sign_concord_{name}"] = (
                    float(np.sign(d_hat) == np.sign(d_obs)) if d_obs != 0 else float(d_hat == 0)
                )
            rows.append(row)

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "t1a_rnaage_per_condition.tsv", sep="\t", index=False)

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
    summary_df.to_csv(out_dir / "t1a_rnaage_summary.tsv", sep="\t", index=False)

    inference = {"rnaage_pin": pin_manifest(model), "donor_level": {}}
    for m in ["additive", "ridge_delta"]:
        if f"abs_err_{m}" not in res.columns or "abs_err_mean" not in res.columns:
            continue
        agg = donor_aggregate_diffs(
            res, f"abs_err_{m}", "abs_err_mean", donor_col="test_donor", how="median"
        )
        diffs = agg["diff"].to_numpy(dtype=float)
        exact = exact_donor_signflip(diffs, statistic="mean")
        exact["cols"] = [f"abs_err_{m}", "abs_err_mean"]
        exact["donor_diffs"] = agg.to_dict(orient="records")
        effect_multi = [donor_level_effect_and_ci(diffs, n_boot=2000, seed=s) for s in seeds]
        wcb_multi = [wild_cluster_bootstrap_mean_diff(diffs, n_boot=9999, seed=s) for s in seeds]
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

    obs_fold = (
        res.groupby("test_donor")
        .agg(
            n=("genotype", "size"),
            median_delta_obs=("delta_obs", "median"),
            mean_delta_obs=("delta_obs", "mean"),
        )
        .reset_index()
    )
    obs_fold.to_csv(out_dir / "t1a_rnaage_obs_by_donor.tsv", sep="\t", index=False)
    (out_dir / "t1a_rnaage_inference.json").write_text(json.dumps(inference, indent=2) + "\n")

    # Concordance with Pasta if available
    pasta_path = Path("data/manifests/t1a_pasta_per_condition.tsv")
    concord = None
    if pasta_path.exists():
        pasta = pd.read_csv(pasta_path, sep="\t")
        key = ["test_donor", "cell_line", "genotype", "treatment"]
        merged = res.merge(pasta[key + ["delta_obs"]].rename(columns={"delta_obs": "pasta_delta_obs"}), on=key)
        if len(merged):
            same = np.sign(merged["delta_obs"]) == np.sign(merged["pasta_delta_obs"])
            concord = {
                "n": int(len(merged)),
                "sign_concord_obs_delta_pasta_vs_rnaage": float(same.mean()),
                "note": "CLOCK-DISCORD rate = 1 - concord on observed Δage sign",
            }

    manifest = {
        "task": "T1a_RNAAgeCalc_delta_age",
        "accession": "GSE325735",
        "protocol": "LODO; RNAAgeCalc skin/DESeq2 on log2(CPM+1) as FPKM proxy; Δage = age(x)-age(within-donor ctrl)",
        "ridge_alpha": ridge_alpha,
        "n_conditions": int(len(res)),
        "n_signature_genes_matched": n_matched,
        "n_signature_genes_listed": model["n_genes"],
        "rnaage_pin": pin_manifest(model),
        "pasta_concordance": concord,
        "summary": summary,
        "python": sys.version,
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "license_note": "GPL-2 coefficient pin from Bioconductor RNAAgeCalc 1.14.0; sensitivity readout only",
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"manifest": manifest, "results": res, "summary": summary_df, "inference": inference}
