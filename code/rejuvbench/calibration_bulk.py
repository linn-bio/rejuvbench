"""B5 bulk metric calibration on Plesa GSE325735 (public human counts only).

Never fabricates results. Writes JSON + TSV under an output directory.
Seed, accession, gene universe, and environment are recorded in the run manifest.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

from .baselines import interpolated_duplicate, leave_one_replicate_pair, mean_baseline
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
from .metrics import deg_weights_from_t, drf, mse, weighted_r2_delta, wmse


@dataclass
class CondKey:
    cell_line: str
    genotype: str
    treatment: str


def _is_main_treat(t: str) -> bool:
    return any(h in t for h in MAIN_TREAT_HINTS) and "OFF" not in t


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        prev = min(prev, val)
        adj[i] = prev
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0, 1)
    return out


def welch_t_vs_rest(td: np.ndarray, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """td: (n_genes,), rest: (n_other, n_genes). Returns t, p (two-sided)."""
    # With bulk n=1 for TD profile we approximate vs other condition means.
    # Use one-sample-like contrast: (td - mean_rest) / (sd_rest / sqrt(n))
    mu = rest.mean(axis=0)
    sd = rest.std(axis=0, ddof=1)
    n = rest.shape[0]
    se = sd / np.sqrt(max(n, 1))
    se = np.maximum(se, 1e-8)
    t = (td - mu) / se
    # df ~ n-1
    df = max(n - 1, 1)
    p = 2 * stats.t.sf(np.abs(t), df)
    return t.astype(float), p.astype(float)


def collect_conditions(meta, libs_set):
    rows = []
    for _, r in meta.iterrows():
        if r["organism"] != "Homo sapiens":
            continue
        if r["cell_line"] not in T1A_LINES:
            continue
        if r["library"] not in libs_set:
            continue
        if r["genotype"] not in SHARED_PERTS and r["genotype"] not in CONTROLS:
            continue
        if not _is_main_treat(str(r["treatment"])) and r["genotype"] not in CONTROLS:
            # keep NT WT controls even if treatment is NT
            if not (r["genotype"] == "WT" and str(r["treatment"]) == "NT"):
                continue
        rows.append(r)
    return rows


def run_calibration(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    seed: int = 0,
    top_var: int = 5000,
    min_mean: float = 0.5,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)
    human_rows = collect_conditions(meta, set(libs))

    # Build condition -> list of library indices
    from collections import defaultdict

    cond_libs: dict[tuple, list[int]] = defaultdict(list)
    for r in human_rows:
        key = (r["cell_line"], r["genotype"], str(r["treatment"]))
        cond_libs[key].append(lib_index[r["library"]])

    # Expression matrix for selected libraries
    use_idx = sorted({i for v in cond_libs.values() for i in v})
    expr_all = cpm_log1p(counts[:, use_idx])
    # Remap condition indices into use_idx space
    remap = {old: new for new, old in enumerate(use_idx)}
    cond_reps = {
        k: np.array([remap[i] for i in v], dtype=int) for k, v in cond_libs.items()
    }

    gmask = select_genes(expr_all, min_mean=min_mean, top_var=top_var)
    gene_ids = [g for g, m in zip(genes, gmask) if m]
    expr = expr_all[gmask]  # genes x samples_used
    n_genes = expr.shape[0]

    # Condition means for mean baseline (perturbations only, main treat)
    pert_keys = [
        k
        for k, idxs in cond_reps.items()
        if k[1] in SHARED_PERTS and _is_main_treat(k[2]) and len(idxs) >= 2
    ]
    if not pert_keys:
        raise RuntimeError("No perturbation conditions with n>=2 found")

    pert_means = []
    for k in pert_keys:
        pert_means.append(expr[:, cond_reps[k]].mean(axis=1))
    mu_all = mean_baseline(np.vstack(pert_means))

    # Control profiles (mTagBFP2 preferred, else WT) under main treat or NT
    ctrl_means = []
    for k, idxs in cond_reps.items():
        if k[1] not in CONTROLS:
            continue
        if k[1] == "mTagBFP2" and _is_main_treat(k[2]):
            ctrl_means.append(expr[:, idxs].mean(axis=1))
        elif k[1] == "WT" and (k[2] == "NT" or _is_main_treat(k[2])):
            ctrl_means.append(expr[:, idxs].mean(axis=1))
    mu_ctrl = mean_baseline(np.vstack(ctrl_means)) if ctrl_means else mu_all.copy()

    records = []
    rng = np.random.default_rng(seed)

    for k in sorted(pert_keys):
        idxs = cond_reps[k]
        reps = expr[:, idxs].T  # n_rep x genes
        n_rep = reps.shape[0]
        # Build rest means excluding this condition
        rest = np.vstack(
            [
                expr[:, cond_reps[ok]].mean(axis=1)
                for ok in pert_keys
                if ok != k
            ]
        )

        # Two orientations for n==2; for n>2 one random split
        orientations = []
        if n_rep == 2:
            orientations = [(reps[0], reps[1]), (reps[1], reps[0])]
            mode = "loro-n2"
        else:
            mu_gt, mu_td, mode = leave_one_replicate_pair(reps, seed=seed + (sum(ord(c) for c in "|".join(k)) % 10000))
            orientations = [(mu_gt, mu_td)]

        for ori_i, (mu_gt, mu_td) in enumerate(orientations):
            t_scores, pvals = welch_t_vs_rest(mu_td, rest)
            padj = bh_fdr(pvals)
            alpha = 1.0 - padj
            mu_id = interpolated_duplicate(mu_td, mu_all, alpha)
            w = deg_weights_from_t(t_scores)

            # Metrics for predictors vs GT
            mse_td = mse(mu_gt, mu_td)
            mse_id = mse(mu_gt, mu_id)
            mse_mean = mse(mu_gt, mu_all)
            mse_ctrl = mse(mu_gt, mu_ctrl)
            mse_perf = 0.0

            wmse_td = wmse(mu_gt, mu_td, w)
            wmse_id = wmse(mu_gt, mu_id, w)
            wmse_mean = wmse(mu_gt, mu_all, w)
            wmse_ctrl = wmse(mu_gt, mu_ctrl, w)

            r2_id = weighted_r2_delta(mu_gt, mu_id, mu_all, w)
            r2_mean = weighted_r2_delta(mu_gt, mu_all, mu_all, w)
            r2_ctrl = weighted_r2_delta(mu_gt, mu_ctrl, mu_all, w)
            r2_td = weighted_r2_delta(mu_gt, mu_td, mu_all, w)

            # DRF: positive=ID, negative=mean baseline; also vs control
            drf_mse_mean = drf(mse_id, mse_mean, mse_perf)
            drf_mse_ctrl = drf(mse_id, mse_ctrl, mse_perf)
            drf_wmse_mean = drf(wmse_id, wmse_mean, 0.0)
            drf_wmse_ctrl = drf(wmse_id, wmse_ctrl, 0.0)
            # For R2 (higher better): perfect=1
            drf_r2_mean = drf(r2_id, r2_mean, 1.0)
            drf_r2_ctrl = drf(r2_id, r2_ctrl, 1.0)

            records.append(
                {
                    "cell_line": k[0],
                    "genotype": k[1],
                    "treatment": k[2],
                    "n_rep": n_rep,
                    "low_n": n_rep < 3,
                    "split_mode": mode,
                    "orientation": ori_i,
                    "n_sig_padj_0.05": int((padj < 0.05).sum()),
                    "mse_td": mse_td,
                    "mse_id": mse_id,
                    "mse_mean": mse_mean,
                    "mse_ctrl": mse_ctrl,
                    "wmse_td": wmse_td,
                    "wmse_id": wmse_id,
                    "wmse_mean": wmse_mean,
                    "wmse_ctrl": wmse_ctrl,
                    "wr2_td": r2_td,
                    "wr2_id": r2_id,
                    "wr2_mean": r2_mean,
                    "wr2_ctrl": r2_ctrl,
                    "drf_mse_vs_mean": drf_mse_mean,
                    "drf_mse_vs_ctrl": drf_mse_ctrl,
                    "drf_wmse_vs_mean": drf_wmse_mean,
                    "drf_wmse_vs_ctrl": drf_wmse_ctrl,
                    "drf_wr2_vs_mean": drf_r2_mean,
                    "drf_wr2_vs_ctrl": drf_r2_ctrl,
                }
            )

    # Aggregate: median over conditions (average orientations first)
    import pandas as pd

    df = pd.DataFrame(records)
    per_cond = (
        df.groupby(["cell_line", "genotype", "treatment", "n_rep", "low_n", "split_mode"], as_index=False)
        .mean(numeric_only=True)
    )
    summary = {
        "n_conditions": int(per_cond.shape[0]),
        "n_low_n": int(per_cond["low_n"].sum()),
        "n_genes": n_genes,
        "median_drf_mse_vs_mean": float(per_cond["drf_mse_vs_mean"].median()),
        "median_drf_wmse_vs_mean": float(per_cond["drf_wmse_vs_mean"].median()),
        "median_drf_wr2_vs_mean": float(per_cond["drf_wr2_vs_mean"].median()),
        "median_drf_mse_vs_ctrl": float(per_cond["drf_mse_vs_ctrl"].median()),
        "median_drf_wmse_vs_ctrl": float(per_cond["drf_wmse_vs_ctrl"].median()),
        "median_mse_id": float(per_cond["mse_id"].median()),
        "median_mse_mean": float(per_cond["mse_mean"].median()),
        "median_mse_ctrl": float(per_cond["mse_ctrl"].median()),
        "median_wmse_id": float(per_cond["wmse_id"].median()),
        "median_wmse_mean": float(per_cond["wmse_mean"].median()),
        "median_wr2_id": float(per_cond["wr2_id"].median()),
        "median_wr2_mean": float(per_cond["wr2_mean"].median()),
        "frac_conditions_wmse_id_beats_mean": float(
            (per_cond["wmse_id"] < per_cond["wmse_mean"]).mean()
        ),
        "frac_conditions_drf_wmse_vs_mean_gt_0": float(
            (per_cond["drf_wmse_vs_mean"] > 0).mean()
        ),
    }

    per_cond_path = out_dir / "calibration_per_condition.tsv"
    per_cond.to_csv(per_cond_path, sep="\t", index=False)
    raw_path = out_dir / "calibration_raw_orientations.tsv"
    df.to_csv(raw_path, sep="\t", index=False)

    gene_list_path = out_dir / "gene_universe.txt"
    gene_list_path.write_text("\n".join(gene_ids) + "\n")

    manifest = {
        "accession": "GSE325735",
        "organism_used": "Homo sapiens only (mouse samples excluded)",
        "counts_file": str(counts_path),
        "meta_file": str(meta_path),
        "seed": seed,
        "top_var": top_var,
        "min_mean_log1p_cpm": min_mean,
        "n_genes": n_genes,
        "n_conditions": summary["n_conditions"],
        "split": "leave-one-replicate-out when n=2; labelled low-n",
        "metrics_refs": {
            "DRF_interpolated_duplicate": "Miller, Mejia et al. Nat Biotechnol 2026 doi:10.1038/s41587-026-03307-w",
            "WMSE_weighted_R2delta": "Mejia et al. arXiv:2506.22641",
        },
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "note": "Bulk adaptation of Shift metrics; all conditions with n<3 footnoted low-n. No model weights downloaded.",
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description="Run RejuvBench B5 bulk calibration")
    p.add_argument("--counts", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top-var", type=int, default=5000)
    p.add_argument("--min-mean", type=float, default=0.5)
    args = p.parse_args(argv)
    man = run_calibration(
        args.counts, args.meta, args.out, seed=args.seed, top_var=args.top_var, min_mean=args.min_mean
    )
    print(json.dumps(man["summary"], indent=2))


if __name__ == "__main__":
    main()
