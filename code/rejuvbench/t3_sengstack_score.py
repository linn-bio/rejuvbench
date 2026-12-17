"""T3 Sengstack methodological positive-control scorer (D15.7).

Scored under v0.1; forward joint rule in phase2-gate-rules-v0.2.md (C1∧C2).
Design: PD14/PD32 libraries define the passage aging axis; SampleName=UNKNOWN
is the Perturb-seq screen. Concordance = Pearson(guide−NT delta, early−late).
Single neonatal donor — NOT a LODO claim. [PATENT-FIRST: not Linn targets.]
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

PUBLISHED_HITS = [
    ("EZH2", "CRA"),
    ("E2F3", "CRA"),
    ("STAT3", "CRI"),
    ("ZFX", "CRI"),
]
GUIDE_THR = 0.0


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _log1p_cpm_rows(X, libsize: np.ndarray) -> np.ndarray:
    if sparse.issparse(X):
        dens = X.toarray().astype(np.float64)
    else:
        dens = np.asarray(X, dtype=np.float64)
    lib = libsize.astype(np.float64)
    lib[lib <= 0] = 1.0
    return np.log1p(dens * (1e6 / lib[:, None]))


def _mean_log_profile(adata: ad.AnnData, idx: np.ndarray, gene_idx: np.ndarray) -> np.ndarray:
    if idx.size == 0:
        return np.full(gene_idx.size, np.nan)
    X = adata.X[idx][:, gene_idx]
    lib = np.asarray(adata.obs["n_counts"].iloc[idx], dtype=np.float64)
    return _log1p_cpm_rows(X, lib).mean(axis=0)


def _guide_mask(obs: pd.DataFrame, gene: str, arm: str) -> np.ndarray:
    cols = [c for c in obs.columns if c.startswith(f"{gene}_{arm}")]
    m = np.zeros(len(obs), dtype=bool)
    for c in cols:
        m |= obs[c].to_numpy() > GUIDE_THR
    return m


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return float("nan")
    aa, bb = a[m], b[m]
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    denom = np.sqrt((aa**2).sum() * (bb**2).sum())
    if denom <= 0:
        return float("nan")
    return float((aa * bb).sum() / denom)


def run_t3(
    h5ad_path: Path,
    out_dir: Path,
    top_var: int = 5000,
    n_random: int = 200,
    seed: int = 0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = _sha256(h5ad_path)
    print(f"loading {h5ad_path} …", flush=True)
    adata = ad.read_h5ad(h5ad_path)
    obs = adata.obs
    print(f"shape={adata.shape}", flush=True)

    early = obs["PD14"].to_numpy()
    late = obs["PD32"].to_numpy()
    screen = (obs["SampleName"].astype(str) == "UNKNOWN").to_numpy()
    nt_cols = [c for c in obs.columns if c.startswith("NT_")]
    nt = np.zeros(len(obs), dtype=bool)
    for c in nt_cols:
        nt |= obs[c].to_numpy() > GUIDE_THR
    if "WT" in obs.columns:
        nt |= obs["WT"].to_numpy().astype(bool)

    rng = np.random.default_rng(seed)
    ctrl_idx = np.where(early | late | (screen & nt))[0]
    if ctrl_idx.size > 4000:
        ctrl_idx = rng.choice(ctrl_idx, size=4000, replace=False)
    X = adata.X[ctrl_idx].tocsr()
    means = np.asarray(X.mean(axis=0)).ravel()
    sumsq = np.asarray(X.power(2).mean(axis=0)).ravel()
    var = sumsq - means**2
    scores = np.where(means >= 0.05, var, -np.inf)
    gene_idx = np.argsort(scores)[::-1][:top_var]

    early_mu = _mean_log_profile(adata, np.where(early)[0], gene_idx)
    late_mu = _mean_log_profile(adata, np.where(late)[0], gene_idx)
    rejuv_axis = early_mu - late_mu

    nt_screen_idx = np.where(screen & nt)[0]
    nt_mu = _mean_log_profile(adata, nt_screen_idx, gene_idx)
    print(
        f"early={int(early.sum())} late={int(late.sum())} "
        f"screen={int(screen.sum())} nt_screen={nt_screen_idx.size}",
        flush=True,
    )

    rows = []
    for gene, arm in PUBLISHED_HITS:
        m = _guide_mask(obs, gene, arm) & screen
        if arm == "CRA" and "CRA" in obs.columns:
            m &= obs["CRA"].to_numpy().astype(bool)
        if arm == "CRI" and "CRI" in obs.columns:
            m &= obs["CRI"].to_numpy().astype(bool)
        idx = np.where(m)[0]
        delta = _mean_log_profile(adata, idx, gene_idx) - nt_mu
        r = pearson(delta, rejuv_axis)
        rows.append(
            {
                "set": "published_hit",
                "gene": gene,
                "arm": arm,
                "n_cells": int(idx.size),
                "pearson_vs_rejuv_axis": r,
                "pass_positive_concordance": bool(r > 0) if np.isfinite(r) else False,
            }
        )
        print(f"  hit {gene}_{arm}: n={idx.size} r={r:.4f}", flush=True)

    if nt_screen_idx.size >= 40:
        perm = rng.permutation(nt_screen_idx)
        a, b = perm[: nt_screen_idx.size // 2], perm[nt_screen_idx.size // 2 :]
        r_nt = pearson(
            _mean_log_profile(adata, a, gene_idx) - _mean_log_profile(adata, b, gene_idx),
            rejuv_axis,
        )
    else:
        r_nt = float("nan")
    rows.append(
        {
            "set": "nt_split_control",
            "gene": "NT_split",
            "arm": "CTRL",
            "n_cells": int(nt_screen_idx.size),
            "pearson_vs_rejuv_axis": r_nt,
            "pass_positive_concordance": False,
        }
    )

    cra_genes = sorted(
        {c.rsplit("_CRA", 1)[0] for c in obs.columns if "_CRA" in c and not c.startswith("NT")}
    )
    picks = rng.choice(cra_genes, size=min(n_random, len(cra_genes)), replace=False)
    rand_rs = []
    for gene in picks:
        m = _guide_mask(obs, gene, "CRA") & screen
        if "CRA" in obs.columns:
            m &= obs["CRA"].to_numpy().astype(bool)
        idx = np.where(m)[0]
        if idx.size < 15:
            continue
        r = pearson(_mean_log_profile(adata, idx, gene_idx) - nt_mu, rejuv_axis)
        rand_rs.append(r)
        rows.append(
            {
                "set": "random_CRA",
                "gene": gene,
                "arm": "CRA",
                "n_cells": int(idx.size),
                "pearson_vs_rejuv_axis": r,
                "pass_positive_concordance": bool(r > 0) if np.isfinite(r) else False,
            }
        )

    hit_df = pd.DataFrame([r for r in rows if r["set"] == "published_hit"])
    median_hit = float(hit_df["pearson_vs_rejuv_axis"].median()) if len(hit_df) else float("nan")
    median_rand = float(np.nanmedian(rand_rs)) if rand_rs else float("nan")
    frac_rand_ge = (
        float(np.mean(np.asarray(rand_rs) >= median_hit))
        if rand_rs and np.isfinite(median_hit)
        else float("nan")
    )
    c1_literal = bool(
        np.isfinite(median_hit) and median_hit > 0 and (not np.isfinite(r_nt) or r_nt <= 0)
    )
    # C2: hit median at/above 95th pct of random null (equiv. frac(random>=hit) <= 0.05)
    c2_pass = bool(np.isfinite(frac_rand_ge) and frac_rand_ge <= 0.05)
    if c1_literal and c2_pass:
        joint = "established"
    elif c1_literal and not c2_pass:
        joint = "inconclusive"
    else:
        joint = "fail"

    pd.DataFrame(rows).to_csv(out_dir / "t3_sengstack_per_perturbation.tsv", sep="\t", index=False)
    summary = {
        "task": "T3_Sengstack_methodological_positive_control",
        "rules_file": "docs/papers/rejuvbench/phase2-gate-rules-v0.1.md",
        "scope": "methodological only; single neonatal donor; NOT LODO; [PATENT-FIRST]",
        "design_note": (
            "PD14/PD32 = passage aging axis; SampleName=UNKNOWN = Perturb-seq screen; "
            "delta = guide vs NT within screen"
        ),
        "deposit": {
            "figshare_article": "https://doi.org/10.6084/m9.figshare.30898748",
            "file": str(h5ad_path),
            "sha256": sha,
            "license": "CC BY 4.0",
        },
        "n_cells": int(adata.n_obs),
        "n_genes_full": int(adata.n_vars),
        "n_hvg": int(gene_idx.size),
        "n_early_ctrl": int(early.sum()),
        "n_late_ctrl": int(late.sum()),
        "n_nt_screen": int(nt_screen_idx.size),
        "published_hits": PUBLISHED_HITS,
        "median_concordance_published_hits": median_hit,
        "nt_split_control_concordance": r_nt,
        "median_concordance_random_CRA": median_rand,
        "n_random_CRA_scored": int(len(rand_rs)),
        "frac_random_ge_hit_median": frac_rand_ge,
        "C1_literal": c1_literal,
        "C2_pass": c2_pass,
        "joint_positive_control": joint,
        "C2_note": (
            "v0.1 scoring recorded C1 literal only. Forward v0.2 requires C1∧C2 "
            f"(frac_random_ge_hit_median={frac_rand_ge}; C2 needs ≤0.05). "
            f"joint={joint}."
        ),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "t3_sengstack_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in [
        "median_concordance_published_hits", "nt_split_control_concordance",
        "median_concordance_random_CRA", "frac_random_ge_hit_median",
        "C1_literal", "C2_pass", "joint_positive_control",
    ]}, indent=2))
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_t3(
        root / "data/external/sengstack/exp3_merged_not_normalized.h5ad",
        root / "data/geo/runs/t3_sengstack",
    )
