"""Pasta relative-age scorer (frozen coefficients; MIT upstream).

Pin: third_party/pasta_pin/ (commit + SHA256 of cvfit/beta/genes).
Preprocess aligned with T1a stack: log1p(CPM) → select Pasta genes →
median-impute missing → rank-normalize per sample → glmnet link × beta_Pasta.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def default_pin_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "third_party" / "pasta_pin"


def load_pasta_model(pin_dir: Path | None = None) -> dict:
    pin = Path(pin_dir) if pin_dir else default_pin_dir()
    genes = [g.strip() for g in (pin / "v_genes_model.txt").read_text().splitlines() if g.strip()]
    coef_df = pd.read_csv(pin / "pasta_coefs_lambda_min.tsv", sep="\t")
    intercept = float(coef_df.loc[coef_df["feature"] == "(Intercept)", "coef"].iloc[0])
    coef_map = {
        str(r.feature): float(r.coef)
        for r in coef_df.itertuples(index=False)
        if r.feature != "(Intercept)"
    }
    beta = float((pin / "beta_Pasta.txt").read_text().strip())
    commit = (pin / "COMMIT.txt").read_text().strip() if (pin / "COMMIT.txt").exists() else None
    sha = {}
    if (pin / "SHA256SUMS").exists():
        for line in (pin / "SHA256SUMS").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                sha[parts[1]] = parts[0]
    return {
        "genes": genes,
        "intercept": intercept,
        "coef": np.array([coef_map[g] for g in genes], dtype=float),
        "beta_Pasta": beta,
        "commit": commit,
        "sha256": sha,
        "pin_dir": str(pin),
        "n_genes": len(genes),
    }


def strip_ensembl_version(gene_ids: list[str] | np.ndarray) -> np.ndarray:
    return np.array([str(g).split(".")[0] for g in gene_ids], dtype=object)


def profiles_to_pasta_matrix(
    gene_ids: list[str] | np.ndarray,
    profiles: np.ndarray,
    pasta_genes: list[str],
) -> np.ndarray:
    """profiles: (n_samples, n_genes_in) expression (e.g. log1p CPM).
    Returns (n_samples, n_pasta) rank-normalized matrix ready for scoring.
    Missing Pasta genes filled with per-sample median of observed Pasta genes.
    """
    ids = strip_ensembl_version(gene_ids)
    idx = {g: i for i, g in enumerate(ids)}
    n = profiles.shape[0]
    mat = np.empty((n, len(pasta_genes)), dtype=float)
    present = []
    for j, g in enumerate(pasta_genes):
        if g in idx:
            mat[:, j] = profiles[:, idx[g]]
            present.append(j)
        else:
            mat[:, j] = np.nan
    if not present:
        raise RuntimeError("No Pasta genes found in expression matrix")
    # median impute per sample across observed pasta genes
    for i in range(n):
        row = mat[i]
        med = np.nanmedian(row)
        if not np.isfinite(med):
            med = 0.0
        row[~np.isfinite(row)] = med
        mat[i] = row
    # rank-normalize each sample (average ties)
    ranked = np.empty_like(mat)
    for i in range(n):
        ranked[i] = _rankdata_average(mat[i])
    return ranked


def _rankdata_average(x: np.ndarray) -> np.ndarray:
    """Match R rank(..., ties.method='average')."""
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    sorted_x = x[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        # ranks i..j-1 → average of (i+1)..j in 1-based
        avg = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def pasta_scores(ranked_mat: np.ndarray, model: dict) -> np.ndarray:
    """ranked_mat: (n_samples, n_pasta). Returns Pasta relative scores."""
    raw = model["intercept"] + ranked_mat @ model["coef"]
    return raw * model["beta_Pasta"]


def score_profiles(
    gene_ids: list[str] | np.ndarray,
    profiles: np.ndarray,
    model: dict | None = None,
) -> np.ndarray:
    model = model or load_pasta_model()
    ranked = profiles_to_pasta_matrix(gene_ids, profiles, model["genes"])
    return pasta_scores(ranked, model)


def pin_manifest(model: dict | None = None) -> dict:
    model = model or load_pasta_model()
    return {
        "software": "pasta (jsalignon/pasta)",
        "license": "MIT",
        "git_commit": model["commit"],
        "n_genes": model["n_genes"],
        "beta_Pasta": model["beta_Pasta"],
        "sha256": model["sha256"],
        "pin_dir": model["pin_dir"],
        "preprocess": "log1p(CPM) → Pasta gene select → median impute → rank(ties=average) → glmnet lambda.min × beta_Pasta",
        "note": "Counsel 'evaluation readout only' confirm remains open in license-matrix; MIT code+weights used as frozen readout.",
    }
