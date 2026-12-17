"""RNAAgeCalc skin/DESeq2 sensitivity scorer (frozen coefficients; GPL-2 upstream).

Pin: third_party/rnaagecalc_pin/ (Bioconductor RNAAgeCalc 1.14.0 coef extract).
Expr path: log2(CPM + 1) as FPKM proxy (gene lengths not pinned; documented).
Missing signature genes: per-sample median impute on log2 scale (no knn).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def default_pin_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "third_party" / "rnaagecalc_pin"


def load_rnaage_model(pin_dir: Path | None = None) -> dict:
    pin = Path(pin_dir) if pin_dir else default_pin_dir()
    coef_df = pd.read_csv(pin / "skin_DESeq2_coefs.csv")
    intercept = float(coef_df.loc[coef_df["feature"] == "(Intercept)", "coef"].iloc[0])
    genes = [str(r.feature) for r in coef_df.itertuples(index=False) if r.feature != "(Intercept)"]
    coef_map = {
        str(r.feature): float(r.coef)
        for r in coef_df.itertuples(index=False)
        if r.feature != "(Intercept)"
    }
    coef = np.array([coef_map[g] for g in genes], dtype=float)
    meta = json.loads((pin / "MANIFEST.json").read_text()) if (pin / "MANIFEST.json").exists() else {}
    return {
        "genes": genes,
        "intercept": intercept,
        "coef": coef,
        "pin_dir": str(pin),
        "n_genes": len(genes),
        "meta": meta,
    }


def pin_manifest(model: dict) -> dict:
    return {
        "tool": "RNAAgeCalc",
        "tissue": "skin",
        "signature": "DESeq2",
        "n_genes": model["n_genes"],
        "pin_dir": model["pin_dir"],
        "upstream": model.get("meta", {}),
    }


def score_cpm_profiles_symbols(
    symbols: list[str],
    profiles_cpm: np.ndarray,
    model: dict,
) -> np.ndarray:
    """profiles_cpm: (n_samples, n_genes) non-log CPM (or FPKM proxy), columns match symbols.
    Returns RNAAge per sample.
    """
    assert profiles_cpm.ndim == 2
    sym_idx = {s.upper(): i for i, s in enumerate(symbols)}
    n = profiles_cpm.shape[0]
    mat = np.empty((n, len(model["genes"])), dtype=float)
    present = []
    for j, g in enumerate(model["genes"]):
        i = sym_idx.get(g.upper())
        if i is None:
            mat[:, j] = np.nan
        else:
            mat[:, j] = profiles_cpm[:, i]
            present.append(j)
    if not present:
        raise RuntimeError("No RNAAgeCalc genes found in expression matrix")
    # log2(x+1); median-impute missing genes per sample
    logmat = np.log2(np.maximum(mat, 0.0) + 1.0)
    for i in range(n):
        row = logmat[i]
        if np.isnan(row).any():
            med = np.nanmedian(row)
            if not np.isfinite(med):
                med = 0.0
            row = np.where(np.isnan(row), med, row)
            logmat[i] = row
    return logmat @ model["coef"] + model["intercept"]
