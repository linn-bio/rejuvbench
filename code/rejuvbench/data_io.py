"""Load public GEO bulk counts + sample metadata for RejuvBench calibration."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd


T1A_LINES = ("AG12657", "AG16359", "AG06294A", "AG09697", "AG13369", "AG12587")
SHARED_PERTS = (
    "HDAC1",
    "OGT",
    "OSKM",
    "PPP1CB",
    "RNASEL",
    "SIRT1",
    "SLC2A13",
    "SRSF1",
    "WDTC1",
)
CONTROLS = ("mTagBFP2", "WT")
MAIN_TREAT_HINTS = ("3days", "3d-ON")  # primary panel dosing windows


def load_sample_meta(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    return df


def load_counts_matrix(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """Return (gene_ids, library_ids, counts float32 matrix genes x samples)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        libs = hdr[1:]
        genes = []
        rows = []
        for line in f:
            p = line.rstrip("\n").split("\t")
            genes.append(p[0].split(".")[0])
            rows.append(np.fromiter((float(x) for x in p[1:]), dtype=np.float32, count=len(libs)))
    mat = np.vstack(rows)
    return genes, libs, mat


def cpm_log1p(counts: np.ndarray) -> np.ndarray:
    """Library-size CPM then log1p. counts: genes x samples."""
    lib = counts.sum(axis=0)
    lib = np.maximum(lib, 1.0)
    cpm = counts / lib * 1e6
    return np.log1p(cpm).astype(np.float32)


def select_genes(expr: np.ndarray, min_mean: float = 0.5, top_var: int = 5000) -> np.ndarray:
    """Return boolean mask over genes."""
    mean = expr.mean(axis=1)
    keep = mean >= min_mean
    idx = np.where(keep)[0]
    if idx.size <= top_var:
        return keep
    var = expr[idx].var(axis=1)
    order = np.argsort(var)[::-1][:top_var]
    mask = np.zeros(expr.shape[0], dtype=bool)
    mask[idx[order]] = True
    return mask
