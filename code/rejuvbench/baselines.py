"""Baselines for bulk calibration (Shift-style, bulk-adapted).

Bulk adaptation (protocol v0.1): when biological n < 3, leave-one-replicate-out
stands in for the single-cell technical duplicate and is labelled low-n.
"""
from __future__ import annotations

import numpy as np


def mean_baseline(profiles: np.ndarray) -> np.ndarray:
    """Mean of condition means (equal weight per condition). profiles: (n_cond, n_genes)."""
    return np.mean(np.asarray(profiles, dtype=float), axis=0)


def control_baseline(control_profiles: np.ndarray) -> np.ndarray:
    return np.mean(np.asarray(control_profiles, dtype=float), axis=0)


def leave_one_replicate_pair(
    replicates: np.ndarray, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, str]:
    """Split replicates into GT and TD profiles.

    replicates: (n_rep, n_genes)
    Returns (mu_gt, mu_td, mode) where mode is 'loro-n2' or 'half-split'.
    """
    x = np.asarray(replicates, dtype=float)
    n = x.shape[0]
    if n < 2:
        raise ValueError("need n>=2 replicates")
    rng = np.random.default_rng(seed)
    if n == 2:
        # leave-one-replicate-out: first as GT, second as TD (caller may swap)
        return x[0], x[1], "loro-n2"
    idx = rng.permutation(n)
    mid = n // 2
    gt = x[idx[:mid]].mean(axis=0)
    td = x[idx[mid:]].mean(axis=0)
    return gt, td, "half-split"


def interpolated_duplicate(
    mu_td: np.ndarray, mu_all: np.ndarray, alpha: np.ndarray
) -> np.ndarray:
    """mu_ID = alpha * mu_TD + (1-alpha) * mu_all (per gene)."""
    a = np.clip(np.asarray(alpha, dtype=float), 0.0, 1.0)
    return a * np.asarray(mu_td, dtype=float) + (1.0 - a) * np.asarray(mu_all, dtype=float)
