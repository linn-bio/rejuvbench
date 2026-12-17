"""Train-fold-only cross-perturbation contrast weights and nested-CV helpers (D14 contract).

Contract: y_test / test-donor profiles never enter DEG contrast weights, HVG
selection, or hyperparameter scores. Nested-CV α is selected with the same
WMSE used for final scoring (weights from the *inner* train donors only).
Note: `_welch_t` is a legacy internal name that computes the cross-perturbation
standardized contrast weight `(td - mu_rest) / max(sd_rest / sqrt(n_rest), 1e-8)`
(without target within-perturbation variance; not a two-sample Welch's t-test).
"""
from __future__ import annotations

import numpy as np

from .baselines import mean_baseline
from .data_io import SHARED_PERTS
from .donors import T1A_DONORS
from .metrics import deg_weights_from_t, wmse
from .t1a_eval import _match_ctrl, _welch_t


def train_mean_by_genotype(df, train_donors: set[str] | list[str]) -> dict[str, np.ndarray]:
    train_donors = set(train_donors)
    out = {}
    for g in SHARED_PERTS:
        sub = df[(df["donor"].isin(train_donors)) & (df["genotype"] == g)]
        if not sub.empty:
            out[g] = mean_baseline(np.vstack(sub["profile"].to_list()))
    return out


def deg_weights_train_only(train_mean: dict[str, np.ndarray], genotype: str) -> np.ndarray | None:
    """Cross-perturbation standardized contrast weights from train genotype means only — never y_test."""
    if genotype not in train_mean:
        return None
    rest = [v for g, v in train_mean.items() if g != genotype]
    if len(rest) < 2:
        v = train_mean[genotype]
        return np.ones_like(v) / v.size
    return deg_weights_from_t(_welch_t(train_mean[genotype], np.vstack(rest)))


def uniform_weights(n: int) -> np.ndarray:
    return np.ones(n, dtype=float) / float(n)


def score_condition(y, yhat, ctrl, w_deg):
    """Return deg_wmse, mse_uniform, pearson_delta."""
    from .metrics import mse, pearson_delta

    return {
        "deg_wmse": wmse(y, yhat, w_deg),
        "mse_uniform": mse(y, yhat),
        "pearson_delta": pearson_delta(y, yhat, ctrl),
    }


def nested_cv_alpha_deg(
    df,
    outer_test_donor: str,
    predict_fn,
    alpha_grid,
):
    """Select α by median DEG-WMSE on inner LODO folds.

    predict_fn(inner_train, inner_test, alpha) -> list of dicts with keys
    y, yhat, genotype (and optionally ctrl). Weights from inner_train only.
    """
    train = [d for d in T1A_DONORS if d != outer_test_donor]
    if len(train) < 2:
        return float(alpha_grid[len(alpha_grid) // 2]), {"fallback": True, "n_train": len(train)}
    scores = {float(a): [] for a in alpha_grid}
    for inner_test in train:
        inner_train = [d for d in train if d != inner_test]
        tm = train_mean_by_genotype(df, inner_train)
        for a in alpha_grid:
            recs = predict_fn(inner_train, inner_test, a)
            if not recs:
                continue
            vals = []
            for r in recs:
                w = deg_weights_train_only(tm, r["genotype"])
                if w is None:
                    w = uniform_weights(r["y"].size)
                vals.append(wmse(r["y"], r["yhat"], w))
            if vals:
                scores[float(a)].append(float(np.median(vals)))
    med = {a: (float(np.median(v)) if v else float("inf")) for a, v in scores.items()}
    best = min(med, key=med.get)
    return best, {"inner_median_deg_wmse_by_alpha": med, "n_train": len(train)}
