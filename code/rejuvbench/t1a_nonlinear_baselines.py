"""D13.7: self-trained open nonlinear baselines on T1a LODO (numpy MLP + RFF).

Per outer fold: train-only HVG; PCA on train profiles; residual head predicts
delta in PCA space from concat(PCA(basal), one-hot genotype). Nested CV on
train donors for hyperparameters. Train-only DEG WMSE weights (D13.3 contract).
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
    SHARED_PERTS,
    T1A_LINES,
    cpm_log1p,
    load_counts_matrix,
    load_sample_meta,
    select_genes,
)
from .donors import LINE_TO_DONOR, T1A_DONORS
from .metrics import deg_weights_from_t, drf, mse, wmse
from .t1a_eval import _match_ctrl, _welch_t, collect_condition_means
from .t1a_perfold_hvg_deg import (
    _donor_libs,
    _mean_delta,
    _train_only_deg_weights,
)

PERT_LIST = list(SHARED_PERTS)
PCA_K = 32


def _onehot(g: str) -> np.ndarray:
    v = np.zeros(len(PERT_LIST), dtype=np.float64)
    if g in PERT_LIST:
        v[PERT_LIST.index(g)] = 1.0
    return v


def _fit_pca(X: np.ndarray, k: int):
    """X: n × d. Return mean, components (k × d), explained."""
    mu = X.mean(axis=0)
    Xc = X - mu
    # economy SVD
    try:
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    except np.linalg.LinAlgError:
        k_eff = min(k, X.shape[0], X.shape[1])
        return mu, np.eye(X.shape[1])[:k_eff], np.ones(k_eff)
    k_eff = min(k, vt.shape[0], X.shape[0])
    comps = vt[:k_eff]
    return mu, comps, s[:k_eff]


def _transform(X, mu, comps):
    return (X - mu) @ comps.T


def _inverse(Z, mu, comps):
    return Z @ comps + mu


class _MLP:
    """2-layer ReLU MLP; Adam; L2 on weights."""

    def __init__(self, d_in, d_hidden, d_out, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1 / np.sqrt(d_in), size=(d_in, d_hidden))
        self.b1 = np.zeros(d_hidden)
        self.W2 = rng.normal(0, 1 / np.sqrt(d_hidden), size=(d_hidden, d_out))
        self.b2 = np.zeros(d_out)

    def forward(self, X):
        H = np.maximum(0.0, X @ self.W1 + self.b1)
        return H @ self.W2 + self.b2, H

    def fit(self, X, Y, l2=1e-3, lr=1e-2, n_epochs=200, batch=64, seed=0):
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        # Adam state
        m = {k: np.zeros_like(v) for k, v in [("W1", self.W1), ("b1", self.b1), ("W2", self.W2), ("b2", self.b2)]}
        v = {k: np.zeros_like(val) for k, val in m.items()}
        t = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for _ in range(n_epochs):
            idx = rng.permutation(n)
            for start in range(0, n, batch):
                sl = idx[start : start + batch]
                xb, yb = X[sl], Y[sl]
                yhat, H = self.forward(xb)
                err = yhat - yb
                # grads
                gW2 = H.T @ err / len(sl) + l2 * self.W2
                gb2 = err.mean(axis=0)
                dH = err @ self.W2.T
                dH *= (H > 0).astype(float)
                gW1 = xb.T @ dH / len(sl) + l2 * self.W1
                gb1 = dH.mean(axis=0)
                grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}
                t += 1
                for name, g in grads.items():
                    m[name] = beta1 * m[name] + (1 - beta1) * g
                    v[name] = beta2 * v[name] + (1 - beta2) * (g * g)
                    mhat = m[name] / (1 - beta1**t)
                    vhat = v[name] / (1 - beta2**t)
                    param = getattr(self, name)
                    param -= lr * mhat / (np.sqrt(vhat) + eps)
                    setattr(self, name, param)
        return self

    def predict(self, X):
        yhat, _ = self.forward(X)
        return yhat


def _rff_map(X, n_feat, seed, lengthscale=1.0):
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    W = rng.normal(0, 1.0 / lengthscale, size=(d, n_feat))
    b = rng.uniform(0, 2 * np.pi, size=n_feat)
    return np.cos(X @ W + b) * np.sqrt(2.0 / n_feat), W, b


def _ridge_multi(X, Y, alpha):
    """Multi-output ridge: (X'X + αI)^{-1} X'Y."""
    d = X.shape[1]
    A = X.T @ X + alpha * np.eye(d)
    try:
        return np.linalg.solve(A, X.T @ Y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, X.T @ Y, rcond=None)[0]


def _build_xy(df, donors, mu, comps, use_residual_target_additive=True):
    """Rows: each train donor×pert condition. X=concat(PCA(ctrl), onehot); Y=PCA(delta)."""
    Xs, Ys, meta = [], [], []
    # D19: pin train-donor row order. Plain set() iteration follows PYTHONHASHSEED and
    # changes Adam mini-batch trajectories for mlp_residual_pca (RFF ridge is
    # order-invariant). Order D5,D4,D2,D6,D3 reproduces D18 Path B freeze median
    # 0.435965 (per-fold leave-one-out filter of this permutation).
    _DONOR_ROW_ORDER = ("D5", "D4", "D2", "D6", "D3")
    donors_set = set(donors)
    donors = [d for d in _DONOR_ROW_ORDER if d in donors_set]
    donors += sorted(donors_set - set(_DONOR_ROW_ORDER))
    for donor in donors:
        ctrl = _match_ctrl(df, donor)
        if ctrl is None:
            continue
        z_ctrl = _transform(ctrl[None, :], mu, comps)[0]
        for g in PERT_LIST:
            rows = df[(df["donor"] == donor) & (df["genotype"] == g)]
            if rows.empty:
                continue
            for _, r in rows.iterrows():
                delta = r["profile"] - ctrl
                if use_residual_target_additive:
                    # residual vs train-mean additive later applied at predict;
                    # here target is full delta in PCA — residual head learns delta
                    pass
                z_delta = _transform((ctrl + delta)[None, :], mu, comps)[0] - z_ctrl
                x = np.concatenate([z_ctrl, _onehot(g)])
                Xs.append(x)
                Ys.append(z_delta)
                meta.append((donor, g))
    if not Xs:
        return None, None, None
    return np.vstack(Xs), np.vstack(Ys), meta


def _predict_delta_mlp(model, ctrl, g, mu, comps):
    z_ctrl = _transform(ctrl[None, :], mu, comps)[0]
    x = np.concatenate([z_ctrl, _onehot(g)])[None, :]
    z_delta = model.predict(x)[0]
    # reconstruct delta in gene space via PCA inverse of (ctrl+delta) - ctrl
    yhat_profile = _inverse((z_ctrl + z_delta)[None, :], mu, comps)[0]
    return yhat_profile - ctrl


def _predict_delta_rff(Wcoef, W, b, ctrl, g, mu, comps):
    z_ctrl = _transform(ctrl[None, :], mu, comps)[0]
    x = np.concatenate([z_ctrl, _onehot(g)])[None, :]
    phi = np.cos(x @ W + b) * np.sqrt(2.0 / W.shape[1])
    z_delta = phi @ Wcoef
    yhat_profile = _inverse((z_ctrl + z_delta)[None, :], mu, comps)[0]
    return yhat_profile[0] - ctrl


def _inner_wmse(df, test_donor, train_donors, predict_fn):
    rows = df[(df["donor"] == test_donor) & (df["genotype"].isin(SHARED_PERTS))]
    vals = []
    for _, r in rows.iterrows():
        ctrl = _match_ctrl(df, test_donor, prefer_line=r["cell_line"])
        if ctrl is None:
            continue
        dhat = predict_fn(ctrl, r["genotype"])
        yhat = ctrl + dhat
        w = np.ones_like(r["profile"]) / r["profile"].size
        vals.append(wmse(r["profile"], yhat, w))
    return float(np.median(vals)) if vals else float("inf")


def _select_mlp_hp(df, outer_test, mu, comps, seed=0):
    train = [d for d in T1A_DONORS if d != outer_test]
    grid = [
        {"hidden": 32, "l2": 1e-2, "lr": 1e-2},
        {"hidden": 64, "l2": 1e-3, "lr": 1e-2},
        {"hidden": 64, "l2": 1e-2, "lr": 5e-3},
    ]
    scores = {i: [] for i in range(len(grid))}
    for inner_test in train:
        inner_train = [d for d in train if d != inner_test]
        X, Y, _ = _build_xy(df, inner_train, mu, comps)
        if X is None or len(X) < 4:
            continue
        for i, hp in enumerate(grid):
            mlp = _MLP(X.shape[1], hp["hidden"], Y.shape[1], seed=seed)
            mlp.fit(X, Y, l2=hp["l2"], lr=hp["lr"], n_epochs=150, batch=32, seed=seed)

            def pred(ctrl, g, _mlp=mlp):
                return _predict_delta_mlp(_mlp, ctrl, g, mu, comps)

            scores[i].append(_inner_wmse(df, inner_test, inner_train, pred))
    med = {i: (float(np.median(v)) if v else float("inf")) for i, v in scores.items()}
    best_i = min(med, key=med.get)
    return grid[best_i], med


def _select_rff_hp(df, outer_test, mu, comps, seed=0):
    train = [d for d in T1A_DONORS if d != outer_test]
    grid = [
        {"n_feat": 64, "alpha": 1.0, "ls": 1.0},
        {"n_feat": 128, "alpha": 10.0, "ls": 1.0},
        {"n_feat": 128, "alpha": 1.0, "ls": 2.0},
    ]
    scores = {i: [] for i in range(len(grid))}
    for inner_test in train:
        inner_train = [d for d in train if d != inner_test]
        X, Y, _ = _build_xy(df, inner_train, mu, comps)
        if X is None or len(X) < 4:
            continue
        for i, hp in enumerate(grid):
            phi, W, b = _rff_map(X, hp["n_feat"], seed=seed + 7, lengthscale=hp["ls"])
            coef = _ridge_multi(phi, Y, hp["alpha"])

            def pred(ctrl, g, _W=W, _b=b, _c=coef):
                return _predict_delta_rff(_c, _W, _b, ctrl, g, mu, comps)

            scores[i].append(_inner_wmse(df, inner_test, inner_train, pred))
    med = {i: (float(np.median(v)) if v else float("inf")) for i, v in scores.items()}
    best_i = min(med, key=med.get)
    return grid[best_i], med


def run_nonlinear(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    top_var: int = 5000,
    min_mean: float = 0.5,
    seed: int = 0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)
    expr = cpm_log1p(counts)

    per_cond = []
    hp_log = []

    for test_donor in T1A_DONORS:
        train_donors = [d for d in T1A_DONORS if d != test_donor]
        train_idx = _donor_libs(meta, lib_index, set(train_donors))
        gmask = select_genes(expr[:, train_idx], min_mean=min_mean, top_var=top_var)
        df = collect_condition_means(expr, gmask, meta, lib_index)

        # PCA on train condition profiles
        train_profiles = np.vstack(
            df[df["donor"].isin(train_donors)]["profile"].to_list()
        )
        mu, comps, _ = _fit_pca(train_profiles, PCA_K)

        train_mean = {}
        for g in SHARED_PERTS:
            sub = df[(df["donor"].isin(train_donors)) & (df["genotype"] == g)]
            if not sub.empty:
                train_mean[g] = mean_baseline(np.vstack(sub["profile"].to_list()))

        # Hyperparam selection
        mlp_hp, mlp_med = _select_mlp_hp(df, test_donor, mu, comps, seed=seed)
        rff_hp, rff_med = _select_rff_hp(df, test_donor, mu, comps, seed=seed)
        hp_log.append(
            {
                "test_donor": test_donor,
                "mlp_hp": mlp_hp,
                "mlp_inner_med": mlp_med,
                "rff_hp": rff_hp,
                "rff_inner_med": rff_med,
                "n_genes": int(gmask.sum()),
                "pca_k": int(comps.shape[0]),
            }
        )

        X, Y, _ = _build_xy(df, train_donors, mu, comps)
        mlp = _MLP(X.shape[1], mlp_hp["hidden"], Y.shape[1], seed=seed)
        mlp.fit(X, Y, l2=mlp_hp["l2"], lr=mlp_hp["lr"], n_epochs=200, batch=32, seed=seed)
        phi, W, b = _rff_map(X, rff_hp["n_feat"], seed=seed + 7, lengthscale=rff_hp["ls"])
        rff_coef = _ridge_multi(phi, Y, rff_hp["alpha"])

        test_rows = df[(df["donor"] == test_donor) & (df["genotype"].isin(SHARED_PERTS))]
        for _, r in test_rows.iterrows():
            y = r["profile"]
            g = r["genotype"]
            ctrl = _match_ctrl(df, test_donor, prefer_line=r["cell_line"])
            mu_d = _mean_delta(df, set(train_donors), g)
            if ctrl is None or g not in train_mean or mu_d is None:
                continue
            w = _train_only_deg_weights(train_mean, g)
            if w is None:
                w = np.ones_like(y) / y.size
            preds = {
                "mean": train_mean[g],
                "additive": ctrl + mu_d,
                "mlp_residual_pca": ctrl
                + _predict_delta_mlp(mlp, ctrl, g, mu, comps),
                "rff_residual_pca": ctrl
                + _predict_delta_rff(rff_coef, W, b, ctrl, g, mu, comps),
            }
            wmse_mean = wmse(y, preds["mean"], w)
            for name, yhat in preds.items():
                per_cond.append(
                    {
                        "method": name,
                        "test_donor": test_donor,
                        "cell_line": r["cell_line"],
                        "genotype": g,
                        "treatment": r["treatment"],
                        "wmse": wmse(y, yhat, w),
                        "mse": mse(y, yhat),
                        "drf_vs_mean": drf(wmse(y, yhat, w), wmse_mean, 0.0),
                        "mlp_hidden": mlp_hp["hidden"],
                        "mlp_l2": mlp_hp["l2"],
                        "rff_n_feat": rff_hp["n_feat"],
                        "rff_alpha": rff_hp["alpha"],
                    }
                )

    pdf = pd.DataFrame(per_cond)
    pdf.to_csv(out_dir / "t1a_nonlinear_per_condition.tsv", sep="\t", index=False)
    summary_rows = []
    for m in ("mean", "additive", "mlp_residual_pca", "rff_residual_pca"):
        sub = pdf[pdf["method"] == m]
        summary_rows.append(
            {
                "method": m,
                "median_wmse": float(sub["wmse"].median()),
                "mean_wmse": float(sub["wmse"].mean()),
                "median_drf_vs_mean": float(sub["drf_vs_mean"].median())
                if m != "mean"
                else None,
                "n": int(len(sub)),
                "protocol": "per_fold_HVG_trainDEG_nestedCV_PCA32",
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("median_wmse")
    summary["rank"] = range(1, len(summary) + 1)
    summary.to_csv(out_dir / "t1a_nonlinear_summary.tsv", sep="\t", index=False)

    bundle = {
        "task": "T1a_nonlinear_baselines_D13.7",
        "methods": {
            "mlp_residual_pca": "2-layer ReLU MLP; input PCA(basal)+onehot(pert); predict PCA(delta); Adam+L2",
            "rff_residual_pca": "Random Fourier features + multi-output ridge on same inputs",
        },
        "hp_log": hp_log,
        "summary": summary.to_dict(orient="records"),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "t1a_nonlinear_bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    (out_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "task": "T1a_nonlinear_baselines",
                "n_condition_rows": int(len(pdf)),
                "timestamp_utc": bundle["timestamp_utc"],
            },
            indent=2,
        )
        + "\n"
    )
    return {"summary": summary, "bundle": bundle}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_nonlinear(
        root / "data/geo/GSE325735_human_raw_counts.txt.gz",
        root / "data/geo/GSE325735_sample_meta.tsv",
        root / "data/geo/runs/t1a_nonlinear",
    )
