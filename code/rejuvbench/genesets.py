"""Public GENESET-CANDIDATE loaders + mean-z scoring (train-ctrl calibrated).

Gene IDs are gene symbols in pinned JSON under third_party/genesets_pin/.
Counsel-cleared dermal SI panels remain [FTO-GATED] and are not loaded here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def default_pin_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "third_party" / "genesets_pin"


def default_gene_map() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "third_party"
        / "gene_maps"
        / "ensembl_to_symbol_ncbi.tsv"
    )


def load_geneset(set_id: str, pin_dir: Path | None = None) -> dict:
    pin = Path(pin_dir) if pin_dir else default_pin_dir()
    path = pin / f"{set_id}.json"
    if not path.exists():
        # allow short names
        cand = list(pin.glob(f"*{set_id}*.json"))
        if len(cand) == 1:
            path = cand[0]
        else:
            raise FileNotFoundError(path)
    data = json.loads(path.read_text())
    raw = path.read_bytes()
    data["_path"] = str(path)
    data["_sha256"] = hashlib.sha256(raw).hexdigest()
    return data


def load_ensembl_to_symbol(map_path: Path | None = None) -> dict[str, str]:
    path = Path(map_path) if map_path else default_gene_map()
    df = pd.read_csv(path, sep="\t")
    out = {}
    for r in df.itertuples(index=False):
        eid = str(r.ensembl_id).split(".")[0]
        sym = str(r.symbol).strip()
        if eid and sym and sym != "nan":
            out[eid] = sym
    return out


def symbol_indices(
    ensembl_ids: list[str] | np.ndarray,
    symbols: list[str],
    eid2sym: dict[str, str],
) -> tuple[np.ndarray, list[str]]:
    """Map gene-set symbols onto ensembl-ordered matrix rows. Returns (indices, matched_symbols)."""
    want = {s.upper(): s for s in symbols}
    idxs = []
    matched = []
    for i, eid in enumerate(ensembl_ids):
        sym = eid2sym.get(str(eid).split(".")[0], "")
        if sym.upper() in want:
            idxs.append(i)
            matched.append(want[sym.upper()])
    return np.asarray(idxs, dtype=int), matched


def fit_gene_z_stats(
    ctrl_profiles: np.ndarray,
    *,
    sd_floor: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """ctrl_profiles: (n_ctrl, n_genes_in_set). Return (mu, sd) per gene.

    sd_floor (log1p-CPM units) prevents zero-variance genes among few train
    controls from exploding mean-z scores when a held-out donor expresses them.
    """
    mu = ctrl_profiles.mean(axis=0)
    sd = ctrl_profiles.std(axis=0, ddof=1)
    sd = np.maximum(sd, float(sd_floor))
    return mu.astype(float), sd.astype(float)


def mean_z_score(profile: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    """profile: (n_genes_in_set,)."""
    z = (profile - mu) / sd
    return float(np.nanmean(z))


def calibrate_thresholds(
    ctrl_scores: np.ndarray,
    *,
    q_abs: float = 0.05,
    rel_mult: float = 2.0,
) -> dict:
    """Train-fold-only thresholds from control identity/senescence scores.

    τ_abs = q-quantile of control scores (identity floor / senescence ref).
    τ_rel = rel_mult × median absolute deviation of control scores from their median
            (proxy when true technical Δ replicates are scarce).
    τ_S for senescence gate uses the same MAD rule on train ctrl S scores
    as the favorable ΔS magnitude threshold.
    """
    ctrl = np.asarray(ctrl_scores, dtype=float)
    ctrl = ctrl[np.isfinite(ctrl)]
    if ctrl.size == 0:
        raise ValueError("No finite control scores for calibration")
    tau_abs = float(np.quantile(ctrl, q_abs))
    med = float(np.median(ctrl))
    mad = float(np.median(np.abs(ctrl - med)))
    if mad < 1e-8:
        mad = float(np.std(ctrl, ddof=1)) if ctrl.size > 1 else 1e-3
    tau_rel = float(rel_mult * mad)
    return {
        "tau_abs": tau_abs,
        "tau_rel": tau_rel,
        "q_abs": q_abs,
        "rel_mult": rel_mult,
        "n_ctrl": int(ctrl.size),
        "ctrl_median": med,
        "ctrl_mad": mad,
        "ctrl_mean": float(np.mean(ctrl)),
        "ctrl_min": float(np.min(ctrl)),
        "ctrl_max": float(np.max(ctrl)),
    }


def apply_identity_gate(
    I_pred: float,
    I_ctrl: float,
    tau_abs: float,
    tau_rel: float,
) -> dict:
    delta = float(I_pred - I_ctrl)
    fail_abs = bool(I_pred < tau_abs)
    fail_rel = bool(delta < -tau_rel)
    return {
        "I_pred": float(I_pred),
        "I_ctrl": float(I_ctrl),
        "delta_I": delta,
        "fail_abs": fail_abs,
        "fail_rel": fail_rel,
        "pass": not (fail_abs or fail_rel),
        "code": (
            "ID-FAIL-ABS"
            if fail_abs and not fail_rel
            else "ID-FAIL-REL"
            if fail_rel and not fail_abs
            else "ID-FAIL-BOTH"
            if fail_abs and fail_rel
            else "ID-PASS"
        ),
    }


def apply_senescence_axis(
    S_pred: float,
    S_ctrl: float,
    tau_S: float,
) -> dict:
    delta = float(S_pred - S_ctrl)
    return {
        "S_pred": float(S_pred),
        "S_ctrl": float(S_ctrl),
        "delta_S": delta,
        "favorable": bool(delta <= -tau_S),
        "unfavorable": bool(delta > tau_S),
        "code": (
            "SEN-DOWN"
            if delta <= -tau_S
            else "SEN-UP"
            if delta > tau_S
            else "SEN-FLAT"
        ),
    }
