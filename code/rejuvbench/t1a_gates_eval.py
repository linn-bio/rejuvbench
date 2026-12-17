"""T1a identity + senescence gates under LODO (GENESET-CANDIDATE public sets).

Aggregation: mean z vs train-fold control gene means/sds (frozen in genesets.py).
Thresholds calibrated on train-fold controls only (q_abs=0.05; τ_rel = 2×MAD).
Plesa/Lu SI panels remain [FTO-GATED] and are not scored here.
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
    MAIN_TREAT_HINTS,
    SHARED_PERTS,
    T1A_LINES,
    cpm_log1p,
    load_counts_matrix,
    load_sample_meta,
)
from .donors import LINE_TO_DONOR, T1A_DONORS
from .genesets import (
    apply_identity_gate,
    apply_senescence_axis,
    calibrate_thresholds,
    fit_gene_z_stats,
    load_ensembl_to_symbol,
    load_geneset,
    mean_z_score,
    symbol_indices,
)
from .t1a_eval import _is_main_treat, _match_ctrl, _ridge_fit_deltas, _train_pert_delta
from .t1a_pasta_eval import _predict_lodo_profiles, collect_condition_profiles


IDENTITY_SET = "FIBROBLAST_IDENTITY_MSIGDB_C8_CONSENSUS_ge2_v0.1"
SENESCENCE_SET = "SAUL_SEN_MAYO"
Q_ABS = 0.05
REL_MULT = 2.0


def _subset_profiles(profiles: np.ndarray, idxs: np.ndarray) -> np.ndarray:
    return profiles[:, idxs] if profiles.ndim == 2 else profiles[idxs]


def run_t1a_gates(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    ridge_alpha: float = 1.0,
    q_abs: float = Q_ABS,
    rel_mult: float = REL_MULT,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    g_I = load_geneset(IDENTITY_SET)
    g_S = load_geneset(SENESCENCE_SET)
    eid2sym = load_ensembl_to_symbol()

    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)

    t1a_libs = [
        lib
        for lib, i in lib_index.items()
        if meta.loc[meta["library"] == lib, "cell_line"].isin(T1A_LINES).any()
    ]
    t1a_idx = [lib_index[l] for l in t1a_libs]
    expr_all = cpm_log1p(counts[:, t1a_idx])
    remap = {old: new for new, old in enumerate(t1a_idx)}
    lib_index_t1a = {lib: remap[lib_index[lib]] for lib in t1a_libs}

    idx_I, matched_I = symbol_indices(genes, g_I["gene_symbols"], eid2sym)
    idx_S, matched_S = symbol_indices(genes, g_S["gene_symbols"], eid2sym)
    if idx_I.size == 0 or idx_S.size == 0:
        raise RuntimeError(f"Gene-set overlap empty: I={idx_I.size} S={idx_S.size}")

    # Use union of I∪S rows for compact profiles
    union = np.unique(np.concatenate([idx_I, idx_S]))
    pos = {int(g): i for i, g in enumerate(union)}
    local_I = np.array([pos[int(i)] for i in idx_I], dtype=int)
    local_S = np.array([pos[int(i)] for i in idx_S], dtype=int)
    expr = expr_all[union]
    kept_ids = [genes[i] for i in union]
    df = collect_condition_profiles(expr, kept_ids, meta, lib_index_t1a)

    rows = []
    fold_calib = {}
    for donor in T1A_DONORS:
        train_donors = set(T1A_DONORS) - {donor}
        # Train controls for z-stats + thresholds
        ctrl_mats_I = []
        ctrl_mats_S = []
        ctrl_I_scores = []
        ctrl_S_scores = []
        for d in sorted(train_donors):
            c = _match_ctrl(df, d)
            if c is None:
                continue
            cI = c[local_I]
            cS = c[local_S]
            ctrl_mats_I.append(cI)
            ctrl_mats_S.append(cS)
        if len(ctrl_mats_I) < 2:
            raise RuntimeError(f"Too few train controls for donor {donor}")
        mu_I, sd_I = fit_gene_z_stats(np.vstack(ctrl_mats_I))
        mu_S, sd_S = fit_gene_z_stats(np.vstack(ctrl_mats_S))
        for cI, cS in zip(ctrl_mats_I, ctrl_mats_S):
            ctrl_I_scores.append(mean_z_score(cI, mu_I, sd_I))
            ctrl_S_scores.append(mean_z_score(cS, mu_S, sd_S))
        thr_I = calibrate_thresholds(np.array(ctrl_I_scores), q_abs=q_abs, rel_mult=rel_mult)
        thr_S = calibrate_thresholds(np.array(ctrl_S_scores), q_abs=q_abs, rel_mult=rel_mult)
        # Senescence τ_S = same MAD-based magnitude (rel rule)
        tau_S = thr_S["tau_rel"]
        fold_calib[donor] = {
            "identity": thr_I,
            "senescence": {**thr_S, "tau_S": tau_S},
            "n_genes_I_matched": int(len(matched_I)),
            "n_genes_S_matched": int(len(matched_S)),
        }

        for rec in _predict_lodo_profiles(df, donor, ridge_alpha):
            y = rec["y"]
            ctrl = rec["ctrl"]
            I_ctrl = mean_z_score(ctrl[local_I], mu_I, sd_I)
            S_ctrl = mean_z_score(ctrl[local_S], mu_S, sd_S)
            # observed
            I_obs = mean_z_score(y[local_I], mu_I, sd_I)
            S_obs = mean_z_score(y[local_S], mu_S, sd_S)
            id_obs = apply_identity_gate(I_obs, I_ctrl, thr_I["tau_abs"], thr_I["tau_rel"])
            sen_obs = apply_senescence_axis(S_obs, S_ctrl, tau_S)
            base = {
                "test_donor": donor,
                "cell_line": rec["cell_line"],
                "genotype": rec["genotype"],
                "treatment": rec["treatment"],
                "n_rep": rec["n_rep"],
                "tau_I_abs": thr_I["tau_abs"],
                "tau_I_rel": thr_I["tau_rel"],
                "tau_S": tau_S,
                "I_ctrl": I_ctrl,
                "S_ctrl": S_ctrl,
                "I_obs": I_obs,
                "S_obs": S_obs,
                "delta_I_obs": id_obs["delta_I"],
                "delta_S_obs": sen_obs["delta_S"],
                "id_pass_obs": id_obs["pass"],
                "id_code_obs": id_obs["code"],
                "sen_code_obs": sen_obs["code"],
            }
            for name, pred in rec["preds"].items():
                I_p = mean_z_score(pred[local_I], mu_I, sd_I)
                S_p = mean_z_score(pred[local_S], mu_S, sd_S)
                idg = apply_identity_gate(I_p, I_ctrl, thr_I["tau_abs"], thr_I["tau_rel"])
                seng = apply_senescence_axis(S_p, S_ctrl, tau_S)
                # AGE-DOWN-UNSAFE needs Pasta; here flag ID/SEN only
                unsafe = (not idg["pass"]) or seng["unfavorable"]
                base[f"I_{name}"] = I_p
                base[f"S_{name}"] = S_p
                base[f"delta_I_{name}"] = idg["delta_I"]
                base[f"delta_S_{name}"] = seng["delta_S"]
                base[f"id_pass_{name}"] = idg["pass"]
                base[f"id_code_{name}"] = idg["code"]
                base[f"sen_code_{name}"] = seng["code"]
                base[f"gate_unsafe_{name}"] = unsafe
            rows.append(base)

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "t1a_gates_per_condition.tsv", sep="\t", index=False)

    models = ["mean", "control", "additive", "ridge_delta"]
    summary = []
    for m in models:
        col = f"id_pass_{m}"
        if col not in res:
            continue
        sub = res[res[col].notna()]
        summary.append(
            {
                "model": m,
                "label": "GENESET-CANDIDATE",
                "n": int(len(sub)),
                "id_pass_rate": float(sub[col].mean()),
                "id_fail_abs_rate": float((sub[f"id_code_{m}"] == "ID-FAIL-ABS").mean()),
                "id_fail_rel_rate": float(
                    sub[f"id_code_{m}"].isin(["ID-FAIL-REL", "ID-FAIL-BOTH"]).mean()
                ),
                "sen_down_rate": float((sub[f"sen_code_{m}"] == "SEN-DOWN").mean()),
                "sen_up_rate": float((sub[f"sen_code_{m}"] == "SEN-UP").mean()),
                "sen_flat_rate": float((sub[f"sen_code_{m}"] == "SEN-FLAT").mean()),
                "gate_unsafe_rate": float(sub[f"gate_unsafe_{m}"].mean()),
                "median_delta_I": float(sub[f"delta_I_{m}"].median()),
                "median_delta_S": float(sub[f"delta_S_{m}"].median()),
            }
        )
    # observed rates
    summary.append(
        {
            "model": "obs",
            "label": "GENESET-CANDIDATE",
            "n": int(len(res)),
            "id_pass_rate": float(res["id_pass_obs"].mean()),
            "id_fail_abs_rate": float((res["id_code_obs"] == "ID-FAIL-ABS").mean()),
            "id_fail_rel_rate": float(
                res["id_code_obs"].isin(["ID-FAIL-REL", "ID-FAIL-BOTH"]).mean()
            ),
            "sen_down_rate": float((res["sen_code_obs"] == "SEN-DOWN").mean()),
            "sen_up_rate": float((res["sen_code_obs"] == "SEN-UP").mean()),
            "sen_flat_rate": float((res["sen_code_obs"] == "SEN-FLAT").mean()),
            "gate_unsafe_rate": float(
                ((~res["id_pass_obs"]) | (res["sen_code_obs"] == "SEN-UP")).mean()
            )
            if len(res)
            else float("nan"),
            "median_delta_I": float(res["delta_I_obs"].median()),
            "median_delta_S": float(res["delta_S_obs"].median()),
        }
    )
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_dir / "t1a_gates_summary.tsv", sep="\t", index=False)

    # Per-donor id pass for additive
    donor_tbl = []
    for d, g in res.groupby("test_donor"):
        donor_tbl.append(
            {
                "test_donor": d,
                "n": int(len(g)),
                "id_pass_rate_obs": float(g["id_pass_obs"].mean()),
                "id_pass_rate_additive": float(g["id_pass_additive"].mean())
                if "id_pass_additive" in g
                else None,
                "id_pass_rate_ridge_delta": float(g["id_pass_ridge_delta"].mean())
                if "id_pass_ridge_delta" in g
                else None,
                "sen_up_rate_obs": float((g["sen_code_obs"] == "SEN-UP").mean()),
                "tau_I_abs": float(g["tau_I_abs"].iloc[0]),
                "tau_I_rel": float(g["tau_I_rel"].iloc[0]),
                "tau_S": float(g["tau_S"].iloc[0]),
            }
        )
    donor_df = pd.DataFrame(donor_tbl)
    donor_df.to_csv(out_dir / "t1a_gates_by_donor.tsv", sep="\t", index=False)

    (out_dir / "t1a_gates_fold_calibration.json").write_text(
        json.dumps(fold_calib, indent=2) + "\n"
    )

    manifest = {
        "task": "T1a_identity_senescence_gates",
        "label": "GENESET-CANDIDATE",
        "accession": "GSE325735",
        "aggregation": "mean_z_train_ctrl",
        "q_abs": q_abs,
        "rel_mult": rel_mult,
        "identity_set": {
            "set_id": g_I["set_id"],
            "n_genes_listed": g_I["n_genes"],
            "n_genes_matched": len(matched_I),
            "sha256": g_I["_sha256"],
            "path": g_I["_path"],
        },
        "senescence_set": {
            "set_id": g_S["set_id"],
            "n_genes_listed": g_S["n_genes"],
            "n_genes_matched": len(matched_S),
            "sha256": g_S["_sha256"],
            "path": g_S["_path"],
        },
        "fto_gated_not_run": [
            "Plesa Nat Aging 2026 dermal fibroblast identity SI",
            "Lu Cell 2025 mesenchymal identity panels",
        ],
        "ridge_alpha": ridge_alpha,
        "n_conditions": int(len(res)),
        "summary": summary,
        "python": sys.version,
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "deterministic_note": (
            "Gate scores and thresholds are deterministic given the LODO fold "
            "(no RNG). Seed tags are not used."
        ),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "manifest": manifest,
        "results": res,
        "summary": summary_df,
        "donor": donor_df,
        "fold_calib": fold_calib,
    }
