"""D12 ID-gate diagnostic: obs-LODO τ calibration + shrinkage controls.

1) Calibrate τ on train-fold *observed* I / ΔI (not only controls); report held-out obs pass.
2) Shrinkage: pred_λ = λ·pred + (1-λ)·mean  for λ∈{0,0.5,1} on additive & ridge_delta.
3) Test whether ID pass rises monotonically as λ decreases (more shrink toward mean).
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data_io import T1A_LINES, cpm_log1p, load_counts_matrix, load_sample_meta
from .donors import T1A_DONORS
from .genesets import (
    apply_identity_gate,
    calibrate_thresholds,
    fit_gene_z_stats,
    load_ensembl_to_symbol,
    load_geneset,
    mean_z_score,
    symbol_indices,
)
from .t1a_eval import _match_ctrl, _ridge_fit_deltas, _train_pert_delta
from .t1a_gates_eval import IDENTITY_SET, Q_ABS, REL_MULT
from .t1a_pasta_eval import _predict_lodo_profiles, collect_condition_profiles
from .baselines import mean_baseline


def run_id_gate_diagnostic(
    counts_path: Path,
    meta_path: Path,
    out_dir: Path,
    ridge_alpha: float = 1.0,
    lambdas: tuple[float, ...] = (0.0, 0.5, 1.0),
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    g_I = load_geneset(IDENTITY_SET)
    eid2sym = load_ensembl_to_symbol()
    genes, libs, counts = load_counts_matrix(counts_path)
    lib_index = {lib: i for i, lib in enumerate(libs)}
    meta = load_sample_meta(meta_path)

    t1a_libs = [
        lib
        for lib in lib_index
        if meta.loc[meta["library"] == lib, "cell_line"].isin(T1A_LINES).any()
    ]
    t1a_idx = [lib_index[l] for l in t1a_libs]
    expr_all = cpm_log1p(counts[:, t1a_idx])
    remap = {old: new for new, old in enumerate(t1a_idx)}
    lib_index_t1a = {lib: remap[lib_index[lib]] for lib in t1a_libs}

    idx_I, matched_I = symbol_indices(genes, g_I["gene_symbols"], eid2sym)
    expr = expr_all[idx_I]
    kept = [genes[i] for i in idx_I]
    df = collect_condition_profiles(expr, kept, meta, lib_index_t1a)

    obs_rows = []
    shrink_rows = []
    fold_calib = {}

    for donor in T1A_DONORS:
        train_donors = set(T1A_DONORS) - {donor}
        # z-stats still from train controls (expression scale)
        ctrl_mats = []
        for d in sorted(train_donors):
            c = _match_ctrl(df, d)
            if c is not None:
                ctrl_mats.append(c)
        mu, sd = fit_gene_z_stats(np.vstack(ctrl_mats))

        # --- (1) obs-LODO τ: calibrate on train observed I and ΔI ---
        train_I = []
        train_dI = []
        train_rows = df[(df["donor"].isin(train_donors)) & (df["genotype"].isin(
            __import__("rejuvbench.data_io", fromlist=["SHARED_PERTS"]).SHARED_PERTS
        ))]
        for _, r in train_rows.iterrows():
            ctrl = _match_ctrl(df, r["donor"], prefer_line=r["cell_line"])
            if ctrl is None:
                continue
            Ii = mean_z_score(r["profile"], mu, sd)
            Ic = mean_z_score(ctrl, mu, sd)
            train_I.append(Ii)
            train_dI.append(Ii - Ic)
        thr_obs = calibrate_thresholds(np.array(train_I), q_abs=Q_ABS, rel_mult=REL_MULT)
        # relative τ from train observed ΔI MAD
        dI = np.asarray(train_dI, dtype=float)
        dI = dI[np.isfinite(dI)]
        mad_dI = float(np.median(np.abs(dI - np.median(dI)))) if len(dI) else thr_obs["tau_rel"]
        if mad_dI < 1e-8:
            mad_dI = float(np.std(dI, ddof=1)) if len(dI) > 1 else 1e-3
        thr_obs["tau_rel_from_delta"] = float(REL_MULT * mad_dI)
        thr_obs["tau_rel_used"] = thr_obs["tau_rel_from_delta"]
        # also control-calibrated τ (original protocol) for comparison
        ctrl_I = [mean_z_score(c, mu, sd) for c in ctrl_mats]
        thr_ctrl = calibrate_thresholds(np.array(ctrl_I), q_abs=Q_ABS, rel_mult=REL_MULT)
        fold_calib[donor] = {
            "obs_lodo": thr_obs,
            "ctrl_calibrated": thr_ctrl,
            "n_train_obs": int(len(train_I)),
        }

        # evaluate held-out observations under obs-LODO τ
        test_rows = df[(df["donor"] == donor) & (df["genotype"].isin(
            __import__("rejuvbench.data_io", fromlist=["SHARED_PERTS"]).SHARED_PERTS
        ))]
        for _, r in test_rows.iterrows():
            ctrl = _match_ctrl(df, donor, prefer_line=r["cell_line"])
            if ctrl is None:
                continue
            I_obs = mean_z_score(r["profile"], mu, sd)
            I_ctrl = mean_z_score(ctrl, mu, sd)
            g_obs = apply_identity_gate(
                I_obs, I_ctrl, thr_obs["tau_abs"], thr_obs["tau_rel_used"]
            )
            g_ctrl_tau = apply_identity_gate(
                I_obs, I_ctrl, thr_ctrl["tau_abs"], thr_ctrl["tau_rel"]
            )
            obs_rows.append(
                {
                    "test_donor": donor,
                    "cell_line": r["cell_line"],
                    "genotype": r["genotype"],
                    "treatment": r["treatment"],
                    "I_obs": I_obs,
                    "I_ctrl": I_ctrl,
                    "delta_I": g_obs["delta_I"],
                    "id_pass_obs_lodo_tau": g_obs["pass"],
                    "id_code_obs_lodo_tau": g_obs["code"],
                    "id_pass_ctrl_tau": g_ctrl_tau["pass"],
                    "id_code_ctrl_tau": g_ctrl_tau["code"],
                    "tau_abs_obs": thr_obs["tau_abs"],
                    "tau_rel_obs": thr_obs["tau_rel_used"],
                    "tau_abs_ctrl": thr_ctrl["tau_abs"],
                    "tau_rel_ctrl": thr_ctrl["tau_rel"],
                }
            )

        # --- (2) shrinkage on additive / ridge using ctrl-calibrated τ (main protocol) ---
        recs = _predict_lodo_profiles(df, donor, ridge_alpha)
        for rec in recs:
            if "mean" not in rec["preds"]:
                continue
            mean_p = rec["preds"]["mean"]
            I_ctrl = mean_z_score(rec["ctrl"], mu, sd)
            for base in ("additive", "ridge_delta"):
                if base not in rec["preds"]:
                    continue
                pred = rec["preds"][base]
                for lam in lambdas:
                    mix = lam * pred + (1.0 - lam) * mean_p
                    I_p = mean_z_score(mix, mu, sd)
                    g = apply_identity_gate(
                        I_p, I_ctrl, thr_ctrl["tau_abs"], thr_ctrl["tau_rel"]
                    )
                    shrink_rows.append(
                        {
                            "test_donor": donor,
                            "cell_line": rec["cell_line"],
                            "genotype": rec["genotype"],
                            "treatment": rec["treatment"],
                            "base_model": base,
                            "lambda": lam,
                            "shrinkage": 1.0 - lam,  # 0=pure pred, 1=pure mean
                            "I_pred": I_p,
                            "I_ctrl": I_ctrl,
                            "delta_I": g["delta_I"],
                            "id_pass": g["pass"],
                            "id_code": g["code"],
                        }
                    )

    obs_df = pd.DataFrame(obs_rows)
    shrink_df = pd.DataFrame(shrink_rows)
    obs_df.to_csv(out_dir / "id_gate_obs_lodo_per_condition.tsv", sep="\t", index=False)
    shrink_df.to_csv(out_dir / "id_gate_shrinkage_per_condition.tsv", sep="\t", index=False)

    obs_summary = {
        "n": int(len(obs_df)),
        "id_pass_rate_obs_lodo_tau": float(obs_df["id_pass_obs_lodo_tau"].mean()),
        "id_pass_rate_ctrl_tau_on_obs": float(obs_df["id_pass_ctrl_tau"].mean()),
        "by_donor_obs_lodo": obs_df.groupby("test_donor")["id_pass_obs_lodo_tau"]
        .mean()
        .astype(float)
        .to_dict(),
        "by_donor_ctrl_tau": obs_df.groupby("test_donor")["id_pass_ctrl_tau"]
        .mean()
        .astype(float)
        .to_dict(),
    }

    shrink_summary_rows = []
    mono = {}
    for base in ("additive", "ridge_delta"):
        sub = shrink_df[shrink_df["base_model"] == base]
        rates = []
        for lam in sorted(lambdas):
            s = sub[sub["lambda"] == lam]
            rate = float(s["id_pass"].mean()) if len(s) else float("nan")
            rates.append((lam, rate))
            shrink_summary_rows.append(
                {
                    "base_model": base,
                    "lambda": lam,
                    "shrinkage": 1.0 - lam,
                    "n": int(len(s)),
                    "id_pass_rate": rate,
                }
            )
        # Monotone rising with shrinkage ≡ pass rate non-decreasing as λ decreases
        # Order by increasing shrinkage (λ: 1 → 0.5 → 0)
        ordered = [r for _, r in sorted(rates, key=lambda x: -x[0])]  # λ=1,0.5,0
        rising = all(ordered[i] <= ordered[i + 1] + 1e-12 for i in range(len(ordered) - 1))
        mono[base] = {
            "pass_rates_lambda_1_0.5_0": ordered,
            "monotone_rising_with_shrinkage": bool(rising),
        }

    shrink_sum = pd.DataFrame(shrink_summary_rows)
    shrink_sum.to_csv(out_dir / "id_gate_shrinkage_summary.tsv", sep="\t", index=False)
    pd.DataFrame(
        [{"metric": k, "value": v} for k, v in obs_summary.items() if not isinstance(v, dict)]
    ).to_csv(out_dir / "id_gate_obs_lodo_summary.tsv", sep="\t", index=False)

    # Decision rule for Results wording
    both_mono = all(v["monotone_rising_with_shrinkage"] for v in mono.values())
    decision = {
        "both_models_monotone_rising_with_shrinkage": both_mono,
        "results_wording": (
            "ID gate = necessary-but-not-sufficient; not a primary ranking metric"
            if both_mono
            else "FALLBACK: demote ID gate to diagnostic — threshold not cleanly decoupled from shrinkage"
        ),
        "per_model": mono,
    }

    (out_dir / "id_gate_fold_calibration.json").write_text(json.dumps(fold_calib, indent=2) + "\n")
    (out_dir / "id_gate_decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    (out_dir / "id_gate_obs_lodo_summary.json").write_text(json.dumps(obs_summary, indent=2) + "\n")

    manifest = {
        "task": "T1a_ID_gate_diagnostic_D12",
        "n_obs": int(len(obs_df)),
        "n_shrink_rows": int(len(shrink_df)),
        "lambdas": list(lambdas),
        "obs_summary": obs_summary,
        "shrinkage_summary": shrink_summary_rows,
        "decision": decision,
        "identity_set": g_I["set_id"],
        "n_genes_matched": len(matched_I),
        "python": sys.version,
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    man = run_id_gate_diagnostic(
        root / "data/geo/GSE325735_human_raw_counts.txt.gz",
        root / "data/geo/GSE325735_sample_meta.tsv",
        root / "data/geo/runs/t1a_id_gate_diagnostic",
    )
    print(json.dumps({"obs": man["obs_summary"], "decision": man["decision"],
                      "shrink": man["shrinkage_summary"]}, indent=2))
