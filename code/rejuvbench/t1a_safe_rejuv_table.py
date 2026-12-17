"""D12 SAFE-REJUV × Pasta coupling table (no superiority claims).

Rows = methods; columns = Δage-younger rate, ID pass, SEN-UP rate, joint SAFE-REJUV.
Donor-level Webb WCB CIs on SAFE-REJUV rate vs mean baseline (descriptive).
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .stats_lodo import wild_cluster_bootstrap_mean_diff


MODELS = ("obs", "mean", "control", "additive", "ridge_delta")


def _safe_flags(row: pd.Series, model: str) -> dict:
    """SAFE-REJUV: ID pass AND Pasta Δage < 0 AND sen not SEN-UP."""
    if model == "obs":
        delta = float(row["delta_obs"])
        id_pass = bool(row["id_pass_obs"])
        sen = str(row["sen_code_obs"])
    else:
        delta = float(row[f"delta_{model}"])
        id_pass = bool(row[f"id_pass_{model}"])
        sen = str(row[f"sen_code_{model}"])
    age_younger = delta < 0.0
    sen_up = sen == "SEN-UP"
    # criterion 3: SEN-DOWN or SEN-FLAT (inconclusive) OK; SEN-UP fails
    sen_ok = not sen_up
    safe = bool(id_pass and age_younger and sen_ok)
    return {
        "delta_age_younger": age_younger,
        "id_pass": id_pass,
        "sen_up": sen_up,
        "safe_rejuv": safe,
        "delta_age": delta,
        "sen_code": sen,
    }


def build_table(
    pasta_path: Path,
    gates_path: Path,
    out_dir: Path,
    n_boot: int = 9999,
    seed: int = 0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pasta = pd.read_csv(pasta_path, sep="\t")
    gates = pd.read_csv(gates_path, sep="\t")
    keys = ["test_donor", "cell_line", "genotype", "treatment"]
    m = pasta.merge(gates, on=keys, how="inner", suffixes=("", "_g"))
    assert len(m) == len(pasta) == len(gates), (len(m), len(pasta), len(gates))

    per_rows = []
    for model in MODELS:
        for _, r in m.iterrows():
            f = _safe_flags(r, model)
            per_rows.append(
                {
                    "test_donor": r["test_donor"],
                    "cell_line": r["cell_line"],
                    "genotype": r["genotype"],
                    "treatment": r["treatment"],
                    "model": model,
                    **f,
                }
            )
    per = pd.DataFrame(per_rows)
    per.to_csv(out_dir / "safe_rejuv_per_condition.tsv", sep="\t", index=False)

    summary_rows = []
    donor_rate_rows = []
    for model in MODELS:
        sub = per[per["model"] == model]
        summary_rows.append(
            {
                "model": model,
                "n": int(len(sub)),
                "delta_age_younger_rate": float(sub["delta_age_younger"].mean()),
                "id_pass_rate": float(sub["id_pass"].mean()),
                "sen_up_rate": float(sub["sen_up"].mean()),
                "safe_rejuv_rate": float(sub["safe_rejuv"].mean()),
            }
        )
        for d, g in sub.groupby("test_donor"):
            donor_rate_rows.append(
                {
                    "model": model,
                    "test_donor": d,
                    "n": int(len(g)),
                    "delta_age_younger_rate": float(g["delta_age_younger"].mean()),
                    "id_pass_rate": float(g["id_pass"].mean()),
                    "sen_up_rate": float(g["sen_up"].mean()),
                    "safe_rejuv_rate": float(g["safe_rejuv"].mean()),
                }
            )
    summary = pd.DataFrame(summary_rows)
    donor_rates = pd.DataFrame(donor_rate_rows)
    summary.to_csv(out_dir / "safe_rejuv_summary.tsv", sep="\t", index=False)
    donor_rates.to_csv(out_dir / "safe_rejuv_by_donor.tsv", sep="\t", index=False)

    # WCB on donor-level SAFE-REJUV rate difference vs mean baseline
    mean_by_d = {
        r["test_donor"]: r["safe_rejuv_rate"]
        for _, r in donor_rates[donor_rates["model"] == "mean"].iterrows()
    }
    wcb_block = {}
    for model in MODELS:
        if model == "mean":
            continue
        diffs = []
        donors = []
        for _, r in donor_rates[donor_rates["model"] == model].iterrows():
            d = r["test_donor"]
            diffs.append(float(r["safe_rejuv_rate"] - mean_by_d[d]))
            donors.append(d)
        wcb = wild_cluster_bootstrap_mean_diff(diffs, n_boot=n_boot, seed=seed)
        wcb_block[model] = {
            "donors": donors,
            "donor_diffs_vs_mean": diffs,
            "wcb": wcb,
            "note": "Descriptive CI only; no superiority claim.",
        }

    (out_dir / "safe_rejuv_wcb.json").write_text(json.dumps(wcb_block, indent=2) + "\n")
    manifest = {
        "task": "T1a_SAFE_REJUV_Pasta_coupling_D12",
        "definition": (
            "SAFE-REJUV iff id_pass AND Pasta Δage < 0 (younger) "
            "AND sen_code != SEN-UP (SEN-DOWN or SEN-FLAT OK)."
        ),
        "n_conditions": int(len(m)),
        "models": list(MODELS),
        "summary": summary_rows,
        "wcb_vs_mean": {
            k: {
                "mean_diff": v["wcb"].get("mean_diff"),
                "ci_low": v["wcb"].get("ci_low"),
                "ci_high": v["wcb"].get("ci_high"),
                "n_donors": v["wcb"].get("n_donors"),
            }
            for k, v in wcb_block.items()
        },
        "python": sys.version,
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "disclaimer": "No superiority claims; ID gate is diagnostic (D12.1).",
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    man = build_table(
        root / "data/manifests/t1a_pasta_per_condition.tsv",
        root / "data/manifests/t1a_gates_per_condition.tsv",
        root / "data/geo/runs/t1a_safe_rejuv",
    )
    print(json.dumps({"summary": man["summary"], "wcb": man["wcb_vs_mean"]}, indent=2))
