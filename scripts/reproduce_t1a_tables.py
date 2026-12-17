#!/usr/bin/env python3
"""Reproduce and verify committed RejuvBench T1a tables (Three-Layer Architecture).

Usage (from repo root):
  # Layer 1 (offline, zero GEO download, zero third_party/):
  python3 scripts/regenerate_figures.py --check
  PYTHONPATH=code pytest code/tests
  PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --verify-manifests-only

  # Layer 2 (raw GEO core-baseline rerun, zero third_party/ weights or clocks):
  python3 scripts/fetch_gse325735.py
  PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --core-only

  # Layer 3 (full board + optional third_party/ embeddings & Pasta clock):
  PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --atol-pasta 5e-3
  PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --skip-pasta

Layer summary:
  Layer 1 (--verify-manifests-only): Checks committed manifests, recomputes
    pooled-80 medians, donor macro-averages, exact 2^5 donor sign-flip p-values,
    and runs preflight validator self-checks without downloading GEO counts or
    third_party/ assets.
  Layer 2 (--core-only): Reruns deterministic core baselines (control, mean,
    additive, ridge_delta) end-to-end from GSE325735_human_raw_counts.txt.gz and
    bundled GSE325735_sample_meta.tsv with zero third_party/ dependencies.
  Layer 3 (default): Adds third_party/-backed embeddings (embed_gene2vec,
    embed_geneformer_v1), shuffle/random ablations, mlp_residual_pca,
    rff_residual_pca (--atol-stochastic 1e-2; macOS arm64 vs Linux x86_64 BLAS
    SVD sign sensitivity documented in Supplementary Note 8), and Pasta Δage
    (--atol-pasta 5e-3 for cross-platform float32 rank-tie differences up to
    ~1.23e-3 condition / ~2.79e-4 median).

Default expected medians (DEG-WMSE; data/manifests/t1a_d14/strict_inner_isolation/t1a_d14_strict_summary.tsv, v0.9.2):
  ridge_delta ≈ 0.190, additive ≈ 0.202, mean ≈ 0.245,
  embed_gene2vec ≈ 0.317, embed_geneformer_v1 ≈ 0.325, control ≈ 0.356.
  (Pass --legacy-shared-inner-cv to check historical v0.8.0 shared-inner-CV manifests.)

Exits 0 iff all checked entries match committed manifests within tolerances.
Does not download restricted-license model weights.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# D18: pin BLAS/OpenMP threads before NumPy import (determinism for mlp_residual_pca).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ROOT / "data/geo/GSE325735_human_raw_counts.txt.gz"
META = ROOT / "data/geo/GSE325735_sample_meta.tsv"
MANIFESTS = ROOT / "data/manifests"
D14_DIR = MANIFESTS / "t1a_d14"
D14_STRICT_DIR = D14_DIR / "strict_inner_isolation"
THIRD_PARTY = ROOT / "third_party"


def _nonneg_finite_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
    if not np.isfinite(val) or val < 0.0:
        raise argparse.ArgumentTypeError(f"tolerance must be finite and >= 0, got {raw!r}")
    return val


def _check(name: str, got: float, expected: float, atol: float, failures: list[str]) -> None:
    if (
        not np.isfinite(atol)
        or atol < 0.0
        or not np.isfinite(got)
        or not np.isfinite(expected)
        or abs(got - expected) > atol
    ):
        failures.append(f"{name}: got {got!r} expected {expected!r} (atol={atol})")
    else:
        print(f"  OK  {name}: {got}")


def _verify_layer1_manifests(
    atol: float = 1e-9,
    manifests_dir: Path | None = None,
    runs_dir: Path | None = None,
) -> list[str]:
    """Layer 1: fail-closed offline verification of v0.9.2 strict + legacy manifests."""
    from rejuvbench.stats_lodo import donor_aggregate_diffs, exact_donor_signflip
    from rejuvbench.submission.validate import EXPECTED_DONOR_COUNTS, validate

    m_root = MANIFESTS if manifests_dir is None else Path(manifests_dir)
    r_root = (ROOT / "runs") if runs_dir is None else Path(runs_dir)
    d14_dir = m_root / "t1a_d14"
    strict_dir = d14_dir / "strict_inner_isolation"

    print("==> Layer 1: Offline manifest verification (fail-closed, zero download, zero third_party/)")
    failures: list[str] = []

    required_files = [
        d14_dir / "t1a_d14_per_condition.tsv",
        d14_dir / "t1a_d14_summary.tsv",
        d14_dir / "donor_macro_avg_median.tsv",
        d14_dir / "donor_signflip.json",
        strict_dir / "t1a_d14_strict_per_condition.tsv",
        strict_dir / "t1a_d14_strict_summary.tsv",
        strict_dir / "strict_inner_isolation_compare.tsv",
        strict_dir / "S0_S1_d14_strict_summary.tsv",
        strict_dir / "S0_S1_d14_strict_summary.json",
        r_root / "2026-11-13-s3a-drf/summary.tsv",
        r_root / "2026-11-13-s3b-power/n_min.tsv",
        r_root / "2026-11-13-s3c-104m-rescore/summary.tsv",
        r_root / "2026-11-09-i1-label-controls-c2b-fix/summary.tsv",
    ]
    missing = [str(p) for p in required_files if not p.is_file()]
    if missing:
        return [f"Layer1 missing required artifact: {m}" for m in missing]

    per_cond_path = d14_dir / "t1a_d14_per_condition.tsv"
    summary_path = d14_dir / "t1a_d14_summary.tsv"
    macro_path = d14_dir / "donor_macro_avg_median.tsv"
    signflip_path = d14_dir / "donor_signflip.json"

    per_cond = pd.read_csv(per_cond_path, sep="\t")
    exp_summary = pd.read_csv(summary_path, sep="\t")
    exp_macro = pd.read_csv(macro_path, sep="\t")
    exp_sf = json.loads(signflip_path.read_text(encoding="utf-8"))

    # Map seed families cleanly as in t1a_board_d14.
    def _family(m: str) -> str:
        if m.startswith("random_gene2vec"):
            return "random_gene2vec"
        if m.startswith("random_geneformer"):
            return "random_geneformer_v1"
        return m

    gcols = ["test_donor", "cell_line", "genotype", "treatment"]
    agg_cols = ["deg_wmse", "mse_uniform", "pearson_delta", "drf_deg_vs_mean", "drf_mse_vs_mean"]

    def _agg_family(sub: pd.DataFrame, fam: str, context: str) -> pd.DataFrame:
        if fam in ("random_gene2vec", "random_geneformer_v1"):
            expected_seeds = {f"{fam}_s0", f"{fam}_s1", f"{fam}_s2"}
            seen_methods = set(sub["method"].astype(str))
            if seen_methods != expected_seeds or len(sub) != 240:
                failures.append(
                    f"{context} incomplete seed rows for {fam}: len={len(sub)} methods={sorted(seen_methods)} "
                    f"(expected 240 rows across {sorted(expected_seeds)})"
                )
            else:
                per_cond_seeds = sub.groupby(gcols)["method"].apply(lambda s: set(s.astype(str)))
                per_cond_counts = sub.groupby(gcols)["method"].size()
                bad_conds = per_cond_seeds[per_cond_seeds != expected_seeds]
                dup_conds = per_cond_counts[per_cond_counts != 3]
                if len(per_cond_seeds) != 80 or not bad_conds.empty or not dup_conds.empty:
                    failures.append(
                        f"{context} per-condition seed coverage mismatch for {fam}: "
                        f"n_cond={len(per_cond_seeds)}, bad={len(bad_conds)}, non3={len(dup_conds)}"
                    )
            return sub.groupby(gcols)[agg_cols].median().reset_index()
        seen_methods = set(sub["method"].astype(str))
        n_unique = len(sub.drop_duplicates(subset=gcols))
        if seen_methods != {fam} or len(sub) != 80 or n_unique != 80:
            failures.append(
                f"{context} condition coverage mismatch for {fam}: "
                f"len={len(sub)}, unique={n_unique}, methods={sorted(seen_methods)} (expected 80 unique rows)"
            )
        return sub

    def _build_sub_obj(pc_df: pd.DataFrame, model_name: str):
        ms = pc_df[pc_df["method"] == "mean"].set_index(gcols)
        rs = pc_df[pc_df["method"] == "ridge_delta"].set_index(gcols)
        pcs = []
        by_d_m = {d: [] for d in EXPECTED_DONOR_COUNTS}
        by_d_mean = {d: [] for d in EXPECTED_DONOR_COUNTS}
        for key in sorted(ms.index):
            d, line, geno, treat = key
            wm = float(rs.loc[key, "deg_wmse"])
            wmn = float(ms.loc[key, "deg_wmse"])
            pcs.append({"test_donor": d, "cell_line": line, "genotype": geno, "treatment": treat, "wmse_model": wm, "wmse_mean": wmn})
            by_d_m[d].append(wm)
            by_d_mean[d].append(wmn)
        return {
            "schema_version": "t1a_external_v0.1",
            "model_name": model_name,
            "license_status": "rights_holder_run",
            "task": "T1a",
            "protocol": "LODO",
            "gene_universe_sha256": "0" * 64,
            "seeds": [0],
            "per_condition": pcs,
            "donor_level": {
                "wmse_diffs": [
                    {
                        "donor": d,
                        "n_conditions": EXPECTED_DONOR_COUNTS[d],
                        "diff_vs_mean": float(np.median(by_d_m[d]) - np.median(by_d_mean[d])),
                    }
                    for d in sorted(EXPECTED_DONOR_COUNTS)
                ]
            },
        }

    # --- Legacy v0.8.0 checks ---
    per_cond["family"] = per_cond["method"].map(_family)
    legacy_aggs: dict[str, pd.DataFrame] = {}
    for _, row in exp_summary.iterrows():
        fam = row["method"]
        sub = per_cond[per_cond["family"] == fam]
        if sub.empty:
            failures.append(f"Layer1 legacy missing family {fam} in t1a_d14_per_condition.tsv")
            continue
        agg = _agg_family(sub, fam, "L1 legacy")
        legacy_aggs[fam] = agg
        _check(f"L1 legacy pooled_median[{fam}]", float(agg["deg_wmse"].median()), float(row["median_deg_wmse"]), atol, failures)
        _check(f"L1 legacy mse_uniform[{fam}]", float(agg["mse_uniform"].median()), float(row["median_mse_uniform"]), atol, failures)
        if fam != "control":
            _check(f"L1 legacy pearson_delta[{fam}]", float(agg["pearson_delta"].median()), float(row["median_pearson_delta"]), atol, failures)
        else:
            if not pd.isna(row["median_pearson_delta"]) or bool(agg["pearson_delta"].notna().any()):
                failures.append(
                    f"L1 legacy control pearson_delta must be NaN/empty in summary and per_condition, "
                    f"got summary={row['median_pearson_delta']!r}"
                )
        if fam != "mean":
            if not np.isfinite(row["median_drf_deg_vs_mean"]) or not np.isfinite(row["median_drf_mse_vs_mean"]):
                failures.append(
                    f"L1 legacy non-finite DRF in t1a_d14_summary.tsv for {fam}: "
                    f"deg={row['median_drf_deg_vs_mean']!r}, mse={row['median_drf_mse_vs_mean']!r}"
                )
        else:
            if (
                not pd.isna(row["median_drf_deg_vs_mean"])
                or not pd.isna(row["median_drf_mse_vs_mean"])
                or bool(agg["drf_deg_vs_mean"].notna().any())
                or bool(agg["drf_mse_vs_mean"].notna().any())
            ):
                failures.append(
                    f"L1 legacy mean DRF must be NaN/empty in summary and per_condition, "
                    f"got deg={row['median_drf_deg_vs_mean']!r}, mse={row['median_drf_mse_vs_mean']!r}"
                )

    for _, row in exp_macro.iterrows():
        fam = row["method"]
        agg = legacy_aggs.get(fam)
        if agg is None:
            sub = per_cond[per_cond["family"] == fam]
            agg = _agg_family(sub, fam, "L1 legacy macro")
        donor_meds = agg.groupby("test_donor")["deg_wmse"].median()
        _check(f"L1 legacy donor_macro_avg[{fam}]", float(donor_meds.mean()), float(row["donor_macro_avg_median_deg_wmse"]), atol, failures)

    mean_sub = per_cond[per_cond["method"] == "mean"].set_index(gcols)
    ridge_sub = per_cond[per_cond["method"] == "ridge_delta"].set_index(gcols)
    paired = pd.DataFrame(
        {
            "test_donor": mean_sub.index.get_level_values("test_donor"),
            "wmse_ridge": ridge_sub.loc[mean_sub.index, "deg_wmse"].to_numpy(dtype=float),
            "wmse_mean": mean_sub["deg_wmse"].to_numpy(dtype=float),
        }
    )
    agg_diffs = donor_aggregate_diffs(paired, "wmse_ridge", "wmse_mean", how="median")
    sf = exact_donor_signflip(agg_diffs["diff"].to_numpy(dtype=float), statistic="mean")
    _check("L1 legacy ridge_signflip_p_two_sided", float(sf["p_two_sided"]), float(exp_sf["signflip_p_ridge"]), atol, failures)
    _check("L1 legacy ridge_mean_donor_delta", float(sf["obs"]), float(exp_sf["mean_donor_delta_ridge"]), atol, failures)

    v_errs_leg = validate(_build_sub_obj(per_cond, "ridge_delta_v080_check"), canonical_manifest=per_cond_path)
    if v_errs_leg:
        failures.append(f"L1 legacy preflight validator failed: {v_errs_leg}")
    else:
        print("  OK  L1 legacy preflight submission validator self-check (80 conditions, 5 donors)")

    # --- Primary v0.9.2 strict_inner_isolation fail-closed checks ---
    spc_path = strict_dir / "t1a_d14_strict_per_condition.tsv"
    ssum_path = strict_dir / "t1a_d14_strict_summary.tsv"
    scmp_path = strict_dir / "strict_inner_isolation_compare.tsv"
    ss01_path = strict_dir / "S0_S1_d14_strict_summary.tsv"
    ss01_json_path = strict_dir / "S0_S1_d14_strict_summary.json"

    spc = pd.read_csv(spc_path, sep="\t")
    ssum = pd.read_csv(ssum_path, sep="\t")
    scmp = pd.read_csv(scmp_path, sep="\t")
    ss01 = pd.read_csv(ss01_path, sep="\t")
    ss01_json = json.loads(ss01_json_path.read_text(encoding="utf-8"))

    if len(ssum) != 12:
        failures.append(f"L1 strict expected 12 families in t1a_d14_strict_summary.tsv, got {len(ssum)}")

    spc["family"] = spc["method"].map(_family)
    strict_aggs: dict[str, pd.DataFrame] = {}
    for fam, sub in spc.groupby("family"):
        strict_aggs[fam] = _agg_family(sub, fam, "L1 strict")

    if len(strict_aggs) != 12:
        failures.append(f"L1 strict expected 12 families in t1a_d14_strict_per_condition.tsv, got {len(strict_aggs)}")

    recomputed = []
    for _, row in ssum.iterrows():
        fam = row["method"]
        if fam not in strict_aggs:
            failures.append(f"L1 strict missing family {fam} in t1a_d14_strict_per_condition.tsv")
            continue
        agg = strict_aggs[fam]
        if int(len(agg)) != 80 or int(row["n"]) != 80:
            failures.append(f"L1 strict condition count for {fam}: len={len(agg)}, summary.n={row['n']} (expected 80)")
        med_deg = float(agg["deg_wmse"].median())
        med_mse = float(agg["mse_uniform"].median())
        _check(f"L1 strict median_deg_wmse[{fam}]", med_deg, float(row["median_deg_wmse"]), atol, failures)
        _check(f"L1 strict median_mse_uniform[{fam}]", med_mse, float(row["median_mse_uniform"]), atol, failures)
        if fam != "control":
            _check(f"L1 strict median_pearson_delta[{fam}]", float(agg["pearson_delta"].median()), float(row["median_pearson_delta"]), atol, failures)
        else:
            if not pd.isna(row["median_pearson_delta"]) or bool(agg["pearson_delta"].notna().any()):
                failures.append(
                    f"L1 strict control pearson_delta must be NaN/empty in summary and per_condition, "
                    f"got summary={row['median_pearson_delta']!r}"
                )
        if fam != "mean":
            _check(f"L1 strict median_drf_deg_vs_mean[{fam}]", float(agg["drf_deg_vs_mean"].median()), float(row["median_drf_deg_vs_mean"]), atol, failures)
            _check(f"L1 strict median_drf_mse_vs_mean[{fam}]", float(agg["drf_mse_vs_mean"].median()), float(row["median_drf_mse_vs_mean"]), atol, failures)
        else:
            if (
                not pd.isna(row["median_drf_deg_vs_mean"])
                or not pd.isna(row["median_drf_mse_vs_mean"])
                or bool(agg["drf_deg_vs_mean"].notna().any())
                or bool(agg["drf_mse_vs_mean"].notna().any())
            ):
                failures.append(
                    f"L1 strict mean DRF must be NaN/empty in summary and per_condition, "
                    f"got deg={row['median_drf_deg_vs_mean']!r}, mse={row['median_drf_mse_vs_mean']!r}"
                )
        rk_deg = int(row["rank_deg_wmse"]) if np.isfinite(row["rank_deg_wmse"]) else -1
        rk_mse = int(row["rank_mse_uniform"]) if np.isfinite(row["rank_mse_uniform"]) else -1
        recomputed.append((fam, med_deg, med_mse, rk_deg, rk_mse))

    exp_rank_deg = {f: idx + 1 for idx, (f, *_) in enumerate(sorted(recomputed, key=lambda x: x[1]))}
    exp_rank_mse = {f: idx + 1 for idx, (f, *_) in enumerate(sorted(recomputed, key=lambda x: x[2]))}
    if sorted(x[3] for x in recomputed) != list(range(1, 13)):
        failures.append(f"L1 strict rank_deg_wmse is not a 1..12 permutation: {[x[3] for x in recomputed]}")
    if sorted(x[4] for x in recomputed) != list(range(1, 13)):
        failures.append(f"L1 strict rank_mse_uniform is not a 1..12 permutation: {[x[4] for x in recomputed]}")
    for fam, _, _, rk_deg, rk_mse in recomputed:
        if rk_deg != exp_rank_deg[fam]:
            failures.append(f"L1 strict rank_deg_wmse[{fam}]: got {rk_deg}, expected {exp_rank_deg[fam]}")
        if rk_mse != exp_rank_mse[fam]:
            failures.append(f"L1 strict rank_mse_uniform[{fam}]: got {rk_mse}, expected {exp_rank_mse[fam]}")

    # Strict macro-averages against strict_inner_isolation_compare.tsv
    if len(scmp) != 12:
        failures.append(f"L1 strict expected 12 rows in strict_inner_isolation_compare.tsv, got {len(scmp)}")
    for _, row in scmp.iterrows():
        fam = row["method"]
        if fam not in strict_aggs:
            failures.append(f"L1 strict compare missing family {fam}")
            continue
        donor_meds = strict_aggs[fam].groupby("test_donor")["deg_wmse"].median()
        _check(f"L1 strict donor_macro_avg[{fam}]", float(donor_meds.mean()), float(row["after_macro_deg_wmse"]), atol, failures)

    # Strict positive DRF fraction for ridge_delta (51/80 = 0.6375)
    s_ridge_agg = strict_aggs["ridge_delta"]
    s_ridge_pos = int((s_ridge_agg["drf_deg_vs_mean"] > 0).sum())
    if s_ridge_pos != 51:
        failures.append(f"L1 strict ridge_delta positive DRF count: got {s_ridge_pos}, expected 51")
    _check("L1 strict ridge_delta frac_pos_drf", s_ridge_pos / 80.0, 0.6375, atol, failures)

    # Strict ridge vs mean & ridge vs additive donor-level sign-flip
    s_mean = strict_aggs["mean"].set_index(gcols)
    s_add = strict_aggs["additive"].set_index(gcols)
    s_ridge = s_ridge_agg.set_index(gcols)

    p_rm = pd.DataFrame({"test_donor": s_mean.index.get_level_values("test_donor"), "a": s_ridge.loc[s_mean.index, "deg_wmse"].to_numpy(float), "b": s_mean["deg_wmse"].to_numpy(float)})
    d_rm = donor_aggregate_diffs(p_rm, "a", "b", how="median")
    sf_rm = exact_donor_signflip(d_rm["diff"].to_numpy(float), statistic="mean")
    _check("L1 strict ridge_vs_mean signflip_p", float(sf_rm["p_two_sided"]), 0.1875, atol, failures)
    _check("L1 strict ridge_vs_mean mean_diff", float(sf_rm["obs"]), -0.04767698531995354, 1e-6, failures)
    d6_strict_share = float(d_rm.loc[d_rm["donor"] == "D6", "diff"].iloc[0]) / float(d_rm["diff"].sum())
    _check("L1 strict ridge D6 improvement share", d6_strict_share, 0.676382, 1e-4, failures)

    p_ra = pd.DataFrame({"test_donor": s_add.index.get_level_values("test_donor"), "a": s_ridge.loc[s_add.index, "deg_wmse"].to_numpy(float), "b": s_add["deg_wmse"].to_numpy(float)})
    d_ra = donor_aggregate_diffs(p_ra, "a", "b", how="median")
    sf_ra = exact_donor_signflip(d_ra["diff"].to_numpy(float), statistic="mean")
    if int((d_ra["diff"] < 0).sum()) != 3:
        failures.append(f"L1 strict ridge_vs_additive donor wins: got {(d_ra['diff'] < 0).sum()}, expected 3")
    _check("L1 strict ridge_vs_additive signflip_p", float(sf_ra["p_two_sided"]), 0.6250, atol, failures)
    _check("L1 strict ridge_vs_additive mean_diff", float(sf_ra["obs"]), -0.005236264681863612, 1e-6, failures)

    # Strict S0 vs S1 (all 12 methods rank-invariant; TSV + JSON verified against recomputed 1..12 ranks)
    if len(ss01) != 12:
        failures.append(f"L1 strict expected 12 rows in S0_S1_d14_strict_summary.tsv, got {len(ss01)}")
    s0_vals = {fam: float(agg["deg_wmse"].median()) for fam, agg in strict_aggs.items()}
    s1_vals = {fam: float(agg.loc[agg["test_donor"] != "D2", "deg_wmse"].median()) for fam, agg in strict_aggs.items()}
    exp_s0_rank = {f: idx + 1 for idx, (f, _) in enumerate(sorted(s0_vals.items(), key=lambda x: x[1]))}
    exp_s1_rank = {f: idx + 1 for idx, (f, _) in enumerate(sorted(s1_vals.items(), key=lambda x: x[1]))}
    tsv_s0_ranks = []
    tsv_s1_ranks = []
    for _, row in ss01.iterrows():
        fam = row["model"]
        if fam not in strict_aggs:
            failures.append(f"L1 strict S0/S1 missing model {fam}")
            continue
        s0_val = s0_vals[fam]
        s1_val = s1_vals[fam]
        _check(f"L1 strict S0[{fam}]", s0_val, float(row["S0_median_deg_wmse"]), atol, failures)
        _check(f"L1 strict S1[{fam}]", s1_val, float(row["S1_median_deg_wmse"]), atol, failures)
        _check(f"L1 strict S0-S1[{fam}]", s0_val - s1_val, float(row["delta_S0_minus_S1"]), atol, failures)
        if int(row["S0_n"]) != 80 or int(row["S1_n"]) != 71:
            failures.append(f"L1 strict S0/S1 sample counts mismatch for {fam}: S0_n={row['S0_n']}, S1_n={row['S1_n']}")
        r0 = int(row["S0_rank"]) if np.isfinite(row["S0_rank"]) else -1
        r1 = int(row["S1_rank"]) if np.isfinite(row["S1_rank"]) else -1
        tsv_s0_ranks.append(r0)
        tsv_s1_ranks.append(r1)
        if r0 != exp_s0_rank[fam] or r1 != exp_s1_rank[fam]:
            failures.append(
                f"L1 strict S0/S1 TSV rank mismatch for {fam}: got ({r0}, {r1}), expected ({exp_s0_rank[fam]}, {exp_s1_rank[fam]})"
            )
        if r0 != r1 or exp_s0_rank[fam] != exp_s1_rank[fam] or not bool(row["rank_invariant"]):
            failures.append(f"L1 strict S0/S1 rank invariance failed for {fam}: S0={r0} S1={r1}")
    if sorted(tsv_s0_ranks) != list(range(1, 13)) or sorted(tsv_s1_ranks) != list(range(1, 13)):
        failures.append(f"L1 strict S0/S1 TSV ranks are not 1..12 permutations: S0={tsv_s0_ranks}, S1={tsv_s1_ranks}")

    json_models = ss01_json.get("models", [])
    if len(json_models) != 12 or not bool(ss01_json.get("all_12_ranks_invariant")):
        failures.append(
            f"L1 strict S0_S1_d14_strict_summary.json invalid header/count: len={len(json_models)}, all_inv={ss01_json.get('all_12_ranks_invariant')}"
        )
    lin_embed = ("ridge_delta", "additive", "mean", "embed_gene2vec", "embed_geneformer_v1")
    exp_max_abs = max(abs(s0_vals[f] - s1_vals[f]) for f in lin_embed if f in s0_vals)
    _check(
        "L1 strict S0/S1 JSON max_abs_delta_linear_and_embed",
        exp_max_abs,
        float(ss01_json.get("max_abs_delta_linear_and_embed", float("nan"))),
        atol,
        failures,
    )
    seen_json_models = set()
    for entry in json_models:
        fam = str(entry.get("model", ""))
        seen_json_models.add(fam)
        if fam not in strict_aggs:
            failures.append(f"L1 strict S0/S1 JSON missing model {fam}")
            continue
        s0_val = s0_vals[fam]
        s1_val = s1_vals[fam]
        _check(f"L1 strict JSON S0[{fam}]", s0_val, float(entry.get("S0_median_deg_wmse", float("nan"))), atol, failures)
        _check(f"L1 strict JSON S1[{fam}]", s1_val, float(entry.get("S1_median_deg_wmse", float("nan"))), atol, failures)
        _check(f"L1 strict JSON S0-S1[{fam}]", s0_val - s1_val, float(entry.get("delta_S0_minus_S1", float("nan"))), atol, failures)
        if entry.get("S0_n") != 80 or entry.get("S1_n") != 71:
            failures.append(f"L1 strict JSON S0/S1 n mismatch for {fam}: {entry.get('S0_n')}, {entry.get('S1_n')}")
        if entry.get("S0_rank") != exp_s0_rank[fam] or entry.get("S1_rank") != exp_s1_rank[fam] or not bool(entry.get("rank_invariant")):
            failures.append(
                f"L1 strict JSON S0/S1 rank mismatch for {fam}: got ({entry.get('S0_rank')}, {entry.get('S1_rank')}, inv={entry.get('rank_invariant')}), expected ({exp_s0_rank[fam]}, {exp_s1_rank[fam]})"
            )
    if seen_json_models != set(strict_aggs):
        failures.append(f"L1 strict S0/S1 JSON model set mismatch: {sorted(seen_json_models)}")

    v_errs_strict = validate(_build_sub_obj(spc, "ridge_delta_v092_strict_check"), canonical_manifest=spc_path)
    if v_errs_strict:
        failures.append(f"L1 strict preflight validator failed: {v_errs_strict}")
    else:
        print("  OK  L1 strict preflight submission validator self-check (80 conditions, 5 donors)")

    # --- Public runs/ supporting table verification (Tables S1/S2/S3/S10) ---
    s3a = pd.read_csv(r_root / "2026-11-13-s3a-drf/summary.tsv", sep="\t")
    rep_row = s3a.loc[s3a["entity"] == "REP"]
    if rep_row.empty:
        failures.append("L1 runs/2026-11-13-s3a-drf missing REP row")
    else:
        _check("L1 S3-A REP median_DRF", float(rep_row["median_DRF"].iloc[0]), 0.9617656491152775, 1e-6, failures)
        _check("L1 S3-A REP frac_pos", float(rep_row["frac_pos"].iloc[0]), 0.9875, 1e-6, failures)

    s3b = pd.read_csv(r_root / "2026-11-13-s3b-power/n_min.tsv", sep="\t")
    q3b = s3b[(s3b["endpoint"] == "DEG-WMSE") & (s3b["contrast"] == "ridge-mean") & (s3b["sigma_tier"].astype(str).isin(["x1", "x1.0"])) & (s3b["test"] == "signflip") & (np.isclose(s3b["delta_star"].astype(float), 0.0245))]
    for dist_k, exp_n in [("G", 73), ("T", 65)]:
        sub_b = q3b[q3b["dist"] == dist_k]
        if sub_b.empty:
            failures.append(f"L1 S3-B missing dist={dist_k} row")
        else:
            _check(f"L1 S3-B N_min[{dist_k}]", float(sub_b["N_min"].iloc[0]), float(exp_n), 1e-9, failures)

    s3c = pd.read_csv(r_root / "2026-11-13-s3c-104m-rescore/summary.tsv", sep="\t").set_index("method")
    for mk, ev in [("104M_formal(d0c5ffb,metrics.json)", 0.25420731863154788), ("104M_repro_rescored(e1574f7,npz)", 0.23612296985307413)]:
        if mk not in s3c.index:
            failures.append(f"L1 S3-C missing {mk}")
        else:
            _check(f"L1 S3-C {mk}", float(s3c.loc[mk, "pooled80_median"]), ev, 1e-6, failures)

    c2b = pd.read_csv(r_root / "2026-11-09-i1-label-controls-c2b-fix/summary.tsv", sep="\t").set_index("method")
    if "C2b_train_shuffle_ridge_delta" not in c2b.index:
        failures.append("L1 c2b-fix missing C2b_train_shuffle_ridge_delta")
    else:
        _check("L1 c2b-fix ridge pooled_median", float(c2b.loc["C2b_train_shuffle_ridge_delta", "pooled_median_deg_wmse"]), 0.3541877156092974, 1e-6, failures)

    return failures


def _has_layer3_pins() -> bool:
    req = [
        THIRD_PARTY / "gene2vec_pin/gene2vec_dim_200_iter_9.npz",
        THIRD_PARTY / "gene_maps/ensembl_to_symbol_ncbi.tsv",
        THIRD_PARTY / "geneformer_pin/gene_token_embeddings_v1_10m.npz",
        THIRD_PARTY / "pasta_pin/pasta_coefs_lambda_min.tsv",
    ]
    return all(p.is_file() for p in req)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "data/geo/runs/reproduce_t1a")
    p.add_argument("--atol", type=_nonneg_finite_float, default=1e-6)
    p.add_argument(
        "--atol-stochastic",
        type=_nonneg_finite_float,
        default=1e-2,
        help="Tolerance for seeded shuffle/random/MLP/RFF (D16.4)",
    )
    p.add_argument(
        "--atol-pasta",
        type=_nonneg_finite_float,
        default=5e-3,
        help="Tolerance for year-scale float32 rank-based Pasta medians "
        "(max observed cross-platform condition jitter ~1.23e-3, "
        "median ~2.79e-4 / <0.043%% rel on ~11.88 yr)",
    )
    p.add_argument(
        "--verify-manifests-only",
        action="store_true",
        help="Layer 1: offline verification from data/manifests/ only (no GEO download or third_party/)",
    )
    p.add_argument("--manifests-dir", type=Path, default=MANIFESTS, help="Override data/manifests path (for Layer 1 testing)")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="Override runs/ path (for Layer 1 testing)")
    p.add_argument(
        "--core-only",
        action="store_true",
        help="Layer 2: rerun core baselines (control, mean, additive, ridge_delta) from raw GEO counts without third_party/",
    )
    p.add_argument(
        "--legacy-shared-inner-cv",
        action="store_true",
        help="Run D14 with legacy shared outer HVG/PCA in inner CV and check against frozen v0.8.0 summary",
    )
    p.add_argument("--skip-pasta", action="store_true")
    p.add_argument("--skip-d14", action="store_true", help="Skip D14 primary board re-run (not recommended)")
    p.add_argument("--reuse-board", type=Path, default=None, help="Skip training; check an existing t1a_d14 output dir")
    p.add_argument("--legacy-pooled-hvg", action="store_true", help="Also check LEGACY pooled-HVG nested ablation (appendix)")
    p.add_argument("--legacy-fixed-alpha", action="store_true", help="Also check fixed-α=1 LEGACY board (appendix)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--ridge-alpha", type=float, default=1.0, help="Only used for legacy fixed-α / Pasta fixed-α path")
    p.add_argument(
        "--mlp-reselect",
        action="store_true",
        help="Re-run nested MLP HP selection (writes mlp_inner_med). "
        "Default pins committed t1a_d14_bundle.json per-fold {hidden,l2} (D18).",
    )
    p.add_argument(
        "--mlp-hp-bundle",
        type=Path,
        default=D14_DIR / "t1a_d14_bundle.json",
        help="Bundle JSON providing mlp_residual_pca hp_log pins (D18)",
    )
    args = p.parse_args(argv)

    sys.path.insert(0, str(ROOT / "code"))

    if args.verify_manifests_only:
        failures = _verify_layer1_manifests(manifests_dir=args.manifests_dir, runs_dir=args.runs_dir)
        if failures:
            print("\nFAIL: Layer 1 verification mismatches:", file=sys.stderr)
            for f in failures:
                print(" -", f, file=sys.stderr)
            return 1
        print("\nPASS: Layer 1 manifest verification succeeded.")
        return 0

    if not META.is_file():
        print(f"FAIL: missing {META}", file=sys.stderr)
        return 2

    if not COUNTS.is_file() and args.reuse_board is None:
        print(
            "FAIL: missing GSE325735 raw counts under data/geo/.\n"
            "  For Layer 1 (offline):   PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --verify-manifests-only\n"
            "  For Layer 2 (download):  python3 scripts/fetch_gse325735.py && PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --core-only",
            file=sys.stderr,
        )
        return 2

    if not args.core_only and args.reuse_board is None and not _has_layer3_pins():
        print(
            "FAIL: Layer 3 third_party/ embedding or clock pins are not present in this bundle.\n"
            "  Run Layer 1 (--verify-manifests-only) or Layer 2 (--core-only) instead.",
            file=sys.stderr,
        )
        return 2

    failures: list[str] = []
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    # --- Primary: D14 leak-free per-fold HVG + train-only DEG board ---
    if not args.skip_d14:
        strict_mode = not args.legacy_shared_inner_cv
        mode_lbl = (
            "Layer 2 core baselines (--core-only)"
            if args.core_only
            else ("Layer 3 full T1a D14 board (strict inner)" if strict_mode else "Layer 3 legacy shared-inner-CV board")
        )
        print(f"==> {mode_lbl}")
        from rejuvbench.t1a_board_d14 import load_mlp_hp_pin_from_bundle, run_board

        exp_summary_path = (
            (D14_STRICT_DIR / "t1a_d14_strict_summary.tsv")
            if strict_mode
            else (D14_DIR / "t1a_d14_summary.tsv")
        )
        exp_bundle_path = (
            (D14_STRICT_DIR / "t1a_d14_strict_bundle.json")
            if strict_mode and (D14_STRICT_DIR / "t1a_d14_strict_bundle.json").is_file()
            else args.mlp_hp_bundle
        )
        bundle_meta = {}
        if exp_bundle_path.is_file():
            bundle_meta = json.loads(exp_bundle_path.read_text(encoding="utf-8"))
        exp_py = str(bundle_meta.get("python", "")).split()[0] if bundle_meta else "?"
        exp_np = str(bundle_meta.get("numpy", "?"))
        got_py = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        got_np = np.__version__
        env_ok = (got_np == exp_np) and got_py.startswith(exp_py[:5] if exp_py != "?" else got_py)
        print(
            f"  env: Python {got_py} / NumPy {got_np}; "
            f"bundle expected Python {exp_py} / NumPy {exp_np}; "
            f"threads OPENBLAS/OMP/MKL="
            f"{os.environ.get('OPENBLAS_NUM_THREADS')}/"
            f"{os.environ.get('OMP_NUM_THREADS')}/"
            f"{os.environ.get('MKL_NUM_THREADS')}"
            + ("" if env_ok else "  [ENV DIFFERS FROM BUNDLE]")
        )

        mlp_pin = None
        if not args.core_only:
            if not args.mlp_reselect:
                mlp_pin = load_mlp_hp_pin_from_bundle(exp_bundle_path)
                print(
                    f"  D18 mlp pin from {exp_bundle_path}: "
                    + ", ".join(f"{d}=({mlp_pin[d]['hidden']},{mlp_pin[d]['l2']})" for d in sorted(mlp_pin))
                )
            else:
                print("  D18 mlp: nested re-selection enabled (--mlp-reselect)")

        board_dir = args.reuse_board if args.reuse_board else (out / ("t1a_d14_core" if args.core_only else "t1a_d14"))
        if args.reuse_board is None:
            run_board(
                COUNTS,
                META,
                board_dir,
                mlp_hp_by_donor=mlp_pin,
                core_only=args.core_only,
                strict_inner_isolation=strict_mode,
            )
        else:
            print(f"  reusing board at {board_dir}")

        exp = pd.read_csv(exp_summary_path, sep="\t")
        got_path = Path(board_dir) / "t1a_d14_summary.tsv"
        if not got_path.is_file():
            failures.append("D14 board: missing t1a_d14_summary.tsv from run")
            got = pd.DataFrame()
        else:
            got = pd.read_csv(got_path, sep="\t")

        core_methods = ["ridge_delta", "additive", "mean", "control"]
        embed_methods = ["embed_gene2vec", "embed_geneformer_v1"]
        primary = core_methods if args.core_only else (core_methods + embed_methods)

        if len(got):
            for m in primary:
                e = exp.loc[exp["method"] == m, "median_deg_wmse"]
                g = got.loc[got["method"] == m, "median_deg_wmse"]
                if e.empty:
                    failures.append(f"D14 expected missing method {m}")
                    continue
                if g.empty:
                    failures.append(f"D14 run missing method {m}")
                    continue
                _check(f"D14 median_deg_wmse[{m}]", float(g.iloc[0]), float(e.iloc[0]), args.atol, failures)
        if strict_mode:
            print(
                "  NOTE: strict_inner_isolation=True preserves control/mean/additive within 1e-6 of frozen v0.8.0 "
                "(ridge_delta=0.189924 vs frozen 0.194368 due to fold D5 inner HVG selecting alpha=1.0)."
            )

        if not args.core_only and len(got):
            stochastic = [
                "shuffle_gene2vec",
                "shuffle_geneformer_v1",
                "random_gene2vec",
                "random_geneformer_v1",
                "mlp_residual_pca",
                "rff_residual_pca",
            ]
            print("==> D16.4 seeded stochastic asserts (atol-stochastic)")
            for m in stochastic:
                e = exp.loc[exp["method"] == m, "median_deg_wmse"]
                g = got.loc[got["method"] == m, "median_deg_wmse"]
                if e.empty:
                    failures.append(f"D14 expected missing stochastic method {m}")
                    continue
                if g.empty:
                    failures.append(f"D14 run missing stochastic method {m}")
                    continue
                _check(f"D14 median_deg_wmse[{m}]", float(g.iloc[0]), float(e.iloc[0]), args.atol_stochastic, failures)

    if args.core_only:
        if failures:
            print("\nFAIL: Layer 2 core mismatches:", file=sys.stderr)
            for f in failures:
                print(" -", f, file=sys.stderr)
            return 1
        print("\nPASS: Layer 2 core baselines match committed manifests (control, mean, additive, ridge_delta).")
        return 0

    # --- Optional LEGACY pooled-HVG nested ablation (appendix) ---
    if args.legacy_pooled_hvg:
        print("==> LEGACY pooled-HVG nested ablation (appendix; not main tables)")
        from rejuvbench.t1a_embed_ablation import run_ablation

        run_ablation(COUNTS, META, out / "t1a_embed_ablation")
        exp_abl = pd.read_csv(MANIFESTS / "t1a_embed_ablation_summary.tsv", sep="\t")
        got_path = out / "t1a_embed_ablation" / "t1a_embed_ablation_summary.tsv"
        got_abl = pd.read_csv(got_path, sep="\t") if got_path.is_file() else pd.DataFrame()
        legacy_models = {
            "additive": 0.28673982039342083,
            "ridge_delta": 0.2894452126048267,
            "embed_gene2vec": 0.2911652647912817,
            "embed_geneformer_v1": 0.291161263351386,
        }
        for _, row in exp_abl.iterrows():
            m = row["method"]
            if m in legacy_models:
                legacy_models[m] = float(row["median_wmse"])
        if len(got_abl):
            method_col = "method" if "method" in got_abl.columns else "model"
            for m, ev in legacy_models.items():
                g = got_abl.loc[got_abl[method_col] == m, "median_wmse"]
                if g.empty:
                    failures.append(f"legacy nested-CV missing method {m}")
                else:
                    _check(f"legacy nestedCV median_wmse[{m}]", float(g.iloc[0]), ev, args.atol, failures)

    # --- Optional LEGACY fixed-α board ---
    if args.legacy_fixed_alpha:
        print("==> LEGACY fixed-α=1 board (appendix)")
        from rejuvbench.t1a_eval import run_t1a

        expected = json.loads((MANIFESTS / "t1a_summary_seed0.json").read_text(encoding="utf-8"))
        exp_med = expected["median_wmse_by_model_seed0"]
        bundle = run_t1a(COUNTS, META, out / "t1a", seeds=list(args.seeds), ridge_alpha=args.ridge_alpha)
        got_med = bundle["summary"]["median_wmse_by_model_seed0"]
        for model, ev in exp_med.items():
            _check(f"fixedα median_wmse[{model}]", float(got_med[model]), float(ev), args.atol, failures)

    if not args.skip_pasta:
        print("==> Layer 3 optional extension: T1a Pasta Δage")
        from rejuvbench.t1a_pasta_eval import run_t1a_pasta

        pasta = run_t1a_pasta(COUNTS, META, out / "t1a_pasta", ridge_alpha=args.ridge_alpha, seeds=[0])
        exp_pasta = pd.read_csv(MANIFESTS / "t1a_pasta_summary.tsv", sep="\t")
        got_pasta = pasta["summary"]
        for _, row in exp_pasta.iterrows():
            m = row["model"]
            g = got_pasta.loc[got_pasta["model"] == m]
            if g.empty:
                failures.append(f"Pasta missing model {m}")
                continue
            _check(
                f"Pasta median_abs_err[{m}]",
                float(g["median_abs_err"].iloc[0]),
                float(row["median_abs_err"]),
                args.atol_pasta,
                failures,
            )

    if failures:
        print("\nFAIL: mismatches:")
        for f in failures:
            print(" -", f)
        return 1
    print("\nPASS: reproduced T1a tables match committed manifests (D14 primary).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
