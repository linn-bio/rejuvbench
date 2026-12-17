"""Donor-aware inference for T1a (n_donors=5).

Corrected protocol (Gemini P0 on 61aa268):
  1) Aggregate each donor to ONE paired difference, then exact donor-level
     sign-flip over 2^G patterns (G=5 → 32). Never flip condition rows
     (that is pseudo-replication).
  2) Primary reporting: donor-level effect sizes + CI. With G=5, OLS
     cluster-robust SEs are biased small; prefer wild cluster bootstrap
     (Webb 6-point) on donor aggregates, or donor-resample percentile CI.
  3) MixedLM is secondary; if Group Var≈0, record usable=false and do not
     cite its p-values.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class PowerNote:
    n_donors: int
    wilcoxon_exact_min_two_sided_p: float
    signflip_exact_min_two_sided_p: float
    signflip_exact_min_one_sided_p: float
    note: str


def wilcoxon_n5_floor() -> PowerNote:
    return PowerNote(
        n_donors=5,
        wilcoxon_exact_min_two_sided_p=0.0625,
        signflip_exact_min_two_sided_p=0.0625,
        signflip_exact_min_one_sided_p=0.03125,
        note=(
            "With n=5 donor folds, exact two-sided donor-level sign-flip "
            "(or Wilcoxon) has floor p=2/32=0.0625; one-sided floor=1/32=0.03125. "
            "Neither can reject at two-sided α=0.05. Prefer donor-level effect "
            "sizes and CIs; do not flip condition/sample rows (pseudo-replication)."
        ),
    )


def donor_aggregate_diffs(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    donor_col: str = "test_donor",
    how: str = "median",
) -> pd.DataFrame:
    """One paired difference per donor: agg(col_a) - agg(col_b)."""
    rows = []
    for d, sub in df.groupby(donor_col, sort=True):
        a = sub[col_a].to_numpy(dtype=float)
        b = sub[col_b].to_numpy(dtype=float)
        m = np.isfinite(a) & np.isfinite(b)
        if not m.any():
            continue
        if how == "median":
            da, db = float(np.median(a[m])), float(np.median(b[m]))
        else:
            da, db = float(np.mean(a[m])), float(np.mean(b[m]))
        rows.append(
            {
                "donor": d,
                "n_conditions": int(m.sum()),
                "agg_a": da,
                "agg_b": db,
                "diff": da - db,
            }
        )
    return pd.DataFrame(rows)


def exact_donor_signflip(
    donor_diffs: np.ndarray,
    statistic: str = "mean",
) -> dict:
    """Exact sign-flip over all 2^G patterns on donor-level differences.

    Returns exact two-sided and one-sided p-values. Floors at G=5:
      two-sided min = 2/32 = 0.0625; one-sided min = 1/32 = 0.03125.
    """
    d = np.asarray(donor_diffs, dtype=float)
    d = d[np.isfinite(d)]
    g = int(d.size)
    if g == 0:
        return {
            "n_donors": 0,
            "obs": float("nan"),
            "p_two_sided": float("nan"),
            "p_one_sided": float("nan"),
            "n_patterns": 0,
            "method": "exact_donor_signflip",
        }
    if statistic == "median":
        obs = float(np.median(d))
        def stat(x):
            return float(np.median(x))
    else:
        obs = float(np.mean(d))
        def stat(x):
            return float(np.mean(x))

    n_pat = 1 << g  # 2^G
    nulls = np.empty(n_pat, dtype=float)
    for i, signs in enumerate(itertools.product([-1.0, 1.0], repeat=g)):
        nulls[i] = stat(d * np.asarray(signs))
    # two-sided: |null| >= |obs|
    count_two = int(np.sum(np.abs(nulls) >= abs(obs) - 1e-15))
    # one-sided (obs negative = model better for error metrics): null <= obs
    if obs <= 0:
        count_one = int(np.sum(nulls <= obs + 1e-15))
    else:
        count_one = int(np.sum(nulls >= obs - 1e-15))
    return {
        "n_donors": g,
        "n_patterns": n_pat,
        "obs_mean_diff" if statistic == "mean" else "obs_median_diff": obs,
        "obs": obs,
        "statistic": statistic,
        "p_two_sided": float(count_two / n_pat),
        "p_one_sided": float(count_one / n_pat),
        "floor_two_sided": 2.0 / n_pat,
        "floor_one_sided": 1.0 / n_pat,
        "method": "exact_donor_signflip",
        "note": (
            "Pseudo-replication warning: do NOT sign-flip condition rows. "
            "Only donor aggregates are flipped."
        ),
    }


# Deprecated name kept as thin wrapper that FORCES donor aggregation
def stratified_permutation_p(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    donor_col: str = "test_donor",
    n_perm: int = 5000,  # ignored; exact enumeration used
    seed: int = 0,  # ignored
    statistic: str = "mean",
) -> dict:
    """Compatibility wrapper → exact donor-level sign-flip (not condition flip)."""
    agg = donor_aggregate_diffs(df, col_a, col_b, donor_col=donor_col, how="median")
    out = exact_donor_signflip(agg["diff"].to_numpy(), statistic=statistic)
    out["cols"] = [col_a, col_b]
    out["donor_diffs"] = agg.to_dict(orient="records")
    out["aggregation"] = "per_donor_median_then_signflip"
    # keep legacy key for callers expecting p_two_sided
    return out


def donor_blocked_bootstrap_median(
    df: pd.DataFrame,
    value_col: str,
    donor_col: str = "test_donor",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Resample conditions within each donor, then overall median (descriptive)."""
    rng = np.random.default_rng(seed)
    donors = list(df[donor_col].unique())
    blocks = {d: df.loc[df[donor_col] == d, value_col].to_numpy(dtype=float) for d in donors}
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        parts = []
        for d in donors:
            v = blocks[d]
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            parts.append(rng.choice(v, size=v.size, replace=True))
        boots[i] = np.nan if not parts else np.median(np.concatenate(parts))
    obs = float(df[value_col].median())
    return {
        "n_rows": int(df[value_col].notna().sum()),
        "n_donors": len(donors),
        "median": obs,
        "ci_low": float(np.nanquantile(boots, alpha / 2)),
        "ci_high": float(np.nanquantile(boots, 1 - alpha / 2)),
        "n_boot": n_boot,
        "seed": seed,
        "alpha": alpha,
        "method": "donor_blocked_bootstrap_conditions_within_donor",
        "role": "descriptive_condition_level",
    }


def donor_level_effect_and_ci(
    donor_diffs: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Effect size on G donor differences + percentile CI by resampling donors."""
    d = np.asarray(donor_diffs, dtype=float)
    d = d[np.isfinite(d)]
    g = int(d.size)
    if g == 0:
        return {"n_donors": 0, "mean_diff": float("nan"), "median_diff": float("nan")}
    rng = np.random.default_rng(seed)
    boots_mean = np.empty(n_boot, dtype=float)
    boots_med = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(d, size=g, replace=True)
        boots_mean[i] = float(np.mean(sample))
        boots_med[i] = float(np.median(sample))
    return {
        "n_donors": g,
        "mean_diff": float(np.mean(d)),
        "median_diff": float(np.median(d)),
        "donor_diffs": [float(x) for x in d],
        "ci_mean_low": float(np.quantile(boots_mean, alpha / 2)),
        "ci_mean_high": float(np.quantile(boots_mean, 1 - alpha / 2)),
        "ci_median_low": float(np.quantile(boots_med, alpha / 2)),
        "ci_median_high": float(np.quantile(boots_med, 1 - alpha / 2)),
        "n_boot": n_boot,
        "seed": seed,
        "alpha": alpha,
        "method": "donor_resample_percentile_ci",
        "note": "With G=5, donor-resample CIs are wide and discrete; report alongside exact sign-flip floors.",
    }


_WEBB_WEIGHTS = np.array(
    [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)],
    dtype=float,
)


def wild_cluster_bootstrap_mean_diff(
    donor_diffs: np.ndarray,
    n_boot: int = 9999,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Wild cluster bootstrap CI for mean(donor_diffs) using Webb 6-point weights.

    With few clusters, Rademacher/Webb wild bootstrap is preferred over
    cluster-robust OLS Wald intervals (which understate SE at G=5).
    """
    d = np.asarray(donor_diffs, dtype=float)
    d = d[np.isfinite(d)]
    g = int(d.size)
    if g == 0:
        return {"status": "empty"}
    obs = float(np.mean(d))
    # center under null for CI via percentile of obs - (boot_mean - obs) ... 
    # Standard WCB for mean: boot_j = mean(d * w_j) where w_j drawn per cluster;
    # for CI of the mean difference we use equal-tailed percentile of wild draws
    # around the observed mean: 2*obs - boot (basic) or percentile of boots.
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        w = rng.choice(_WEBB_WEIGHTS, size=g, replace=True)
        # recentered: obs + mean((d - obs) * w)
        boots[i] = obs + float(np.mean((d - obs) * w))
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    # two-sided p under H0: mean=0 using same wild draws of mean(d*w)
    nulls = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        w = rng.choice(_WEBB_WEIGHTS, size=g, replace=True)
        nulls[i] = float(np.mean(d * w))
    p_two = float((np.sum(np.abs(nulls) >= abs(obs)) + 1) / (n_boot + 1))
    return {
        "n_donors": g,
        "mean_diff": obs,
        "ci_low": lo,
        "ci_high": hi,
        "p_two_sided_wcb": p_two,
        "n_boot": n_boot,
        "seed": seed,
        "alpha": alpha,
        "weights": "Webb_6point",
        "method": "wild_cluster_bootstrap_webb",
        "note": (
            "Descriptive WCB p-values with G=5 remain coarse; primary claims use "
            "effect size + CI, not rejection at α=0.05."
        ),
    }


def mixed_effects_wmse(
    df: pd.DataFrame,
    value_col: str,
    model_col: str = "model",
    donor_col: str = "test_donor",
    geno_col: str = "genotype",
) -> dict:
    """Fit diagnostics only. Do not use cluster-OLS Wald p as primary at G=5."""
    try:
        import statsmodels.formula.api as smf
        import statsmodels.api as sm
    except ImportError:
        return {"status": "statsmodels_missing"}

    data = df[[model_col, value_col, donor_col, geno_col]].dropna().copy()
    data = data.rename(
        columns={model_col: "model", value_col: "y", donor_col: "donor", geno_col: "genotype"}
    )
    levels = list(data["model"].unique())
    ref = "mean" if "mean" in levels else levels[0]
    data["model"] = pd.Categorical(data["model"], categories=[ref] + [m for m in levels if m != ref])
    dummies = pd.get_dummies(data["model"], drop_first=True, dtype=float)
    X = sm.add_constant(dummies)
    y = data["y"].to_numpy(dtype=float)
    groups = data["donor"]
    ols = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    block = {
        "status": "diagnostic_only",
        "backend": "statsmodels.OLS_cluster_by_donor",
        "formula": "y ~ C(model); cov=cluster(donor)",
        "ref_model": ref,
        "params": {str(k): float(v) for k, v in ols.params.items()},
        "bse": {str(k): float(v) for k, v in ols.bse.items()},
        "pvalues": {str(k): float(v) for k, v in ols.pvalues.items()},
        "nobs": int(ols.nobs),
        "n_clusters": int(groups.nunique()),
        "usable_as_primary": False,
        "note": (
            "NOT primary at n_clusters=5: cluster-robust Wald SEs are typically "
            "too small. Prefer donor-level effects + wild cluster bootstrap (Webb) "
            "or donor-resample CI. Cluster-OLS numbers kept only for audit."
        ),
    }
    try:
        md = smf.mixedlm("y ~ C(model)", data, groups=data["donor"])
        mdf = md.fit(reml=False, method="lbfgs")
        gv = float(mdf.params.get("Group Var", float("nan")))
        block["mixedlm_secondary"] = {
            "params": {k: float(v) for k, v in mdf.params.items()},
            "pvalues": {k: float(v) for k, v in mdf.pvalues.items()},
            "converged": bool(mdf.converged),
            "group_var": gv,
            "usable": bool(mdf.converged and gv == gv and gv > 1e-8),
            "note": (
                f"Group Var={gv}. When Group Var≈0 the random-intercept MixedLM "
                "is singular / unusable; do not cite MixedLM p-values."
            ),
        }
    except Exception as e:
        block["mixedlm_secondary"] = {"status": "failed", "error": str(e)}
    return block


def run_inference_bundle(
    per_condition: pd.DataFrame,
    out_dir: Path,
    seeds: list[int],
    n_boot: int = 2000,
    n_perm: int = 5000,  # ignored; exact 2^G used
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if "seed" in per_condition.columns:
        base = per_condition[per_condition["seed"] == sorted(per_condition["seed"].unique())[0]].copy()
    else:
        base = per_condition.copy()

    power = asdict(wilcoxon_n5_floor())
    results: dict = {
        "power": power,
        "wmse_protocol": {
            "canonical_for_T1a": "LODO same-genotype train-donor mean",
            "b5_calibration_mean_wmse_0.6004": (
                "Different task: within-condition replicate / interpolated-duplicate "
                "calibration using a GLOBAL pooled mean of all pert condition means "
                "(n_rep>=2). Not comparable to T1a LODO mean WMSE."
            ),
            "t1a_lodo_mean_wmse": (
                "LODO: predict held-out donor condition mean with train-donor "
                "same-genotype mean. Harder (unseen donor) → higher WMSE."
            ),
        },
        "bootstrap_condition_level_descriptive": {},
        "donor_level": {},
        "mixed_diagnostic": {},
        "removed": {
            "condition_level_signflip_p_approx_0.0002": (
                "Deleted: flipped condition rows within donor (pseudo-replication). "
                "Replaced by exact donor-level sign-flip over 2^G=32 patterns."
            ),
            "ols_cluster_wald_as_primary": (
                "Demoted to diagnostic_only; G=5 cluster SEs understate uncertainty."
            ),
        },
    }

    for model in ["additive", "ridge_delta"]:
        wmse_m = f"wmse_{model}"
        if wmse_m not in base.columns or "wmse_mean" not in base.columns:
            continue
        agg = donor_aggregate_diffs(base, wmse_m, "wmse_mean", how="median")
        diffs = agg["diff"].to_numpy(dtype=float)
        exact = exact_donor_signflip(diffs, statistic="mean")
        exact["cols"] = [wmse_m, "wmse_mean"]
        exact["donor_diffs"] = agg.to_dict(orient="records")

        effect_multi = []
        wcb_multi = []
        for s in seeds:
            effect_multi.append(donor_level_effect_and_ci(diffs, n_boot=n_boot, seed=s))
            wcb_multi.append(
                wild_cluster_bootstrap_mean_diff(diffs, n_boot=max(n_boot, 9999), seed=s)
            )

        # descriptive condition-level DRF bootstrap (not for p-values)
        col = f"drf_wmse_{model}_vs_mean"
        boot_drf = []
        if col in base.columns:
            for s in seeds:
                boot_drf.append(
                    donor_blocked_bootstrap_median(base, col, n_boot=n_boot, seed=s)
                )

        results["donor_level"][model] = {
            "exact_signflip": exact,
            "effect_ci_per_seed": effect_multi,
            "wild_cluster_bootstrap_per_seed": wcb_multi,
            "point": {
                "mean_donor_diff_wmse": float(np.mean(diffs)),
                "median_donor_diff_wmse": float(np.median(diffs)),
                "per_donor": agg.to_dict(orient="records"),
            },
        }
        if boot_drf:
            results["bootstrap_condition_level_descriptive"][col] = {
                "per_seed": boot_drf,
                "median_of_medians": float(np.median([b["median"] for b in boot_drf])),
                "ci_low_min": float(np.min([b["ci_low"] for b in boot_drf])),
                "ci_high_max": float(np.max([b["ci_high"] for b in boot_drf])),
                "role": "descriptive_only_not_for_pseudo_replicated_p",
            }

    long_rows = []
    for m in ["mean", "control", "additive", "ridge_delta"]:
        c = f"wmse_{m}"
        if c not in base.columns:
            continue
        tmp = base[["test_donor", "genotype", c]].dropna().copy()
        tmp = tmp.rename(columns={c: "wmse"})
        tmp["model"] = m
        long_rows.append(tmp)
    if long_rows:
        long_df = pd.concat(long_rows, ignore_index=True)
        results["mixed_diagnostic"]["wmse"] = mixed_effects_wmse(
            long_df, value_col="wmse", model_col="model", donor_col="test_donor", geno_col="genotype"
        )
        long_df.to_csv(out_dir / "t1a_wmse_long.tsv", sep="\t", index=False)

    (out_dir / "inference_bundle.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
