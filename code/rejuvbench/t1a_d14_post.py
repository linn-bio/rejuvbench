"""D14 post-board: dual ranking, DRF recalibration, mean>ridge diagnostic."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def dual_rank_table(summary: pd.DataFrame) -> pd.DataFrame:
    """summary columns: method, median_deg_wmse, median_mse_uniform, median_pearson_delta, ..."""
    s = summary.copy()
    # D30.1: integer ranks (method="min" yields floats); matches committed dual_rank.tsv bytes
    s["rank_deg"] = s["median_deg_wmse"].rank(method="min").astype(int)
    s["rank_mse"] = s["median_mse_uniform"].rank(method="min").astype(int)
    s["rank_pearson"] = (-s["median_pearson_delta"]).rank(method="min")  # higher better
    return s.sort_values("median_deg_wmse")


def _donor_col(df: pd.DataFrame) -> str:
    if "test_donor" in df.columns:
        return "test_donor"
    if "donor" in df.columns:
        return "donor"
    raise KeyError("per_condition needs test_donor or donor")


def _condition_keys(df: pd.DataFrame) -> list[str]:
    """Board-aligned condition key: (test_donor, cell_line, genotype, treatment) → n=80."""
    keys = [_donor_col(df)]
    if "cell_line" in df.columns:
        keys.append("cell_line")
    keys.extend(["genotype", "treatment"])
    return keys


def _family_name(method: str) -> str:
    m = str(method)
    if m.startswith("random_gene2vec"):
        return "random_gene2vec"
    if m.startswith("random_geneformer"):
        return "random_geneformer_v1"
    return m


def drf_gate_stats(per_cond: pd.DataFrame, method: str, vs: str = "mean") -> dict:
    """Board-aligned DRF gate stats for one method or random_* family.

    Prefers precomputed ``drf_deg_vs_mean`` (same vector as dual_rank / board).
    Condition key includes cell_line when present (n=80). random_* seeds are
    pooled under the family name; n = unique conditions after seed median.
    """
    pc = per_cond.copy()
    pc["family"] = pc["method"].map(_family_name)
    fam = _family_name(method)
    sub = pc[pc["family"] == fam]
    keys = _condition_keys(pc)

    if fam == vs or fam == "mean":
        n = (
            int(pc[pc["family"] == "mean"].groupby(keys).ngroups)
            if "mean" in set(pc["family"])
            else int(len(sub))
        )
        return {
            "method": fam,
            "n": n,
            "median_drf": float("nan"),
            "frac_pos": float("nan"),
            "mean_drf": float("nan"),
        }

    if "drf_deg_vs_mean" in sub.columns and vs == "mean":
        d = sub["drf_deg_vs_mean"].to_numpy(dtype=float)
        d = d[np.isfinite(d)]
    else:
        base = (
            pc[pc["family"] == vs][keys + ["deg_wmse"]]
            .drop_duplicates(keys)
            .rename(columns={"deg_wmse": "wmse_ref"})
        )
        m = sub.merge(base, on=keys, how="inner")
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 1.0 - m["deg_wmse"].to_numpy() / m["wmse_ref"].to_numpy()
        d = d[np.isfinite(d)]

    if sub["method"].nunique() > 1:
        n = int(sub.groupby(keys)["deg_wmse"].median().shape[0])
    else:
        n = int(sub.groupby(keys).ngroups) if keys[0] in sub.columns else int(len(d))

    return {
        "method": fam,
        "n": int(n),
        "median_drf": float(np.median(d)) if len(d) else float("nan"),
        "frac_pos": float(np.mean(d > 0)) if len(d) else float("nan"),
        "mean_drf": float(np.mean(d)) if len(d) else float("nan"),
    }


# Method orders preserved from D15 committed gate artifacts
GATE_ALL_METHODS = (
    "ridge_delta",
    "additive",
    "mean",
    "embed_gene2vec",
    "embed_geneformer_v1",
    "shuffle_gene2vec",
    "shuffle_geneformer_v1",
    "control",
    "random_gene2vec",
    "random_geneformer_v1",
    "rff_residual_pca",
    "mlp_residual_pca",
)
GATE_PASS_METHODS = (
    "control",
    "mean",
    "additive",
    "ridge_delta",
    "embed_gene2vec",
    "embed_geneformer_v1",
    "shuffle_gene2vec",
    "mlp_residual_pca",
    "rff_residual_pca",
)
GATE_GRID_METHODS = (
    "control",
    "additive",
    "ridge_delta",
    "embed_gene2vec",
    "embed_geneformer_v1",
    "shuffle_gene2vec",
    "mlp_residual_pca",
    "rff_residual_pca",
)
GATE_TAU_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
GATE_PHI_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
# D31.1: single float wire format for empty-dir-reproducible gate TSVs
def _fmt_float(x) -> str:
    """Pinned float text for gate tables (D31.1). ``repr`` = round-trip, deterministic."""
    return repr(float(x))


def _fmt_gate_all_row(st: dict) -> str:
    if st["method"] == "mean" or (
        isinstance(st["median_drf"], float) and np.isnan(st["median_drf"])
    ):
        return f"{st['method']}\t{st['n']}\t\t\t"
    return (
        f"{st['method']}\t{st['n']}\t{_fmt_float(st['median_drf'])}\t"
        f"{_fmt_float(st['frac_pos'])}\t{_fmt_float(st['mean_drf'])}"
    )


def _fmt_gate_pass_row(
    st: dict, tau_pri=0.5, phi_pri=0.9, tau_post=0.2, phi_post=0.6
) -> str:
    med, frac = st["median_drf"], st["frac_pos"]
    if st["method"] == "mean" or (isinstance(med, float) and np.isnan(med)):
        return f"{st['method']}\t\t\tFalse\tFalse"
    pass_pri = bool(med >= tau_pri and frac >= phi_pri)
    pass_post = bool(med >= tau_post and frac >= phi_post)
    return (
        f"{st['method']}\t{_fmt_float(med)}\t{_fmt_float(frac)}\t"
        f"{pass_pri}\t{pass_post}"
    )


def regenerate_gate_tables(
    per_cond: pd.DataFrame,
    out_dir: Path,
    *,
    preserve_unchanged_rows: bool = False,
) -> dict:
    """Regenerate the three D15 gate TSVs from current per_condition (D31/D31.1).

    Uses board-aligned ``drf_gate_stats`` (precomputed DRF + cell_line key +
    random family). All floats go through ``_fmt_float`` (``repr``) so a write
    into an empty directory is byte-identical to the committed tables (D31.1).
    ``preserve_unchanged_rows`` is retained only for legacy diffs; default False.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {m: drf_gate_stats(per_cond, m) for m in GATE_ALL_METHODS}

    paths = {
        "all": out_dir / "drf_vs_mean_all_methods.tsv",
        "pass": out_dir / "drf_preregistered_gate_pass.tsv",
        "grid": out_dir / "drf_tau_phi_pass_grid.tsv",
    }
    old = {k: (p.read_text() if p.is_file() else "") for k, p in paths.items()}
    # Legacy preserve set (D31); unused when preserve_unchanged_rows=False (D31.1 default)
    regen_methods = frozenset(
        {"mlp_residual_pca", "random_gene2vec", "random_geneformer_v1"}
    )

    all_lines = ["method\tn\tmedian_drf\tfrac_pos\tmean_drf"]
    old_all_by = {}
    if old["all"]:
        for line in old["all"].splitlines()[1:]:
            if line.strip():
                old_all_by[line.split("\t", 1)[0]] = line
    for m in GATE_ALL_METHODS:
        if preserve_unchanged_rows and m not in regen_methods and m in old_all_by:
            all_lines.append(old_all_by[m])
        else:
            all_lines.append(_fmt_gate_all_row(stats[m]))
    paths["all"].write_text("\n".join(all_lines) + "\n")

    pass_lines = [
        "method\tmedian_drf\tfrac_pos\tpass_0.50_0.90\tpass_posthoc_0.20_0.60"
    ]
    old_pass_by = {}
    if old["pass"]:
        for line in old["pass"].splitlines()[1:]:
            if line.strip():
                old_pass_by[line.split("\t", 1)[0]] = line
    for m in GATE_PASS_METHODS:
        if preserve_unchanged_rows and m not in regen_methods and m in old_pass_by:
            pass_lines.append(old_pass_by[m])
        else:
            pass_lines.append(_fmt_gate_pass_row(stats[m]))
    paths["pass"].write_text("\n".join(pass_lines) + "\n")

    grid_lines = ["method\ttau\tphi\tpass\tmedian_drf\tfrac_pos"]
    old_grid_by = {}
    if old["grid"]:
        for line in old["grid"].splitlines()[1:]:
            if not line.strip():
                continue
            parts = line.split("\t")
            old_grid_by[(parts[0], parts[1], parts[2])] = line
    for m in GATE_GRID_METHODS:
        st = stats[m]
        med, frac = st["median_drf"], st["frac_pos"]
        for tau in GATE_TAU_GRID:
            for phi in GATE_PHI_GRID:
                key = (m, str(tau), str(phi))
                # Also accept repr-formatted keys when reading old grids
                key_repr = (m, _fmt_float(tau), _fmt_float(phi))
                if (
                    preserve_unchanged_rows
                    and m not in regen_methods
                    and (key in old_grid_by or key_repr in old_grid_by)
                ):
                    grid_lines.append(old_grid_by.get(key) or old_grid_by[key_repr])
                else:
                    passed = int(bool(med >= tau and frac >= phi))
                    grid_lines.append(
                        f"{m}\t{_fmt_float(tau)}\t{_fmt_float(phi)}\t{passed}\t"
                        f"{_fmt_float(med)}\t{_fmt_float(frac)}"
                    )
    paths["grid"].write_text("\n".join(grid_lines) + "\n")

    return {"stats": stats, "paths": {k: str(p) for k, p in paths.items()}}



def recalibrate_gate(
    per_cond: pd.DataFrame,
    methods=("control", "additive", "ridge_delta"),
    tau_candidates=(0.0, 0.25, 0.5, 0.75),
    phi_candidates=(0.5, 0.75, 0.9, 0.95),
) -> pd.DataFrame:
    """Find (τ, φ) where control fails and additive/ridge pass on leak-free board."""
    stats = {m: drf_gate_stats(per_cond, m) for m in methods if m in set(per_cond["method"])}
    rows = []
    for tau in tau_candidates:
        for phi in phi_candidates:
            passes = {}
            for m, st in stats.items():
                passes[m] = bool(st["median_drf"] >= tau and st["frac_pos"] >= phi)
            rows.append(
                {
                    "tau": tau,
                    "phi": phi,
                    **{f"pass_{m}": passes.get(m) for m in methods},
                    **{f"med_{m}": stats[m]["median_drf"] for m in stats},
                    **{f"frac_{m}": stats[m]["frac_pos"] for m in stats},
                    "desired": (
                        (not passes.get("control", True))
                        and passes.get("additive", False)
                        and passes.get("ridge_delta", False)
                    ),
                }
            )
    return pd.DataFrame(rows)


def mean_vs_ridge_diagnostic(per_cond: pd.DataFrame, out_path: Path) -> dict:
    """Why mean can beat ridge under DEG-WMSE (leak-free)."""
    methods = ["mean", "additive", "ridge_delta"]
    sub = per_cond[per_cond["method"].isin(methods)].copy()
    # pivot
    wide = sub.pivot_table(
        index=["donor", "genotype", "treatment"],
        columns="method",
        values="deg_wmse",
        aggfunc="first",
    )
    wide["ridge_minus_mean"] = wide["ridge_delta"] - wide["mean"]
    wide["additive_minus_mean"] = wide["additive"] - wide["mean"]
    # where ridge loses to mean
    lose = wide[wide["ridge_minus_mean"] > 0]
    win = wide[wide["ridge_minus_mean"] <= 0]
    by_donor = (
        wide.assign(ridge_loses=wide["ridge_minus_mean"] > 0)
        .groupby(level="donor")
        .agg(
            n=("ridge_minus_mean", "size"),
            frac_ridge_loses=("ridge_loses", "mean"),
            median_ridge_minus_mean=("ridge_minus_mean", "median"),
            median_mean=("mean", "median"),
            median_ridge=("ridge_delta", "median"),
            median_additive=("additive", "median"),
        )
        .reset_index()
    )
    by_pert = (
        wide.assign(ridge_loses=wide["ridge_minus_mean"] > 0)
        .groupby(level="genotype")
        .agg(
            n=("ridge_minus_mean", "size"),
            frac_ridge_loses=("ridge_loses", "mean"),
            median_ridge_minus_mean=("ridge_minus_mean", "median"),
        )
        .reset_index()
    )
    summary = {
        "n_conditions": int(len(wide)),
        "frac_ridge_worse_than_mean": float((wide["ridge_minus_mean"] > 0).mean()),
        "median_ridge_minus_mean": float(wide["ridge_minus_mean"].median()),
        "median_deg_wmse_mean": float(wide["mean"].median()),
        "median_deg_wmse_ridge": float(wide["ridge_delta"].median()),
        "median_deg_wmse_additive": float(wide["additive"].median()),
        "note": (
            "Under leak-free train-only DEG weights, ridge can overfit train-donor "
            "effect sizes that do not transfer; mean is a shrunk same-genotype "
            "predictor. Positive ridge_minus_mean = ridge worse (higher WMSE)."
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    by_donor.to_csv(out_path.with_name(out_path.stem + "_by_donor.tsv"), sep="\t", index=False)
    by_pert.to_csv(out_path.with_name(out_path.stem + "_by_pert.tsv"), sep="\t", index=False)
    wide.reset_index().to_csv(out_path.with_name(out_path.stem + "_pairs.tsv"), sep="\t", index=False)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_all(run_dir: Path, docs_dir: Path) -> None:
    summary = pd.read_csv(run_dir / "summary.tsv", sep="\t")
    per = pd.read_csv(run_dir / "per_condition.tsv", sep="\t")
    dual = dual_rank_table(summary)
    dual.to_csv(run_dir / "dual_rank.tsv", sep="\t", index=False)
    gate = recalibrate_gate(per)
    gate.to_csv(run_dir / "drf_gate_recalib.tsv", sep="\t", index=False)
    desired = gate[gate["desired"]]
    stats_rows = [drf_gate_stats(per, m) for m in sorted(per["method"].unique())]
    pd.DataFrame(stats_rows).to_csv(run_dir / "drf_vs_mean_all_methods.tsv", sep="\t", index=False)
    diag = mean_vs_ridge_diagnostic(per, run_dir / "mean_vs_ridge_diagnostic.json")
    # markdown report
    lines = [
        "# D14 board post-processing",
        "",
        "## Dual ranking (primary = median DEG-WMSE)",
        "",
        dual[
            [
                c
                for c in [
                    "method",
                    "median_deg_wmse",
                    "rank_deg",
                    "median_mse_uniform",
                    "rank_mse",
                    "median_pearson_delta",
                    "rank_pearson",
                ]
                if c in dual.columns
            ]
        ].to_string(index=False),
        "",
        "## DRF vs mean (leak-free DEG-WMSE)",
        "",
        pd.DataFrame(stats_rows).to_string(index=False),
        "",
        "## Gate recalibration grid (desired: control fail, additive+ridge pass)",
        "",
        desired.to_string(index=False) if len(desired) else gate.to_string(index=False),
        "",
        "## Mean vs ridge diagnostic",
        "",
        json.dumps(diag, indent=2),
        "",
    ]
    (docs_dir / "d14-board-post-v0.1.md").write_text("\n".join(lines))
    print("wrote post artifacts to", run_dir)


if __name__ == "__main__":
    run_all(Path("data/geo/runs/t1a_d14"), Path("docs/papers/rejuvbench"))
