import numpy as np
import pandas as pd

from rejuvbench.stats_lodo import (
    donor_aggregate_diffs,
    exact_donor_signflip,
    stratified_permutation_p,
    wilcoxon_n5_floor,
    wild_cluster_bootstrap_mean_diff,
)


def test_wilcoxon_floor_documented():
    p = wilcoxon_n5_floor()
    assert abs(p.wilcoxon_exact_min_two_sided_p - 0.0625) < 1e-12
    assert abs(p.signflip_exact_min_two_sided_p - 0.0625) < 1e-12
    assert abs(p.signflip_exact_min_one_sided_p - 0.03125) < 1e-12


def test_exact_signflip_all_negative_hits_floor():
    # All five donor diffs negative → most extreme → two-sided p = 2/32
    diffs = np.array([-1.0, -2.0, -0.5, -3.0, -1.5])
    out = exact_donor_signflip(diffs, statistic="mean")
    assert out["n_patterns"] == 32
    assert abs(out["p_two_sided"] - 0.0625) < 1e-12
    assert abs(out["p_one_sided"] - 0.03125) < 1e-12


def test_exact_signflip_rejects_condition_pseudoreplication_path():
    # Wrapper aggregates to donors first: 5 donors × many conditions → still 32 patterns
    rows = []
    for d in ["D2", "D3", "D4", "D5", "D6"]:
        for i in range(16):
            rows.append({"test_donor": d, "a": 0.2, "b": 1.5})
    df = pd.DataFrame(rows)
    out = stratified_permutation_p(df, "a", "b", statistic="mean")
    assert out["n_patterns"] == 32
    assert out["n_donors"] == 5
    assert abs(out["p_two_sided"] - 0.0625) < 1e-12
    assert "donor_diffs" in out


def test_near_null_not_extreme():
    # Near-zero diffs → p should be 1.0 (all patterns as extreme)
    diffs = np.array([0.01, -0.01, 0.0, 0.005, -0.005])
    out = exact_donor_signflip(diffs, statistic="mean")
    assert out["p_two_sided"] >= 0.5


def test_donor_aggregate_one_row_per_donor():
    df = pd.DataFrame(
        {
            "test_donor": ["D2", "D2", "D3", "D3"],
            "a": [1.0, 3.0, 10.0, 12.0],
            "b": [0.0, 0.0, 5.0, 5.0],
        }
    )
    agg = donor_aggregate_diffs(df, "a", "b", how="median")
    assert len(agg) == 2
    assert abs(agg.loc[agg.donor == "D2", "diff"].iloc[0] - 2.0) < 1e-12


def test_wcb_returns_ci():
    diffs = np.array([-1.0, -0.8, -1.2, -0.9, -1.1])
    out = wild_cluster_bootstrap_mean_diff(diffs, n_boot=500, seed=0)
    assert out["ci_low"] < out["mean_diff"] < out["ci_high"]
    assert out["weights"] == "Webb_6point"
