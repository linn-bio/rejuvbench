import copy
import csv
import json
import math
import statistics
from pathlib import Path

from rejuvbench.submission.validate import (
    EXPECTED_DONOR_COUNTS,
    load_canonical_conditions,
    validate,
)


MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "data/manifests/t1a_d14/t1a_d14_per_condition.tsv"
)


def _build_valid_submission() -> dict:
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    ridge_by_key = {}
    mean_by_key = {}
    for row in rows:
        key = (row["test_donor"], row["cell_line"], row["genotype"], row["treatment"])
        if row["method"] == "ridge_delta":
            ridge_by_key[key] = float(row["deg_wmse"])
        elif row["method"] == "mean":
            mean_by_key[key] = float(row["deg_wmse"])

    per_condition = []
    by_donor_model = {d: [] for d in EXPECTED_DONOR_COUNTS}
    by_donor_mean = {d: [] for d in EXPECTED_DONOR_COUNTS}
    for key in sorted(ridge_by_key):
        donor, line, geno, treat = key
        wm = ridge_by_key[key]
        wmean = mean_by_key[key]
        per_condition.append(
            {
                "test_donor": donor,
                "cell_line": line,
                "genotype": geno,
                "treatment": treat,
                "wmse_model": wm,
                "wmse_mean": wmean,
            }
        )
        by_donor_model[donor].append(wm)
        by_donor_mean[donor].append(wmean)

    wmse_diffs = [
        {
            "donor": d,
            "n_conditions": EXPECTED_DONOR_COUNTS[d],
            "diff_vs_mean": statistics.median(by_donor_model[d])
            - statistics.median(by_donor_mean[d]),
        }
        for d in sorted(EXPECTED_DONOR_COUNTS)
    ]
    return {
        "schema_version": "t1a_external_v0.1",
        "model_name": "ridge_delta_reference",
        "license_status": "rights_holder_run",
        "task": "T1a",
        "protocol": "LODO",
        "gene_universe_sha256": "0123456789abcdef" * 4,
        "seeds": [0],
        "per_condition": per_condition,
        "donor_level": {"wmse_diffs": wmse_diffs},
    }


def test_canonical_keys_count_and_split():
    keys = load_canonical_conditions(MANIFEST)
    assert len(keys) == 80
    counts = {}
    for donor, _, _, _ in keys:
        counts[donor] = counts.get(donor, 0) + 1
    assert counts == EXPECTED_DONOR_COUNTS


def test_valid_80_condition_submission_passes():
    sub = _build_valid_submission()
    assert validate(sub) == []


def test_tiny_diff_within_tolerance_passes():
    sub = _build_valid_submission()
    sub["donor_level"]["wmse_diffs"][0]["diff_vs_mean"] += 1e-7
    assert validate(sub) == []


def test_missing_row_fails():
    sub = _build_valid_submission()
    sub["per_condition"].pop()
    errs = validate(sub)
    assert any("missing 1 canonical condition" in e for e in errs)


def test_duplicate_row_fails():
    sub = _build_valid_submission()
    sub["per_condition"].append(copy.deepcopy(sub["per_condition"][0]))
    errs = validate(sub)
    assert any("duplicate condition key" in e for e in errs)

    # Also fail when total length stays 80 via 1 duplicate + 1 missing
    sub2 = _build_valid_submission()
    sub2["per_condition"][-1] = copy.deepcopy(sub2["per_condition"][0])
    errs2 = validate(sub2)
    assert any("duplicate condition key" in e for e in errs2)
    assert any("missing 1 canonical condition" in e for e in errs2)


def test_rejects_nan_and_inf():
    for bad in (float("nan"), float("inf"), float("-inf")):
        sub = _build_valid_submission()
        sub["per_condition"][0]["wmse_model"] = bad
        errs = validate(sub)
        assert any("finite number" in e for e in errs)

        sub2 = _build_valid_submission()
        sub2["donor_level"]["wmse_diffs"][0]["diff_vs_mean"] = bad
        errs2 = validate(sub2)
        assert any("finite numeric diff_vs_mean" in e for e in errs2)


def test_rejects_bool_values():
    for bad in (True, False):
        sub = _build_valid_submission()
        sub["per_condition"][0]["wmse_mean"] = bad
        errs = validate(sub)
        assert any("finite number" in e for e in errs)

        sub2 = _build_valid_submission()
        sub2["donor_level"]["wmse_diffs"][0]["diff_vs_mean"] = bad
        errs2 = validate(sub2)
        assert any("finite numeric diff_vs_mean" in e for e in errs2)


def test_donor_level_inconsistency_fails():
    sub = _build_valid_submission()
    sub["donor_level"]["wmse_diffs"][0]["diff_vs_mean"] += 5e-4
    errs = validate(sub)
    assert any("disagrees with recomputed per-condition median difference" in e for e in errs)
