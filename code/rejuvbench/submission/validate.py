"""Preflight validator for external T1a submissions (format and numerical integrity only).

This utility performs schema checks, finite-number validation (rejecting booleans,
NaN, and Inf), exact 80-condition canonical key alignment against the frozen LODO
panel (D2=9, D3=19, D4=10, D5=18, D6=24), and donor-level median consistency
checks. Passing this preflight checker does NOT constitute automated leaderboard
acceptance or scientific validity clearance.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


REQUIRED_DONORS = {"D2", "D3", "D4", "D5", "D6"}
EXPECTED_DONOR_COUNTS = {"D2": 9, "D3": 19, "D4": 10, "D5": 18, "D6": 24}
CONDITION_KEY_FIELDS = ("test_donor", "cell_line", "genotype", "treatment")
CONSISTENCY_ATOL = 1e-6

DEFAULT_CANONICAL_MANIFEST = (
    Path(__file__).resolve().parents[3]
    / "data/manifests/t1a_d14/t1a_d14_per_condition.tsv"
)


def _is_finite_number(val: Any) -> bool:
    """Return True iff val is an int or float (not bool) and finite."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def load_canonical_conditions(
    manifest_path: Path | None = None,
) -> set[tuple[str, str, str, str]]:
    """Load the 80 canonical (test_donor, cell_line, genotype, treatment) keys."""
    path = Path(manifest_path) if manifest_path is not None else DEFAULT_CANONICAL_MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"Canonical T1a condition manifest not found: {path}")
    keys: set[tuple[str, str, str, str]] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            keys.add(tuple(str(row[col]) for col in CONDITION_KEY_FIELDS))  # type: ignore[arg-type]
    if len(keys) != 80:
        raise ValueError(f"Expected 80 canonical conditions in {path}, got {len(keys)}")
    return keys


def validate(
    obj: Any,
    canonical_manifest: Path | None = None,
) -> list[str]:
    """Validate format and numerical integrity of an external T1a submission."""
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["submission root must be a JSON object"]

    if obj.get("schema_version") != "t1a_external_v0.1":
        errs.append("schema_version must be t1a_external_v0.1")
    if obj.get("task") != "T1a" or obj.get("protocol") != "LODO":
        errs.append("task/protocol must be T1a / LODO")
    if obj.get("license_status") not in {
        "rights_holder_run",
        "academic_proxy",
        "written_exemption",
    }:
        errs.append("license_status invalid")

    g = obj.get("gene_universe_sha256", "")
    if (
        not isinstance(g, str)
        or len(g) != 64
        or any(c not in "0123456789abcdef" for c in g.lower())
    ):
        errs.append("gene_universe_sha256 must be 64 hex chars")

    try:
        canonical_keys = load_canonical_conditions(canonical_manifest)
    except (OSError, ValueError) as exc:
        errs.append(f"failed to load canonical condition manifest: {exc}")
        return errs

    pcs = obj.get("per_condition")
    if not isinstance(pcs, list) or not pcs:
        errs.append("per_condition must be a non-empty list")
        pcs = []

    seen_keys: set[tuple[str, str, str, str]] = set()
    dup_keys: list[tuple[str, str, str, str]] = []
    extra_keys: list[tuple[str, str, str, str]] = []
    donor_wmse_model: dict[str, list[float]] = {d: [] for d in REQUIRED_DONORS}
    donor_wmse_mean: dict[str, list[float]] = {d: [] for d in REQUIRED_DONORS}
    donor_row_invalid: set[str] = set()

    for i, row in enumerate(pcs):
        if not isinstance(row, dict):
            errs.append(f"per_condition[{i}] must be an object")
            continue

        missing_fields = [
            k for k in (*CONDITION_KEY_FIELDS, "wmse_model", "wmse_mean") if k not in row
        ]
        for k in missing_fields:
            errs.append(f"per_condition[{i}] missing {k}")

        key_vals: list[str] = []
        key_valid = True
        for k in CONDITION_KEY_FIELDS:
            if k not in row:
                key_valid = False
                continue
            val = row[k]
            if not isinstance(val, str) or not val.strip():
                errs.append(f"per_condition[{i}].{k} must be a non-empty string")
                key_valid = False
            else:
                key_vals.append(val)

        donor = row.get("test_donor") if isinstance(row.get("test_donor"), str) else None
        row_nums_valid = True
        for k in ("wmse_model", "wmse_mean"):
            if k not in row:
                row_nums_valid = False
            elif not _is_finite_number(row[k]):
                errs.append(f"per_condition[{i}].{k} must be a finite number (non-bool)")
                row_nums_valid = False

        if not row_nums_valid and donor in donor_row_invalid or (not row_nums_valid and donor in REQUIRED_DONORS):
            if donor in REQUIRED_DONORS:
                donor_row_invalid.add(donor)

        if key_valid:
            key = (key_vals[0], key_vals[1], key_vals[2], key_vals[3])
            if key in seen_keys:
                dup_keys.append(key)
                if key[0] in REQUIRED_DONORS:
                    donor_row_invalid.add(key[0])
            else:
                seen_keys.add(key)
                if key not in canonical_keys:
                    extra_keys.append(key)
                    if key[0] in REQUIRED_DONORS:
                        donor_row_invalid.add(key[0])
                elif row_nums_valid and key[0] in REQUIRED_DONORS:
                    donor_wmse_model[key[0]].append(float(row["wmse_model"]))
                    donor_wmse_mean[key[0]].append(float(row["wmse_mean"]))

    if dup_keys:
        errs.append(
            f"per_condition contains {len(dup_keys)} duplicate condition key(s); "
            f"first={dup_keys[0]}"
        )
    if extra_keys:
        errs.append(
            f"per_condition contains {len(extra_keys)} non-canonical condition key(s); "
            f"first={extra_keys[0]}"
        )
    missing_keys = sorted(canonical_keys - seen_keys)
    if missing_keys:
        errs.append(
            f"per_condition missing {len(missing_keys)} canonical condition(s) "
            f"(expected 80: {EXPECTED_DONOR_COUNTS}); first={missing_keys[0]}"
        )

    dl = obj.get("donor_level")
    if not isinstance(dl, dict):
        errs.append("donor_level must be an object")
        return errs
    diffs = dl.get("wmse_diffs")
    if not isinstance(diffs, list) or not diffs:
        errs.append("donor_level.wmse_diffs must be a non-empty list")
        return errs

    seen_donors: set[str] = set()
    dup_donors: list[str] = []
    for entry in diffs:
        if not isinstance(entry, dict):
            errs.append("donor_level.wmse_diffs entry must be an object")
            continue
        donor = entry.get("donor")
        if not isinstance(donor, str) or donor not in REQUIRED_DONORS:
            errs.append(f"donor_level.wmse_diffs has invalid donor {donor!r}")
            continue
        if donor in seen_donors:
            dup_donors.append(donor)
            continue
        seen_donors.add(donor)

        if "n_conditions" in entry:
            nc = entry["n_conditions"]
            if not isinstance(nc, int) or isinstance(nc, bool) or nc != EXPECTED_DONOR_COUNTS[donor]:
                errs.append(
                    f"donor {donor} n_conditions={nc!r} does not match expected "
                    f"{EXPECTED_DONOR_COUNTS[donor]}"
                )

        if "diff_vs_mean" not in entry or not _is_finite_number(entry["diff_vs_mean"]):
            errs.append(f"donor {donor} missing finite numeric diff_vs_mean")
            continue

        # Consistency against per_condition when donor's rows are complete and valid.
        if (
            not missing_keys
            and not dup_keys
            and not extra_keys
            and donor not in donor_row_invalid
            and len(donor_wmse_model[donor]) == EXPECTED_DONOR_COUNTS[donor]
            and len(donor_wmse_mean[donor]) == EXPECTED_DONOR_COUNTS[donor]
        ):
            expected_diff = statistics.median(donor_wmse_model[donor]) - statistics.median(
                donor_wmse_mean[donor]
            )
            got_diff = float(entry["diff_vs_mean"])
            if abs(got_diff - expected_diff) > CONSISTENCY_ATOL:
                errs.append(
                    f"donor {donor} diff_vs_mean={got_diff:.8f} disagrees with "
                    f"recomputed per-condition median difference {expected_diff:.8f} "
                    f"(|diff|={abs(got_diff - expected_diff):.2e} > {CONSISTENCY_ATOL})"
                )

    if dup_donors:
        errs.append(f"donor_level.wmse_diffs has duplicate donor(s): {sorted(dup_donors)}")
    if seen_donors != REQUIRED_DONORS:
        errs.append(
            f"donor_level.wmse_diffs must cover {sorted(REQUIRED_DONORS)}; got {sorted(seen_donors)}"
        )
    return errs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Preflight format and numerical-integrity check for RejuvBench external T1a submission"
    )
    p.add_argument("path", type=Path)
    p.add_argument(
        "--canonical-manifest",
        type=Path,
        default=None,
        help="Optional override path for t1a_d14_per_condition.tsv",
    )
    args = p.parse_args(argv)
    obj = json.loads(args.path.read_text(encoding="utf-8"))
    errs = validate(obj, canonical_manifest=args.canonical_manifest)
    if errs:
        print("INVALID:", file=sys.stderr)
        for e in errs:
            print(" -", e, file=sys.stderr)
        return 1
    print("OK: submission passes format and numerical-integrity preflight checks (not a scientific acceptance gate)")
    diffs = [float(d["diff_vs_mean"]) for d in obj["donor_level"]["wmse_diffs"]]
    print(f"donor_mean_diff_vs_mean={sum(diffs)/len(diffs):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
