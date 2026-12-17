"""Sex-call probe on Gill Log2_RPM matrices (GSE165176/177).

Public GEO supplements — no SRA re-quant. Missing required genes → abort.
Median = statistics.median (even-n = mean of two central values).
"""
from __future__ import annotations

import gzip
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

YG = ["RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY", "ZFY", "USP9Y"]
REQUIRED = ["XIST"] + YG


def _load_matrix(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    with gzip.open(path, "rt") as f:
        hdr = f.readline().rstrip("\n").split("\t")
    feat_i = hdr.index("Feature")
    sample_idx = []
    for i, name in enumerate(hdr):
        if re.match(r"^[NYO]\d_", name) or re.search(r"_(Sendai|Exp\d|Fib)", name):
            # sample columns start after metadata; match donor-like names
            if i > feat_i and not name in (
                "ID",
                "Description",
                "Feature Strand",
                "Type",
                "Feature Orientation",
                "Distance",
            ):
                sample_idx.append(i)
    # refine: columns that look like N2_... / Y1_...
    sample_idx = [i for i, n in enumerate(hdr) if re.match(r"^[NYO]\d_", n)]
    samples = [hdr[i] for i in sample_idx]
    want = {g: None for g in REQUIRED}
    with gzip.open(path, "rt") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            feat = p[feat_i]
            if feat in want and want[feat] is None:
                want[feat] = np.array([float(p[i]) for i in sample_idx], dtype=float)
    missing = [g for g, v in want.items() if v is None]
    if missing:
        raise SystemExit(f"FATAL: required genes absent from {path.name}: {missing}")
    return samples, {g: want[g] for g in REQUIRED}


def donor_of(sample: str) -> str:
    return sample.split("_", 1)[0]


def run(paths: list[Path], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # merge samples across files (same gene universe)
    all_samples = []
    gene_cols = {g: [] for g in REQUIRED}
    sample_file = []
    for path in paths:
        samples, genes = _load_matrix(path)
        for i, s in enumerate(samples):
            all_samples.append(s)
            sample_file.append(path.name)
            for g in REQUIRED:
                gene_cols[g].append(genes[g][i])
    for g in REQUIRED:
        gene_cols[g] = np.asarray(gene_cols[g], dtype=float)

    rows = []
    for i, s in enumerate(all_samples):
        xist = float(gene_cols["XIST"][i])
        ysum = float(sum(gene_cols[g][i] for g in YG))
        # Heuristic on log2 RPM: Y-sum high & XIST low → male; inverse → female
        if ysum >= 20 and xist <= 4:
            call = "M"
        elif xist >= 6 and ysum <= 15:
            call = "F"
        else:
            call = "ambiguous"
        rows.append(
            {
                "sample": s,
                "donor": donor_of(s),
                "file": sample_file[i],
                "XIST_log2rpm": xist,
                "Ysum_log2rpm": ysum,
                "call": call,
            }
        )
    sdf = pd.DataFrame(rows)
    sdf.to_csv(out_dir / "gill_sample_sex.tsv", sep="\t", index=False)

    donor_rows = []
    for donor, g in sdf.groupby("donor"):
        calls = g["call"].value_counts().to_dict()
        med_x = statistics.median(g["XIST_log2rpm"].tolist())
        med_y = statistics.median(g["Ysum_log2rpm"].tolist())
        # majority call among non-ambiguous; else ambiguous
        non_amb = {k: v for k, v in calls.items() if k != "ambiguous"}
        if not non_amb:
            dcall = "ambiguous"
        else:
            dcall = max(non_amb, key=non_amb.get)
            if len(non_amb) > 1 and len(set(non_amb.values())) == 1:
                dcall = "ambiguous"
        donor_rows.append(
            {
                "donor": donor,
                "n_samples": int(len(g)),
                "call": dcall,
                "calls": str(calls),
                "median_XIST_log2rpm": round(med_x, 4),
                "median_Ysum_log2rpm": round(med_y, 4),
            }
        )
    ddf = pd.DataFrame(donor_rows).sort_values("donor")
    ddf.to_csv(out_dir / "gill_donor_sex.tsv", sep="\t", index=False)
    summary = {
        "files": [p.name for p in paths],
        "n_samples": int(len(sdf)),
        "donors": ddf.to_dict(orient="records"),
        "thresholds_note": "Heuristic on Log2_RPM (not CPM); treat as provisional until matched to paper Methods.",
        "metric": "log2_rpm_geo_supplement",
    }
    (out_dir / "gill_sexcheck_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    argv = argv or sys.argv[1:]
    out = Path(argv[0])
    paths = [Path(p) for p in argv[1:]]
    print(json.dumps(run(paths, out), indent=2))


if __name__ == "__main__":
    main()
