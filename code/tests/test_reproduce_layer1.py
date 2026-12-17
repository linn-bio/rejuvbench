"""Fail-closed unit tests for Layer 1 (--verify-manifests-only) verifier."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts/reproduce_t1a_tables.py"


def _run_layer1(manifests_dir: Path, runs_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--verify-manifests-only",
            "--manifests-dir",
            str(manifests_dir),
            "--runs-dir",
            str(runs_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _copy_fixture(tmp_path: Path) -> tuple[Path, Path]:
    m_dst = tmp_path / "manifests"
    r_dst = tmp_path / "runs"
    shutil.copytree(REPO_ROOT / "data/manifests/t1a_d14", m_dst / "t1a_d14")
    for sub in (
        "2026-11-13-s3a-drf",
        "2026-11-13-s3b-power",
        "2026-11-13-s3c-104m-rescore",
        "2026-11-09-i1-label-controls-c2b-fix",
    ):
        shutil.copytree(REPO_ROOT / "runs" / sub, r_dst / sub)
    return m_dst, r_dst


def test_layer1_passes_on_committed_manifests():
    proc = _run_layer1(REPO_ROOT / "data/manifests", REPO_ROOT / "runs")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_layer1_fails_closed_when_strict_dir_missing(tmp_path: Path):
    m_dst, r_dst = _copy_fixture(tmp_path)
    shutil.rmtree(m_dst / "t1a_d14/strict_inner_isolation")
    proc = _run_layer1(m_dst, r_dst)
    assert proc.returncode != 0


def test_layer1_fails_closed_on_tampered_strict_drf(tmp_path: Path):
    m_dst, r_dst = _copy_fixture(tmp_path)
    sum_path = m_dst / "t1a_d14/strict_inner_isolation/t1a_d14_strict_summary.tsv"
    df = pd.read_csv(sum_path, sep="\t")
    df.loc[df["method"] == "random_gene2vec", "median_drf_deg_vs_mean"] = -0.398545
    df.to_csv(sum_path, sep="\t", index=False)
    proc = _run_layer1(m_dst, r_dst)
    assert proc.returncode != 0


def test_layer1_fails_closed_when_s0_s1_missing_or_tampered(tmp_path: Path):
    m_dst, r_dst = _copy_fixture(tmp_path)
    s01_path = m_dst / "t1a_d14/strict_inner_isolation/S0_S1_d14_strict_summary.tsv"
    df = pd.read_csv(s01_path, sep="\t")
    df.loc[df["model"] == "ridge_delta", "S1_median_deg_wmse"] = 0.999
    df.to_csv(s01_path, sep="\t", index=False)
    proc = _run_layer1(m_dst, r_dst)
    assert proc.returncode != 0
    s01_path.unlink()
    proc2 = _run_layer1(m_dst, r_dst)
    assert proc2.returncode != 0


def test_layer1_fails_closed_when_runs_supporting_table_missing(tmp_path: Path):
    m_dst, r_dst = _copy_fixture(tmp_path)
    (r_dst / "2026-11-13-s3a-drf/summary.tsv").unlink()
    proc = _run_layer1(m_dst, r_dst)
    assert proc.returncode != 0


def test_layer1_fails_closed_on_fake_s0_s1_rank_match(tmp_path: Path):
    m_dst, r_dst = _copy_fixture(tmp_path)
    s01_tsv = m_dst / "t1a_d14/strict_inner_isolation/S0_S1_d14_strict_summary.tsv"
    df = pd.read_csv(s01_tsv, sep="\t")
    df.loc[df["model"] == "ridge_delta", ["S0_rank", "S1_rank"]] = 99
    df.to_csv(s01_tsv, sep="\t", index=False)
    proc_tsv = _run_layer1(m_dst, r_dst)
    assert proc_tsv.returncode != 0

    m_dst2, r_dst2 = _copy_fixture(tmp_path / "json_case")
    s01_json = m_dst2 / "t1a_d14/strict_inner_isolation/S0_S1_d14_strict_summary.json"
    obj = json.loads(s01_json.read_text(encoding="utf-8"))
    for entry in obj["models"]:
        if entry["model"] == "ridge_delta":
            entry["S0_rank"] = 99
            entry["S1_rank"] = 99
    s01_json.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    proc_json = _run_layer1(m_dst2, r_dst2)
    assert proc_json.returncode != 0


def test_layer1_fails_closed_on_missing_seed_row(tmp_path: Path):
    m_dst, r_dst = _copy_fixture(tmp_path)
    spc_path = m_dst / "t1a_d14/strict_inner_isolation/t1a_d14_strict_per_condition.tsv"
    df = pd.read_csv(spc_path, sep="\t")
    drop_mask = (
        (df["method"] == "random_gene2vec_s0")
        & (df["test_donor"] == "D2")
        & (df["genotype"] == "HDAC1")
    )
    assert int(drop_mask.sum()) >= 1
    first_idx = df.index[drop_mask][0]
    df = df.drop(index=first_idx)
    df.to_csv(spc_path, sep="\t", index=False)
    proc = _run_layer1(m_dst, r_dst)
    assert proc.returncode != 0


def test_layer1_fails_closed_on_nan_summary_metric(tmp_path: Path):
    m_dst, r_dst = _copy_fixture(tmp_path)
    ssum_path = m_dst / "t1a_d14/strict_inner_isolation/t1a_d14_strict_summary.tsv"
    df = pd.read_csv(ssum_path, sep="\t")
    df.loc[df["method"] == "ridge_delta", "median_deg_wmse"] = float("nan")
    df.to_csv(ssum_path, sep="\t", index=False)
    proc = _run_layer1(m_dst, r_dst)
    assert proc.returncode != 0


def test_layer1_fails_closed_on_unexpected_nonnull_control_pearson_and_mean_drf(tmp_path: Path):
    m_dst1, r_dst1 = _copy_fixture(tmp_path / "ctrl_pearson")
    ssum1 = m_dst1 / "t1a_d14/strict_inner_isolation/t1a_d14_strict_summary.tsv"
    df1 = pd.read_csv(ssum1, sep="\t")
    df1.loc[df1["method"] == "control", "median_pearson_delta"] = 0.1
    df1.to_csv(ssum1, sep="\t", index=False)
    proc1 = _run_layer1(m_dst1, r_dst1)
    assert proc1.returncode != 0

    m_dst2, r_dst2 = _copy_fixture(tmp_path / "mean_drf")
    ssum2 = m_dst2 / "t1a_d14/strict_inner_isolation/t1a_d14_strict_summary.tsv"
    df2 = pd.read_csv(ssum2, sep="\t")
    df2.loc[df2["method"] == "mean", "median_drf_deg_vs_mean"] = 0.5
    df2.to_csv(ssum2, sep="\t", index=False)
    proc2 = _run_layer1(m_dst2, r_dst2)
    assert proc2.returncode != 0

    m_dst3, r_dst3 = _copy_fixture(tmp_path / "legacy_ctrl")
    lsum = m_dst3 / "t1a_d14/t1a_d14_summary.tsv"
    df3 = pd.read_csv(lsum, sep="\t")
    df3.loc[df3["method"] == "control", "median_pearson_delta"] = 0.1
    df3.to_csv(lsum, sep="\t", index=False)
    proc3 = _run_layer1(m_dst3, r_dst3)
    assert proc3.returncode != 0
