#!/usr/bin/env python3
"""Fetch and SHA-256 verify public GSE325735 human bulk RNA-seq raw counts.

Layer 2 reproduction helper: downloads the unmodified public NCBI GEO
supplementary matrix GSE325735_human_raw_counts.txt.gz into data/geo/
(gitignored) and checks its exact SHA-256 digest before running core
baselines via:
  PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --core-only
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "data/geo/GSE325735_human_raw_counts.txt.gz"
GSE325735_COUNTS_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE325nnn/GSE325735/suppl/"
    "GSE325735_human_raw_counts.txt.gz"
)
EXPECTED_SHA256 = "8f1d726665a18a0f92285d790014077953be1e0733c93efc92939a1c4090046d"
EXPECTED_BYTES = 26007361


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: Path) -> bool:
    if not path.is_file():
        return False
    digest = sha256_file(path)
    nbytes = path.stat().st_size
    if digest != EXPECTED_SHA256 or nbytes != EXPECTED_BYTES:
        raise RuntimeError(
            f"SHA-256/size mismatch for {path}: got sha256={digest} bytes={nbytes}, "
            f"expected sha256={EXPECTED_SHA256} bytes={EXPECTED_BYTES}"
        )
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    p.add_argument("--url", default=GSE325735_COUNTS_URL)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)

    dest: Path = args.dest
    if args.check_only:
        if not dest.is_file():
            print(f"MISSING: {dest}")
            return 2
        verify_file(dest)
        print(f"OK: {dest} sha256={EXPECTED_SHA256} bytes={EXPECTED_BYTES}")
        return 0

    if dest.is_file() and not args.force:
        verify_file(dest)
        print(f"OK (already present): {dest} sha256={EXPECTED_SHA256}")
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {args.url} -> {dest}")
    with urllib.request.urlopen(args.url, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)
    verify_file(dest)
    print(f"OK (downloaded & verified): {dest} sha256={EXPECTED_SHA256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
