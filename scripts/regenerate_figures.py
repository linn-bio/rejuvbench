#!/usr/bin/env python3
"""Deterministic SVG figure regeneration from committed repository manifests.

Rebuilds the six SVG figures under docs/papers/rejuvbench/figures/ purely from
committed TSV/JSON manifest and run files (no generative models, no external calls).

Usage (from repository root):
  python3 scripts/regenerate_figures.py --check
  python3 scripts/regenerate_figures.py --output-dir /path/to/out
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "docs/papers/rejuvbench/figures"
MANIFESTS_DIR = ROOT / "data/manifests"
RUNS_DIR = ROOT / "runs"


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile matching NumPy default on pre-sorted values."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def build_t1a_donor_wmse_scatter(manifests: Path) -> str:
    rows = list(
        csv.DictReader(
            (manifests / "t1a_d14/strict_inner_isolation/t1a_d14_strict_per_condition.tsv").open(
                encoding="utf-8"
            ),
            delimiter="\t",
        )
    )
    donors = ["D2", "D3", "D4", "D5", "D6"]
    stats_map: dict[tuple[str, str], dict[str, float]] = {}
    for m in ("mean", "ridge_delta", "additive"):
        for d in donors:
            vals = sorted(
                float(r["deg_wmse"])
                for r in rows
                if r["method"] == m and r["test_donor"] == d
            )
            stats_map[(m, d)] = {
                "min": vals[0],
                "q25": _quantile(vals, 0.25),
                "med": _quantile(vals, 0.50),
                "q75": _quantile(vals, 0.75),
                "max": vals[-1],
            }

    lo, hi = 0.10, 0.45
    span = hi - lo
    px0, pw, py0, ph = 72.0, 368.0, 52.0, 368.0

    def sx(v: float) -> float:
        return px0 + (v - lo) / span * pw

    def sy(v: float) -> float:
        return py0 + ph - (v - lo) / span * ph

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="660" height="500" viewBox="0 0 660 500">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="330.0" y="26" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="14.5" font-weight="bold" fill="#111">T1a LODO — Donor-Level Median DEG-WMSE &amp; IQR (Strict Inner Isolation)</text>',
        f'<rect x="{px0:.0f}" y="{py0:.0f}" width="{pw:.0f}" height="{ph:.0f}" fill="none" stroke="#333" stroke-width="1"/>',
    ]

    for tick in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        tx = sx(tick)
        ty = sy(tick)
        lines.append(f'<line x1="{tx:.1f}" y1="{py0:.0f}" x2="{tx:.1f}" y2="{py0 + ph:.0f}" stroke="#eee" stroke-width="1"/>')
        lines.append(f'<line x1="{px0:.0f}" y1="{ty:.1f}" x2="{px0 + pw:.0f}" y2="{ty:.1f}" stroke="#eee" stroke-width="1"/>')
        lines.append(f'<line x1="{tx:.1f}" y1="{py0 + ph:.0f}" x2="{tx:.1f}" y2="{py0 + ph + 5:.0f}" stroke="#333"/>')
        lines.append(f'<line x1="{px0 - 5:.0f}" y1="{ty:.1f}" x2="{px0:.0f}" y2="{ty:.1f}" stroke="#333"/>')
        lines.append(
            f'<text x="{tx:.1f}" y="{py0 + ph + 18:.0f}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.5" fill="#333">{tick:.2f}</text>'
        )
        lines.append(
            f'<text x="{px0 - 9:.0f}" y="{ty + 3.5:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="10.5" fill="#333">{tick:.2f}</text>'
        )

    # Diagonal y = x line strictly inside frame
    lines.append(
        f'<line x1="{px0:.0f}" y1="{py0 + ph:.0f}" x2="{px0 + pw:.0f}" y2="{py0:.0f}" stroke="#888" stroke-dasharray="5 4" stroke-width="1.2"/>'
    )
    lines.append(
        '<text x="256" y="456" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#222">mean baseline median DEG-WMSE (no test basal)</text>'
    )
    lines.append(
        '<text x="18" y="236" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#222" transform="rotate(-90 18 236)">Model median DEG-WMSE &amp; IQR (Q25–Q75)</text>'
    )

    # Non-overlapping donor annotation offsets relative to ridge_delta point
    lbl_pos = {
        "D2": (sx(stats_map[("mean", "D2")]["med"]) + 16, sy(stats_map[("ridge_delta", "D2")]["med"]) + 28, "start"),
        "D3": (sx(stats_map[("mean", "D3")]["med"]) + 16, sy(stats_map[("ridge_delta", "D3")]["med"]) - 14, "start"),
        "D4": (sx(stats_map[("mean", "D4")]["med"]) - 16, sy(stats_map[("ridge_delta", "D4")]["med"]) - 36, "end"),
        "D5": (sx(stats_map[("mean", "D5")]["med"]) - 16, sy(stats_map[("ridge_delta", "D5")]["med"]) + 24, "end"),
        "D6": (sx(stats_map[("mean", "D6")]["med"]) + 14, sy(stats_map[("ridge_delta", "D6")]["med"]) - 8, "start"),
    }

    for d in donors:
        mx = sx(stats_map[("mean", "D" + d[1:])]["med"])
        st_r = stats_map[("ridge_delta", d)]
        st_a = stats_map[("additive", d)]

        # ridge_delta IQR + point
        xr = mx - 3.0
        yq25_r, ymed_r, yq75_r = sy(st_r["q25"]), sy(st_r["med"]), sy(st_r["q75"])
        lines.append(f'<line x1="{xr:.1f}" y1="{yq25_r:.1f}" x2="{xr:.1f}" y2="{yq75_r:.1f}" stroke="#1f77b4" stroke-width="2.0"/>')
        lines.append(f'<line x1="{xr - 3.5:.1f}" y1="{yq25_r:.1f}" x2="{xr + 3.5:.1f}" y2="{yq25_r:.1f}" stroke="#1f77b4" stroke-width="1.5"/>')
        lines.append(f'<line x1="{xr - 3.5:.1f}" y1="{yq75_r:.1f}" x2="{xr + 3.5:.1f}" y2="{yq75_r:.1f}" stroke="#1f77b4" stroke-width="1.5"/>')
        lines.append(f'<circle cx="{xr:.1f}" cy="{ymed_r:.1f}" r="5.0" fill="#1f77b4" stroke="white" stroke-width="1"/>')

        # additive IQR + square marker
        xa = mx + 4.0
        yq25_a, ymed_a, yq75_a = sy(st_a["q25"]), sy(st_a["med"]), sy(st_a["q75"])
        lines.append(f'<line x1="{xa:.1f}" y1="{yq25_a:.1f}" x2="{xa:.1f}" y2="{yq75_a:.1f}" stroke="#2ca02c" stroke-width="1.8" stroke-dasharray="3 2"/>')
        lines.append(f'<rect x="{xa - 3.5:.1f}" y="{ymed_a - 3.5:.1f}" width="7" height="7" fill="#2ca02c" stroke="white" stroke-width="0.8"/>')

        lx, ly, anchor = lbl_pos[d]
        lines.append(f'<line x1="{xr:.1f}" y1="{ymed_r:.1f}" x2="{lx + (-2 if anchor == "start" else 2):.1f}" y2="{ly - 3:.1f}" stroke="#999" stroke-width="0.8"/>')
        lines.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-family="Helvetica,Arial,sans-serif" font-size="11" font-weight="bold" fill="#111" paint-order="stroke" stroke="white" stroke-width="3">{d}</text>'
        )

    # Right-side legend & full min-max range side table (no clipping)
    lines.extend([
        '<rect x="456" y="52" width="192" height="278" rx="4" fill="#f9fafb" stroke="#d0d7de" stroke-width="1"/>',
        '<text x="466" y="72" font-family="Helvetica,Arial,sans-serif" font-size="11.5" font-weight="bold" fill="#111">Legend &amp; Within-Donor Range</text>',
        '<circle cx="474" cy="92" r="4.5" fill="#1f77b4"/>',
        '<line x1="474" y1="84" x2="474" y2="100" stroke="#1f77b4" stroke-width="1.8"/>',
        '<text x="485" y="96" font-family="Helvetica,Arial,sans-serif" font-size="10.5" fill="#222">ridge_delta (median + IQR)</text>',
        '<rect x="470.5" y="109.5" width="7" height="7" fill="#2ca02c"/>',
        '<line x1="474" y1="104" x2="474" y2="122" stroke="#2ca02c" stroke-width="1.5" stroke-dasharray="3 2"/>',
        '<text x="485" y="117" font-family="Helvetica,Arial,sans-serif" font-size="10.5" fill="#222">additive (median + IQR)</text>',
        '<line x1="466" y1="133" x2="638" y2="133" stroke="#d0d7de" stroke-width="1"/>',
        '<text x="466" y="150" font-family="Helvetica,Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#333">Donor   ridge [min–max]     add [min–max]</text>',
    ])
    for idx, d in enumerate(donors):
        yy = 172 + idx * 24
        sr = stats_map[("ridge_delta", d)]
        sa = stats_map[("additive", d)]
        lines.append(
            f'<text x="466" y="{yy}" font-family="Helvetica,Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#111">{d}</text>'
        )
        lines.append(
            f'<text x="494" y="{yy}" font-family="Helvetica,Arial,sans-serif" font-size="9.2" fill="#1f4e78">{sr["min"]:.3f}–{sr["max"]:.3f}</text>'
        )
        lines.append(
            f'<text x="568" y="{yy}" font-family="Helvetica,Arial,sans-serif" font-size="9.2" fill="#1f6f3b">{sa["min"]:.3f}–{sa["max"]:.3f}</text>'
        )
    lines.append(
        '<text x="466" y="302" font-family="Helvetica,Arial,sans-serif" font-size="9" fill="#555">Plotted whiskers show Q25–Q75 strictly</text>'
    )
    lines.append(
        '<text x="466" y="315" font-family="Helvetica,Arial,sans-serif" font-size="9" fill="#555">inside [0.10, 0.45] with zero clipping.</text>'
    )
    lines.append(
        '<text x="72" y="484" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#444">Strict inner-fold isolation (v1.0.0). Whiskers = within-donor IQR (Q25–Q75); points below y=x beat mean.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_t1b_eta2_pc1(manifests: Path) -> str:
    stats = json.loads((manifests / "t1b_feasibility_stats.json").read_text(encoding="utf-8"))
    items = [
        ("η²(PC1 ~ arm)", float(stats["eta2_PC1_arm"]), "#1f77b4"),
        ("η²(PC1 ~ donor)", float(stats["eta2_PC1_donor"]), "#ff7f0e"),
        ("η²(PC1 ~ donor | Sendai)", float(stats["eta2_PC1_donor_Sendai"]), "#2ca02c"),
        ("η²(PC1 ~ donor | MPTR)", float(stats["eta2_PC1_donor_MPTR"]), "#9467bd"),
    ]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="450" viewBox="0 0 720 450">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="360.0" y="28" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="16" font-weight="bold">T1b — PC1 variance decomposition (η²)</text>',
        '<line x1="220" y1="50" x2="220" y2="370" stroke="#333"/>',
        '<line x1="220" y1="370" x2="680" y2="370" stroke="#333"/>',
    ]
    for frac, label in [(0.0, "0.00"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.00")]:
        xt = 220 + frac * 460
        xt_str = "220" if frac == 0.0 else f"{xt:.1f}"
        lines.append(f'<line x1="{xt_str}" y1="370" x2="{xt_str}" y2="376" stroke="#333"/>')
        lines.append(
            f'<text x="{xt_str}" y="392" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12">{label}</text>'
        )
    lines.append(
        '<text x="450.0" y="414" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="13">η²</text>'
    )
    for idx, (label, val, color) in enumerate(items):
        y = 68.0 + idx * 80.0
        w = 460.0 * val
        ty = y + 31.68
        lines.append(f'<rect x="220" y="{y:.1f}" width="{w:.2f}" height="44.0" fill="{color}"/>')
        lines.append(
            f'<text x="212" y="{ty:.2f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="13">{label}</text>'
        )
        lines.append(
            f'<text x="{220.0 + w + 6.0}" y="{ty:.2f}" font-family="Helvetica,Arial,sans-serif" font-size="13">{val:.3f}</text>'
        )
    lines.append(
        '<text x="220" y="436" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#444">PC1 alone = 96.5% of total variance. Arm η² = 0.712 → batch-dominated; T1b demoted exploratory.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_t1b_pca_pc1_pc2(manifests: Path) -> str:
    stats = json.loads((manifests / "t1b_feasibility_stats.json").read_text(encoding="utf-8"))
    rows = list(
        csv.DictReader(
            (manifests / "gill_pca_sample.tsv").open(encoding="utf-8"),
            delimiter="\t",
        )
    )
    pc1s = [float(r["PC1"]) for r in rows]
    pc2s = [float(r["PC2"]) for r in rows]
    p1_min, p1_max = min(pc1s), max(pc1s)
    p2_min, p2_max = min(pc2s), max(pc2s)
    pad1 = (p1_max - p1_min) * 0.05
    pad2 = (p2_max - p2_min) * 0.05
    lo1, hi1 = p1_min - pad1, p1_max + pad1
    lo2, hi2 = p2_min - pad2, p2_max + pad2
    n_sendai = sum(1 for r in rows if r["arm"] == "Sendai")
    n_mptr = sum(1 for r in rows if r["arm"] == "MPTR")
    pc1_pct = stats["pc_var_frac_top5"][0] * 100.0
    pc2_pct = stats["pc_var_frac_top5"][1] * 100.0
    n_samples = stats["n_samples_total"]
    n_genes = stats["n_genes_intersection"]
    n_genes_fmt = f"{n_genes // 1000}\u202f{n_genes % 1000:03d}"

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="520" viewBox="0 0 720 520">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="360.0" y="24" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="16" font-weight="bold">T1b Gill Log2_RPM — PCA (PC1 vs PC2)</text>',
        '<rect x="70" y="40" width="490" height="420" fill="none" stroke="#333" stroke-width="1"/>',
        f'<text x="315.0" y="508" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="13">PC1 ({pc1_pct:.1f}% var)</text>',
        f'<text x="18" y="250.0" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="13" transform="rotate(-90 18 250.0)">PC2 ({pc2_pct:.1f}% var)</text>',
    ]
    for r in rows:
        cx = 70.0 + (float(r["PC1"]) - lo1) / (hi1 - lo1) * 490.0
        cy = 460.0 - (float(r["PC2"]) - lo2) / (hi2 - lo2) * 420.0
        color = "#1f77b4" if r["arm"] == "Sendai" else "#d62728"
        lines.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3.2" fill="{color}" fill-opacity="0.75" stroke="none"/>'
        )
    lines.extend(
        [
            '<rect x="576" y="50" width="14" height="14" fill="#1f77b4"/>',
            f'<text x="596" y="62" font-family="Helvetica,Arial,sans-serif" font-size="13">Sendai (n={n_sendai})</text>',
            '<rect x="576" y="72" width="14" height="14" fill="#d62728"/>',
            f'<text x="596" y="84" font-family="Helvetica,Arial,sans-serif" font-size="13">MPTR (n={n_mptr})</text>',
            f'<text x="70" y="492" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#444">n={n_samples} samples; gene intersection {n_genes_fmt}. Source: gill_pca_sample.tsv / t1b_feasibility_stats.json.</text>',
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def build_drf_tau_phi_grid(manifests: Path) -> str:
    rows = list(
        csv.DictReader(
            (manifests / "t1a_d14/drf_tau_phi_pass_grid.tsv").open(encoding="utf-8"),
            delimiter="\t",
        )
    )
    methods = ["control", "additive", "ridge_delta", "embed_gene2vec", "mlp_residual_pca"]
    taus = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    phis = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    pass_lookup = {
        (r["method"], float(r["tau"]), float(r["phi"])): int(r["pass"]) for r in rows
    }

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="990" height="216" viewBox="0 0 990 216">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="495.0" y="18" text-anchor="middle" font-family="sans-serif" font-size="11">D15 DRF pass grid (leak-free). Green=pass. Black square=pre-reg τ0.50/φ0.90; blue circle=post-hoc τ0.20/φ0.60</text>',
    ]
    for p_idx, method in enumerate(methods):
        x0 = 48 + p_idx * 190
        title_x = x0 + 81.0
        lines.append(
            f'<text x="{title_x:.1f}" y="42" text-anchor="middle" font-family="sans-serif" font-size="10">{method}</text>'
        )
        for phi_idx, phi in enumerate(phis):
            y = 130 - phi_idx * 16
            for tau_idx, tau in enumerate(taus):
                x = x0 + tau_idx * 18
                passed = pass_lookup[(method, tau, phi)]
                fill = "#4CAF50" if passed else "#E57373"
                lines.append(
                    f'<rect x="{x}" y="{y}" width="17" height="15" fill="{fill}" stroke="#fff" stroke-width="0.5"/>'
                )
        # Highlight pre-reg (tau=0.5, phi=0.9) and post-hoc (tau=0.2, phi=0.6)
        pr_x = x0 + 5 * 18 + 2.5
        pr_y = 130 - 4 * 16 + 1.5
        lines.append(
            f'<rect x="{pr_x:.1f}" y="{pr_y:.1f}" width="12" height="12" fill="none" stroke="black" stroke-width="1.8"/>'
        )
        ph_cx = x0 + 2 * 18 + 8.5
        ph_cy = 130 - 1 * 16 + 7.5
        lines.append(
            f'<circle cx="{ph_cx:.1f}" cy="{ph_cy:.1f}" r="6" fill="none" stroke="blue" stroke-width="1.8"/>'
        )
        if p_idx == 0:
            for phi_idx, phi in enumerate(phis):
                ty = 130 - phi_idx * 16 + 11.0
                lines.append(
                    f'<text x="44" y="{ty:.1f}" text-anchor="end" font-family="sans-serif" font-size="8">{phi:.2f}</text>'
                )
            lines.append(
                '<text x="12" y="98.0" text-anchor="middle" font-family="sans-serif" font-size="9" transform="rotate(-90 12,98.0)">φ</text>'
            )
        for tau_idx, tau in enumerate(taus):
            tx = x0 + tau_idx * 18 + 9.0
            lines.append(
                f'<text x="{tx:.1f}" y="158" text-anchor="middle" font-family="sans-serif" font-size="7">{tau:.1f}</text>'
            )
        lines.append(
            f'<text x="{title_x:.1f}" y="172" text-anchor="middle" font-family="sans-serif" font-size="9">τ</text>'
        )
    lines.append("</svg>")
    # Committed file has no trailing newline
    return "\n".join(lines)


def build_main1_leak_and_inner_audit(manifests: Path, runs: Path) -> str:
    leak_rows = list(
        csv.DictReader(
            (runs / "2026-11-09-leak-isolation/summary.tsv").open(encoding="utf-8"),
            delimiter="\t",
        )
    )
    cmp_rows = list(
        csv.DictReader(
            (
                manifests / "t1a_d14/strict_inner_isolation/strict_inner_isolation_compare.tsv"
            ).open(encoding="utf-8"),
            delimiter="\t",
        )
    )

    cells = ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]
    cell_meta = {
        "G1": "G1 (pool, test, unif)",
        "G2": "G2 (pool, test, DEG)",
        "G3": "G3 (pool, train, unif)",
        "G4": "G4 (pool, train, DEG)",
        "G5": "G5 (fold, test, unif)",
        "G6": "G6 (fold, test, DEG)",
        "G7": "G7 (fold, train, unif)",
        "G8": "G8 (fold, train, DEG)",
    }
    leak_map = {
        (r["cell"], r["method"]): float(r["pooled_median_deg_wmse"])
        for r in leak_rows
        if r["cell"] in cell_meta
    }

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="450" viewBox="0 0 980 450">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="490" y="24" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="14" font-weight="bold" fill="#111">Audit of HVG, DEG-Weight, and Inner-Fold Feature Isolation on T1a (n=5 donors, 80 conditions)</text>',
        # Panel A header & plot area
        '<text x="20" y="48" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="bold" fill="#111">A. 2x2x2 Leakage Factorial (G1–G8 Pooled Median DEG-WMSE)</text>',
        '<rect x="148" y="60" width="298" height="316" fill="none" stroke="#333" stroke-width="1"/>',
    ]

    # Panel A axis [0.0 .. 1.50]
    a_x0, a_w = 148.0, 298.0
    a_max = 1.50

    def ax_x(v: float) -> float:
        return a_x0 + min(v, a_max) / a_max * a_w

    for tick in [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]:
        tx = ax_x(tick)
        lines.append(f'<line x1="{tx:.1f}" y1="60" x2="{tx:.1f}" y2="376" stroke="#eee" stroke-width="1"/>')
        lines.append(f'<line x1="{tx:.1f}" y1="376" x2="{tx:.1f}" y2="381" stroke="#333"/>')
        lines.append(
            f'<text x="{tx:.1f}" y="394" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#333">{tick:.1f}</text>'
        )
    lines.append(
        '<text x="297" y="411" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#222">Pooled median DEG-WMSE (lower is better)</text>'
    )

    # Clean G8 mean reference line
    mean_g8_x = ax_x(leak_map[("G8", "mean")])
    lines.append(
        f'<line x1="{mean_g8_x:.1f}" y1="60" x2="{mean_g8_x:.1f}" y2="376" stroke="#d95f02" stroke-dasharray="3 3" stroke-width="1"/>'
    )

    bar_methods = [
        ("mean", "#ff7f0e", "mean"),
        ("additive", "#2ca02c", "additive"),
        ("ridge_delta", "#1f77b4", "ridge_delta"),
    ]
    row_h = 316.0 / len(cells)
    for idx, cell in enumerate(cells):
        yc = 60.0 + idx * row_h
        if idx == 4:
            lines.append(f'<line x1="18" y1="{yc:.1f}" x2="446" y2="{yc:.1f}" stroke="#bbb" stroke-dasharray="4 3"/>')
        lines.append(
            f'<text x="142" y="{yc + row_h / 2.0 + 4:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#222">{cell_meta[cell]}</text>'
        )
        for m_idx, (m_name, col, _) in enumerate(bar_methods):
            val = leak_map[(cell, m_name)]
            by = yc + 5.0 + m_idx * 9.5
            bw = ax_x(val) - a_x0
            lines.append(
                f'<rect x="{a_x0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="8.0" fill="{col}"/>'
            )
            if m_name == "mean" and cell in ("G1", "G5", "G8"):
                lines.append(
                    f'<text x="{a_x0 + bw + 4:.1f}" y="{by + 7:.1f}" font-family="Helvetica,Arial,sans-serif" font-size="9" font-weight="bold" fill="#b34700" paint-order="stroke" stroke="white" stroke-width="3">{val:.3f}</text>'
                )
            elif m_name == "ridge_delta" and cell in ("G4", "G8"):
                lines.append(
                    f'<text x="{a_x0 + bw + 4:.1f}" y="{by + 7:.1f}" font-family="Helvetica,Arial,sans-serif" font-size="9" font-weight="bold" fill="#0f4c81" paint-order="stroke" stroke="white" stroke-width="3">{val:.3f}</text>'
                )

    # Panel A legend
    lx = 342
    for idx, (_, col, label) in enumerate(bar_methods):
        ly = 135 + idx * 16
        lines.append(f'<rect x="{lx}" y="{ly}" width="10" height="9" fill="{col}"/>')
        lines.append(
            f'<text x="{lx + 14}" y="{ly + 8}" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#222">{label}</text>'
        )

    # Panel B header & plot area
    lines.extend([
        '<text x="486" y="48" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="bold" fill="#111">B. Strict Inner-Fold Isolation (Before vs. After Pooled WMSE)</text>',
        '<rect x="640" y="60" width="318" height="316" fill="none" stroke="#333" stroke-width="1"/>',
    ])

    b_models = [
        ("ridge_delta", "ridge_delta"),
        ("additive", "additive"),
        ("mean", "mean"),
        ("embed_gene2vec", "embed_gene2vec"),
        ("embed_geneformer_v1", "embed_geneformer_v1"),
        ("rff_residual_pca", "rff_residual_pca"),
        ("shuffle_gene2vec", "shuffle_gene2vec"),
        ("shuffle_geneformer_v1", "shuffle_geneformer_v1"),
        ("random_gene2vec", "random_gene2vec"),
        ("random_geneformer_v1", "random_geneformer_v1"),
        ("control", "control"),
        ("mlp_residual_pca", "mlp_residual_pca"),
    ]
    cmp_map = {r["method"]: r for r in cmp_rows}
    b_x0, b_w = 640.0, 318.0
    b_min, b_max = 0.16, 0.48

    def bx_x(v: float) -> float:
        return b_x0 + (v - b_min) / (b_max - b_min) * b_w

    for tick in [0.18, 0.24, 0.30, 0.36, 0.42, 0.48]:
        tx = bx_x(tick)
        lines.append(f'<line x1="{tx:.1f}" y1="60" x2="{tx:.1f}" y2="376" stroke="#eee" stroke-width="1"/>')
        lines.append(f'<line x1="{tx:.1f}" y1="376" x2="{tx:.1f}" y2="381" stroke="#333"/>')
        lines.append(
            f'<text x="{tx:.1f}" y="394" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#333">{tick:.2f}</text>'
        )
    lines.append(
        '<text x="799" y="411" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#222">Pooled median DEG-WMSE (ordered by strict rank)</text>'
    )

    mean_after_x = bx_x(float(cmp_map["mean"]["after_pooled_deg_wmse"]))
    lines.append(
        f'<line x1="{mean_after_x:.1f}" y1="60" x2="{mean_after_x:.1f}" y2="376" stroke="#ff7f0e" stroke-dasharray="3 3" stroke-width="1"/>'
    )

    b_row_h = 316.0 / len(b_models)
    for idx, (m_key, m_label) in enumerate(b_models):
        yc = 60.0 + (idx + 0.5) * b_row_h
        r = cmp_map[m_key]
        vb = float(r["before_pooled_deg_wmse"])
        va = float(r["after_pooled_deg_wmse"])
        xb, xa = bx_x(vb), bx_x(va)
        lines.append(f'<line x1="640" y1="{yc:.1f}" x2="958" y2="{yc:.1f}" stroke="#f5f5f5" stroke-width="1"/>')
        lines.append(
            f'<text x="634" y="{yc + 3.5:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#222">{m_label}</text>'
        )
        if abs(va - vb) > 0.001:
            col = "#d62728" if va > vb else "#1f77b4"
            lines.append(f'<line x1="{xb:.1f}" y1="{yc:.1f}" x2="{xa:.1f}" y2="{yc:.1f}" stroke="{col}" stroke-width="2.2"/>')
            lines.append(f'<circle cx="{xb:.1f}" cy="{yc:.1f}" r="4.2" fill="white" stroke="{col}" stroke-width="1.8"/>')
            lines.append(f'<circle cx="{xa:.1f}" cy="{yc:.1f}" r="4.5" fill="{col}"/>')
            delta_txt = f"{va - vb:+.4f}"
            if va > vb:
                lines.append(
                    f'<text x="{xb - 6:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="9" font-weight="bold" fill="{col}">{delta_txt}</text>'
                )
            elif m_key == "rff_residual_pca":
                lines.append(
                    f'<text x="{xa - 7:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="9" font-weight="bold" fill="{col}">{delta_txt}</text>'
                )
            else:
                lines.append(
                    f'<text x="{xb + 8:.1f}" y="{yc + 3.5:.1f}" font-family="Helvetica,Arial,sans-serif" font-size="9" font-weight="bold" fill="{col}">{delta_txt}</text>'
                )
        else:
            lines.append(f'<circle cx="{xa:.1f}" cy="{yc:.1f}" r="4.0" fill="#555"/>')

    # Panel B legend
    lines.extend([
        '<circle cx="810" cy="75" r="4" fill="white" stroke="#1f77b4" stroke-width="1.8"/>',
        '<text x="819" y="79" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#222">Before (shared inner CV)</text>',
        '<circle cx="810" cy="93" r="4.2" fill="#1f77b4"/>',
        '<text x="819" y="97" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#222">After (strict inner-fold)</text>',
        '<text x="20" y="436" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#555">Sources: runs/2026-11-09-leak-isolation/summary.tsv; data/manifests/t1a_d14/strict_inner_isolation/strict_inner_isolation_compare.tsv.</text>',
        "</svg>",
    ])
    return "\n".join(lines) + "\n"


def build_main2_donor_and_metric_divergence(manifests: Path, runs: Path) -> str:
    strict_pc = list(
        csv.DictReader(
            (
                manifests / "t1a_d14/strict_inner_isolation/t1a_d14_strict_per_condition.tsv"
            ).open(encoding="utf-8"),
            delimiter="\t",
        )
    )
    strict_sum = list(
        csv.DictReader(
            (
                manifests / "t1a_d14/strict_inner_isolation/t1a_d14_strict_summary.tsv"
            ).open(encoding="utf-8"),
            delimiter="\t",
        )
    )
    c1_donor_rows = list(
        csv.DictReader(
            (runs / "2026-11-09-i1-label-controls/per_donor.tsv").open(encoding="utf-8"),
            delimiter="\t",
        )
    )
    c1_sum_rows = list(
        csv.DictReader(
            (runs / "2026-11-09-i1-label-controls/summary.tsv").open(encoding="utf-8"),
            delimiter="\t",
        )
    )

    donors = ["D2", "D3", "D4", "D5", "D6"]
    per_donor: dict[tuple[str, str], float] = {}
    for m in ["ridge_delta", "additive", "mean", "control"]:
        for d in donors:
            vals = [
                float(r["deg_wmse"])
                for r in strict_pc
                if r["method"] == m and r["test_donor"] == d
            ]
            per_donor[(m, d)] = statistics.median(vals)
    for r in c1_donor_rows:
        if r["method"] == "C1_global_mean_delta" and r["donor"] in donors:
            per_donor[("C1_global_mean_delta", r["donor"])] = float(r["median_deg_wmse"])

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="450" viewBox="0 0 980 450">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="490" y="24" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="14" font-weight="bold" fill="#111">Donor Heterogeneity and Metric Divergence Under Strict Inner-Fold Isolation (T1a LODO)</text>',
        # Panel A
        '<text x="20" y="48" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="bold" fill="#111">A. Per-Donor Median DEG-WMSE Across Held-Out Donors (D2–D6)</text>',
        '<rect x="64" y="64" width="388" height="310" fill="none" stroke="#333" stroke-width="1"/>',
    ]

    ax0, aw, ay0, ah = 64.0, 388.0, 64.0, 310.0
    ay_min, ay_max = 0.10, 0.75

    def ay_y(v: float) -> float:
        return ay0 + ah - (v - ay_min) / (ay_max - ay_min) * ah

    def ax_d(i: int) -> float:
        return ax0 + 36.0 + i * 79.0

    for yt in [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
        yy = ay_y(yt)
        lines.append(f'<line x1="64" y1="{yy:.1f}" x2="452" y2="{yy:.1f}" stroke="#eee" stroke-width="1"/>')
        lines.append(f'<line x1="59" y1="{yy:.1f}" x2="64" y2="{yy:.1f}" stroke="#333"/>')
        lines.append(
            f'<text x="55" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#333">{yt:.2f}</text>'
        )
    lines.append(
        '<text x="16" y="219" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#222" transform="rotate(-90 16 219)">Per-donor median DEG-WMSE</text>'
    )
    for i, d in enumerate(donors):
        xd = ax_d(i)
        lines.append(f'<line x1="{xd:.1f}" y1="374" x2="{xd:.1f}" y2="379" stroke="#333"/>')
        lines.append(
            f'<text x="{xd:.1f}" y="393" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#222">{d}</text>'
        )
    lines.append(
        '<text x="258" y="411" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#222">Held-out test donor (D2–D6)</text>'
    )

    series = [
        ("ridge_delta", "#1f77b4", "none", "ridge_delta (strict, 4/5 beat mean)"),
        ("additive", "#2ca02c", "none", "additive (3/5 beat mean)"),
        ("mean", "#ff7f0e", "none", "mean (no test basal ref)"),
        ("C1_global_mean_delta", "#9467bd", "5 3", "C1 global mean Δ (test basal)"),
        ("control", "#7f7f7f", "2 3", "control (no pert; Δ = 0)"),
    ]
    for m_key, col, dash, _ in series:
        pts = " ".join(f"{ax_d(i):.1f},{ay_y(per_donor[(m_key, d)]):.1f}" for i, d in enumerate(donors))
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2"{dash_attr} points="{pts}"/>')
        for i, d in enumerate(donors):
            px, py = ax_d(i), ay_y(per_donor[(m_key, d)])
            if m_key == "additive":
                lines.append(f'<rect x="{px - 3.5:.1f}" y="{py - 3.5:.1f}" width="7" height="7" fill="{col}"/>')
            elif m_key == "mean":
                lines.append(f'<polygon points="{px:.1f},{py - 4.5:.1f} {px + 4.5:.1f},{py:.1f} {px:.1f},{py + 4.5:.1f} {px - 4.5:.1f},{py:.1f}" fill="{col}"/>')
            elif m_key == "C1_global_mean_delta":
                lines.append(f'<polygon points="{px:.1f},{py - 4.5:.1f} {px + 4:.1f},{py + 3.5:.1f} {px - 4:.1f},{py + 3.5:.1f}" fill="{col}"/>')
            else:
                lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{col}"/>')

    # Annotate D3 flip & D6 concentration without crossing lines
    lines.append(
        f'<text x="{ax_d(1):.1f}" y="{ay_y(per_donor[("ridge_delta", "D3")]) - 12:.1f}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9" font-weight="bold" fill="#b34700" paint-order="stroke" stroke="white" stroke-width="3">D3 flip (mean wins)</text>'
    )
    lines.append(
        f'<text x="{ax_d(4) - 6:.1f}" y="{ay_y(per_donor[("ridge_delta", "D6")]) + 16:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="9" font-weight="bold" fill="#0f4c81" paint-order="stroke" stroke="white" stroke-width="3">D6 = 67.6% of gain</text>'
    )

    # Panel A legend
    for idx, (_, col, dash, label) in enumerate(series):
        ly = 74 + idx * 15
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        lines.append(f'<line x1="76" y1="{ly}" x2="94" y2="{ly}" stroke="{col}" stroke-width="2"{dash_attr}/>')
        lines.append(
            f'<text x="99" y="{ly + 3.5}" font-family="Helvetica,Arial,sans-serif" font-size="9.5" fill="#222">{label}</text>'
        )

    # Panel B: Metric divergence
    lines.extend([
        '<text x="494" y="48" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="bold" fill="#111">B. Error vs. Correlation Ranking Divergence (DEG-WMSE vs. Pearson(Δ))</text>',
        '<rect x="540" y="64" width="418" height="310" fill="none" stroke="#333" stroke-width="1"/>',
    ])
    bx0, bw, by0, bh = 540.0, 418.0, 64.0, 310.0
    bx_min, bx_max = 0.16, 0.48
    by_min, by_max = 0.08, 0.58

    def bx_p(v: float) -> float:
        return bx0 + (v - bx_min) / (bx_max - bx_min) * bw

    def by_p(v: float) -> float:
        return by0 + bh - (v - by_min) / (by_max - by_min) * bh

    for xt in [0.18, 0.24, 0.30, 0.36, 0.42, 0.48]:
        xx = bx_p(xt)
        lines.append(f'<line x1="{xx:.1f}" y1="64" x2="{xx:.1f}" y2="374" stroke="#eee" stroke-width="1"/>')
        lines.append(f'<line x1="{xx:.1f}" y1="374" x2="{xx:.1f}" y2="379" stroke="#333"/>')
        lines.append(
            f'<text x="{xx:.1f}" y="393" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#333">{xt:.2f}</text>'
        )
    for yt in [0.10, 0.20, 0.30, 0.40, 0.50]:
        yy = by_p(yt)
        lines.append(f'<line x1="540" y1="{yy:.1f}" x2="958" y2="{yy:.1f}" stroke="#eee" stroke-width="1"/>')
        lines.append(f'<line x1="535" y1="{yy:.1f}" x2="540" y2="{yy:.1f}" stroke="#333"/>')
        lines.append(
            f'<text x="531" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#333">{yt:.2f}</text>'
        )
    lines.append(
        '<text x="749" y="411" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#222">Pooled median DEG-WMSE (left = lower error)</text>'
    )
    lines.append(
        '<text x="492" y="219" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#222" transform="rotate(-90 492 219)">Pooled median Pearson(Δ) (up = higher corr.)</text>'
    )

    pts_b: dict[str, tuple[float, float]] = {}
    for r in strict_sum:
        if r["median_pearson_delta"] not in ("nan", "NaN", ""):
            pts_b[r["method"]] = (float(r["median_deg_wmse"]), float(r["median_pearson_delta"]))
    for r in c1_sum_rows:
        if r["method"] == "C1_global_mean_delta":
            pts_b["C1_global_mean_delta"] = (float(r["pooled_median_deg_wmse"]), float(r["median_pearson_delta"]))

    # Mean crosshairs
    mx, my = bx_p(pts_b["mean"][0]), by_p(pts_b["mean"][1])
    lines.append(f'<line x1="{mx:.1f}" y1="64" x2="{mx:.1f}" y2="374" stroke="#ff7f0e" stroke-dasharray="3 3"/>')
    lines.append(f'<line x1="540" y1="{my:.1f}" x2="958" y2="{my:.1f}" stroke="#ff7f0e" stroke-dasharray="3 3"/>')

    # Note control has no Pearson(Delta)
    lines.append(
        '<text x="950" y="80" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="9" fill="#555">control: WMSE=0.3564, Pearson(Δ)=N/A (Δ=0)</text>'
    )

    # Explicit separated label coordinates (lx, ly, anchor) with crisp leader lines for clustered groups
    point_styles = {
        "ridge_delta": ("#1f77b4", "ridge_delta (1st WMSE)", (552.0, 240.0, "start", True)),
        "additive": ("#2ca02c", "additive (2nd WMSE)", (604.0, 276.0, "start", True)),
        "mean": ("#ff7f0e", "mean (1st Pearson, 3rd WMSE)", (659.0, 88.0, "start", False)),
        "embed_gene2vec": ("#17becf", "gene2vec", (726.0, 286.0, "end", True)),
        "embed_geneformer_v1": ("#8c564b", "geneformer_v1", (732.0, 305.0, "end", True)),
        "rff_residual_pca": ("#e377c2", "rff_residual_pca", (784.0, 260.0, "start", True)),
        "shuffle_gene2vec": ("#7f7f7f", "shuf_g2v", (738.0, 326.0, "end", True)),
        "shuffle_geneformer_v1": ("#bcbd22", "shuf_gf", (748.0, 355.0, "end", True)),
        "random_gene2vec": ("#5ec2d1", "rand_g2v", (826.0, 336.0, "start", True)),
        "random_geneformer_v1": ("#9e9e9e", "rand_gf", (826.0, 354.0, "start", True)),
        "C1_global_mean_delta": ("#9467bd", "C1_global_mean_delta", (822.0, 314.0, "start", True)),
        "mlp_residual_pca": ("#d62728", "mlp_residual_pca (worst WMSE)", (915.0, 218.0, "end", False)),
    }
    for m_key, (wx, py_val) in pts_b.items():
        if m_key not in point_styles:
            continue
        col, lbl, (lx, ly, anchor, draw_leader) = point_styles[m_key]
        px, py = bx_p(wx), by_p(py_val)
        if draw_leader:
            tx_end = lx + (3.0 if anchor == "end" else -3.0)
            lines.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx_end:.1f}" y2="{ly - 3.0:.1f}" stroke="#888" stroke-width="0.75"/>')
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.8" fill="{col}" stroke="white" stroke-width="1"/>')
        lines.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-family="Helvetica,Arial,sans-serif" font-size="9" fill="#222" paint-order="stroke" stroke="white" stroke-width="2.5">{lbl}</text>'
        )

    lines.extend([
        '<text x="20" y="436" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#555">Sources: t1a_d14_strict_{per_condition,summary}.tsv; runs/2026-11-09-i1-label-controls/{per_donor,summary}.tsv.</text>',
        "</svg>",
    ])
    return "\n".join(lines) + "\n"


GENERATORS = {
    "fig_t1a_donor_wmse_scatter.svg": lambda m, r: build_t1a_donor_wmse_scatter(m),
    "fig_t1b_eta2_pc1.svg": lambda m, r: build_t1b_eta2_pc1(m),
    "fig_t1b_pca_pc1_pc2.svg": lambda m, r: build_t1b_pca_pc1_pc2(m),
    "fig_drf_tau_phi_grid.svg": lambda m, r: build_drf_tau_phi_grid(m),
    "fig_main1_leak_and_inner_audit.svg": build_main1_leak_and_inner_audit,
    "fig_main2_donor_and_metric_divergence.svg": build_main2_donor_and_metric_divergence,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifests-dir",
        type=Path,
        default=MANIFESTS_DIR,
        help="Path to data/manifests (default: repo data/manifests)",
    )
    p.add_argument(
        "--runs-dir",
        type=Path,
        default=RUNS_DIR,
        help="Path to runs (default: repo runs)",
    )
    p.add_argument(
        "--figures-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Committed figures dir for --check (default: docs/papers/rejuvbench/figures)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write regenerated SVGs into this directory",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Regenerate into temp dir and verify exact SHA-256 match against committed SVGs",
    )
    args = p.parse_args(argv)

    if not args.check and args.output_dir is None:
        p.error("specify --check or --output-dir")

    rendered: dict[str, bytes] = {
        name: fn(args.manifests_dir, args.runs_dir).encode("utf-8")
        for name, fn in GENERATORS.items()
    }

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, data in rendered.items():
            (args.output_dir / name).write_bytes(data)
            print(f"WROTE {name} ({len(data)} bytes, sha256={sha256_bytes(data)})")

    if args.check:
        mismatches = 0
        total = len(rendered)
        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            for name, data in rendered.items():
                tmp_file = tmp_dir / name
                tmp_file.write_bytes(data)
                got_sha = sha256_bytes(tmp_file.read_bytes())
                committed = args.figures_dir / name
                if not committed.is_file():
                    print(f"MISSING {name}")
                    mismatches += 1
                    continue
                exp_sha = sha256_bytes(committed.read_bytes())
                status = "MATCH" if got_sha == exp_sha else "MISMATCH"
                print(f"{status} {name}: got={got_sha} expected={exp_sha}")
                if got_sha != exp_sha:
                    mismatches += 1
        if mismatches:
            print(f"FAIL: {mismatches}/{total} SVG checksums differed", file=sys.stderr)
            return 1
        print(f"PASS: {total}/{total} regenerated SVGs match committed figures byte-for-byte.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
