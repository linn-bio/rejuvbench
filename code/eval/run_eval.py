#!/usr/bin/env python3
"""Minimal RejuvBench evaluation entrypoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cmd_calibrate(args):
    from rejuvbench.calibration_bulk import run_calibration

    man = run_calibration(
        Path(args.counts),
        Path(args.meta),
        Path(args.out),
        seed=args.seed,
        top_var=args.top_var,
        min_mean=args.min_mean,
    )
    print(json.dumps(man["summary"], indent=2))


def cmd_demo(_args):
    import numpy as np
    from rejuvbench.metrics import deg_weights_from_t, drf, mse, wmse
    from rejuvbench.baselines import interpolated_duplicate

    rng = np.random.default_rng(0)
    y = rng.normal(size=100)
    noise = rng.normal(scale=0.1, size=100)
    yhat = y + noise
    mean = np.zeros(100)
    w = deg_weights_from_t(np.abs(y))
    print(
        json.dumps(
            {
                "mse_yhat": mse(y, yhat),
                "mse_mean": mse(y, mean),
                "wmse_yhat": wmse(y, yhat, w),
                "drf_mse": drf(mse(y, yhat), mse(y, mean), 0.0),
                "id_equals_y_when_alpha1": bool(
                    np.allclose(interpolated_duplicate(y, mean, np.ones(100)), y)
                ),
            },
            indent=2,
        )
    )


def cmd_t1a(args):
    from rejuvbench.t1a_eval import run_t1a
    from rejuvbench.stats_lodo import run_inference_bundle

    seeds = [int(x) for x in args.seeds.split(",")]
    out = run_t1a(
        Path(args.counts),
        Path(args.meta),
        Path(args.out),
        seeds=seeds,
        ridge_alpha=args.ridge_alpha,
        top_var=args.top_var,
        min_mean=args.min_mean,
    )
    inf = run_inference_bundle(
        out["results"],
        Path(args.out),
        seeds=seeds,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
    )
    print(json.dumps({"summary": out["summary"], "inference_keys": list(inf.keys())}, indent=2))


def cmd_t1a_pasta(args):
    from rejuvbench.t1a_pasta_eval import run_t1a_pasta

    seeds = [int(x) for x in args.seeds.split(",")]
    out = run_t1a_pasta(
        Path(args.counts),
        Path(args.meta),
        Path(args.out),
        ridge_alpha=args.ridge_alpha,
        seeds=seeds,
    )
    print(json.dumps({"summary": out["summary"].to_dict(orient="records"),
                      "n": out["manifest"]["n_conditions"],
                      "pasta_commit": out["manifest"]["pasta_pin"]["git_commit"]}, indent=2))


def cmd_t1a_embed(args):
    from rejuvbench.t1a_embed_eval import run_t1a_embed
    seeds = [int(x) for x in args.seeds.split(",")]
    out = run_t1a_embed(
        Path(args.counts), Path(args.meta), Path(args.out),
        ridge_alpha=args.ridge_alpha, seeds=seeds,
    )
    print(__import__('json').dumps({
        'wmse': out['wmse_summary'].to_dict(orient='records'),
        'pasta': out['pasta_summary'].to_dict(orient='records'),
    }, indent=2))




def cmd_t1a_rnaage(args):
    from rejuvbench.t1a_rnaage_eval import run_t1a_rnaage

    seeds = [int(x) for x in args.seeds.split(",")]
    out = run_t1a_rnaage(
        Path(args.counts),
        Path(args.meta),
        Path(args.out),
        ridge_alpha=args.ridge_alpha,
        seeds=seeds,
    )
    print(json.dumps({"summary": out["summary"].to_dict(orient="records"),
                      "n": out["manifest"]["n_conditions"],
                      "matched": out["manifest"]["n_signature_genes_matched"],
                      "pasta_concordance": out["manifest"]["pasta_concordance"]}, indent=2))

def cmd_t1a_gates(args):
    from rejuvbench.t1a_gates_eval import run_t1a_gates

    out = run_t1a_gates(
        Path(args.counts),
        Path(args.meta),
        Path(args.out),
        ridge_alpha=args.ridge_alpha,
    )
    print(json.dumps({"summary": out["summary"].to_dict(orient="records"),
                      "n": out["manifest"]["n_conditions"],
                      "identity_set": out["manifest"]["identity_set"]["set_id"],
                      "senescence_set": out["manifest"]["senescence_set"]["set_id"]}, indent=2))

def cmd_gill(args):
    from rejuvbench.gill_sexcheck import run

    paths = [Path(p) for p in args.matrices]
    print(json.dumps(run(paths, Path(args.out)), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="run_eval")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="B5 bulk calibration")
    c.add_argument("--counts", required=True)
    c.add_argument("--meta", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--top-var", type=int, default=5000)
    c.add_argument("--min-mean", type=float, default=0.5)
    c.set_defaults(func=cmd_calibrate)
    d = sub.add_parser("metrics-demo", help="Synthetic metrics smoke test")
    d.set_defaults(func=cmd_demo)
    t = sub.add_parser("t1a", help="T1a LODO baselines + inference")
    t.add_argument("--counts", required=True)
    t.add_argument("--meta", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--seeds", default="0,1,2,3,4")
    t.add_argument("--ridge-alpha", type=float, default=1.0)
    t.add_argument("--top-var", type=int, default=5000)
    t.add_argument("--min-mean", type=float, default=0.5)
    t.add_argument("--n-boot", type=int, default=2000)
    t.add_argument("--n-perm", type=int, default=5000)
    t.set_defaults(func=cmd_t1a)
    tp = sub.add_parser("t1a-pasta", help="T1a LODO Pasta Δage + donor-level inference")
    tp.add_argument("--counts", required=True)
    tp.add_argument("--meta", required=True)
    tp.add_argument("--out", required=True)
    tp.add_argument("--seeds", default="0,1,2,3,4")
    tp.add_argument("--ridge-alpha", type=float, default=1.0)
    tp.set_defaults(func=cmd_t1a_pasta)
    te = sub.add_parser("t1a-embed", help="T1a LODO embed+ridge (Gene2vec/Geneformer)")
    te.add_argument("--counts", required=True)
    te.add_argument("--meta", required=True)
    te.add_argument("--out", required=True)
    te.add_argument("--seeds", default="0,1,2,3,4")
    te.add_argument("--ridge-alpha", type=float, default=1.0)
    te.set_defaults(func=cmd_t1a_embed)
    tr = sub.add_parser("t1a-rnaage", help="T1a LODO RNAAgeCalc skin/DESeq2 + donor-level inference")
    tr.add_argument("--counts", required=True)
    tr.add_argument("--meta", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--seeds", default="0,1,2,3,4")
    tr.add_argument("--ridge-alpha", type=float, default=1.0)
    tr.set_defaults(func=cmd_t1a_rnaage)
    tg = sub.add_parser("t1a-gates", help="T1a LODO identity/senescence gates (GENESET-CANDIDATE)")
    tg.add_argument("--counts", required=True)
    tg.add_argument("--meta", required=True)
    tg.add_argument("--out", required=True)
    tg.add_argument("--ridge-alpha", type=float, default=1.0)
    tg.set_defaults(func=cmd_t1a_gates)
    g = sub.add_parser("gill-sexcheck", help="Gill Log2_RPM sex-check")
    g.add_argument("--out", required=True)
    g.add_argument("--matrices", nargs="+", required=True)
    g.set_defaults(func=cmd_gill)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
