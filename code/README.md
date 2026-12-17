# RejuvBench v1.0.0 Evaluation Package

Linn Bio — public-data evaluation only.

## Layout

- `rejuvbench/` — metrics, baselines, bulk calibration
- `eval/run_eval.py` — CLI (`calibrate`, `metrics-demo`)
- `tests/` — unit tests (no GEO download required)

## Quickstart

```bash
cd code
pip install -e '.[dev]'   # or: pip install numpy scipy pandas pyyaml pytest
pytest -q
python eval/run_eval.py metrics-demo
```

## Reproducing T1a Tables (Three-Layer Workflow)

From the repository root:

- **Layer 1 (Offline, zero download):** verify figures, frozen manifests, and unit tests:
  ```bash
  python3 scripts/regenerate_figures.py --check
  PYTHONPATH=code pytest code/tests
  PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --verify-manifests-only
  ```
- **Layer 2 (Raw GEO core baselines, zero third-party weights/clocks):** fetch public `GSE325735` counts (paired with the committed `data/geo/GSE325735_sample_meta.tsv`) and rerun `control`, `mean`, `additive`, and `ridge_delta`:
  ```bash
  python3 scripts/fetch_gse325735.py
  PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --core-only
  ```
- **Layer 3 (Optional extensions requiring `third_party/` pins):** run embeddings (`embed_gene2vec`, `embed_geneformer_v1`), `mlp_residual_pca`, `rff_residual_pca`, and `Pasta` (`--atol-pasta 5e-3`, `--atol-stochastic 1e-2`):
  ```bash
  PYTHONPATH=code python3 scripts/reproduce_t1a_tables.py --atol-pasta 5e-3
  ```

### B5 bulk calibration (needs local GEO download)

```bash
# counts: GEO suppl GSE325735_human_raw_counts.txt.gz → data/geo/ (via scripts/fetch_gse325735.py)
# meta:   data/geo/GSE325735_sample_meta.tsv (derived from family SOFT; in repo)
python eval/run_eval.py calibrate \
  --counts ../data/geo/GSE325735_human_raw_counts.txt.gz \
  --meta ../data/geo/GSE325735_sample_meta.tsv \
  --out ../data/geo/runs/calibration-seed0 \
  --seed 0
```

Do **not** download restricted-license model weights without written rights-holder permission.

## CI

GitHub Actions workflow example (needs `workflow` scope to install under `.github/workflows/`):
`docs/papers/rejuvbench/ci-examples/rejuvbench-tests.yml`.
Local, from `code/`: `pytest -q`. From the repository root: `PYTHONPATH=code pytest code/tests`.
