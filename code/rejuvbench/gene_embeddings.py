"""Frozen gene embeddings for embed+ridge T1a methods (license-OK pins only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_ensembl_to_symbol(
    path: Path | None = None,
) -> dict[str, str]:
    path = path or (ROOT / "third_party/gene_maps/ensembl_to_symbol_ncbi.tsv")
    out: dict[str, str] = {}
    with path.open() as f:
        next(f)
        for line in f:
            ens, sym = line.rstrip("\n").split("\t")
            out[ens.split(".")[0]] = sym
    return out


def load_gene2vec(path: Path | None = None) -> tuple[dict[str, int], np.ndarray]:
    """Return symbol→row index and (n × 200) matrix."""
    path = path or (ROOT / "third_party/gene2vec_pin/gene2vec_dim_200_iter_9.npz")
    z = np.load(path, allow_pickle=True)
    syms = [str(s) for s in z["symbols"]]
    E = z["embeddings"].astype(np.float32)
    return {s: i for i, s in enumerate(syms)}, E


def load_geneformer_v1(path: Path | None = None) -> tuple[dict[str, int], np.ndarray]:
    """Return ENSG→row index and (n × 256) token embedding matrix."""
    path = path or (ROOT / "third_party/geneformer_pin/gene_token_embeddings_v1_10m.npz")
    z = np.load(path, allow_pickle=True)
    ens = [str(s).split(".")[0] for s in z["ensembl_ids"]]
    E = z["embeddings"].astype(np.float32)
    return {e: i for i, e in enumerate(ens)}, E


def align_embeddings(
    gene_ids: list[str],
    kind: str,
    ensembl_to_symbol: dict[str, str] | None = None,
) -> tuple[np.ndarray, dict]:
    """Build (n_genes × d) matrix aligned to gene_ids (Ensembl without version).

    kind: 'gene2vec' | 'geneformer_v1'
    Missing genes → zero rows. Returns matrix and stats.
    """
    gids = [g.split(".")[0] for g in gene_ids]
    if kind == "gene2vec":
        idx_map, Eraw = load_gene2vec()
        if ensembl_to_symbol is None:
            ensembl_to_symbol = load_ensembl_to_symbol()
        d = Eraw.shape[1]
        E = np.zeros((len(gids), d), dtype=np.float32)
        hit = 0
        for i, ens in enumerate(gids):
            sym = ensembl_to_symbol.get(ens)
            if sym is None:
                continue
            j = idx_map.get(sym)
            if j is None:
                # try uppercase
                j = idx_map.get(sym.upper())
            if j is None:
                continue
            E[i] = Eraw[j]
            hit += 1
        stats = {
            "kind": kind,
            "dim": d,
            "n_genes": len(gids),
            "n_with_embedding": hit,
            "frac": hit / max(len(gids), 1),
            "pin": "third_party/gene2vec_pin/gene2vec_dim_200_iter_9.npz",
            "license": "MIT (jingcheng-du/Gene2vec)",
        }
        return E, stats
    if kind == "geneformer_v1":
        idx_map, Eraw = load_geneformer_v1()
        d = Eraw.shape[1]
        E = np.zeros((len(gids), d), dtype=np.float32)
        hit = 0
        for i, ens in enumerate(gids):
            j = idx_map.get(ens)
            if j is None:
                continue
            E[i] = Eraw[j]
            hit += 1
        stats = {
            "kind": kind,
            "dim": d,
            "n_genes": len(gids),
            "n_with_embedding": hit,
            "frac": hit / max(len(gids), 1),
            "pin": "third_party/geneformer_pin/gene_token_embeddings_v1_10m.npz",
            "license": "Apache-2.0 (ctheodoris/Geneformer V1-10M token emb)",
        }
        return E, stats
    raise ValueError(f"unknown embedding kind: {kind}")


def ridge_embed_delta(
    E: np.ndarray,
    mean_delta: np.ndarray,
    alpha: float = 1.0,
    fallback_delta: np.ndarray | None = None,
) -> np.ndarray:
    """Predict delta ≈ E @ v with ridge; zero-emb genes use fallback or gene-wise shrink.

    v = (E_hᵀ E_h + α I)^{-1} E_hᵀ μ  using only rows with ||e||>0.
    """
    norms = np.linalg.norm(E, axis=1)
    mask = norms > 0
    if not mask.any():
        if fallback_delta is not None:
            return fallback_delta.copy()
        return np.zeros_like(mean_delta)
    Eh = E[mask].astype(np.float64)
    mu_h = mean_delta[mask].astype(np.float64)
    d = Eh.shape[1]
    A = Eh.T @ Eh + alpha * np.eye(d, dtype=np.float64)
    b = Eh.T @ mu_h
    v = np.linalg.solve(A, b).astype(np.float32)
    delta = (E.astype(np.float64) @ v.astype(np.float64)).astype(np.float32)
    # genes without embedding: fallback
    if fallback_delta is not None:
        delta[~mask] = fallback_delta[~mask]
    else:
        delta[~mask] = mean_delta[~mask]
    return delta
