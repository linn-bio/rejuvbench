from pathlib import Path

import numpy as np
import pytest

from rejuvbench.gene_embeddings import (
    align_embeddings,
    load_ensembl_to_symbol,
    ridge_embed_delta,
)

ROOT = Path(__file__).resolve().parents[2]
_HAS_GENE2VEC = (
    (ROOT / "third_party/gene2vec_pin/gene2vec_dim_200_iter_9.npz").is_file()
    and (ROOT / "third_party/gene_maps/ensembl_to_symbol_ncbi.tsv").is_file()
)
_HAS_GENEFORMER = (
    ROOT / "third_party/geneformer_pin/gene_token_embeddings_v1_10m.npz"
).is_file()


def test_ridge_embed_recovers_direction():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(50, 8)).astype(np.float32)
    v_true = rng.normal(size=8).astype(np.float32)
    mu = E @ v_true
    hat = ridge_embed_delta(E, mu, alpha=1e-3, fallback_delta=np.zeros(50))
    # correlation of hat vs mu should be high
    corr = np.corrcoef(hat, mu)[0, 1]
    assert corr > 0.99


@pytest.mark.skipif(not _HAS_GENE2VEC, reason="optional third_party/gene2vec_pin not bundled")
def test_align_gene2vec_nonzero():
    # a few real ENSG from map that likely exist in gene2vec
    m = load_ensembl_to_symbol()
    # pick TP53
    ens = [e for e, s in m.items() if s == "TP53"][0]
    E, st = align_embeddings([ens, "ENSG00000000000"], "gene2vec", m)
    assert E.shape == (2, 200)
    assert st["n_with_embedding"] >= 1


@pytest.mark.skipif(not _HAS_GENEFORMER, reason="optional third_party/geneformer_pin not bundled")
def test_align_geneformer():
    E, st = align_embeddings(["ENSG00000000003", "ENSG00000000000"], "geneformer_v1")
    assert E.shape[1] == 256
    assert st["n_with_embedding"] >= 1
