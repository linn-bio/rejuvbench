from pathlib import Path

import numpy as np
import pytest

from rejuvbench.pasta_score import _rankdata_average, load_pasta_model, pasta_scores

ROOT = Path(__file__).resolve().parents[2]
_HAS_PASTA_PIN = (ROOT / "third_party/pasta_pin/pasta_coefs_lambda_min.tsv").is_file()


def test_rank_average_ties():
    x = np.array([1.0, 2.0, 2.0, 4.0])
    r = _rankdata_average(x)
    np.testing.assert_allclose(r, [1.0, 2.5, 2.5, 4.0])


@pytest.mark.skipif(not _HAS_PASTA_PIN, reason="optional third_party/pasta_pin not bundled")
def test_pasta_model_loads():
    m = load_pasta_model()
    assert m["n_genes"] == 8113
    assert m["coef"].shape == (8113,)
    assert np.isfinite(m["beta_Pasta"])


@pytest.mark.skipif(not _HAS_PASTA_PIN, reason="optional third_party/pasta_pin not bundled")
def test_pasta_score_finite():
    m = load_pasta_model()
    rng = np.random.default_rng(0)
    # random ranks
    mat = np.vstack([rng.permutation(m["n_genes"]) + 1.0 for _ in range(2)])
    sc = pasta_scores(mat, m)
    assert sc.shape == (2,)
    assert np.all(np.isfinite(sc))
