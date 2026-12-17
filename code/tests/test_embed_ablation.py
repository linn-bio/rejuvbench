import numpy as np
from rejuvbench.t1a_embed_ablation import make_random_E, make_shuffled_E, ALPHA_GRID


def test_random_preserves_mask():
    E = np.zeros((10, 4), dtype=np.float32)
    E[1] = [1, 0, 0, 0]
    E[5] = [0, 1, 0, 0]
    R = make_random_E(E, seed=0)
    assert np.allclose(R[0], 0)
    assert np.linalg.norm(R[1]) > 0
    assert np.linalg.norm(R[5]) > 0
    assert not np.allclose(R[1], E[1])


def test_shuffle_preserves_rows_set():
    rng = np.random.default_rng(0)
    E = rng.standard_normal((8, 3)).astype(np.float32)
    E[2] = 0
    E[7] = 0
    S = make_shuffled_E(E, seed=1)
    assert np.allclose(S[2], 0) and np.allclose(S[7], 0)
    orig = {tuple(E[i].tolist()) for i in range(8) if np.linalg.norm(E[i]) > 0}
    new = {tuple(S[i].tolist()) for i in range(8) if np.linalg.norm(S[i]) > 0}
    assert orig == new


def test_alpha_grid_nonempty():
    assert len(ALPHA_GRID) >= 3
