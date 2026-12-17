import math
import numpy as np
import pytest

from rejuvbench.metrics import deg_weights_from_t, drf, mse, weighted_r2_delta, wmse
from rejuvbench.baselines import interpolated_duplicate, leave_one_replicate_pair


def test_mse_zero_on_identity():
    y = np.array([1.0, 2.0, 3.0])
    assert mse(y, y) == 0.0


def test_wmse_uniform_equals_mse():
    y = np.array([0.0, 1.0, 2.0])
    yhat = np.array([0.0, 1.0, 4.0])
    w = np.ones(3) / 3
    assert abs(wmse(y, yhat, w) - mse(y, yhat)) < 1e-12


def test_weighted_r2_mean_baseline_negative_or_nan():
    y = np.array([1.0, 2.0, 3.0])
    mu = np.array([1.5, 1.5, 1.5])
    w = np.ones(3) / 3
    # predicting mu_all => Delta_hat = 0; R2 should be <= 0 for non-constant delta
    r2 = weighted_r2_delta(y, mu, mu, w)
    assert r2 <= 1e-9


def test_drf_perfect_positive():
    # error metric: pos better than neg
    assert abs(drf(0.0, 1.0, 0.0) - 1.0) < 1e-6


def test_deg_weights_sum_to_one():
    w = deg_weights_from_t(np.array([0.0, 1.0, 2.0, 3.0]))
    assert abs(w.sum() - 1.0) < 1e-12
    assert w[-1] >= w[0]


def test_loro_n2():
    reps = np.array([[1.0, 2.0], [3.0, 4.0]])
    a, b, mode = leave_one_replicate_pair(reps, seed=0)
    assert mode == "loro-n2"
    np.testing.assert_array_equal(a, reps[0])
    np.testing.assert_array_equal(b, reps[1])


def test_interpolated_duplicate_endpoints():
    td = np.array([10.0, 0.0])
    mean = np.array([0.0, 10.0])
    full = interpolated_duplicate(td, mean, np.array([1.0, 1.0]))
    none = interpolated_duplicate(td, mean, np.array([0.0, 0.0]))
    np.testing.assert_allclose(full, td)
    np.testing.assert_allclose(none, mean)


def test_wilcoxon_floor_documented():
    from rejuvbench.stats_lodo import wilcoxon_n5_floor

    p = wilcoxon_n5_floor()
    assert abs(p.wilcoxon_exact_min_two_sided_p - 0.0625) < 1e-12

