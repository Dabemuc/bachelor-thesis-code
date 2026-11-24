import numpy as np

from thesis.analysis.stats import bootstrap_ci, mean, median, p5


def test_mean_ci_matches_normal_approximation():
    x = np.random.default_rng(0).normal(0.5, 1.0, 4000)
    est, lo, hi = bootstrap_ci(x, mean, n_boot=4000)
    se = x.std(ddof=1) / np.sqrt(len(x))
    assert np.isclose(est, x.mean())
    assert abs((hi - lo) - 2 * 1.96 * se) < 0.15 * 2 * 1.96 * se


def test_deterministic_and_contains_estimate():
    x = np.random.default_rng(1).random(500)
    a, b = bootstrap_ci(x, p5, n_boot=500), bootstrap_ci(x, p5, n_boot=500)
    assert a == b and a[1] <= a[0] <= a[2]
    assert bootstrap_ci(np.ones(50), median, n_boot=100) == (1.0, 1.0, 1.0)
