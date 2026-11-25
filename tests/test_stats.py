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


from thesis.analysis.stats import diff_median_e, e_s, median_e_minus_s, pair_list, two_stage


def _toy_es(n=400, k=4, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    E = np.clip(0.9 - shift + rng.normal(0, 0.03, (n, k)), 0, 1)
    S = np.clip(0.9 + rng.normal(0, 0.03, (n, len(pair_list(k)))), 0, 1)
    return E, S


def test_e_s_weights_and_nan():
    E = np.array([[0.2, 0.4, np.nan]])
    S = np.array([[0.5, 0.7, 0.9]])          # Paare (0,1), (0,2), (1,2)
    e, s = e_s(E, S, np.array([1.0, 1.0, 1.0]))
    assert np.isclose(e[0], 0.3) and np.isclose(s[0], 0.7)
    e, s = e_s(E, S, np.array([2.0, 0.0, 1.0]))   # Compile 0 doppelt, 1 fehlt
    assert np.isclose(e[0], 0.2)                  # Compile 2 ist NaN
    assert np.isclose(s[0], 0.7)                  # nur Paar (0,2), Gewicht 2·1


def test_two_stage_detects_shift_and_null():
    E, S = _toy_es(shift=0.05)
    r = two_stage([(E, S)], median_e_minus_s, n_boot=300, level=0.95)
    assert r["ki_oben"] < 0 and r["p_boot"] < 0.01
    E0, S0 = _toy_es(shift=0.0, seed=1)
    r0 = two_stage([(E0, S0)], median_e_minus_s, n_boot=300, level=0.95)
    assert r0["ki_unten"] < 0 < r0["ki_oben"]


def test_two_stage_wider_than_images_only():
    rng = np.random.default_rng(3)
    E, S = _toy_es(seed=2)
    E = E + rng.normal(0, 0.05, (1, E.shape[1]))   # Compile-Effekt: ganze Spalten verschoben
    a = two_stage([(E, S)], median_e_minus_s, n_boot=300, level=0.95)
    b = two_stage([(E, S)], median_e_minus_s, n_boot=300, level=0.95, compiles=False)
    assert (a["ki_oben"] - a["ki_unten"]) > (b["ki_oben"] - b["ki_unten"])


def test_paired_model_comparison():
    E1, S1 = _toy_es(shift=0.0, seed=4)
    E2, S2 = _toy_es(shift=0.1, seed=5)
    r = two_stage([(E1, S1), (E2, S2)], diff_median_e, n_boot=200, level=0.95)
    assert 0.07 < r["wert"] < 0.13 and r["ki_unten"] > 0


from thesis.analysis.stats import jackknife_ci, pigeonhole_ci


def test_corrected_cis_are_centered_on_estimate():
    E, S = _toy_es(shift=0.05, seed=7)
    for fn in (pigeonhole_ci, jackknife_ci):
        r = fn([(E, S)], median_e_minus_s, n_boot=300, level=0.95)
        assert np.isclose((r["ki_unten"] + r["ki_oben"]) / 2, r["wert"])
        assert r["ki_oben"] < 0


def test_jackknife_compile_part_sees_compile_effect():
    rng = np.random.default_rng(8)
    E, S = _toy_es(seed=9)
    a = jackknife_ci([(E, S)], median_e_minus_s, n_boot=200, level=0.95)
    E2 = E + rng.normal(0, 0.05, (1, E.shape[1]))
    b = jackknife_ci([(E2, S)], median_e_minus_s, n_boot=200, level=0.95)
    assert b["se_compiles"] > 3 * a["se_compiles"]


from thesis.analysis.stats import pigeonhole_matrices, spearman_rows, weighted_rows


def test_pigeonhole_matrices_spearman():
    rng = np.random.default_rng(10)
    A = rng.random((500, 5))
    B = A + rng.normal(0, 0.1, A.shape)            # stark gekoppelt
    r = pigeonhole_matrices([A, B], spearman_rows, n_boot=200)
    assert r["wert"] > 0.8 and r["ki_unten"] > 0.6
    C = rng.random((500, 5))
    r0 = pigeonhole_matrices([A, C], spearman_rows, n_boot=200)
    assert r0["ki_unten"] < 0 < r0["ki_oben"]
    assert np.allclose(weighted_rows(np.array([[1.0, np.nan, 3.0]]), np.array([1.0, 1.0, 1.0])), [2.0])
