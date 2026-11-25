import numpy as np

from thesis.analysis.eigencam import upsample_normalize
from thesis.analysis.konsens import konsens_ci, konsens_draws, konsens_iou, normalized, upsample_matrix
from thesis.analysis.maps import pairwise_iou, unit_maps, upsampled_range


def test_upsample_matrix_equals_pil():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(4, 7, 7)).astype(np.float32)
    lo, hi = upsampled_range(raw)
    r = normalized(raw, lo, hi)
    A = upsample_matrix()
    for i in range(4):
        assert np.allclose(A @ r[i] @ A.T, upsample_normalize(raw[i]), atol=1e-5)


def test_single_compile_konsens_equals_pair_iou():
    rng = np.random.default_rng(1)
    raw = rng.normal(size=(3, 7, 7)).astype(np.float32)   # FP32, zwei Compiles
    lo, hi = upsampled_range(raw)
    r = normalized(raw, lo, hi)
    W = np.array([[1.0, 0.0], [0.0, 1.0]])
    got = konsens_iou(r[0], r[1:], np.array([True, True]), W)
    want = pairwise_iou(unit_maps(raw), 0.15)[0, 1:]
    assert np.allclose(got, want, atol=1e-3)


def test_invalid_maps_are_skipped_and_draws_shape():
    rng = np.random.default_rng(2)
    raw = rng.normal(size=(5, 3, 7, 7)).astype(np.float32)
    ref = rng.normal(size=(5, 7, 7)).astype(np.float32)
    rr = normalized(ref, *upsampled_range(ref))
    R = np.stack([normalized(x, *upsampled_range(x)) for x in raw])
    valid = np.ones((5, 3), bool)
    valid[0] = False
    point, draws, W = konsens_draws(rr, R, valid, n_draws=20, n_jobs=1, chunk=2, log=lambda *_: None)
    assert point.shape == (5,) and draws.shape == (5, 20) and W.shape == (20, 3)
    assert np.isnan(point[0]) and np.isnan(draws[0]).all()
    lo, hi = konsens_ci(draws[1:], image_draws=5)
    assert lo <= np.nanmedian(point[1:]) + 0.2 and lo <= hi



def test_konsens_jackknife():
    from thesis.analysis.konsens import konsens_jackknife_ci
    rng = np.random.default_rng(3)
    raw = rng.normal(size=(6, 4, 7, 7)).astype(np.float32)
    ref = rng.normal(size=(6, 7, 7)).astype(np.float32)
    rr = normalized(ref, *upsampled_range(ref))
    R = np.stack([normalized(x, *upsampled_range(x)) for x in raw])
    point, jk, W = konsens_draws(rr, R, np.ones((6, 4), bool), n_jobs=1, jackknife=True, log=lambda *_: None)
    assert W.shape == (4, 4) and (W.sum(1) == 3).all() and jk.shape == (6, 4)
    r = konsens_jackknife_ci(point, jk, n_boot=200)
    assert r["ki_unten"] <= r["wert"] <= r["ki_oben"]
