"""Eigen-CAM mit und ohne Zentrierung: Definitionen und Default."""

import numpy as np

from thesis.analysis.eigencam import first_pc_projection


def _features(seed=0, k=32):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:7, :7]
    blob = np.exp(-((yy - 2) ** 2 + (xx - 4) ** 2) / 4)
    return np.maximum(blob[..., None] * rng.uniform(0, 3, k) + rng.normal(0, 0.1, (7, 7, k)), 0.0)


def test_default_ist_zentriert():
    f = _features()
    assert np.array_equal(first_pc_projection(f), first_pc_projection(f, center=True))
    assert abs(first_pc_projection(f).mean()) < 1e-9          # zentriert: Projektion hat Mittel 0


def test_ohne_zentrierung_entspricht_paper():
    f = _features()
    o = f.reshape(49, -1)
    v1 = np.linalg.svd(o, full_matrices=False)[2][0]           # Muhammad & Yeasin 2020, Gl. 2–3
    soll = (o @ v1).reshape(7, 7)
    ist = first_pc_projection(f, center=False)
    assert np.allclose(ist, soll) or np.allclose(ist, -soll)
    assert (ist >= -1e-9).all()                                # Aktivierungen ≥ 0 → einheitliches Vorzeichen


def test_zentrierte_karte_haengt_nicht_vom_kanalmittel_ab():
    f = _features()
    offset = np.random.default_rng(1).uniform(0, 5, f.shape[-1])
    a, b = first_pc_projection(f), first_pc_projection(f + offset)
    assert np.allclose(a, b) or np.allclose(a, -b)
    c = first_pc_projection(f + offset, center=False)
    assert not np.allclose(first_pc_projection(f, center=False), c)
