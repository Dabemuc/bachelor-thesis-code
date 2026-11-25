"""Konsens-Karten (Auswertungsplan Abschn. 5): Mittel der normierten Karten der k Compiles gegen FP32.

Die Konsens-Karte mittelt den compile-abhängigen Anteil heraus und schätzt so die Größe des
systematischen Anteils. ⚠️ Eigenes Konstrukt, entspricht keinem realen Modell.

Rechenweg: Bilineares Hochskalieren ist linear (``maps.upsampled_range``). Mit der Matrix
``A`` [224 × 7] gilt hochskaliert(r) = A · r · Aᵀ (geprüft gegen PIL in ``tests/test_konsens.py``).
So kostet eine Konsens-Karte für viele Compile-Ziehungen nur Matrixprodukte; teuer bleibt die
Top-k-Maske. KI: zweistufig, mit weniger Compile-Ziehungen als bei e − s (Abschn. 6: „beim
Konsens ggf. weniger Ziehungen“).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..common.config import IMAGE_SIZE
from .maps import TOPK_FRACTIONS


@lru_cache(maxsize=4)
def upsample_matrix(n: int = 7, size: int = IMAGE_SIZE) -> np.ndarray:
    """A [size × n] mit PIL-bilinear(r) = A r Aᵀ (Zeilensumme 1)."""
    from PIL import Image
    cols = []
    for i in range(n):
        r = np.zeros((n, n), np.float32)
        r[i, :] = 1.0                                   # Zeile i = 1 → hochskaliert = a_i · 1ᵀ
        im = Image.fromarray(r, mode="F").resize((size, size), Image.BILINEAR)
        cols.append(np.asarray(im, dtype=np.float64)[:, 0])
    return np.stack(cols, axis=1)


def normalized(raw7: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """[N, 7, 7] → normierte 7×7-Karten r mit hochskaliert(r) = normierte 224er-Karte; konstant → 0."""
    span = (hi - lo)[:, None, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(span > 0, (raw7 - lo[:, None, None]) / span, 0.0)
    return r


def _topk(x: np.ndarray, frac: float) -> np.ndarray:
    k = max(1, int(round(frac * x.shape[-1])))
    thr = np.partition(x, -k, axis=-1)[..., -k]
    return x >= thr[..., None]


def konsens_iou(r_ref: np.ndarray, R: np.ndarray, valid: np.ndarray, W: np.ndarray,
                frac: float = TOPK_FRACTIONS[0]) -> np.ndarray:
    """Top-k-IoU(FP32, Konsens) für jede Gewichtszeile von W.

    r_ref [7, 7], R [K, 7, 7] (normiert, ggf. ausgerichtet), valid [K] (False = leere Karte),
    W [B, K] Compile-Gewichte. Rückgabe [B] (NaN, wenn keine gültige Karte gezogen wurde).
    """
    A = upsample_matrix(R.shape[-1])
    w = W * valid[None, :]
    tot = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.einsum("bk,khw->bhw", w, R) / tot[:, None, None]
    up = (A @ C @ A.T).reshape(len(W), -1).astype(np.float32)
    ref = _topk((A @ r_ref @ A.T).ravel()[None, :].astype(np.float32), frac)[0]
    m = _topk(up, frac)
    inter = (m & ref).sum(1)
    union = (m | ref).sum(1)
    out = inter / np.maximum(union, 1)
    out[tot <= 0] = np.nan
    return out


def _chunk(args) -> np.ndarray:
    r_ref, R, valid, W, frac = args
    return np.stack([konsens_iou(r_ref[n], R[n], valid[n], W, frac) for n in range(len(r_ref))])


def konsens_draws(r_ref: np.ndarray, R: np.ndarray, valid: np.ndarray, n_draws: int = 200,
                  seed: int = 20261124, n_jobs: int = 2, chunk: int = 500,
                  frac: float = TOPK_FRACTIONS[0], log=print, jackknife: bool = False
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Konsens-IoU je Bild: Schätzwert (alle Compiles, Gewicht 1) und weitere Gewichtungen.

    ``jackknife=True``: je einen Compile weglassen (K Zeilen) – seit 24.11.2026 der Weg fürs KI.
    Sonst ``n_draws`` Compile-Ziehungen mit Zurücklegen (⚠️ verzerrt, Konsens hängt von der Zahl
    gemittelter Compiles ab). r_ref [N, 7, 7], R [N, K, 7, 7], valid [N, K].
    Rückgabe (punkt [N], werte [N, B], W [B, K]).
    """
    rng = np.random.default_rng(seed)
    k = R.shape[1]
    if jackknife:
        W = np.vstack([np.ones(k), 1.0 - np.eye(k)])
    else:
        W = np.vstack([np.ones(k)] + [np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_draws)]).astype(float)
    jobs = [(r_ref[i:i + chunk], R[i:i + chunk], valid[i:i + chunk], W, frac) for i in range(0, len(r_ref), chunk)]
    t0, out = time.time(), []
    if n_jobs <= 1:
        for j, a in enumerate(jobs, 1):
            out.append(_chunk(a))
    else:
        with ProcessPoolExecutor(n_jobs) as ex:
            for j, res in enumerate(ex.map(_chunk, jobs), 1):
                out.append(res)
                if j % 10 == 0 or j == len(jobs):
                    log(f"Konsens: {j}/{len(jobs)} Abschnitte ({time.time() - t0:.0f} s)")
    res = np.concatenate(out)
    return res[:, 0], res[:, 1:], W[1:]


def konsens_ci(draws: np.ndarray, level: float = 0.95, image_draws: int = 50, seed: int = 20261124,
               stat=np.nanmedian) -> tuple[float, float]:
    """KI aus den Compile-Ziehungen, je Compile-Ziehung zusätzlich ``image_draws`` Bild-Ziehungen."""
    rng = np.random.default_rng(seed)
    n, b = draws.shape
    vals = [stat(draws[rng.integers(0, n, n), j]) for j in range(b) for _ in range(image_draws)]
    alpha = (1 - level) / 2
    lo, hi = np.nanquantile(vals, [alpha, 1 - alpha])
    return float(lo), float(hi)


def save(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def konsens_jackknife_ci(punkt: np.ndarray, jk: np.ndarray, level: float = 0.95, n_boot: int = 10_000,
                         seed: int = 20261124, stat=np.nanmedian) -> dict:
    """KI für den Konsens-Median: Bootstrap über Bilder + Jackknife über Compiles (wie ``stats.jackknife_ci``)."""
    from statistics import NormalDist

    rng = np.random.default_rng(seed)
    n = len(punkt)
    est = float(stat(punkt))
    boots = np.array([stat(punkt[rng.integers(0, n, n)]) for _ in range(n_boot)])
    se_img = float(np.nanstd(boots, ddof=1))
    vals = np.array([stat(jk[:, i]) for i in range(jk.shape[1])])
    k = len(vals)
    se_c = float(np.sqrt((k - 1) / k * np.sum((vals - vals.mean()) ** 2)))
    se = float(np.hypot(se_img, se_c))
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    return {"wert": est, "ki_unten": est - z * se, "ki_oben": est + z * se,
            "se_bilder": se_img, "se_compiles": se_c}
