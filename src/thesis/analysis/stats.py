"""Bootstrap-Konfidenzintervalle für die Kern-Auswertung (reines NumPy).

* ``bootstrap_ci``      Bootstrap nur über Bilder (Perzentil-Intervall), z. B. für den
                        Repräsentativitäts-Check (Auswertungsplan 2.2 Pkt. 5, Abschn. 6).
Zweistufig (Bilder + Compiles) folgt mit Notebook 02.

Literatur: Efron & Tibshirani 1993, An Introduction to the Bootstrap (Perzentil-Methode).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

N_BOOT = 10_000          # Ziehungen (Auswertungsplan Abschn. 6)
SEED = 20261124          # fest, damit jeder Lauf dieselben Intervalle liefert


def p5(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.percentile(x, 5, axis=axis)


def median(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.median(x, axis=axis)


def mean(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.mean(x, axis=axis)


def bootstrap_ci(values: np.ndarray, stat: Callable = median, level: float = 0.95,
                 n_boot: int = N_BOOT, seed: int = SEED, chunk: int = 500) -> tuple[float, float, float]:
    """(Schätzwert, untere Grenze, obere Grenze); Bilder mit Zurücklegen ziehen.

    ``stat(x, axis=-1)`` muss zeilenweise rechnen. NaN-Werte vorher entfernen.
    """
    x = np.asarray(values, dtype=np.float64)
    if np.isnan(x).any():
        raise ValueError("NaN in values – vorher entfernen (z. B. leere Grad-CAM-Karten)")
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        stop = min(start + chunk, n_boot)
        idx = rng.integers(0, len(x), size=(stop - start, len(x)))
        stats[start:stop] = stat(x[idx], axis=-1)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(stats, [alpha, 1 - alpha])
    return float(stat(x[None, :], axis=-1)[0]), float(lo), float(hi)
