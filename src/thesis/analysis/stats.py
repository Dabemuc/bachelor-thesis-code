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


# --------------------------------------------------------------------------- zweistufig

LEVEL_MAIN = 1 - 0.05 / 6   # Bonferroni über 6 Hauptaussagen (Auswertungsplan Abschn. 6) ≈ 99,2 %


def pair_list(k: int) -> list[tuple[int, int]]:
    """Paare (i, j), i < j, in der Reihenfolge der Spalten von S."""
    return [(i, j) for i in range(k) for j in range(i + 1, k)]


def e_s(E: np.ndarray, S: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Effekt e und Streuung s je Bild bei Compile-Gewichten ``w`` (Anzahl Ziehungen je Compile).

    E [N, K]: IoU(FP32, Xᵢ); S [N, P]: IoU(Xᵢ, Xⱼ) für ``pair_list(K)``; NaN = fehlend (leere Karte).
    e = gewichtetes Mittel über Compiles; s = Mittel über Paare verschiedener Compiles mit
    Gewicht wᵢ·wⱼ. Paare eines Compiles mit sich selbst (IoU = 1) kommen nicht vor (Abschn. 6).
    """
    k = E.shape[1]
    pairs = np.array(pair_list(k))
    wp = w[pairs[:, 0]] * w[pairs[:, 1]]
    me, ms = ~np.isnan(E), ~np.isnan(S)
    with np.errstate(invalid="ignore", divide="ignore"):
        e = (np.where(me, E, 0.0) @ w) / (me @ w)
        s = (np.where(ms, S, 0.0) @ wp) / (ms @ wp)
    return e, s


def two_stage(groups: list[tuple[np.ndarray, np.ndarray]], stat: Callable, level: float = LEVEL_MAIN,
              n_boot: int = N_BOOT, seed: int = SEED, compiles: bool = True) -> dict:
    """Zweistufiges Bootstrap: je Ziehung Bilder (gemeinsam für alle Gruppen) und Compiles
    (je Gruppe getrennt) mit Zurücklegen ziehen.

    ``groups`` = [(E, S), …] mit derselben Bildreihenfolge (z. B. zwei Modelle beim gepaarten
    Vergleich). ``stat(list[(e, s)]) -> float``. ``compiles=False`` = nur über Bilder.
    Rückgabe: Schätzwert, KI, Bootstrap-p (zweiseitig, H₀: Wert = 0) und alle Ziehungen.
    """
    rng = np.random.default_rng(seed)
    n = groups[0][0].shape[0]
    ones = [np.ones(E.shape[1]) for E, _ in groups]
    est = float(stat([e_s(E, S, w) for (E, S), w in zip(groups, ones)]))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        parts = []
        for (E, S), w1 in zip(groups, ones):
            w = np.bincount(rng.integers(0, len(w1), len(w1)), minlength=len(w1)).astype(float) if compiles else w1
            e, s = e_s(E[idx], S[idx], w)
            parts.append((e, s))
        draws[b] = stat(parts)
    alpha = (1 - level) / 2
    lo, hi = np.nanquantile(draws, [alpha, 1 - alpha])
    p = min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0)))
    return {"wert": est, "ki_unten": float(lo), "ki_oben": float(hi), "niveau": level, "p_boot": float(p),
            "ziehungen": draws}


def median_e_minus_s(parts) -> float:
    e, s = parts[0]
    return float(np.nanmedian(e - s))


def diff_median_e(parts) -> float:
    """Modellvergleich: Median(e) Modell 1 − Median(e) Modell 2 (gleiche Bilder)."""
    return float(np.nanmedian(parts[0][0]) - np.nanmedian(parts[1][0]))
