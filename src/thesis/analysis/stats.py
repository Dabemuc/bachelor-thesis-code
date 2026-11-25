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

    ⚠️ Mit ``compiles=True`` verzerrt (gefunden 24.11.2026, Auswertungsplan Abschn. 12): Eine
    Ziehung enthält im Mittel nur ≈ 6,5 der 10 Compiles, e und s je Bild werden verrauschter und
    der Median verschiebt sich. Für die Compile-Unsicherheit ``jackknife_ci`` verwenden.
    ``compiles=False`` (nur Bilder) ist unverändert gültig.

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


def jackknife_ci(groups: list[tuple[np.ndarray, np.ndarray]], stat: Callable, level: float = LEVEL_MAIN,
                 n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """KI aus zwei Anteilen (entschieden 24.11.2026, Auswertungsplan Abschn. 12):

    * Bilder: Bootstrap über Bilder mit allen Compiles (Standardabweichung der Ziehungen),
    * Compiles: Jackknife, je Gruppe jeden Compile einmal weglassen
      (Var = (k−1)/k · Σ (θ₋ᵢ − θ̄)²; Efron & Tibshirani 1993, Kap. 11),
    Gesamt-SE = √(SE²_Bilder + Σ SE²_Compiles); KI und p über die Normalverteilung.
    Gleiche Statistik wie der Schätzwert, ohne Verkleinerung der Compile-Zahl beim Ziehen.
    """
    from statistics import NormalDist

    nb = two_stage(groups, stat, level=level, n_boot=n_boot, seed=seed, compiles=False)
    se_img = float(np.nanstd(nb["ziehungen"], ddof=1))
    se_c2, jk = 0.0, []
    for g, (E, _) in enumerate(groups):
        k = E.shape[1]
        vals = []
        for i in range(k):
            parts = []
            for h, (Eh, Sh) in enumerate(groups):
                w = np.ones(Eh.shape[1])
                if h == g:
                    w[i] = 0.0
                parts.append(e_s(Eh, Sh, w))
            vals.append(stat(parts))
        vals = np.array(vals)
        jk.append(vals)
        se_c2 += (k - 1) / k * np.sum((vals - vals.mean()) ** 2)
    se = float(np.sqrt(se_img ** 2 + se_c2))
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    est = nb["wert"]
    p = 2 * (1 - NormalDist().cdf(abs(est) / se)) if se > 0 else 0.0
    return {"wert": est, "ki_unten": est - z * se, "ki_oben": est + z * se, "niveau": level, "p": float(p),
            "se_bilder": se_img, "se_compiles": float(np.sqrt(se_c2)), "jackknife": jk}


def pigeonhole_ci(groups: list[tuple[np.ndarray, np.ndarray]], stat: Callable, level: float = LEVEL_MAIN,
                  n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """KI = Schätzwert ± z · SE, SE aus dem Pigeonhole-Bootstrap (Bilder und Compiles getrennt mit
    Zurücklegen; Owen 2007, Ann. Appl. Stat. 1(2), doi:10.1214/07-AOAS122).

    Entschieden 24./25.11.2026 (Auswertungsplan Abschn. 12): Die Ziehungen liefern nur die Streuung,
    nicht das Zentrum – Perzentil-Intervalle sind bei dieser nichtlinearen Statistik verschoben
    (``two_stage``). Für Mittelwerte ist die SE nach Owen leicht konservativ.
    """
    from statistics import NormalDist

    r = two_stage(groups, stat, level=level, n_boot=n_boot, seed=seed, compiles=True)
    d = r["ziehungen"]
    se = float(np.nanstd(d, ddof=1))
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    est = r["wert"]
    p = 2 * (1 - NormalDist().cdf(abs(est) / se)) if se > 0 else 0.0
    return {"wert": est, "ki_unten": est - z * se, "ki_oben": est + z * se, "niveau": level, "p": float(p),
            "se": se, "zentrum_ziehungen": float(np.nanmean(d)), "ziehungen": d}


# --------------------------------------------------------------------------- mehrere Matrizen (TF2, FF-2, TF3)

def weighted_rows(M: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Zeilenmittel einer Matrix [N, K] mit Compile-Gewichten w; NaN = fehlend."""
    m = ~np.isnan(M)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.where(m, M, 0.0) @ w) / (m @ w)


def pigeonhole_matrices(mats: list[np.ndarray], stat: Callable, level: float = 0.95,
                        n_boot: int = N_BOOT, seed: int = SEED, compiles: bool = True) -> dict:
    """KI = Schätzwert ± z · SE für eine Statistik über mehrere Bild × Compile-Matrizen.

    Alle Matrizen [N, K] teilen Bilder und Compiles (z. B. Aktivierungsabstand und CAM-Abstand
    desselben Compiles). Je Ziehung: Bilder und Compiles mit Zurücklegen (Pigeonhole, Owen 2007),
    dieselben Gewichte für alle Matrizen; ``stat(list[vektor je Matrix]) -> float`` auf den
    gewichteten Zeilenmitteln. ``compiles=False`` = nur Bilder. Wie ``pigeonhole_ci`` liefern die
    Ziehungen nur die SE.
    """
    from statistics import NormalDist

    rng = np.random.default_rng(seed)
    n, k = mats[0].shape
    ones = np.ones(k)
    est = float(stat([weighted_rows(M, ones) for M in mats]))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        w = np.bincount(rng.integers(0, k, k), minlength=k).astype(float) if compiles else ones
        draws[b] = stat([weighted_rows(M[idx], w) for M in mats])
    se = float(np.nanstd(draws, ddof=1))
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    return {"wert": est, "ki_unten": est - z * se, "ki_oben": est + z * se, "niveau": level, "se": se,
            "zentrum_ziehungen": float(np.nanmean(draws))}


def spearman_rows(parts) -> float:
    """Spearman-Korrelation zweier Vektoren (NaN-Paare ausgelassen)."""
    from .metrics import spearman
    a, b = parts
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(spearman(a[ok], b[ok]))
