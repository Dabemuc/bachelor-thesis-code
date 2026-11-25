"""Daten für TF3 und Accuracy (Notebook ``05_tf3_ausgabe_fokus``).

TF3 (Exposé V2): „Wie hängt die Fokusverschiebung mit dem Accuracy-Einbruch zusammen?“
Festlegung (Auswertungsplan Abschn. 7, 24.11.2026): Ausgabeabweichung 1 − Logit-Cosinus (Haupt),
ΔP der FP32-Klasse (Zweit), je Bild über Compiles gemittelt, Spearman mit 1 − e; Ausgabe aus derselben
Quelle wie die CAM (Chip ↔ Eigen-CAM, Emulator ↔ Grad-CAM); Gruppen mit/ohne Top-1-Wechsel
(≥ 1 Compile), strenge Teilmenge gleicher Vorhersagen (alle Compiles = FP32-Top-1). Beschreibend, 95 %.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import kern

QCOLS = ["source", "image_id", "top1", "top1_ok", "top5_ok", "logit_cos", "p_t", "fp32_top1", "sat"]


def load_quellen(model: str, cache: Path = kern.CACHE_DIR) -> pd.DataFrame:
    return pd.read_parquet(Path(cache) / "tabellen" / f"quellen_{model}.parquet", columns=QCOLS)


def matrix(q: pd.DataFrame, ids: np.ndarray, prefix: str, col: str, k: int = 10) -> np.ndarray:
    """[N, K]: Spalte ``col`` der Quellen ``prefix``01 … ``prefix``K in Bildreihenfolge ``ids``."""
    cols = [q[q.source == f"{prefix}{i:02d}"].set_index("image_id")[col].reindex(ids).to_numpy(float)
            for i in range(1, k + 1)]
    return np.stack(cols, axis=1)


def fp32(q: pd.DataFrame, ids: np.ndarray, col: str) -> np.ndarray:
    return q[q.source == "fp32"].set_index("image_id")[col].reindex(ids).to_numpy(float)


def mean_of(parts) -> float:
    return float(np.nanmean(parts[0]))


def group_diff(parts) -> float:
    """Median(e) bei Bildern ohne Top-1-Wechsel − Median(e) mit Wechsel (in ≥ 1 gezogenen Compile)."""
    e, t = parts
    wechsel = t > 0
    return float(np.nanmedian(e[~wechsel]) - np.nanmedian(e[wechsel]))
