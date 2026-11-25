"""Daten für FF-2 (Notebook ``04_ff2_drift``): Drift Chip gegen Drift Emulator.

FF Teil 2 (Exposé V2): „… wie verhält sich der hardware-real gemessene Drift zu dem in
Software-Simulation vorhergesagten?“ Simulation = DFC-Emulator desselben Compiles (Abweichung vom
Exposé, Auswertungsplan 1.1). Je Bild gepaart: IoU(FP32, Chipᵢ) gegen IoU(FP32, Emuᵢ), Eigen-CAM an
FP32 ausgerichtet, Teilmenge 5 000. Beschreibend, KI 95 %.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fp32_matrix(v: pd.DataFrame, ids: np.ndarray, prefix: str, col: str = "iou15_al", k: int = 10,
                cam: str = "eig") -> np.ndarray:
    """[N, K]: Metrik FP32 ↔ ``prefix``NN je Compile."""
    cols = []
    for i in range(1, k + 1):
        d = v[(v.cam == cam) & (v.a == "fp32") & (v.b == f"{prefix}{i:02d}")]
        cols.append(d.set_index("image_id")[col].reindex(ids).to_numpy(float))
    return np.stack(cols, axis=1)


def median_diff(parts) -> float:
    """Median der gepaarten Differenz je Bild (Chip − Emulator)."""
    a, b = parts
    return float(np.nanmedian(a - b))


def diff_of_medians(parts) -> float:
    a, b = parts
    return float(np.nanmedian(a) - np.nanmedian(b))


def mean_diff(parts) -> float:
    a, b = parts
    return float(np.nanmean(a - b))
