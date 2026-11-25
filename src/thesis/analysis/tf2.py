"""Daten für TF2 (Notebook ``03_tf2_emulator_chip``): Emulator ↔ Chip desselben Compiles.

TF2 (Exposé V2): „Wie groß ist die Abweichung zwischen Schattenmodell und realer NPU auf Ebene der
Zwischenaktivierungen, und wie stark schlägt sie in die daraus berechneten CAMs durch?“
Schattenmodell = DFC-Emulator (``runner.infer``). Nur Eigen-CAM (der Chip liefert keine Gradienten),
an FP32 ausgerichtet wie in FF-1 (Auswertungsplan Abschn. 12). Beschreibend, KI 95 %.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import ff1, kern

AKT = ("rel_err", "cos", "frac_equal")


def teil_ids(v: pd.DataFrame) -> np.ndarray:
    return np.sort(v[(v.cam == "eig") & (v.a == "fp32") & v.b.str.startswith("emu_")].image_id.unique())


def pair_matrix(v: pd.DataFrame, ids: np.ndarray, col: str = "iou15_al", k: int = 10,
                a_prefix: str = "chip_k", b_prefix: str = "emu_k") -> np.ndarray:
    """[N, K]: Metrik zwischen ``a_prefix``NN und ``b_prefix``NN desselben Compiles, Eigen-CAM."""
    cols = []
    for i in range(1, k + 1):
        d = v[(v.cam == "eig") & (v.a == f"{a_prefix}{i:02d}") & (v.b == f"{b_prefix}{i:02d}")]
        cols.append(d.set_index("image_id")[col].reindex(ids).to_numpy(float))
    return np.stack(cols, axis=1)


def restrict(ids_all: np.ndarray, M: np.ndarray, ids: np.ndarray) -> np.ndarray:
    pos = {i: n for n, i in enumerate(ids_all)}
    return M[np.array([pos[i] for i in ids])]


def aktivierung(model: str, ids: np.ndarray, k: int = 10, cache: Path = kern.CACHE_DIR) -> dict[str, np.ndarray]:
    """Je Maß [N, K] für die Teilmenge (Emulator-Lauf ``emu_kNN`` ↔ Chip ``chip_kNN``)."""
    a = pd.read_parquet(Path(cache) / "tabellen" / f"aktivierung_{model}.parquet")
    out = {}
    for m in AKT:
        cols = [a[a.source == f"emu_k{i:02d}"].set_index("ids")[m].reindex(ids).to_numpy(float)
                for i in range(1, k + 1)]
        out[m] = np.stack(cols, axis=1)
    return out


def aktivierung_voll(model: str, cache: Path = kern.CACHE_DIR) -> pd.DataFrame:
    a = pd.read_parquet(Path(cache) / "tabellen" / f"aktivierung_{model}.parquet")
    return a[a.source == "emuvoll_k01"]


def top1_matrix(model: str, ids: np.ndarray, prefix: str, k: int = 10, cache: Path = kern.CACHE_DIR) -> np.ndarray:
    q = pd.read_parquet(Path(cache) / "tabellen" / f"quellen_{model}.parquet", columns=["source", "image_id", "top1"])
    cols = [q[q.source == f"{prefix}{i:02d}"].set_index("image_id").top1.reindex(ids).to_numpy(float)
            for i in range(1, k + 1)]
    return np.stack(cols, axis=1)


def fp32_top1(model: str, ids: np.ndarray, cache: Path = kern.CACHE_DIR) -> np.ndarray:
    q = pd.read_parquet(Path(cache) / "tabellen" / f"quellen_{model}.parquet", columns=["source", "image_id", "top1"])
    return q[q.source == "fp32"].set_index("image_id").top1.reindex(ids).to_numpy(float)


__all__ = ["AKT", "teil_ids", "pair_matrix", "restrict", "aktivierung", "aktivierung_voll", "top1_matrix",
           "fp32_top1", "ff1"]
