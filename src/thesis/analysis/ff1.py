"""Daten für FF-1 (Notebook ``02_ff1_effekt``): Effekt- und Streuungsmatrizen, Konsens-Eingaben.

* Eigen-CAM: FP32 ↔ Chip (48 000 Bilder, hardware-real), Spalten ``*_al`` = an FP32 ausgerichtet
  (Hauptauswertung seit 24.11.2026, Auswertungsplan Abschn. 12).
* Grad-CAM: FP32 ↔ Emulator (Teilmenge 5 000), leere Karten = NaN (Ausschluss je Compile, Abschn. 8).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import kern
from .konsens import normalized
from .stats import pair_list

VERFAHREN = {
    "Eigen-CAM": {"cam": "eig", "prefix": "chip_", "col": "iou15_al"},
    "Grad-CAM": {"cam": "grad", "prefix": "emu_", "col": "iou15"},
}


def load_vergleiche(model: str, cache: Path = kern.CACHE_DIR, cols=("iou15", "iou15_al", "cc")) -> pd.DataFrame:
    v = pd.read_parquet(Path(cache) / "tabellen" / f"vergleiche_{model}.parquet",
                        columns=["cam", "a", "b", "image_id", *cols])
    for c in ("cam", "a", "b"):
        v[c] = v[c].astype(str)
    return v


def matrices(v: pd.DataFrame, verfahren: str, col: str | None = None):
    """(ids, sources, E [N, K], S [N, P]) für ein Verfahren; ``col`` überschreibt die Metrik."""
    cfg = VERFAHREN[verfahren]
    col = col or cfg["col"]
    d = v[(v.cam == cfg["cam"]) & v.b.str.startswith(cfg["prefix"])]
    sources = sorted(d[d.a == "fp32"].b.unique())
    eff = d[d.a == "fp32"].pivot(index="image_id", columns="b", values=col)[sources]
    pairs = d[d.a.isin(sources)]
    sp = pairs.pivot(index="image_id", columns=["a", "b"], values=col)
    cols = [(sources[i], sources[j]) for i, j in pair_list(len(sources))]
    sp = sp.reindex(index=eff.index, columns=pd.MultiIndex.from_tuples(cols))
    return eff.index.to_numpy(), sources, eff.to_numpy(float), sp.to_numpy(float)


def konsens_inputs(v: pd.DataFrame, model: str, verfahren: str, ids: np.ndarray, sources: list[str],
                   cache: Path = kern.CACHE_DIR):
    """(r_ref [N,7,7], R [N,K,7,7], valid [N,K]) normiert, Eigen-CAM an FP32 ausgerichtet."""
    cam = VERFAHREN[verfahren]["cam"]
    fp = kern.load_source(cache, model, "fp32")
    pos = {i: n for n, i in enumerate(fp["ids"])}
    sel = np.array([pos[i] for i in ids])
    r_ref = normalized(fp[f"{cam}_raw"][sel], fp[f"{cam}_lo"][sel], fp[f"{cam}_hi"][sel])
    R, valid = [], []
    for s in sources:
        d = kern.load_source(cache, model, s)
        p = {i: n for n, i in enumerate(d["ids"])}
        idx = np.array([p[i] for i in ids])
        r = normalized(d[f"{cam}_raw"][idx], d[f"{cam}_lo"][idx], d[f"{cam}_hi"][idx])
        if cam == "eig":
            cc = v[(v.cam == "eig") & (v.a == "fp32") & (v.b == s)].set_index("image_id").cc.reindex(ids).to_numpy()
            r = np.where((cc < 0)[:, None, None], 1.0 - r, r)       # an FP32 ausrichten
            valid.append(np.ones(len(ids), bool))
        else:
            valid.append(~d["grad_empty"][idx].astype(bool))
        R.append(r)
    return r_ref, np.stack(R, axis=1), np.stack(valid, axis=1)
