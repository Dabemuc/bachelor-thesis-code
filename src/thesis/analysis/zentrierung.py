"""Eigen-CAM ohne Zentrierung (Notebook ``11_eigencam_zentrierung``), Sensitivitätsanalyse, 25.12.2026.

Die Hauptauswertung zieht vor der SVD je Kanal den Mittelwert ab, Muhammad & Yeasin 2020 (Gl. 2–3)
beschreiben das nicht. Hier wird nur dieser Schritt weggelassen (``first_pc_projection(center=False)``),
alles andere bleibt: Orientierung über die Aktivierungsenergie, Skalierung, Ausrichtung an FP32,
Maße und Statistik laufen durch die Funktionen des Kerns.

Umfang wie FF-1 Eigen-CAM: FP32 und zehn Chip-Compiles je Modell, 48 000 Bilder. Eigener Cache
``auswertung_cache/zentrierung/``, die Zwischendateien des Kerns werden nur gelesen.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import ff1, kern, robustheit
from .eigencam import first_pc_projection
from .maps import pairwise_cc, pairwise_iou, unit_maps

CACHE = kern.CACHE_DIR / "zentrierung"
OHNE = "Eigen-CAM ohne Zentrierung"


def inventory(spec: kern.KernSpec = kern.KernSpec()) -> pd.DataFrame:
    """Kern-Blöcke, die FF-1 Eigen-CAM braucht: FP32 und Chip auf der vollen Liste."""
    inv = kern.inventory(spec)
    return inv[(inv.source == "fp32") | inv.source.str.startswith("chip_")].reset_index(drop=True)


def pruefe_extraktion(inv: pd.DataFrame, n: int = 100, kern_cache: Path = kern.CACHE_DIR) -> pd.DataFrame:
    """Mit Zentrierung muss derselbe Weg die gespeicherten Kern-Karten liefern (erste ``n`` Bilder)."""
    zeilen = []
    for (model, source), g in inv[inv.source.isin(["fp32", "chip_k01"])].groupby(["model", "source"]):
        with np.load(Path(g.sort_values("offset").path.iloc[0]) / "features.npz") as z:
            ids, feats = z["ids"][:n], z["features"][:n]
        k = kern.load_source(kern_cache, model, source)
        neu = np.stack([first_pc_projection(f) for f in feats])
        zeilen.append({"model": model, "source": source, "Bilder": len(ids),
                       "gleiche IDs": bool((k["ids"][:n] == ids).all()),
                       "max. Abweichung": float(np.abs(neu - k["eig_raw"][:n]).max()),
                       "max. Betrag": float(np.abs(neu).max())})
    return pd.DataFrame(zeilen)


def _extract_block(run: str, path: str, cache: str) -> str:
    out = Path(cache) / "blocks" / f"{run}.npz"
    if out.exists():
        return f"übersprungen {run}"
    t0 = time.time()
    with np.load(Path(path) / "features.npz") as z:
        ids, feats = z["ids"], z["features"]
    raw = np.stack([first_pc_projection(f, center=False) for f in feats]).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, eig_raw=raw)
    tmp.rename(out)
    return f"fertig {run} ({time.time() - t0:.0f} s)"


def extract(inv: pd.DataFrame, cache: Path = CACHE, kern_cache: Path = kern.CACHE_DIR, n_jobs: int = 2,
            log=print) -> None:
    """7×7-Karten ohne Zentrierung je Quelle; Vorhandenes wird übersprungen.

    ``n_jobs``: Speicher je Prozess bis ≈ 3 GB (MobileNetV3-Block), wie ``kern.extract_all``.
    """
    with ProcessPoolExecutor(n_jobs) as ex:
        for f in [ex.submit(_extract_block, r.run, r.path, str(cache)) for r in inv.itertuples()]:
            log(f.result())
    for (model, source), g in inv.groupby(["model", "source"]):
        out = Path(cache) / model / f"{source}.npz"
        if out.exists():
            continue
        teile = [dict(np.load(Path(cache) / "blocks" / f"{r}.npz")) for r in g.sort_values("offset").run]
        ids = np.concatenate([t["ids"] for t in teile])
        if not (ids == kern.load_source(kern_cache, model, "fp32")["ids"]).all():
            raise ValueError(f"{model}/{source}: Bild-IDs ≠ Kern")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, ids=ids, eig_raw=np.concatenate([t["eig_raw"] for t in teile]))


def vergleiche(model: str, cache: Path = CACHE, n_jobs: int = 4, log=print) -> pd.DataFrame:
    """Vergleichstabelle wie im Kern (FP32 ↔ Chip und Chip ↔ Chip), einmal gerechnet und gespeichert."""
    datei = Path(cache) / "tabellen" / f"vergleiche_{model}.parquet"
    if not datei.exists():
        datei.parent.mkdir(parents=True, exist_ok=True)
        kern.vergleiche_table(Path(cache), model, n_jobs=n_jobs, with_rank=False, log=log).to_parquet(datei)
    return ff1.load_vergleiche(model, cache)


def jobs(V: dict[str, dict[str, pd.DataFrame]]) -> list[dict]:
    """Die drei Eigen-CAM-Hauptaussagen je Variante, im Format von ``robustheit``.

    ``V`` = {Variante: {Modell: Vergleichstabelle}}; die Hauptauswertung heißt ``robustheit.HAUPT``.
    """
    out = []
    m1, m2 = kern.MODELS
    for var, je_modell in V.items():
        mats = {m: ff1.matrices(je_modell[m], "Eigen-CAM") for m in (m1, m2)}
        basis = {"variante": var, "verfahren": "Eigen-CAM", "spalte": "iou15_al", "leer_als_null": False}
        for m in (m1, m2):
            out.append({**basis, "art": "e − s", "model": m, "groups": [mats[m][2:]]})
        if not (mats[m1][0] == mats[m2][0]).all():
            raise ValueError("Modellvergleich braucht dieselben Bilder")
        out.append({**basis, "art": "Δ Median(e)", "model": f"{m1} − {m2}", "groups": [mats[m1][2:], mats[m2][2:]]})
    return out


def flips(v: pd.DataFrame) -> dict:
    """Vorzeichenwechsel FP32 ↔ Chip (CC < 0): Anteil der Bild-Compile-Paare und Spannweite je Compile."""
    d = v[(v.cam == "eig") & (v.a == "fp32") & v.b.str.startswith("chip_")]
    je = d.assign(flip=d.cc < 0).groupby("b").flip.mean()
    return {"Anteil Paare": float(je.mean()), "je Compile min": float(je.min()), "je Compile max": float(je.max())}


def _karten_chunk(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty((len(a), 2))
    for n in range(len(a)):
        x = unit_maps(np.stack([a[n], b[n]]))
        out[n] = pairwise_iou(x, 0.15)[0, 1], pairwise_cc(x)[0, 1]
    return out


def varianten_iou(model: str, cache: Path = CACHE, kern_cache: Path = kern.CACHE_DIR, n_jobs: int = 4) -> np.ndarray:
    """[N, 2]: Top-15-%-IoU und CC je Bild zwischen FP32-Karte mit und ohne Zentrierung (nicht ausgerichtet)."""
    a = kern.load_source(kern_cache, model, "fp32")
    b = kern.load_source(cache, model, "fp32")
    assert (a["ids"] == b["ids"]).all()
    teile = np.array_split(np.arange(len(a["ids"])), 48)
    with ProcessPoolExecutor(n_jobs) as ex:
        return np.concatenate(list(ex.map(_karten_chunk, [a["eig_raw"][t] for t in teile],
                                          [b["eig_raw"][t] for t in teile])))


def rechne(job_list: list[dict], cache: Path = CACHE, n_jobs: int = 4) -> pd.DataFrame:
    """Statistik wie in ``06_robustheit`` (Pigeonhole-SE, 99,2 %, gleicher Seed) und Abgleich der Aussagen."""
    return robustheit.vergleich_mit_haupt(
        robustheit.rechne_alle(job_list, Path(cache) / "ergebnisse.json", n_jobs=n_jobs))
