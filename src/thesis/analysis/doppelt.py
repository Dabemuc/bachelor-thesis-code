"""Doppelte Compiles im Kern (Notebook ``09_doppelte_compiles``), explorativ, 23.12.2026.

Zwei Compiles können verschiedene HEF-Hashes haben und trotzdem numerisch gleich rechnen. Hier wird
deshalb über die Ausgaben verglichen, und die Kennzahlen aus 02 bis 06 werden ohne die Doppel
wiederholt. Statistik unverändert aus ``stats`` (Pigeonhole-SE, Schätzwert ± z · SE).
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import ff1, ff2, kern, robustheit, stats, tf2, tf3

VERGLEICH = ("top1", "logit_cos", "p_t", "eig_raw")   # je Bild gespeicherte Ausgaben einer Quelle


def gruppen(model: str, prefix: str, k: int = 10, cache: Path = kern.CACHE_DIR) -> list[list[int]]:
    """Compiles mit exakt gleichen Ausgaben auf allen Bildern, z. B. [[1], [2], …, [4, 10]]."""
    out: list[tuple[dict, list[int]]] = []
    for i in range(1, k + 1):
        d = kern.load_source(cache, model, f"{prefix}{i:02d}")
        d = {q: d[q] for q in VERGLEICH}
        for ref, g in out:
            if all(np.array_equal(ref[q], d[q]) for q in VERGLEICH):
                g.append(i)
                break
        else:
            out.append((d, [i]))
    return [g for _, g in out]


ROHDATEN = {"Logits": "logits.npz", "Feature-Maps": "features.npz", "Gradienten": "gradients.npz"}


def _sha_block(path: str) -> dict:
    """SHA-256 der entpackten Arrays (samt Bild-IDs) eines Laufs, stückweise gelesen."""
    out = {}
    for name, datei in ROHDATEN.items():
        f = Path(path) / datei
        if not f.exists():                               # der Chip liefert keine Gradienten
            continue
        h = hashlib.sha256()
        with zipfile.ZipFile(f) as z:
            for array in sorted(z.namelist()):
                h.update(array.encode())
                with z.open(array) as strom:
                    while stueck := strom.read(1 << 22):
                        h.update(stueck)
        out[name] = h.hexdigest()
    return out


def rohdaten_hashes(inv: pd.DataFrame, datei: Path, n_jobs: int = 4) -> pd.DataFrame:
    """Eine Zeile je Lauf × Rohdatenart mit SHA-256; vorhandene Datei wird geladen.

    ``inv`` braucht die Spalten satz, model, quelle, k, offset, n, run, path.
    """
    datei = Path(datei)
    if not datei.exists():
        with ProcessPoolExecutor(n_jobs) as ex:
            hashes = list(ex.map(_sha_block, inv.path))
        keys = ("satz", "model", "quelle", "k", "offset", "n", "run")
        rows = [{**{q: r[q] for q in keys}, "daten": name, "sha256": sha}
                for r, h in zip(inv.to_dict("records"), hashes) for name, sha in h.items()]
        datei.parent.mkdir(parents=True, exist_ok=True)
        datei.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    r = pd.DataFrame(json.loads(datei.read_text(encoding="utf-8")))
    if set(r.run) != set(inv.run):
        raise ValueError(f"{datei} passt nicht zum Inventar, bitte löschen und neu rechnen")
    return r


def bitgleiche_gruppen(r: pd.DataFrame) -> pd.DataFrame:
    """Compiles mit in allen Blöcken gleichen Hashes, je Satz × Modell × Quelle × Rohdatenart."""
    rows = []
    for key, g in r.groupby(["satz", "model", "quelle", "daten"], sort=False):
        je = {int(k): tuple(d.sort_values("offset")[["offset", "n", "sha256"]].itertuples(index=False, name=None))
              for k, d in g.groupby("k")}
        if len({tuple(b[:2] for b in v) for v in je.values()}) != 1:
            raise ValueError(f"{key}: Blockeinteilung unterscheidet sich zwischen den Compiles")
        gruppen_: dict[tuple, list[int]] = {}
        for k, v in je.items():
            gruppen_.setdefault(v, []).append(k)
        rows.append({**dict(zip(("satz", "model", "quelle", "daten"), key)), "Bilder": int(sum(b[1] for b in next(iter(je.values())))),
                     "Compiles": len(je), "verschiedene": len(gruppen_),
                     "bitgleich": [x for x in gruppen_.values() if len(x) > 1] or "–"})
    return pd.DataFrame(rows)


def ohne(E: np.ndarray, S: np.ndarray, raus: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """E [N, K] und S [N, P] ohne die Compiles ``raus`` (Nummern ab 1)."""
    k = E.shape[1]
    weg = {r - 1 for r in raus}
    return (E[:, [i for i in range(k) if i not in weg]],
            S[:, [n for n, (a, b) in enumerate(stats.pair_list(k)) if a not in weg and b not in weg]])


def spalten_ohne(M: np.ndarray, raus: list[int]) -> np.ndarray:
    return np.delete(M, [r - 1 for r in raus], axis=1)


def median_of(parts) -> float:
    return float(np.nanmedian(parts[0]))


def haupt_jobs(V: dict[str, pd.DataFrame], model: str, raus: list[int]) -> list[dict]:
    """Jobs aus ``robustheit.jobs`` (Hauptmaß + Varianten), bei ``model`` ohne die Compiles ``raus``.

    Zeilen, an denen ``model`` nicht beteiligt ist, entfallen; das andere Modell behält alle Compiles.
    """
    out = []
    for j in robustheit.jobs(V, kern.MODELS):
        if j["art"] == "e − s":
            if j["model"] != model:
                continue
            groups = [ohne(*j["groups"][0], raus)]
        else:
            groups = [ohne(E, S, raus) if m == model else (E, S) for m, (E, S) in zip(kern.MODELS, j["groups"])]
        out.append({**j, "groups": groups, "ersetzt_E_S": None})
    return out


def neben_jobs(v: pd.DataFrame, model: str, raus: list[int], cache: Path = kern.CACHE_DIR) -> list[dict]:
    """Kennzahlen aus 03 (TF2), 04 (FF-2) und 05 (Accuracy, TF3), je mit allen Compiles und ohne ``raus``."""
    q = tf3.load_quellen(model, cache)
    ids = tf2.teil_ids(v)
    ids48, _, E, S = ff1.matrices(v, "Eigen-CAM")
    G, S5 = tf2.pair_matrix(v, ids), tf2.restrict(ids48, S, ids)
    akt = tf2.aktivierung(model, ids, cache=cache)
    C, D = ff2.fp32_matrix(v, ids, "chip_k"), ff2.fp32_matrix(v, ids, "emu_k")
    acc = tf3.matrix(q, ids48, "chip_k", "top1_ok") - tf3.fp32(q, ids48, "top1_ok")[:, None]
    m = [  # (Frage, Kennzahl, Art, Statistik, Matrizen)
        ("TF2", "rel. Aktivierungsfehler, Median", "mat", median_of, [akt["rel_err"]]),
        ("TF2", "g Median (Emulator ↔ Chip)", "mat", median_of, [G]),
        ("TF2", "Median(g − s)", "e_s", None, (G, S5)),
        ("TF2", "Spearman rel_err ↔ 1 − g", "mat", stats.spearman_rows, [akt["rel_err"], 1.0 - G]),
        ("FF-2", "Median(c − d)", "mat", ff2.median_diff, [C, D]),
        ("FF-2", "Spearman c ↔ d", "mat", stats.spearman_rows, [C, D]),
        ("Accuracy", "Δ Top-1 Chip − FP32", "mat", tf3.mean_of, [acc]),
    ]
    for vf, prefix in (("Eigen-CAM", "chip_k"), ("Grad-CAM", "emu_k")):
        i, _, Ev, _ = ff1.matrices(v, vf)
        O = 1.0 - tf3.matrix(q, i, prefix, "logit_cos")
        T = (tf3.matrix(q, i, prefix, "top1") != tf3.fp32(q, i, "top1")[:, None]).astype(float)
        m += [("TF3", f"{vf}: Spearman 1 − Logit-Cos ↔ 1 − e", "mat", stats.spearman_rows, [O, 1.0 - Ev]),
              ("TF3", f"{vf}: Median(e) ohne − mit Top-1-Wechsel", "mat", tf3.group_diff, [Ev, T])]
    out = []
    for frage, kennzahl, art, stat, mats in m:
        for name, r in (("alle", []), ("ohne Doppel", raus)):
            x = [ohne(*mats, r)] if art == "e_s" else [spalten_ohne(M, r) for M in mats]
            out.append({"frage": frage, "kennzahl": kennzahl, "compiles": name, "art": art, "stat": stat, "mats": x})
    return out


def _rechne(job: dict) -> dict:
    if job["art"] == "e_s":                              # Median(E-Seite − S-Seite), z. B. g − s in TF2
        r = stats.pigeonhole_ci(job["mats"], stats.median_e_minus_s, level=0.95)
    else:
        r = stats.pigeonhole_matrices(job["mats"], job["stat"])
    return {"Frage": job["frage"], "Kennzahl": job["kennzahl"], "Compiles": job["compiles"],
            "Wert": r["wert"], "KI unten": r["ki_unten"], "KI oben": r["ki_oben"]}


def rechne_alle(jobs: list[dict], datei: Path, n_jobs: int = 4) -> pd.DataFrame:
    """Rechnet die Jobs parallel und speichert sie als JSON; vorhandene Datei wird geladen."""
    datei = Path(datei)
    if not datei.exists():
        if n_jobs > 1:
            with ProcessPoolExecutor(n_jobs) as ex:
                rows = list(ex.map(_rechne, jobs))
        else:
            rows = [_rechne(j) for j in jobs]
        datei.parent.mkdir(parents=True, exist_ok=True)
        datei.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return pd.DataFrame(json.loads(datei.read_text(encoding="utf-8")))
