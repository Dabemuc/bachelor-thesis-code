"""Robustheitsprüfung der FF-1-Hauptaussagen (Notebook ``06_robustheit``).

Umfang entschieden 04.12.2026 (Daniel; Vault: Zeitplan bis Abgabe, Auswertungsplan Abschn. 11
„Nie abstufen“). Gleiche Hauptaussagen wie in ``02_ff1_effekt`` – Median(e − s) je Modell × Verfahren
und Modellvergleich Δ Median(e) je Verfahren, KI 99,2 % (Bonferroni), SE aus dem
Pigeonhole-Bootstrap (Abschn. 12) –, nur mit geändertem Maß bzw. geänderter Regel:

* ``Top-20 %-IoU``               statt Top-15 % (Vergleich Same Predictions; Abschn. 3)
* ``CC``                         Pearson-CC der ganzen Karte (Zweitmaß; Abschn. 3)
* ``Eigen-CAM ohne Ausrichtung`` Vorzeichen der Hauptkomponente nicht an FP32 ausgerichtet
                                 (sichert die Abweichung vom 24.11. ab; Abschn. 12)
* ``Sättigung als IoU = 0``      Grad-CAM: leere Karten (Logit-Sättigung) werden nicht
                                 ausgeschlossen, sondern jeder Vergleich mit einer leeren Karte
                                 zählt 0 (Abschn. 8 Pkt. 3)

Nicht hier (liegen aus ``02`` vor): KI nur über Bilder, Spannweite der Mediane je Compile.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import ff1, stats

HAUPT = "Hauptmaß (Top-15 %-IoU)"

# Variante -> Verfahren -> (Spalte in vergleiche_*.parquet, leere Karte als 0?)
VARIANTEN: dict[str, dict[str, tuple[str, bool]]] = {
    HAUPT: {"Eigen-CAM": ("iou15_al", False), "Grad-CAM": ("iou15", False)},
    "Top-20 %-IoU": {"Eigen-CAM": ("iou20_al", False), "Grad-CAM": ("iou20", False)},
    "CC": {"Eigen-CAM": ("cc_al", False), "Grad-CAM": ("cc", False)},
    "Eigen-CAM ohne Ausrichtung": {"Eigen-CAM": ("iou15", False)},
    "Sättigung als IoU = 0": {"Grad-CAM": ("iou15", True)},
}

SPALTEN = ("iou15", "iou15_al", "iou20", "iou20_al", "cc", "cc_al")


def matrices(v: pd.DataFrame, verfahren: str, col: str, leer_als_null: bool):
    """Wie ``ff1.matrices``; mit ``leer_als_null`` werden fehlende Werte (leere Grad-CAM-Karten)
    in E und S auf 0 gesetzt. Gibt zusätzlich die Zahl der so ersetzten Werte zurück."""
    ids, src, E, S = ff1.matrices(v, verfahren, col)
    ersetzt = (int(np.isnan(E).sum()), int(np.isnan(S).sum()))
    if leer_als_null:
        E, S = np.nan_to_num(E, nan=0.0), np.nan_to_num(S, nan=0.0)
    return ids, src, E, S, ersetzt


def jobs(V: dict[str, pd.DataFrame], models=("resnet18", "mobilenet_v3_large")) -> list[dict]:
    """Alle Rechnungen als unabhängige Jobs: e − s je Modell × Verfahren, Δ Median(e) je Verfahren."""
    out = []
    for var, cfg in VARIANTEN.items():
        for vf, (col, null) in cfg.items():
            mats = {m: matrices(V[m], vf, col, null) for m in models}
            for m in models:
                ids, src, E, S, ersetzt = mats[m]
                out.append({"variante": var, "verfahren": vf, "art": "e − s", "model": m, "spalte": col,
                            "leer_als_null": null, "ersetzt_E_S": ersetzt, "groups": [(E, S)]})
            (i1, _, E1, S1, _), (i2, _, E2, S2, _) = mats[models[0]], mats[models[1]]
            assert (i1 == i2).all(), "Modellvergleich braucht dieselben Bilder"
            out.append({"variante": var, "verfahren": vf, "art": "Δ Median(e)", "model": f"{models[0]} − {models[1]}",
                        "spalte": col, "leer_als_null": null, "ersetzt_E_S": None,
                        "groups": [(E1, S1), (E2, S2)]})
    return out


def _rechne(job: dict) -> dict:
    groups = job["groups"]
    if job["art"] == "e − s":
        E, S = groups[0]
        e, s = stats.e_s(E, S, np.ones(E.shape[1]))
        ok = ~np.isnan(e) & ~np.isnan(s)
        r = stats.pigeonhole_ci(groups, stats.median_e_minus_s)
        extra = {"n": int(ok.sum()), "Median e": float(np.median(e[ok])), "Median s": float(np.median(s[ok])),
                 "P5 e": float(np.percentile(e[ok], 5)), "Anteil e < s": float(np.mean(e[ok] < s[ok])),
                 "belegt": bool(r["ki_oben"] < 0)}
    else:
        r = stats.pigeonhole_ci(groups, stats.diff_median_e)
        extra = {"n": int(groups[0][0].shape[0]), "belegt": bool(r["ki_unten"] > 0)}
    keys = ("variante", "verfahren", "art", "model", "spalte", "leer_als_null")
    return {**{k: job[k] for k in keys}, "Wert": r["wert"], "KI unten": r["ki_unten"], "KI oben": r["ki_oben"],
            "Niveau": r["niveau"], "SE": r["se"], "Zentrum Ziehungen": r["zentrum_ziehungen"], **extra}


def rechne_alle(job_list: list[dict], datei: Path, n_jobs: int = 4) -> pd.DataFrame:
    """Rechnet alle Jobs (parallel) und speichert das Ergebnis als JSON; liegt die Datei schon vor,
    wird sie geladen (gleicher Seed wie ``stats.SEED`` → reproduzierbar)."""
    datei = Path(datei)
    if datei.exists():
        return pd.DataFrame(json.loads(datei.read_text()))
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            rows = list(ex.map(_rechne, job_list))
    else:
        rows = [_rechne(j) for j in job_list]
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    return pd.DataFrame(rows)


def vergleich_mit_haupt(R: pd.DataFrame) -> pd.DataFrame:
    """Je Zeile: Stimmt die Aussage (belegt ja/nein, Vorzeichen) mit dem Hauptmaß überein?"""
    h = R[R.variante == HAUPT].set_index(["verfahren", "art", "model"])
    out = R.copy()
    key = list(zip(out.verfahren, out.art, out.model))
    out["Hauptmaß Wert"] = [h.loc[k, "Wert"] for k in key]
    out["Hauptmaß belegt"] = [bool(h.loc[k, "belegt"]) for k in key]
    out["gleiche Aussage"] = (out["belegt"] == out["Hauptmaß belegt"]) & \
        (np.sign(out["Wert"]) == np.sign(out["Hauptmaß Wert"]))
    return out
