"""E5: Finetune-Ziel nur Logits (Notebook ``10_finetune_ziel``), explorativ, 22./23.12.2026.

Vergleich der Compiles ``*_ftlogits_kNN`` (Finetuning nur auf der Logit-Schicht) mit den Kern-Compiles,
nur Emulator, 5000er-Teilmenge. Extraktion und Kartenvergleich mit den Funktionen des Kerns. Eigener
Cache ``auswertung_cache/ftlogits/``, damit ``kern`` die Läufe nicht als Kern-Quellen einliest.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import kern
from .maps import pairwise_cc, pairwise_iou, unit_maps

CACHE = kern.CACHE_DIR / "ftlogits"
K = 5
_NAME = re.compile(r"^(?P<model>.+)_int8_lvl2_ftlogits_k(?P<k>\d\d)$")


def inventory(results: Path = kern.RESULTS_DIR) -> pd.DataFrame:
    """Eine Zeile je Emulator-Block des Zusatztests."""
    rows = []
    for meta in sorted(Path(results).glob("*_ftlogits_k*_emu_quantized/meta.json")):
        m = json.loads(meta.read_text(encoding="utf-8"))
        hit = _NAME.match(m["config"]["name"])
        if not hit or not (meta.parent / "consistency.npz").exists():
            continue
        cm = (m.get("hef") or {}).get("compile_meta") or {}
        rows.append({"model": hit["model"], "source": f"emu_k{hit['k']}", "k": int(hit["k"]), "role": m["role"],
                     "run": meta.parent.name, "path": str(meta.parent), "offset": int(m.get("offset") or 0),
                     "n": int(m["n_images"]), "subset": m["config"]["subset"], "commit": m["git"]["commit"][:7],
                     "dirty": bool(m["git"]["dirty"]), "hef_sha": m["hef"]["sha256"][:12],
                     "model_script": " ".join(cm.get("model_script", [])).split("loss_layer_names=")[-1]})
    return pd.DataFrame(rows).sort_values(["model", "source", "offset"]).reset_index(drop=True)


def extract(inv: pd.DataFrame, cache: Path = CACHE, kern_cache: Path = kern.CACHE_DIR, n_jobs: int = 2, log=print) -> None:
    """Karten und Ausgaben je Compile wie im Kern (``kern._extract_block``); Vorhandenes wird übersprungen."""
    jobs = [(r, str(cache), str(Path(kern_cache) / r["model"] / "fp32.npz")) for r in inv.to_dict("records")]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            for f in [ex.submit(kern._extract_block, *j) for j in jobs]:
                log(f.result())
    else:
        for j in jobs:
            log(kern._extract_block(*j))
    ids = kern._list_ids(kern.KernSpec().list_teil)
    for (model, source), _ in inv.groupby(["model", "source"]):
        kern._merge_source(inv, Path(cache), model, source, ids)


def _iou_chunk(args) -> np.ndarray:
    ref, raw, empty, cam = args
    out = np.full(raw.shape[:2], np.nan)
    for n in range(len(ref)):
        leer = np.r_[ref[n].max() <= 0 if cam == "grad" else False, empty[n]]
        x = unit_maps(np.concatenate([ref[n][None], raw[n]]), leer)
        if cam == "eig":                                 # am Vorzeichen der FP32-Karte ausrichten
            flip = np.r_[False, pairwise_cc(x)[0, 1:] < 0]
            x = np.where(flip[:, None], 1.0 - x, x)
        out[n] = np.where(leer[1:] | leer[0], np.nan, pairwise_iou(x, 0.15)[0, 1:])
    return out


def iou_fp32(model: str, cam: str, cache: Path = CACHE, k: int = K, kern_cache: Path = kern.CACHE_DIR,
             n_jobs: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(ids, E [N, k]): Top-15-%-IoU FP32 ↔ Compile, Regeln wie im Kern. ``cam`` = eig | grad."""
    src = [kern.load_source(cache, model, f"emu_k{i:02d}") for i in range(1, k + 1)]
    ids = src[0]["ids"]
    fp = kern.load_source(kern_cache, model, "fp32")
    pos = {i: n for n, i in enumerate(fp["ids"])}
    ref = fp[f"{cam}_raw"][[pos[i] for i in ids]]
    raw = np.stack([s[f"{cam}_raw"] for s in src], axis=1)
    empty = np.stack([s["grad_empty"] if cam == "grad" else np.zeros(len(ids), bool) for s in src], axis=1)
    jobs = [(ref[i:i + 250], raw[i:i + 250], empty[i:i + 250], cam) for i in range(0, len(ids), 250)]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            return ids, np.concatenate(list(ex.map(_iou_chunk, jobs)))
    return ids, np.concatenate([_iou_chunk(j) for j in jobs])
