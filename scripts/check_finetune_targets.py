#!/usr/bin/env python3
"""Zeigt je Compile, welche Schichten das Finetuning des DFC als Ziel hatte – dort ausführen, wo artifacts/ liegt:

    python3 scripts/check_finetune_targets.py            # alle *_kNN (Kern und ftlogits)
    python3 scripts/check_finetune_targets.py ftlogits   # nur Namen mit diesem Muster

Quelle ist artifacts/<name>/compile.log: Der DFC gibt beim Training je Ziel eine Kennzahl
„_distill_loss_<Schicht>“ aus (hailo_model_optimization/acceleras/model/distiller.py).
Configs mit „ftlogits“ müssen genau die Logit-Schicht zeigen (ResNet18 fc1, MobileNetV3 fc18), sonst Exit-Code 1. Das ist nötig,
weil der DFC bei unbekanntem Schichtnamen nur warnt und wieder die Voreinstellung verwendet.
Liest nur, ändert nichts.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGITS = {"resnet18": "fc1", "mobilenet_v3_large": "fc18"}
pattern = sys.argv[1] if len(sys.argv) > 1 else ""
bad = n = 0
for d in sorted((ROOT / "artifacts").glob("*_k[0-9][0-9]")):
    if pattern not in d.name:
        continue
    n += 1
    log = d / "compile.log"
    if not log.exists():
        print(f"{d.name}\tkein compile.log")
        bad += "ftlogits" in d.name
        continue
    t = log.read_text(encoding="utf-8", errors="replace")
    t = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", t)
    targets = {x.rstrip("/").split("/")[-1] for x in re.findall(r"_distill_loss_([\w/.\-]+)", t)}
    size = sorted(set(re.findall(r"Using dataset with (\d+) entries for finetune", t)))
    miss = "could not be found in scope" in t or "were found in the hn" in t
    status = ""
    if "ftlogits" in d.name:
        want = LOGITS.get(d.name.split("_int8_")[0])
        ok = targets == {want} and not miss
        status = "OK" if ok else f"FEHLER: erwartet genau {want}"
        bad += not ok
    print(f"{d.name}\tZiele: {', '.join(sorted(targets)) or 'nicht im Log'}\tBilder: {'/'.join(size) or '?'}\t{status}")
print(f"\n{n} Compile-Ordner geprüft, {bad} Problem(e)")
sys.exit(1 if bad or not n else 0)
