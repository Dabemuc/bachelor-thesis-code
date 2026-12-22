#!/usr/bin/env python3
"""Erzeugt die Configs für den Zusatztest „Finetuning nur auf den Logits“ unter configs/ftlogits/.

    python scripts/make_ftlogits_configs.py

Hintergrund (22.12.2026): Das Finetuning des DFC nimmt ohne Angabe alle Endknoten als Ziel
(hailo_model_optimization/algorithms/finetune/qft.py, get_default_loss_layers). Im Kern sind das
Logits UND Feature-Map, also auch die CAM-Schicht; bestätigt an den Compile-Logs aller 20
Kern-Compiles (ResNet18: conv20 + fc1, MobileNetV3: conv31 + fc18). Hier zählt nur die
Logit-Schicht. Die Feature-Map bleibt Ausgang.

Jede Config ist identisch zur Kern-Config bis auf name, hef, model_script und notes; das wird geprüft.
"""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"resnet18": "fc1", "mobilenet_v3_large": "fc18"}  # Logit-Schicht laut Kern-Logs
K = 5
SCRIPT = "post_quantization_optimization(finetune, policy=enabled, loss_layer_names=[{layer}])"

out = ROOT / "configs" / "ftlogits"
out.mkdir(parents=True, exist_ok=True)
for model, layer in MODELS.items():
    script = SCRIPT.format(layer=layer)
    for k in range(1, K + 1):
        src = ROOT / "configs" / "kern" / f"{model}_int8_lvl2_k{k:02d}.yaml"
        s = src.read_text(encoding="utf-8")
        ref = yaml.safe_load(s)
        n = f"{model}_int8_lvl2_ftlogits_k{k:02d}"
        b = s[s.index("name:"):]
        for pat, rep in [
            (r"^name: .*\n", f"name: {n}\n"),
            (r"^hef: .*\n", f"hef: {n}/{model}.hef\n"),
            (r"^optimization_level: 2\n", f'optimization_level: 2\nmodel_script:\n  - "{script}"\n'),
            (r"^notes: .*\n?", f'notes: "Zusatztest (explorativ): Finetune-Ziel nur Logits, Compile {k}/{K}"\n'),
        ]:
            b, cnt = re.subn(pat, lambda _m, r=rep: r, b, flags=re.M)
            assert cnt == 1, (src, pat, cnt)
        head = (f"# Zusatztest Finetune-Ziel, Compile {k} von {K} – erzeugt mit scripts/make_ftlogits_configs.py.\n"
                f"# Identisch zu configs/kern/{src.name}, aber das Finetuning (Stufe 2) hat nur die Logits als Ziel.\n"
                f"# Nach dem Compile prüfen: python3 scripts/check_finetune_targets.py\n")
        dst = out / f"{n}.yaml"
        dst.write_text(head + b, encoding="utf-8")
        c = yaml.safe_load(dst.read_text(encoding="utf-8"))
        diff = {key for key in set(ref) | set(c) if ref.get(key) != c.get(key)}
        assert diff == {"name", "hef", "model_script", "notes"}, (dst, diff)
    print(f"{model}: {K} Configs geprüft")
