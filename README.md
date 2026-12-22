# bachelor-thesis-code

Code zur Bachelorarbeit **„Auswirkungen hardware-realer Quantisierung auf die Erklärbarkeit von
Vision-Classifiern auf Edge-Geräten“** (Hochschule München, Fakultät 07, 2026).

Untersucht wird, ob die INT8-Quantisierung durch die Toolchain des NPU-Herstellers (Hailo-8 auf dem
Raspberry Pi AI HAT+) nicht nur die Accuracy, sondern auch die visuellen Erklärungen (Grad-CAM,
Eigen-CAM) von ResNet18 und MobileNetV3-Large verändert, und wie gut eine Simulation (der Emulator
des Hailo Dataflow Compilers) diesen Drift vorhersagt. Die Ergebnisse stehen in der Arbeit; dieses
Repository enthält Code, Konfigurationen, Bildlisten, die Metadaten aller Messläufe und die
Auswertungs-Notebooks mit ihren Ausgaben.

Nachfolger des Machbarkeits-Prototyps `grad-cam-quant-feasibility` (separates Repository,
Simulation mit Fake-Quantisierung); die Metriken sind von dort übernommen.

## Drei Rechner, ein Repository

| Rechner | Rolle | Paketteil | Einrichtung |
|---|---|---|---|
| **Windows-PC** (x86-64, NVIDIA-GPU) | ONNX → Quantisierung → HEF mit dem Hailo Dataflow Compiler (DFC 3.33.1, in Podman); Emulator (Grad-CAM-Quelle) | `thesis.compile`, `thesis.emulator` | `docker/dfc.Dockerfile`, im Container `pip install -e ".[compile]"` |
| **Raspberry Pi 5 + AI HAT+ 26 TOPS** (Hailo-8, HailoRT 4.23.0) | Inferenz auf dem Chip: Logits + Feature-Map, Latenz, Temperatur | `thesis.edge` | siehe unten |
| **Mac** (Apple Silicon) | ONNX-Export, FP32-Referenz (Logits, Feature-Maps, Gradienten), Auswertung | `thesis.reference`, `thesis.analysis`, `notebooks/` | `uv sync --extra reference --extra analysis` |
| überall | Vorverarbeitung, Bildlisten, Run-Metadaten, Metriken | `thesis.common`, `thesis.analysis` | Basisinstallation |

Der DFC läuft nur auf x86-64, nicht auf ARM (weder auf dem Pi noch auf Apple Silicon).

```
Mac (PyTorch) ── ONNX ──► PC (DFC) ── HEF ──► Pi (HailoRT) ── results/ ──┐
                           └──► PC (Emulator, gleicher Compile) ─ results/ ─┤
Mac (PyTorch, FP32-Referenz) ───────────────────────── results/ ───────────┴─► notebooks/
```

## Regeln, die die Messung gültig halten

1. **Eine Vorverarbeitung** (`thesis/common/preprocess.py`: Resize 256 → CenterCrop 224, uint8)
   für alle Rechner, auch für die FP32-Referenz. Kein `torchvision.transforms`.
2. **Feste Bildlisten** (`data/subsets/*.txt`), einmal erzeugt, nie verändert. Kalibrierbilder sind
   **disjunkt** zu den Auswertungsbildern.
3. **Code per `git pull`** auf alle Rechner. Jeder Lauf schreibt Commit und dirty-Status in `meta.json`.
4. **Der Pi schreibt nur Rohdaten**, ausgewertet wird auf dem Mac (sonst CPU-Last → verfälschte Latenz).
5. **HEF-Ausgänge werden beim Parsen festgelegt** (`end_node_names`): neben den Logits die
   Feature-Map der letzten Faltungsstufe, aus der später Eigen-CAM berechnet wird.

## Daten

ImageNet (ILSVRC2012), Validierungsdatensatz. **Die Bilder sind nicht enthalten** (Nutzungsbedingungen
von ImageNet); sie müssen nach Registrierung auf image-net.org selbst geladen werden. Danach:

```bash
thesis-prepare-imagenet   # Archive aus data/images/imagenet/_archives/ (MD5 geprüft) → data/images/imagenet/val/
```

Bildlisten (`data/subsets/`, Format: `<Pfad>\t<Klassenindex>`):

| Liste | Inhalt |
|---|---|
| `imagenet_calib_2000_seed1.txt` | Kalibrierung + Finetuning des DFC (2 je Klasse); der DFC erhält die ersten 1024 |
| `imagenet_eval_48000.txt` | Auswertung (Rest des Validierungsdatensatzes) |
| `imagenet_eval_strat5000_seed2.txt` | klassengeschichtete Teilmenge der Auswertungsliste (5 je Klasse, Grad-CAM) |

## Hauptuntersuchung reproduzieren

Je Modell 10 Compiles derselben Konfiguration (DFC-Optimierungsstufe 2, Kalibrierung 64 = DFC-Default),
jeder auf Chip und Emulator gemessen.

```bash
# 1) Configs erzeugen (configs/kern/, 20 Stück)
python scripts/make_kern_configs.py

# 2) Mac: ONNX-Export und FP32-Referenzen
thesis-export-onnx resnet18
thesis-export-onnx mobilenet_v3_large
bash scripts/fp32_kern.sh

# 3) Windows-PC, im DFC-Container (GPU, siehe Kommentare in docker/dfc.Dockerfile):
bash scripts/compile_kern.sh
python3 scripts/check_kern_compiles.py      # Hashes, Kontexte, Kalibrierung, SNR prüfen

# 4) Pi (in tmux): Chip-Läufe; parallel auf dem Mac fertige Blöcke abholen
bash scripts/chip_kern.sh
scripts/pull_pi_done.sh --watch             # auf dem Mac

# 5) Windows-PC, im DFC-Container: Emulator (Grad-CAM)
bash scripts/emu_kern.sh subset             # 5000er-Teilmenge, alle 20 Compiles
bash scripts/emu_kern.sh full               # alle 48 000 Bilder, Compile k01 je Modell

# 6) Ergebnisse PC → Mac (bei Bedarf über den Pi)
powershell -ExecutionPolicy Bypass -File scripts\push_results_to_mac.ps1 -Via lee.local
scripts/relay_from_pi.sh pull               # auf dem Mac
```

### Auswertung

```bash
uv run jupyter lab
```

Notebooks in `notebooks/`, in dieser Reihenfolge; die erste Zelle gibt Code-Stand und Plan-Tag aus,
`tabellen_manifest.json` bindet die Zwischentabellen (`auswertung_cache/`, nicht im Git) per Hash daran.

| Notebook | Inhalt |
|---|---|
| `00_daten` | Rohdaten laden, prüfen, Tabellen erzeugen |
| `01_repraesentativitaet` | 5000er-Teilmenge gegen alle 48 000 Bilder |
| `01b_eigencam_vorzeichen` | Vorzeichen der Eigen-CAM (explorativ) |
| `02_ff1_effekt` | Fokusverschiebung FP32 ↔ INT8 gegen Compile-Streuung |
| `03_tf2_emulator_chip` | Emulator ↔ Chip (Aktivierungen und CAM) |
| `04_ff2_drift` | Sagt der Emulator den Drift des Chips vorher? |
| `05_tf3_ausgabe_fokus` | Accuracy und Zusammenhang Ausgabe ↔ Fokus |
| `06_robustheit` | Hauptaussagen aus `02` mit anderen Maßen und Regeln |
| `07_abbildungen` | Druckfertige Abbildungen für die Arbeit (keine neue Auswertung) |
| `08_nebenbefunde` | Zusatzfragen aus dem Schreiben (explorativ) |
| `09_doppelte_compiles` | Doppelte Compiles im Kern, Ergebnisse ohne Doppel (explorativ) |
| `10_finetune_ziel` | E5: Finetuning nur auf den Logits gegen Kern (explorativ) |

Der Auswertungsplan wurde vor Sichtung der Daten festgeschrieben: `docs/auswertungsplan_kern_2026-11-24.md`,
Git-Tag `auswertungsplan-v1`.

## Pi einrichten

```bash
git clone https://github.com/Dabemuc/bachelor-thesis-code.git ~/bachelor-thesis-code && cd ~/bachelor-thesis-code
scripts/pi_setup.sh            # apt install hailo-all → Neustart
scripts/pi_setup.sh verify     # muss HAILO8 melden (nicht HAILO8L)

# hailo_platform kommt per apt → venv muss System-Pakete sehen
uv venv --system-site-packages && uv pip install -e .
```

## Ausgabeformat (alle Läufe)

```
results/<zeit>_<host>_<experiment>/
  meta.json          Commit, dirty-Flag, Versionen, Config; bei Chip-Läufen HEF-Hash und Compile-Metadaten
  predictions.csv    image_id, label, top1, top5[, latency_ms, repeat]
  telemetry.csv      nur Pi: SoC-Temperatur, Drosselstatus, Hailo-Temperatur
  logits.npz         ids [N], logits [N, 1000]                (nicht im Git)
  features.npz       ids [N], features [N, H, W, K] (HWC)     (nicht im Git)
  gradients.npz      FP32 und Emulator: Gradienten für Grad-CAM (nicht im Git)
```

Committet sind Metadaten und CSV-Dateien; die Tensoren (`*.npz`) sind wegen ihrer Größe nicht im Repository.

## Vorstudien

Die Configs unter `configs/*.yaml` (ohne `kern/`) gehören zu den Vorstudien (Ende-zu-Ende-Test,
Determinismus, Emulator gegen Chip, Kalibriergröße, Durchsatz des Feature-Ausgangs). Einzelvergleiche:

```bash
python -m thesis.analysis.compare_runs results/<lauf-a> results/<lauf-b>
```

## Nicht umgesetzt

Früher geplant, aber nicht Teil der Arbeit: 4-Bit-Gewichte und Mixed Precision über das Model Script,
Energiemessung, schichtweise Analyse der Quantisierungsempfindlichkeit.

## Hinweise

- Das DFC-Wheel ist proprietär und nicht enthalten (Hailo Developer Zone, Plattform „Hailo-8/8L“).
- `AGENTS.md`/`CLAUDE.md` enthalten Anweisungen für die KI-Assistenten, die bei der Entwicklung
  eingesetzt wurden.

## Tests

```bash
uv run --extra dev pytest
```
