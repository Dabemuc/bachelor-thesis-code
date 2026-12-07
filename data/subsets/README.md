# Bildlisten

Eine Datei pro fester Bildliste, Format je Zeile: `<Pfad unter data/images/>\t<Klassenindex>`.
Zeilen mit `#` am Anfang beschreiben Quelle, Seed und Umfang. Die Listen werden einmal erzeugt und
danach nicht mehr verändert. Die Bilder selbst (`data/images/`) sind nicht im Repository
(ImageNet-Nutzungsbedingungen).

## ImageNet (ILSVRC2012), Validierungsdatensatz

Erzeugt am 19.10.2026 mit `thesis-prepare-imagenet` aus den Archiven von image-net.org
(`data/images/imagenet/_archives/`, MD5 geprüft); die geschichtete Teilmenge am 03.11.2026 mit
`thesis-make-subset --per-class`.

| Datei | n | Zweck |
|---|---|---|
| `imagenet_calib_2000_seed1.txt` | 2 000 | 2 Bilder je Klasse, Seed 1. Kalibrierung und Finetuning des DFC. Der DFC erhält davon die **ersten 1024** (nach Dateiname, praktisch zufällig: 757 Klassen, höchstens 2 je Klasse). |
| `imagenet_eval_48000.txt` | 48 000 | alle übrigen Bilder, disjunkt zur Kalibrierliste. Accuracy und Eigen-CAM. |
| `imagenet_eval_strat5000_seed2.txt` | 5 000 | Teilmenge der Auswertungsliste, 5 je Klasse, Seed 2. Grad-CAM (Emulator). |
| `imagenet_val_all_50000.txt` | 50 000 | **nur** Sanity-Check der FP32-Top-1 gegen die torchvision-Referenzwerte (enthält die Kalibrierbilder). |

Kalibrierung aus einem abgetrennten Teil des Validierungsdatensatzes statt aus dem Trainingsdatensatz,
weil Kalibrierung und Finetuning keine Labels brauchen. Klassenindex = sortierte WNID-Reihenfolge
(torchvision-Standard); Zuordnung ILSVRC2012_ID → WNID in `data/imagenet_ilsvrc2012_id_to_wnid.tsv`.

## Imagenette (nur Ende-zu-Ende-Test AP0, September 2026)

| Datei | n | Zweck |
|---|---|---|
| `imagenette_calib_1024_seed1.txt` | 1 024 | Kalibrierung, aus `train` |
| `imagenette_val_1000_seed0.txt` | 1 000 | Funktionstest, aus `val` |

Nicht für Ergebnisse der Arbeit verwendet; bleiben zur Nachvollziehbarkeit der ersten Läufe erhalten.

## Neue Liste erzeugen

```bash
thesis-make-subset <kandidaten.txt> data/subsets/<name>.txt -n 1000 --seed 0          # zufällig
thesis-make-subset <kandidaten.txt> data/subsets/<name>.txt --per-class 5 --seed 2    # je Klasse
```
