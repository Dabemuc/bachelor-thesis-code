# Auswertungsplan der Hauptuntersuchung (bereinigte Fassung)

> **Zu dieser Fassung.** Redaktionell bereinigte Fassung vom 19.12.2026 des Auswertungsplans, der am 24.11.2026 vor Sichtung der Daten der Hauptuntersuchung eingefroren wurde. Diese Fassung gibt dessen **Inhalt zum Zeitpunkt des Einfrierens** wieder, ohne Arbeitsvermerke, Zwischenstände und verworfene Entwürfe, und nennt verworfene Alternativen nur dort, wo sie die Entscheidung begründen. Änderungen nach dem Einfrieren stehen ausschließlich in Abschnitt 12. Wo die eingefrorene Fassung in sich widersprüchlich war, ist das in Abschnitt 13 vermerkt.

## 1. Fragen

Forschungsfrage: Verschiebt hardware-reale Quantisierung auf einer Edge-NPU nicht nur die Accuracy, sondern auch den visuellen Fokus eines Vision-Classifiers (FF-1), und wie verhält sich der hardware-real gemessene Drift zu dem in Software-Simulation vorhergesagten (FF-2)?

- **TF1:** Lassen sich CAM-Verfahren auf einer kommerziellen Edge-NPU hardware-real berechnen, und welchen Durchsatz kostet der dafür nötige Zugriff auf Zwischenaktivierungen?
- **TF2:** Wie groß ist die Abweichung zwischen Schattenmodell und realer NPU auf Ebene der Zwischenaktivierungen, und wie stark schlägt sie in die daraus berechneten CAMs durch?
- **TF3:** Wie hängt die Fokusverschiebung mit dem Accuracy-Einbruch zusammen?
- TF4 (Zuordnung zu Schichten) ist nicht Teil der Hauptuntersuchung.

„Simulation“ bezeichnet den Emulator des DFC für denselben Compile. Ab Optimierungsstufe 2 verändert der DFC die Gewichte, sodass der Emulator die bestmögliche Simulation des tatsächlich ausgeführten Modells ist. Eine eigene Fake-Quant-Simulation gehört nicht zur Hauptuntersuchung.

## 2. Versuchsplan

| Faktor | Festlegung |
|---|---|
| Modelle | ResNet18 und MobileNetV3-Large, torchvision-Gewichte `IMAGENET1K_V1` |
| Präzision | FP32 (PyTorch, CPU) als Referenz; INT8, Optimierungsstufe 2, auf dem Chip und im Emulator |
| Kalibrierung | 64 Bilder (Voreinstellung des DFC), nach einem Test mit 1024 Bildern |
| Kompilierstufe | Voreinstellung |
| Compiles | k = 10 Compiles derselben Konfiguration je Modell |
| Bilder | Auswertungsliste von 48 000 ImageNet-Validierungsbildern, disjunkt zur Kalibrierliste; klassengeschichtete Teilmenge von 5 000 Bildern (5 je Klasse, fester Seed), `imagenet_eval_strat5000_seed2.txt` |
| Zielklasse für Grad-CAM | FP32-Top-1 für alle Bilder; ergänzend die strenge Teilmenge der Bilder mit gleicher Vorhersage in allen k Compiles (Abschnitt 7) |

### 2.1 Umfang

- **Accuracy und Logits:** alle 48 000 Bilder (Chip, Emulator ohne Gradienten, FP32).
- **Eigen-CAM (FP32 gegen Chip):** alle 48 000 Bilder, alle 10 Compiles.
- **Grad-CAM (Emulator):** Teilmenge von 5 000 Bildern für alle 10 Compiles; zusätzlich ein Compile je Modell auf allen 48 000 Bildern als Prüfung der Teilmenge.
- **Vergleiche zwischen Emulator und Chip** (TF2, FF-2) und zwischen Eigen- und Grad-CAM: Teilmenge.

### 2.2 Begründung der Teilmenge für Grad-CAM

1. **Rechenzeit:** Der Emulator mit Gradienten ist der Engpass. Gemessen (16.11.2026, 200 Bilder, Batch 4): MobileNetV3 quantisiert 2,1 Bilder/s, ResNet18 15,5 Bilder/s. Die gewählte Lösung braucht rund 13 h (MobileNetV3) und 2 h (ResNet18); alle 48 000 Bilder für alle Compiles hätten ein Vielfaches davon erfordert. Die Wahl fällt vor den Daten der Hauptuntersuchung.
2. **Präzision:** Eine Planungsrechnung aus den Vorstudien (n = 200, grob) ergab, dass das Intervall des Medians von e − s bei 5 000 Bildern deutlich schmaler ist als der erwartete Effekt. Da ein großer Teil der Unsicherheit aus den Compiles stammt, macht eine größere Zahl von Bildern das Intervall kaum schmaler.
3. **Schichtung:** genau 5 Bilder je Klasse, alle 1 000 Klassen gleich gewichtet.
4. **Einordnung:** Kerkouri et al. werten 10 000 Bilder aus. 5 000 Bilder mit 10 Compiles ergeben 50 000 Paare aus Bild und Compile je Modell.
5. **Prüfung der Teilmenge (vorab festgelegtes Kriterium):** Die Teilmenge gilt als repräsentativ, wenn Median, 5. Perzentil und Anteil kollabierter Karten auf allen 48 000 Bildern je Modell und Verfahren im 95-%-Bootstrap-Intervall der Teilmenge liegen (Bootstrap nur über Bilder). Andernfalls wird das als Einschränkung berichtet. Die Prüfung läuft als erster Schritt der Auswertung, ihr Ergebnis wird unabhängig vom Ausgang berichtet.

Grenze: Für die Ränder der Verteilung (5. Perzentil, Minimum, seltene Kollapsfälle) wären mehr Bilder immer besser.

## 3. Messgrößen je Bild

**Heatmaps:** Zielschicht ist die letzte Faltungsstufe. Eigen-CAM ist die erste Hauptkomponente der Feature-Map, Grad-CAM ReLU(Σ αₖ·Aₖ). Beide werden bilinear auf 224 × 224 skaliert und auf [0, 1] normiert. Zum Vorzeichen der Eigen-CAM siehe Abschnitt 8.

| Rolle | Maß | Begründung |
|---|---|---|
| Hauptmaß | Top-15-%-IoU | misst direkt die Überlappung der Fokusregion; vergleichbar mit Quant-XAI; Zufallsniveau k/(2−k) ≈ 0,081 |
| Robustheit | Top-20-%-IoU | vergleichbar mit Same Predictions |
| Zweitmaß | Pearson-CC | ganze Karte ohne Schwellwert; vergleichbar mit Kerkouri et al. und Same Predictions |
| ergänzend | Spearman-Rangkorrelation zwischen den Karten; KLD nur im Anhang | Spearman ≈ 0 zeigt einen Kollaps an (Quant-XAI); KLD wie Kerkouri et al. |
| Ausgabe (TF3) | 1 − Logit-Cosinus, Änderung der Wahrscheinlichkeit der FP32-Klasse, Top-1-Wechsel | erfasst Veränderungen der Ausgabe auch ohne Vorhersagewechsel |

Nicht verwendet: SSIM (für natürliche Bilder entworfen, auf hochskalierten 7 × 7-Karten fraglich), SIM (laut Kerkouri et al. mit Artefakt), Dice (monotone Funktion der IoU), Deletion/Insertion (misst Faithfulness, eine andere Frage).

Einschränkungen: Die effektive Auflösung der Karten beträgt 7 × 7, die IoU ändert sich daher in groben Stufen. Funktionstests der Vorstudien (n = 200, nicht Teil der Daten der Hauptuntersuchung) haben die Wahl des Hauptmaßes mitinformiert.

## 4. Vergleiche

FP32 = PyTorch-Referenz, Cᵢ = Compile i (i = 1 … k), Chipᵢ = Ausführung von Cᵢ auf dem Chip, Emuᵢ = Ausführung von Cᵢ im Emulator.

| Vergleich | Eigen-CAM | Grad-CAM | Frage |
|---|---|---|---|
| Effekt: FP32 gegen Chipᵢ | ja (hardware-real) | – | FF-1 |
| Effekt: FP32 gegen Emuᵢ | ja | ja (Hauptvariante) | FF-1 (Grad-CAM), FF-2 |
| Compile-Streuung: Chipᵢ gegen Chipⱼ, Emuᵢ gegen Emuⱼ (i < j) | ja | ja | FF-1 |
| Emuᵢ gegen Chipᵢ | ja | – | TF2 |
| Hybrid-Grad-CAM (Feature-Map von Chipᵢ, Gradienten aus Emuᵢ) gegen FP32 | – | Nebenvariante | Diskussion TF2 |

**Grad-CAM-Hauptvariante: reiner Emulator.** Feature-Map und Gradienten stammen aus demselben Modell; der Gradientenpfad des Emulators wurde gegen PyTorch bestätigt.

**Abstand zwischen Emulator und Chip bei MobileNetV3:** In den Vorstudien lag er etwas unter der Compile-Streuung, ist aber nicht vernachlässigbar. Er wird als Einschränkung berichtet („Grad-CAM gilt für das emulierte Modell“) und in der Hauptuntersuchung über Eigen-CAM für alle 10 Compiles beziffert. Annahme: Der Abstand wird nur über Eigen-CAM gemessen, seine Übertragung auf Grad-CAM ist nicht geprüft.

**TF1** (Messung außerhalb der Bilddaten): je Modell ein HEF nur mit Logits gegen das HEF mit Logits und Feature-Map; Durchsatz und Latenz mit `hailortcli benchmark`, Latenz am Host, mehrere Wiederholungen.

**TF2 auf Ebene der Aktivierungen:** je Bild auf der dequantisierten Feature-Map von Emuᵢ und Chipᵢ der relative Fehler ‖A_emu − A_chip‖ / ‖A_chip‖, der Cosinus und der Anteil exakt gleicher Werte; dazu die Rangkorrelation (Spearman) zwischen Abweichung der Aktivierungen und Abweichung der Eigen-CAM.

**FF-2:** je Bild IoU(FP32, Chipᵢ) gegen IoU(FP32, Emuᵢ), gepaart (Differenz, Rangkorrelation).

Zusatzgrößen: Top-1- und Top-5-Accuracy, Übereinstimmung der Vorhersagen mit FP32, Latenz und Durchsatz.

## 5. Aggregation und Trennung von Quantisierungswirkung und Compile-Streuung

Je Bild wird zuerst über die Compiles gemittelt, dann über die Bilder:

- **e** (je Bild) = Mittel über i von IoU(FP32, Xᵢ)
- **s** (je Bild) = Mittel über i < j von IoU(Xᵢ, Xⱼ)

Berichtet je Modell und Verfahren: Median, 5. Perzentil und Minimum von e und s sowie die Spannweite der Mediane über die k Compiles.

**Hauptlogik e gegen s (eigene Herleitung).** Nullhypothese: kein systematischer Anteil, jeder Compile weicht für sich zufällig von FP32 ab. Dann geht die zufällige Abweichung in e einmal, in s zweimal ein, und es gilt näherungsweise e ≥ s (die IoU ist nicht linear). e < s spricht für einen systematischen Anteil, also eine gemeinsame Verschiebung aller Compiles weg von FP32.

**Konsens-Vergleich (eigenes Konstrukt)** zur Abschätzung der Größe des systematischen Anteils: die Karten der k Compiles je Bild mitteln und die Konsens-Karte mit FP32 vergleichen. Die Konsens-Karte entspricht keinem ausgeführten Modell und enthält bei endlichem k einen Rest an Streuung.

Zur Einordnung: Zufallsniveau ≈ 0,081 (unabhängige Top-15-%-Masken) und Compile-Streuung s.

**Kollaps:** konstante Karte (Standardabweichung der normierten Karte < 10⁻⁴). Leere Grad-CAM-Karten durch Logit-Sättigung zählen nicht als Kollaps, sondern als Ausfall (Abschnitt 8). Zusätzlich beschreibend: Anteil der Bilder mit Top-15-%-IoU ≤ 0,081.

Verworfen: Varianzzerlegung mit gemischtem Modell (beantwortet die Schwankung zwischen Compiles, nicht die Größe der Verschiebung); Konsens über Feature-Maps statt Karten (vom Verfahren abhängig).

## 6. Unsicherheit und Entscheidung

- **Konfidenzintervalle:** zweistufiger Bootstrap, je Ziehung Bilder und Compiles mit Zurücklegen; Paare eines Compiles mit sich selbst gehen nicht in s ein; 10 000 Ziehungen. Begründung: Die Aussagen sollen für die Voreinstellung des DFC gelten, nicht für zehn bestimmte HEFs, und die Compile-Streuung ist bei MobileNetV3 so groß wie der Effekt. Zusätzlich berichtet: Intervall nur über Bilder und Spannweite der Mediane je Compile. Einschränkung: Ein Bootstrap über nur 10 Compiles unterschätzt die Unsicherheit eher.
- **Kriterium:** Ein systematischer Anteil gilt als belegt, wenn das Intervall von Median(e − s) vollständig unter 0 liegt. Kein klassischer Test (Wilcoxon- und Vorzeichentest halten die Compiles fest und passen nicht zum zweistufigen Intervall). Der Anteil der Bilder mit e < s wird beschreibend berichtet.
- **Modellvergleich:** Differenz der Mediane von e zwischen den Modellen, gepaart über die Bilder (je Ziehung dieselben Bilder für beide Modelle, Compiles je Modell getrennt gezogen).
- **Mehrfachvergleiche:** Bonferroni über sechs Hauptaussagen (e − s für 2 Modelle × 2 Verfahren, Modellvergleich je Verfahren), Intervalle auf 1 − 0,05/6 ≈ 99,2 %. TF2, FF-2 und TF3 beschreibend mit 95-%-Intervallen.

## 7. TF3: Zusammenhang zwischen Fokus und Ausgabe

- Ausgabe aus derselben Quelle wie die Heatmap: Logits des Chips für Eigen-CAM, des Emulators für Grad-CAM.
- Hauptmaß der Ausgabeabweichung: 1 − Logit-Cosinus; Zweitmaß: Änderung der Wahrscheinlichkeit der FP32-Klasse; beide je Bild über die Compiles gemittelt.
- Rangkorrelation (Spearman) zwischen Ausgabeabweichung und 1 − e, mit Bootstrap-Intervall.
- Gruppenvergleich: Bilder mit und ohne Top-1-Wechsel in mindestens einem Compile, Median von e je Gruppe und Differenz mit 95-%-Intervall, beschreibend.
- Strenge Teilmenge: Bilder, deren Vorhersage in allen k Compiles der FP32-Vorhersage entspricht; Größe je Modell berichten. Selektionseffekt: Die Teilmenge enthält gezielt die einfacheren Bilder und zeigt die Veränderung ohne Vorhersagewechsel, nicht die Harmlosigkeit der Quantisierung.
- Über die Modelle hinweg nur beschreibend (zwei Modelle tragen keine Korrelation).
- Einschränkung: Bei gesättigten Bildern verändert das abgeschnittene Ziel-Logit auch die Ausgabemaße. Bei Grad-CAM fallen diese Bilder heraus, bei Eigen-CAM bleiben sie enthalten.

Verworfen: KL-Divergenz der Softmax-Ausgaben; Änderung der Wahrscheinlichkeit als Hauptmaß.

## 8. Sonderfälle

| Fall | Umgang |
|---|---|
| **Logit-Sättigung** (Ziel-Logit am Ende des Ausgabebereichs, Gradient über den STE 0, Grad-CAM leer) | (1) Ausschluss nur aus den Grad-CAM-Maßen, je Compile; Accuracy, Top-1 und Eigen-CAM behalten alle Bilder. (2) Ausfallrate je Modell und Compile als eigenes Ergebnis. (3) Sensitivitätsanalyse mit leerer Karte als IoU = 0. (4) Wiederholung auf den Bildern, die in keinem Compile gesättigt sind. Selektionseffekt (höchste FP32-Logits) als Einschränkung nennen. Verworfen: leere Karte als IoU = 0 im Hauptmaß; Bild aus der ganzen Analyse nehmen; Kalibrierung mit 1024 Bildern. |
| **Vorzeichen der Eigen-CAM** | Hauptauswertung mit energiebasierter Orientierung ohne Referenz, keine Ausrichtung an FP32; Vorzeichenwechsel gegenüber FP32 zählen und berichten; Sensitivitätsanalyse mit Ausrichtung an FP32. |
| Bild in einem Compile anders vorhergesagt | bleibt enthalten (Zielklasse ist FP32-Top-1), geht in die Gruppen von TF3 ein |
| Lauf mit nicht eingecheckten Änderungen (`dirty`) oder abweichendem HEF-Hash zwischen Emulator und Chip | wird nicht verwendet |

Hintergrund zur Sättigung: Der Ausgabebereich wird aus den 64 Kalibrierbildern bestimmt; Logits darüber werden abgeschnitten, und der STE gibt den Gradienten nur innerhalb des Bereichs weiter (Nagel et al. 2021, Abschn. 4.1, Gl. 37). Eigen-CAM ist nicht betroffen. Keine der Referenzarbeiten berichtet den Effekt.

## 9. Was nach Sichtung der Daten erlaubt ist

- Zusätzliche, als explorativ gekennzeichnete Auswertungen.
- Hauptmaß, Aggregation, Zielklasse oder Ausschlussregeln nachträglich zu ändern, ist nur erlaubt, wenn es offen berichtet wird (Abschnitt 12).

## 10. Einordnung gegen die Literatur

Verglichen werden die Kernaussagen der Referenzarbeiten, nicht jede Einzelzahl. Arbeitsgrundlage für den entsprechenden Abschnitt der Arbeit:

| Arbeit | Kernaussage | Gegenstück in dieser Arbeit | Vorbehalte |
|---|---|---|---|
| Kerkouri et al. 2024 | INT8 verändert CAMs messbar, Stärke architekturabhängig | FF-1 (e, e − s) und Modellvergleich | Grad-CAM++, andere Modelle, Software-Quantisierung mit adaptivem Bereich |
| Quant-XAI | starker Drift unter INT8; Grad-CAM-Kollaps bei MobileNetV3-Large | FF-1 MobileNetV3 Grad-CAM; Kollaps und Sättigungsausfälle | 20 Bilder, andere Daten, Fake-Quant |
| Quant-XAI | gradientenbasierte Verfahren driften stärker als gradientenfreie | Grad-CAM gegen Eigen-CAM | dort LIME und IG, hier Eigen-CAM |
| Same Predictions, Different Reasons | Accuracy ist kein verlässlicher Indikator für die Stabilität von Erklärungen | TF3, strenge Teilmenge | nur Gewichte quantisiert, binäre Aufgaben |
| eigene Simulation (Prototyp) | INT8 in Simulation robust, Kollaps erst bei INT4 | FF-1 (hardware-real) | wenige Bilder; INT4 nicht in der Hauptuntersuchung |
| alle | Effekt nur in Simulation gezeigt | hardware-reale Messung und Compile-Streuung als Größe, die eine deterministische Simulation nicht kennt; TF2, FF-2 | – |

## 11. Berichtsebenen und Priorität

Ergebnisse auf drei Ebenen: **Ergebnisteil** (je Modell und Verfahren IoU(FP32, INT8) neben IoU(INT8, INT8), Median(e − s) mit Intervall, Konsens, Modellvergleich), **Robustheit** (eine Tabelle), **Anhang**.

Alle geplanten Nebenanalysen bleiben im Plan. Wird die Zeit knapp, werden in dieser Reihenfolge Analysen abgestuft: (1) KLD, (2) Spearman als eigenes Maß, (3) Hybrid-Grad-CAM, (4) Wiederholung ohne gesättigte Bilder. Nie abgestuft wird, was eine Kernaussage trägt oder eine eigene Entscheidung absichert (Ergebnisteil, Sättigung als IoU = 0, strenge Teilmenge, Sensitivität der Eigen-CAM-Orientierung, Top-20-%-IoU und CC, Intervall nur über Bilder, Spannweite je Compile, Prüfung der Teilmenge).

Regel: Eine Abstufung wird nach Zeit, nicht nach Ergebnis entschieden, datiert festgehalten und in der Arbeit als „nicht durchgeführt“ genannt. Eine bereits gerechnete Analyse wird berichtet.

## 12. Änderungen nach dem Einfrieren

| Datum | Änderung | Anlass | Zeitpunkt relativ zur Sichtung |
|---|---|---|---|
| 24.11.2026 | **Eigen-CAM: Hauptauswertung mit Ausrichtung an FP32**, ohne Ausrichtung als Sensitivitätsanalyse; Anteil der Vorzeichenwechsel als eigener Befund | explorative Prüfung: Vorzeichenwechsel überwiegend Artefakt der Orientierungsregel, bei knappen Bildern praktisch zufällig, auch zwischen Compiles | nach der Prüfung der Teilmenge, vor jeder Auswertung von FF-1 |
| 24./25.11.2026 | **Intervallberechnung:** Schätzwert ± z · SE mit SE aus dem Pigeonhole-Bootstrap (Owen 2007); Gegenprobe Jackknife über Compiles und Bootstrap über Bilder; für den Konsens Jackknife über Compiles und Bootstrap über Bilder | Das zunächst berechnete Perzentil-Intervall war verschoben: Eine Ziehung enthält im Mittel nur ≈ 6,5 verschiedene Compiles, der Schätzwert lag teils außerhalb seines Intervalls, die Verschiebung wies bei e − s in Richtung „belegt“ | nach Sichtung der Schätzwerte und Intervalle von FF-1; macht das Intervall eher vorsichtiger |
| 14.12.2026 | **Hybrid-Grad-CAM nicht ausgewertet** | Die Gradienten würden auf eine Feature-Map angewendet, an der sie nicht berechnet wurden; die Karte entspräche keiner tatsächlich ausgeführten Berechnung und ließe sich gegen keine Referenz prüfen | nach Sichtung der Ergebnisse; Variante nie berechnet |

Vorbehalt zur Ausrichtung: Sie wählt bei knappen Bildern das FP32-nähere Vorzeichen und begünstigt e dort leicht; s wird ebenfalls an FP32 ausgerichtet. Vorzeichenwechsel, die in allen Compiles auftreten, verschwinden aus der IoU und werden über den Anteil der Vorzeichenwechsel berichtet.

**Nicht durchgeführt (Abstufung nach Abschnitt 11, 15.12.2026):** Spearman und KLD als Ähnlichkeitsmaße zwischen Karten (Werte je Bild berechnet, aber nie zusammengefasst; die Kollaps-Definition über die konstante Karte übernimmt die Rolle von Spearman, KLD war nur für den Anhang vorgesehen); Wiederholung auf den Bildern ohne Sättigung (nie gerechnet; die Sensitivitätsanalyse mit IoU = 0 deckt die Frage weitgehend ab).

**Ergänzung ohne Änderung des Verfahrens (18.12.2026):** Intervalle der Hauptaussagen zusätzlich mit dem Quantil der t-Verteilung mit 9 Freiheitsgraden statt z (Sensitivität der Normalannahme); das Kriterium bleibt unverändert.

## 13. Hinweise zur Bereinigung

- Die eingefrorene Fassung nennt in Abschnitt 3 noch „Vorzeichen an FP32 ausgerichtet“, in Abschnitt 8 dagegen die später am 24.11.2026 getroffene Festlegung „keine Ausrichtung an FP32“. Maßgeblich zum Zeitpunkt des Einfrierens ist Abschnitt 8; diese Fassung übernimmt nur ihn.
- Die eingefrorene Fassung enthält eine rekonstruierte Zuordnung der Teilfragen, die durch den Abgleich mit dem Wortlaut der Fragen ersetzt wurde. Übernommen ist nur der Wortlaut (Abschnitt 1).
- Abschnitt 6 der eingefrorenen Fassung beschreibt zunächst Wilcoxon-Tests als Vorschlag und darüber die Entscheidung, keinen klassischen Test zu verwenden. Übernommen ist nur die Entscheidung.
- Die eingefrorene Fassung legt die Art des Bootstrap-Intervalls nicht ausdrücklich fest; berechnet wurde es zunächst als Perzentil-Intervall (Abschnitt 12).
- Planungszahlen aus den Vorstudien und Rechenzeiten sind gekürzt übernommen; die vollständigen Werte stehen in der eingefrorenen Fassung.

## Quellen (Stand des Einfrierens)

- Dunn, O. J. (1961). Multiple Comparisons Among Means. JASA 56(293), 52–64. https://doi.org/10.1080/01621459.1961.10482090
- Efron, B. & Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.
- Bylinskii, Z. et al. (2019). What do different evaluation metrics tell us about saliency models? IEEE TPAMI. https://arxiv.org/abs/1604.03605
- Nagel, M. et al. (2021). A White Paper on Neural Network Quantization. arXiv:2106.08295 (Abschn. 2.2, 3.1, 4.1, Gl. 36–37).
- Sundararajan, M. et al. (2017). Axiomatic Attribution for Deep Networks. ICML.
- Finkelstein, A. et al. (2019). Fighting Quantization Bias With Bias.
- Selvaraju, R. R. et al. (2017). Grad-CAM. ICCV.
- Muhammad, M. B. & Yeasin, M. (2020). Eigen-CAM. IJCNN.
- Khandaker et al. (Quant-XAI): Top-k-IoU, Spearman, Kollaps-Kriterium (zum Zeitpunkt des Einfrierens Preprint).
- Kerkouri et al. (2024). Quantization Effects on Neural Networks Perception: CC, KLD.
- Rabbi et al. (Same Predictions, Different Reasons; Preprint).
- Owen, A. B. (2007). The Pigeonhole Bootstrap. Annals of Applied Statistics 1(2), 386–411 (verwendet ab der Änderung vom 24./25.11.2026).
