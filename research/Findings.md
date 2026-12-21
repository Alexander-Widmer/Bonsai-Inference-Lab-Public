# Erkenntnisse und Hypothesen

- MTP mit FP16-Cache: beobachtet 9.84 t/s; Q8_0: Zwischenmessung 34.86 t/s. Kein kontrollierter A/B-Vergleich.
- Draft-Window 2048 führte laut Runtime-Log zu einem Draft-Kontext von 6400 Tokens bei Zielkontext 16384.
- Q4_0 Draft-Cache und Q8_0 Target-Cache sind aktuelle Testparameter.
- MTP-Vision zeigte starke Einbrüche; Shared Memory, PCIe und Draft-Akzeptanz sind zu untersuchen.
- Einfluss der VM ist nicht nachgewiesen.
- Live-Spitzen um 45 t/s sind keine vollständigen Benchmark-Ergebnisse.

## 2026-12-17 – MTP Draft-Sweep, Workstation

Quellen: [A ohne GPU-Sampler](Experiments/Tuning/2026-12-17_03-07-42/Analysis.json.txt),
[B mit GPU-Sampler](Experiments/Tuning/2026-12-17_04-05-52/Analysis.json.txt)
und die zugehörigen GPU-CSV- und Server-Logs.

Textmodus, 16384 Kontext, Target-KV Q8_0, Draft-KV Q4_0, Draft-Window 2048,
Chaining aus, Seed 42, je 3 × 2048 generierte Tokens.

| Draft | A t/s | B t/s | B Draft-Akzeptanz | B GPU % | B Memory-Util. % | B VRAM Ø MiB | B Leistung Ø W |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 58.78 | 58.60 | 77.86 | 95.04 | 65.43 | 7791 | 96.58 |
| 2 | 29.62 | 40.60 | 55.13 | 95.85 | 45.93 | 7697 | 96.84 |
| 3 | 5.45 | 7.28 | 60.97 | 99.33 | 9.29 | 7823 | 67.02 |

GPU-Durchschnitte aus allen CSV-Samples je Profil (inkl. Startphasen);
Akzeptanz = Summe akzeptierter / Summe vorgeschlagener Draft-Tokens.
Draft 1 erreicht 60.54 t/s mit Sampler, 60.98 t/s ohne. Draft 3 ist
bereits beim Warm-up langsam (7.12 t/s), bevor der GPU-Sampler startet.
Die Akzeptanz liegt bei Draft 3 höher als bei Draft 2, also erklärt
Akzeptanz allein den Einbruch nicht. Hohe GPU-Busy-Zeit bei niedriger
Memory-Utilization und Leistungsaufnahme ist auffällig, jedoch kein Nachweis
für einen bestimmten CUDA-Kernel, PCIe-Stalls oder Shared-GPU-Memory.
Die VRAM-Maxima betragen 7941, 7913 und 7882 MiB von 8192 MiB.
Temperaturmaxima: 53.84, 56.16 und 52.12 °C. PCIe während der aktiven
Messungen überwiegend Gen4 x16; keine PCIe-Bandbreitenmessung vorhanden.
Die Reihenfolge war nicht randomisiert; Sampler-Kausalität nicht belegt.

Wichtig: Alle 18 Antworten enden mit finish_reason=length und leerem
finalen Antworttext (nur Reasoning). OK steht hier allein für den
Durchsatztest. Für Coding-Qualität sind separate Tests mit vollständigen
Antworten, Compiler und Unit-Tests erforderlich.

Empfehlung: Draft 1 zunächst als Text-Kandidat weiter testen, mit identischen
Läufen im Vision-Profil, längerem Kontext und Telemetrie für Shared GPU Memory.

## 2026-12-17 – Vision-Sweep (04-32-03)

[Ausführlicher Bericht und Methodik](Reports/2026-12-17-MTP-Vision.md).
Mit geladenem Vision-Projektor, aber reinem Textprompt: Draft 1 erreicht
59.12 t/s im Mittel (60.99 Spitze), Draft 2 nur 15.89 t/s.
Gegenüber Text Draft 1 mit Sampler (58.60 t/s) praktisch unverändert.
Alle sechs Antworten schöpfen das 2048-Token-Limit während des Reasonings aus.
Draft 1 wird bevorzugtes MTP-Routerprofil für den Workstation-Baselinebetrieb;
16K-Kontext bleibt bis zum nächsten Sweep unverändert. Echter Vision-,
Long-Context- und Coding-Qualitätstest bleiben offen.

## 2026-12-17 – Kontext-Sweep (04-51-06)

[Bericht und Methodik](Reports/2026-12-17-Context-Sweep.md).
Vision-Projektor geladen, Draft 1, 98 Prompt-Tokens: 8K 59.17 t/s,
16K 55.90 t/s, 24K 55.36 t/s, 32K 55.61 t/s. Alle 12 Performance-Runs OK.
32K-Kontextkapazität laut Serverlog bestätigt; nicht vollständig belegt.
Der Router bleibt bis zu echten Bild- und Langkontexttests bei 16K.

## 2026-12-17 – Erster echter Vision-Benchmark (05-14-15)

[Bericht und Methodik](Reports/2026-12-17-Vision-Quality.md).
TechnicalDashboard-v1 (1280 × 800), 1379 Prompt-Tokens, je 597 generierte
Tokens, 16K-Kontext, identischer Prompt, Temperatur 0. Beide Vision-Varianten
bestehen alle drei Runs (17/17 Felder, gültiges JSON, finish_reason=stop);
alle sechs finalen Antworten und Reasoning-Texte sind identisch.
MTP Draft 1: 60.85 t/s im Mittel (61.30 Spitze), ohne MTP 40.91 t/s
(+48.71 % Decode); 860/931 Draft-Tokens akzeptiert (92.37 %).
End-to-end 19.92 statt 20.72 Sekunden im Mittel (3.85 % kürzer), weil
MTP mehr Promptzeit benötigt (10.07 statt 6.08 s). Die Modellvarianten
sind unterschiedliche GGUF-Dateien, also kein isolierter MTP-On/Off-Test.
Alle sechs GPU-CSV-Dateien sind leer; keine VRAM-/Energie-Aussage möglich.
Der Sampler wird auf direkte CSV-Ausgabe mit Fallback umgestellt, ein
Kontrolllauf auf der Workstation bleibt ausstehend.

## 2026-12-17 – Vision 100 W versus 200 W (11-27-15 / 11-22-28)

[Bericht und Methodik](Reports/2026-12-17-Vision-Powerlimit.md).
Der GPU-Sampler ist auf der Workstation verifiziert: alle acht Runs STREAM,
GPUStatus OK, 141 CSV-Samples (109 bei 100 W, 32 bei 200 W), keine fehlerhaften
Zeilen. Bei 100 W erreicht Vision 40.05 t/s, MTP-Vision 59.95 t/s (je drei Runs);
bei 200 W 51.60/88.75 t/s (je ein Run). Alle 136 Feldbewertungen richtig.
MTP-GPU-Energie je vollständiger Antwort geschätzt 1436/1951 J, 0.416/0.306
Completion-Tokens pro GPU-Joule (100/200 W); 100 W ca. 35.9 % effizienter.
Gemessene Powerlimits bestätigt, aber kein isoliertes Powerlimit-A/B
(abweichende Taktprofile und ungleiche Wiederholungen). 100 W bleibt
Effizienzkandidat; 200-W-Replikation und weitere Bild-/Coding-Tests ausstehend.
