# Erster echter Vision-Benchmark – Workstation, 17.12.2026

## Nachweis und Rahmenbedingungen

[Rohdaten der Session 05-14-15](../Experiments/Benchmarks/2026-12-17_05-14-15/),
[Results.csv](../Experiments/Benchmarks/2026-12-17_05-14-15/Results.csv.txt),
[VisionSummary](../Experiments/Benchmarks/2026-12-17_05-14-15/VisionSummary.md.txt),
[Analysis](../Experiments/Benchmarks/2026-12-17_05-14-15/Analysis.json.txt).
Session-Commit `cd77449723a85f3498f10d8e1e54f10513a7aacc`.

Beide Bonsai-2.5-27B-PTQ1_0-Varianten mit BF16-Projektor, Kontext 16384,
99 GPU-Layer angefordert, Flash Attention, Q8_0-K/V, 1 Slot. MTP Draft 1,
Draft-Q4_0-K/V, Fenster 2048, Chaining aus; zweites Profil ohne MTP.
Temperatur 0, Seed 42, Cache-Prompt false. Je drei Wiederholungen mit
demselben 1280 × 800 PNG und identischem Textprompt; Referenz nicht gesendet.
Tatsächlich 1379 Prompt-Tokens, je 597 Completion-Tokens.
Alle Antworten beenden selbstständig mit finish_reason=stop (max. 4096).

## Ergebnisse

| Profil | Run 1 (t/s) | Run 2 (t/s) | Run 3 (t/s) | Ø (t/s) | Std.-Abw. (t/s) | Qualität |
|---|---:|---:|---:|---:|---:|---:|
| Vision | 41.89 | 40.56 | 40.29 | 40.91 | 0.85 | 3/3 PASS |
| MTP-Vision | 60.20 | 61.04 | 61.30 | 60.85 | 0.57 | 3/3 PASS |

| Messwert | Vision | MTP-Vision |
|---|---:|---:|
| Prompt-Rate Ø t/s | 226.80 | 137.07 |
| Promptdauer Ø s | 6.081 | 10.065 |
| Decodedauer Ø s | 14.571 | 9.796 |
| HTTP-Wall-Time Ø s | 20.718 | 19.920 |
| Richtige Felder | 51/51 | 51/51 |
| Aktive GPU-Samples | 0 | 0 |

MTP-Decode liegt 48.71 % höher. Die HTTP-Wall-Time sinkt nur um 3.85 %
(Promptzeit steigt). MTP-Draft-Akzeptanz: (286 + 287 + 287) / (311 + 310 + 310)
= 860/931 = 92.37 %. Serverlogs bestätigen draft-mtp, Chaining aus, den
geladenen Vision-Projektor und 16K-Zielkontext. Alle sechs finalen JSON-
und Reasoning-Texte sind jeweils untereinander identisch.

## Interpretation und Grenzen

- 102/102 Feldbewertungen korrekt auf genau einem synthetischen Bild;
  drei Wiederholungen bei Temperatur 0 sind keine unabhängigen Bildaufgaben.
- MTP erhöht Decode-Durchsatz ohne erkennbaren Qualitätsverlust in diesem
  Test. Die Modellvarianten sind unterschiedliche GGUF-Dateien, sodass
  dies kein isolierter Test identischer Gewichte mit MTP an/aus ist.
- Aufgrund der kurzen Ausgabe (597 Tokens) ist der Vorteil bei der
  Gesamtdauer geringer als der isolierte Decode-Vorteil.
- Alle sechs GPU-CSV-Dateien haben 0 Byte. Weder tatsächliche VRAM-Belegung
  noch Leistungsaufnahme, Temperatur oder vollständig GPU-residente
  Modellgewichte sind aus diesem Run nachweisbar.
- Ursache der fehlenden Telemetrie ist nicht eindeutig nachweisbar,
  da der ursprüngliche Sampler stderr verworfen hat. Pufferung der
  nvidia-smi-Dateiausgabe oder ein Start-/Query-Problem sind Kandidaten.
- Das Vision-Skript erhält einen Sampler, der direkt in CSV schreibt,
  stderr erfasst, auf fehlende Startsamples mit begrenztem Polling
  reagiert und GPU-Abdeckung getrennt von Inferenzstatus bewertet.
- Weitere Bilder, tatsächlicher Notebookvergleich und der automatisierte
  Coding-Qualitätstest folgen nach dem kurzen GPU-Kontrolllauf.
