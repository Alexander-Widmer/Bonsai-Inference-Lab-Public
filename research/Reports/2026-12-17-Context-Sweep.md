# Kontextkapazitäts-Sweep – Workstation, 17.12.2026

## Quellen und Versuchsaufbau

- [Experiment 04-51-06](../Experiments/Tuning/2026-12-17_04-51-06/Manifest.json), Commit 776e6e7.
- [Results](../Experiments/Tuning/2026-12-17_04-51-06/Results.csv.txt), [Analysis](../Experiments/Tuning/2026-12-17_04-51-06/Analysis.json.txt).
- RTX 3060 Ti 8192 MiB VRAM, laut GPU-CSV 100 W Powerlimit.
- Bonsai 2.5 27B MTP mit BF16-Vision-Projektor, Draft 1, Chaining aus,
  Target-KV Q8_0, Draft-KV Q4_0, Draft-Window 2048.
- Je Kontext 3 Wiederholungen, Seed 42, 98 Prompt-Tokens, 2048 generierte Tokens.
- Kontexte aufsteigend ausgeführt; GPU-Sampler aktiv. Kein Bild im Prompt.
- Serverlog bestätigt jeweils n_ctx_slot=8192/16384/24576/32768,
  MTP aktiv und multimodales Modell geladen. Draft-Kontext in allen
  Fällen 6400 Tokens.

## Durchsatz

| Kontext | Run 1 t/s | Run 2 t/s | Run 3 t/s | Mittel t/s | Stichproben-SD t/s |
|---:|---:|---:|---:|---:|---:|
| 8192 | 61.02 | 59.01 | 57.48 | 59.17 | 1.778 |
| 16384 | 56.48 | 55.79 | 55.44 | 55.90 | 0.528 |
| 24576 | 55.56 | 55.46 | 55.07 | 55.36 | 0.258 |
| 32768 | 55.63 | 55.57 | 55.64 | 55.61 | 0.036 |

12/12 Performance-Runs OK, 24'576 generierte Tokens.
Bei 32K ca. 6.01 % weniger Durchsatz als bei 8K. Die 32K-Konfiguration
war in dieser Serie besonders konsistent; nur drei Wiederholungen.

## Telemetrie

| Kontext | Samples | GPU Ø % | Memory-Util. Ø % | VRAM Ø MiB | VRAM max MiB | Leistung Ø W | Temperatur max °C |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 104 | 95.38 | 65.67 | 7994 | 8010 | 95.97 | 53.53 |
| 16384 | 110 | 95.93 | 62.15 | 7956 | 8003 | 96.92 | 55.41 |
| 24576 | 110 | 95.53 | 62.56 | 7907 | 7988 | 97.21 | 55.62 |
| 32768 | 110 | 95.79 | 61.37 | 7829 | 7941 | 97.05 | 55.62 |

434 CSV-Samples, arithmetische Durchschnitte einschliesslich Startphasen.
VRAM-Belegung ist geräteweit; die niedrigeren Werte bei 32K sind kein
Nachweis sinkender KV-Cache-Grösse oder vollständigen GPU-Offloads.
Shared GPU Memory und PCIe-Transferdurchsatz wurden nicht gemessen.
PCIe-Linkbreite x16, Gen4 während des aktiven Betriebs; Gen2 in einzelnen
Samples. Warnung common_fit_params: n_gpu_layers=99 explizit gesetzt,
automatische Anpassung abgebrochen; kein Nachweis einer fehlgeschlagenen
Modellinitialisierung, alle Profile haben Anfragen verarbeitet.
Draft-Akzeptanz je Profil identisch (77.86 % insgesamt).

## Grenzen und nächste Schritte

- 32K wurde als Kontextkapazität erfolgreich initialisiert; reale
  Sequenzlänge war nur 98 + 2048 = 2146 Tokens. Kein voll belegter
  32K-Kontext, kein echter Bildinput.
- Alle 12 Antworten finish_reason=length, final_chars=0: Nur Reasoning,
  kein Coding-Qualitätsnachweis.
- 32K ist ein vielversprechender Kapazitätskandidat. Router-Standard
  bleibt vorläufig bei 16K, bis echte Bild- und Langkontexttests samt
  Shared-Memory-Messung vorliegen.
- Nächster Test: feste [Vision-Fixture v1](../../tests/fixtures/vision/README.md)
  mit Bildinput und 17 unabhängig überprüfbaren Referenzfeldern.
