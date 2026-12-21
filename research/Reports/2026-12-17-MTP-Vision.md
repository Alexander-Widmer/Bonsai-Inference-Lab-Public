# MTP Vision: Draft-Sweep – Workstation, 17.12.2026

## Versuchsaufbau

- Modell: Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf mit BF16 Vision-Projektor.
- RTX 3060 Ti, 8192 MiB VRAM, 100 W Powerlimit laut GPU-CSV.
- Kontext 16384, Target-KV Q8_0, Draft-KV Q4_0, Draft-Window 2048, Chaining aus.
- 3 Wiederholungen je Draft-Profil, Seed 42, 98 Prompt-Tokens, 2048 generierte Tokens.
- identische Textaufgabe (C# LRU-Cache) wie in der vorherigen Text-MTP-Serie.
- GPU-Sampler aktiv. Kein Bild im Request: getestet wird Text-Inferenz bei geladenem Vision-Projektor.

Rohdaten: [Vision 04-32-03](../Experiments/Tuning/2026-12-17_04-32-03/Manifest.json),
[Text mit Sampler 04-05-52](../Experiments/Tuning/2026-12-17_04-05-52/Manifest.json),
[Text ohne Sampler 03-07-42](../Experiments/Tuning/2026-12-17_03-07-42/Manifest.json).

## Ergebnisse

| Profil | Run 1 t/s | Run 2 t/s | Run 3 t/s | Mittel t/s | Stichproben-SD t/s |
|---|---:|---:|---:|---:|---:|
| Vision Draft 1 | 60.99 | 59.01 | 57.37 | 59.12 | 1.81 |
| Vision Draft 2 | 20.60 | 13.32 | 13.74 | 15.89 | 4.09 |

Draft 1 ist im Vision-Test 3.72-mal schneller als Draft 2. Im Text-Vergleich
mit Sampler erreichte Draft 1 58.60 t/s, also nahezu denselben Durchsatz.
Das ist kein Nachweis eines Geschwindigkeitsvorteils durch Vision.

| GPU-Metrik | Vision Draft 1 | Vision Draft 2 |
|---|---:|---:|
| Samples | 104 | 389 |
| GPU-Auslastung Ø % | 95.14 | 98.45 |
| Memory-Utilization Ø % | 65.54 | 17.99 |
| VRAM Ø MiB | 7838 | 7849 |
| VRAM max MiB | 7947 | 7962 |
| GPU-Takt Ø MHz | 931.73 | 1733.33 |
| Leistungsaufnahme Ø W | 96.36 | 76.82 |
| Temperatur max °C | 53.47 | 54.84 |
| Draft-Akzeptanz % | 77.86 | 55.13 |

GPU-Werte sind arithmetische Mittel über alle CSV-Zeilen eines Profils,
inklusive Startphasen, und weder zeitgewichtete Energiemessungen noch
isolierte Prozess-VRAM-Messungen. MTP-Akzeptanz ist die Summe akzeptierter
Draft-Tokens dividiert durch die Summe vorgeschlagener Draft-Tokens.
GPU-Memory-Utilization und VRAM-Belegung sind unterschiedliche Messgrössen.

## Interpretation und Grenzen

- Draft 1 ist über Text und Vision der bevorzugte Kandidat. Die 60.99 t/s
  sind die höchste gemessene Einzelrate dieser Vision-Serie.
- Draft 2 ist bei geladenem Projektor deutlich langsamer und weniger stabil.
  Die identischen Draft-Akzeptanzraten für Text und Vision jeweils gleicher
  Draft-Anzahl erklären diesen zusätzlichen Einbruch nicht.
- Hoher GPU-Busy-Wert und niedrige Memory-Utilization bzw. Leistung
  sind mit einem ineffizienten Ausführungspfad vereinbar. Die Telemetrie
  belegt jedoch weder einen bestimmten CUDA-Kernel noch Shared-Memory-Spill
  oder PCIe-Bandbreitenprobleme.
- Reihenfolge nicht randomisiert; 3 Wiederholungen je Profil. Keine
  allgemeine Aussage über beliebige Prompts, lange Kontexte oder Bilder.
- Alle 6 Antworten: finish_reason=length, final_chars=0 (Reasoning).
  Performance-OK bedeutet nicht, dass verwendbarer C#-Code erzeugt wurde.

## Betriebsentscheidung und weitere Experimente

MTP-Routerprofile Text und Vision auf Draft 1 bei unverändertem 16K-Kontext
umstellen. Draft 2 bleibt als expliziter Tuning-Kandidat verfügbar.
Der Direktserver-Benchmark ist keine produktive Router-End-to-End-Messung;
ein Router-Smoke-Test ist nach Pull erforderlich.

1. Kontextkapazität 8K/16K/24K/32K mit Draft 1, identischem Kurzprompt und
   gleichem MaxTokens. Dies zeigt den Einfluss der konfigurierten Kapazität,
   nicht den Durchsatz bei tatsächlich gefülltem langen Kontext.
2. Separater Long-Context-Test mit kontrollierter Zahl echter Prompt-Tokens,
   Prefill- und Decode-Messung; zusätzlich Shared-GPU-Memory-Telemetrie.
3. Vision-Test mit festem synthetischem Bild und überprüfbarer Zielantwort.
4. Coding-Qualität mit vollständiger Antwort, Compiler und unabhängigen Tests.
