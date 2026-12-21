# Vision – Powerlimit-Vergleich 100 W und 200 W, 17.12.2026

## Quellen

- [200 W, 11-22-28](../Experiments/Benchmarks/2026-12-17_11-22-28/) (1 Run pro Profil), Commit ea0b712ea9b5ee24666003ade70cf638fe533272
- [100 W, 11-27-15](../Experiments/Benchmarks/2026-12-17_11-27-15/) (3 Runs pro Profil), Commit 20635f844840e0056ddd8d20f53437a8165e29da

NVIDIA GeForce RTX 3060 Ti, 8 GiB. Alle abgetasteten Powerlimits entsprechen
100 bzw. 200 W. Der Benutzer berichtet, dass das MSI-Afterburner-Profil beim
200-W-Lauf wahrscheinlich nicht angewendet war. Beide Sessions verwenden
TechnicalDashboard-v1 (1280 × 800), denselben Bild-/Prompt-Hash, denselben
Runtime-EXE-Hash, dieselben Server-Argumente je Profil und dieselbe
Samplingkonfiguration. 16K Kontext, 1379 Prompt- und 597 Completion-Tokens
je Run, Temperatur 0, Seed 42, Draft 1 (MTP) bzw. ohne MTP.

## Ergebnisse

| Profil | Limit W | Runs | Decode Ø t/s | HTTP-Zeit Ø s | GPU-Leistung Ø W | GPU-Energie Ø J | Tokens/J | Max VRAM MiB | Max °C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vision | 100 | 3 | 40.05 | 19.75 | 94.76 | 1871 | 0.319 | 7953 | 52.50 |
| Vision | 200 | 1 | 51.60 | 19.93 | 160.57 | 3200 | 0.187 | 7960 | 56.84 |
| MTP-Vision | 100 | 3 | 59.95 | 15.95 | 90.03 | 1436 | 0.416 | 7947 | 54.81 |
| MTP-Vision | 200 | 1 | 88.75 | 11.57 | 168.69 | 1951 | 0.306 | 7932 | 60.19 |

Die 100-W-MTP-Decode-Raten betragen 59.94, 60.12 und 59.80 t/s;
Promptzeiten 4.75, 6.54 und 6.57 s. Bei 200 W wurde einmal 88.75 t/s
erreicht; diese Messung ist noch keine reproduzierte 200-W-Baseline.
100-W-MTP behält 67.55 % der Decode-Rate und ist pro GPU-Joule ca.
35.86 % effizienter als der einzelne 200-W-MTP-Run; Energie pro Antwort
sinkt ca. 26.39 %. MTP bei 100 W ist in diesem Versuch auch schneller und
energieeffizienter als Vision ohne MTP bei 200 W. Nicht alle Unterschiede
sind allein dem Powerlimit zuzuschreiben, da Takt-/Spannungsprofile,
Temperatur, Hintergrundlast und Run-Reihenfolge nicht isoliert wurden.

Alle acht Antworten sind vollständige, identische JSON-Objekte; auch
Reasoning-Texte stimmen überein. 136/136 Feldbewertungen korrekt auf
demselben Bild. MTP-Akzeptanz 860/931 (92.37 %) bei 100 W, 286/311
(91.96 %) bei 200 W.

## GPU-Telemetrie und Energieabschätzung

Der neue Sampler läuft in beiden Sessions im STREAM-Modus. 109 CSV-Zeilen
bei 100 W (60 Vision, 49 MTP) und 32 bei 200 W (20 Vision, 12 MTP);
alle Runs GPUStatus OK, maximale Empfangslücke 1.016 s, keine malformed rows.
Energieabschätzung per Trapezintegration der gemeldeten `power.draw`-Werte
über den HTTP-Request, anhand der UTC-Empfangszeitpunkte; an Request-Grenzen
jeweils den ersten/letzten Wert konstant fortgeführt. Mittelwert der
Leistung gewichtet nach Requestdauer; Tokens/J = Summe Completion-Tokens /
Summe geschätzter GPU-Energie. Nicht mit reiner Decode-Energie oder
Netzsteckdosenmessung verwechseln (CPU, übriges System, Modellladezeit
und Warm-up nicht enthalten). Abtastung ca. 1 Hz; Messung approximativ.
Peak-VRAM entspricht Stichproben des gesamten GPU-Speichers, nicht einem
Beleg für ausschliesslich dedizierten Speicher oder vollständiges Offloading.

## Empfehlung

100 W als sparsamer Workstation-Betriebskandidat beibehalten (keine
Konfigurationsänderung durch diesen Bericht). 200-W-Profil für kürzere
Antwortlatenz prüfen; für eine belastbare Powerlimit-Kurve mindestens drei
200-W-Runs und optional 125/150/175 W bei kontrolliertem Takt-/Spannungsprofil
und gleicher Hintergrundlast messen. Für Agenten sind vollständige
Antwortzeit, Energie pro gelöster Aufgabe und unabhängige Unit-Tests wichtiger
als isolierter Decode-Durchsatz.
