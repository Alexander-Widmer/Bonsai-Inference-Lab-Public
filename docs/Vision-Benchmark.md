# Vision-Benchmark v1

## Ziel und Testmatrix

Erster tatsächlicher multimodaler Qualitäts- und Performancevergleich. Frühere
Vision-Kontext-Sweeps luden den Projektor, verwendeten aber nur Textprompts.
Dieser Test überträgt das unveränderte 1280 × 800 PNG als Base64-Daten-URL
im `image_url`-Block von `/v1/chat/completions`. Die Referenzantworten
werden ausschliesslich lokal zur Auswertung verwendet, nicht an das Modell gesendet.

| Parameter | Vision | MTP-Vision |
|---|---|---|
| Modell | 2.5-27B PTQ1_0 | 2.5-27B PTQ1_0-mtp |
| Projektor | BF16 | BF16 |
| Kontext | 16384 | 16384 |
| Ziel-KV | Q8_0 | Q8_0 |
| MTP | aus | Draft 1, Q4_0/Q4_0, Fenster 2048, Chaining aus |
| Wiederholungen | 3 | 3 |
| Max. Ausgabetokens | 4096 | 4096 |
| Sampling | Temperatur 0, Seed 42 | identisch |

Alle Profile: 99 GPU-Layer, Flash Attention, eine Slot-Instanz. Die beiden
Modelldateien unterscheiden sich; der Test misst die tatsächlich verfügbaren
Varianten, nicht isoliert den MTP-Algorithmus bei identischen Gewichten.
Parameter sind bewusst im Python-Runner fixiert, damit spätere Router-Änderungen
die Vergleichsbedingungen nicht stillschweigend verändern. Die Umgebung
`LLAMA_ARG_*` und `LLAMA_MTP_CHAIN` wird für den Kindprozess bereinigt.
Die genaue Kommandozeile, Bildhash, Prompt, Referenz, Runtime-EXE-Hash und Dateigrössen
werden in VisionConfig.json festgehalten.

## Ausführung

Router, weitere Benchmarks und möglichst auch externes Live-Monitoring beenden.
Keine bestehenden Prozesse werden automatisch gestoppt. Der PowerShell-Wrapper
verweigert den Start bei laufenden llama-server-Instanzen oder belegten Ports
8080/8081. Port 8090 erzeugt eine Warnung. Der Runner startet die eigenen
Server nacheinander auf HTTP 127.0.0.1:8081 und beendet seine Kindprozesse
im finally-Block. Internetzugriff, MCP und TLS sind für diesen isolierten
Loopback-Test nicht erforderlich. Voraussetzung: Python 3.12 (Standardbibliothek),
vorhandene Runtime/Modelle und optional nvidia-smi.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
pwsh -NoProfile -ExecutionPolicy Bypass -File .\tests\Test-Syntax.ps1
python .\tests\Test-VisionBenchmark.py
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-Vision.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-Vision.ps1
```

Alternativ `Start-Lab.ps1 -Action Vision` oder Menüpunkt 9. Ein schneller
Smoke-Test: `-Runs 1`. Ein Profil separat: `-Model Plain` oder `-Model MTP`.
Optional `-MaxTokens 8192` als neuer Versuch bei zu kurzen Antworten,
`-NoGpuSampler` für uninstrumentierte Vergleichsläufe, `-NoPublish` für lokal.
PlanOnly prüft Bildhash und Matrix ohne Inferenz oder Ergebnisverzeichnis.
Mit `-Root` einen abweichenden Installationspfad angeben.

Jedes Profil erhält einen Text-Warm-up (nicht gemessen); der erste Bildrun kann
noch kalt sein. Jeder Run sendet dasselbe Bild und denselben Prompt mit
cache_prompt=false. Internes Image-Caching wird nicht ausgeschlossen.
Das Tokenlimit ist ein Maximum, kein Sollwert. Die Messung umfasst vollständige
HTTP-Antwort inkl. Reasoning; früheres Ende ist ausdrücklich erwünscht.
Unter der Annahme 35–60 t/s und voller 4096-Tokens-Ausgabe dauert die
Standardmatrix etwa 8–14 Minuten plus Bildverarbeitung und Modellladezeit;
kürzere Antworten können die Dauer deutlich reduzieren.

## Qualität und Telemetrie

17 Felder prüfen OCR, Tabellenverständnis, Farbe, räumliche Position,
Compilerdiagnose, C#-Syntax und Rechnen. Numerische JSON-Werte werden mit
absoluter Toleranz 1e-6 verglichen; Strings müssen exakt stimmen.
Boolean oder Zahlenstrings zählen nicht als Zahlen. Zusätzliche oder
doppelte Schlüssel, Markdown-Codezäune und ungültiges JSON gelten als Fehler.

- **Status OK:** Performance-Request abgeschlossen mit positiven Ausgabe-Tokens
  und gültiger Decode-Rate. Kein Beleg für Korrektheit.
- **QualityStatus PASS:** finish_reason=stop, gültiges JSON-Objekt, alle 17
  Felder richtig und keine zusätzlichen Felder.
- **FAIL:** nicht vollständig korrekt oder ungültiges Antwortformat.
- **INCOMPLETE:** leere finale Antwort oder finish_reason ungleich stop.
- **NOT_RUN:** keine auswertbare Antwort (z. B. Server-/Transportfehler).

Auch eine abgeschnittene Antwort mit 17 richtig erkannten Feldern kann
nie PASS erhalten. Keine Nachbearbeitung, kein zweites Modell als Judge.

Der Sampler bevorzugt einen persistenten nvidia-smi-Prozess (1 Hz), liest dessen
Standardausgabe und schreibt jede vollständige CSV-Zeile direkt auf die Platte.
Falls nach drei Sekunden keine Live-Samples verfügbar sind oder der Prozess
bereits beendet ist, wird er vor dem Request gestoppt und stattdessen ein
separater Polling-Worker mit Einzelabfragen verwendet (2 Sekunden Pause zwischen
Abfragen, 4 Sekunden Timeout). Die beiden Modi werden nicht gemischt. Kein
weiterer GPU-Prozess startet parallel zur laufenden Abfrage. Der Sampler wird
nach dem HTTP-Request ausserhalb der gemessenen Wall-Time beendet. Die Messung enthält Decode- und Prompt-Rate, Ausgabe-
und Prompt-Tokens, End-to-end-Rate, Dauer, FinishReason und Rohantwort mit
Timings (inkl. MTP-Akzeptanz, sofern der Server sie liefert). Die GPU-CSV
enthält Auslastung, VRAM, Temperatur, Leistung, Takt, P-State und PCIe-Link.
`GpuSamples` zählt alle geschriebenen Zeilen, `GpuActiveSamples` nur während
des tatsächlichen HTTP-Requests empfangene Zeilen. `GpuMode` ist STREAM, POLL
oder NONE; `GpuStatus` unterscheidet OK, PARTIAL, NO_ACTIVE_SAMPLES, UNAVAILABLE,
DISABLED und NOT_RUN. `GpuMaxGapSeconds` enthält die grösste Lücke zwischen
empfangenen Samples inklusive der Request-Grenzen. Ab 4 Sekunden (STREAM) bzw.
7 Sekunden (POLL), jeweils strikt überschritten, gilt die Abdeckung als PARTIAL.
Eine fehlende Telemetrie führt zu keiner falschen Qualitäts- oder Performance-
Fehlermeldung, wird jedoch ausdrücklich protokolliert und in der Zusammenfassung
ausgewiesen. `GpuError` und `*-gpu.stderr.log` dokumentieren Diagnose und Fallback.
Die CSV ergänzt den ursprünglichen GPU-Zeitstempel um `sample_received_utc`.
Arrival-Zeiten sind keine Garantie für kontinuierliche Hardwaremessung;
fehlende Messwerte sind keine Nullwerte der Hardware. Dedicated VRAM ist kein Beweis für Shared-Memory-Auslagerung.

## Ergebnisse und automatische Veröffentlichung

`LocalData/Benchmarks/<Zeitstempel>/`:
- Results.csv / Results.json: gleiche Zeilenstruktur auch bei Fehlern.
- VisionSummary.md: Performance und Qualität je Profil.
- *-runN.json / *-runN-score.json: vollständige Antwort und Einzelbewertung je Feld.
- *-runN-gpu.csv: GPU-Rohmessung; *-runN-gpu.stderr.log: Fehler des Samplers.
- *-stderr.log / *-stdout.log: Serverstart, tatsächliche Bildverarbeitung und Inferenz.
- VisionConfig.json / VisionPrompt.txt: Reproduzierbarkeit.
- Analysis.md/json: bestehender Experiment-Analyzer bei Veröffentlichung.

Der bestehende Sync veröffentlicht erst nach dem Ende beider Profile
(oder eines explizit gewählten Profils) und nach der letzten Serverbeendigung.
Die PNG-Datei bleibt einmalig im versionierten Fixture-Verzeichnis; die
Base64-Request-Nutzlast wird nicht erneut gespeichert oder gepusht. Der Publisher
verwendet sein normales 20-MiB-Budget und prüft den Git-Arbeitsbaum.
Bei Abbruch bleiben bisherige Rohdaten lokal und es erfolgt kein automatischer
Sync. Erfolgreiche Veröffentlichung ist unabhängig von der Qualität der Antwort.

## Validierung und Grenzen

CI prüft Hash, Request-Payload, Referenzvergleiche (auch falsche Typen,
fehlende/zusätzliche Felder, ungültige JSON-Werte, abgeschnittene Antworten)
sowie Resultat-/Score-Dateien mit simulierten HTTP-Antworten. Hardwarefreie
Subprozesstests prüfen Live-CSV, Fallback bei blockierter Ausgabe, fehlendes
nvidia-smi, Baseline-Abgrenzung und lückenhafte Abdeckung. Ein Testlauf
auf echter Workstation ist erforderlich; CI besitzt weder GGUF-Dateien noch
CUDA-Inferenzhardware. Eine synthetische technische Abbildung misst
nur einen eng begrenzten Ausschnitt allgemeiner Vision-Fähigkeiten.
