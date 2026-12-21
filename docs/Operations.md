# Betrieb

Produktiv: C:\LocalAI\Bonsai27B. Entwicklung: C:\SourceDepot\Bonsai-Inference-Lab.

Normalbetrieb: Scripts\StartRouter.ps1 (HTTPS 127.0.0.1:8080), Monitoring\StartMonitor.ps1 (HTTP 127.0.0.1:8090).

Standardbenchmark: Scripts\Benchmark.ps1 bei laufendem Router. Seit 17.12.2026 umfasst die Matrix nur die vier Bonsai-2.5-Profile (12 Runs). Bonsai 2.0 bleibt als historische Referenz im Router, wird aber nicht mehr automatisch getestet. Mit -PlanOnly kann die Benchmark-Matrix ohne Inferenz geprüft werden.

Tuning: Router vollständig stoppen, Diagnostics\Start-Diagnostics.ps1 starten. Dieses koordiniert Optimize-BonsaiV2.ps1 und separate Instanzen auf Port 8081. Monitoring darf weiterlaufen. Keine parallelen Inferenzbenchmarks.

PowerShell-Scripts bei Bedarf mit pwsh -NoProfile -ExecutionPolicy Bypass -File <Pfad> starten; keine globale Änderung der Execution Policy erforderlich.

Bei blockiertem Tuning: Get-CimInstance Win32_Process, llama-server.exe und CommandLine prüfen. Nur identifizierte eigene Server nach Abschluss laufender Anfragen beenden.

Bekannt: JSON-Tiefenwarnung in Diagnostics; Monitoring V2 unterstützt Tuning-Sessions, weitere Telemetrie und Laufzeitvalidierung stehen aus.

## Automatischer Experiment-Sync

Benchmark und Optimize-Bonsai (V1/V2/V3) rufen nach Ende der Messungen
`scripts/Sync-Experiment.ps1` für genau die abgeschlossene Session auf.
Start-Diagnostics unterdrückt die Veröffentlichung des eingebetteten Tunings
und veröffentlicht erst das vollständige Diagnostikpaket. CollectOnly bleibt lokal.
Kein Git- oder Python-Analyseprozess läuft dadurch innerhalb der Messzeit.

- Rohe Logs bleiben in `LocalData`; der bestehende Publisher übernimmt nur die
  freigegebenen Dateitypen, mit einem Budget von 20 MiB pro Experiment.
- Der Publisher setzt den erwarteten origin, Branch main und einen sauberen
  Arbeitsbaum voraus. Er aktualisiert main nur per Fast-Forward und verweigert
  ausstehende Commits mit Änderungen ausserhalb von research/Experiments.
  Kein Force-Push; divergierende Historien müssen manuell geklärt werden.
- Fehler werden als Sync-Warnung angezeigt; die lokalen Ergebnisse bleiben erhalten.
  Bei einem Git-Konflikt zuerst den Repository-Stand korrigieren, dann den
  Publisher mit der betreffenden Session erneut aufrufen. Bereits committed
  Sessions können erneut gepusht werden, ohne einen weiteren Commit anzulegen.
- Für rein lokale Läufe: `-NoPublish` an das jeweilige Benchmark-, Tuning- oder
  Diagnostikskript übergeben.

## Kontrollierter Kontext-Sweep (Workstation)

Vor dem Sweep den Router beenden, sicherstellen, dass kein llama-server
läuft und keine weiteren Inferenzbenchmarks aktiv sind. VM- und Monitor-
Zustand gegenüber Vergleichsmessungen möglichst konstant halten.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
pwsh -NoProfile -ExecutionPolicy Bypass -File .\tests\Test-Syntax.ps1
python .\tests\Test-ModelConfiguration.py
pwsh -NoProfile -ExecutionPolicy Bypass -File .\diagnostics\Test-ContextSweep.ps1
```

Das Skript testet 8192, 16384, 24576 und 32768 konfigurierte Tokens,
standardmässig im Vision-Modus (Projektor geladen, Textprompt), Draft 1,
Chaining aus, 3 Wiederholungen, 2048 Ausgabetokens. Es verwendet je Profil
eine neue Serverinstanz, dieselben Samplingparameter und den bisherigen
Kurzprompt. Der GPU-Sampler bleibt aktiv; mit -NoGpuSampler separat testen.
Keine parallelen Tests. Startfehler und fehlgeschlagene Runs bleiben im CSV
sichtbar und werden nicht in das Ranking vollständiger Profile aufgenommen.
Mit -PlanOnly lässt sich die Profilfolge ohne Server, GPU oder Schreibzugriff
prüfen. Die Session enthält alle vier Profile und wird erst am Ende automatisch
publiziert. Optional -Mode Text oder -Mode Both und -NoPublish.

Der Kontextname ist im Profilnamen und im CSV-Feld Context enthalten.
Wichtig: Die tatsächliche Prompt-Länge bleibt kurz; daher keine Messung
eines vollständig gefüllten Kontextfensters. Long-Context-Tests folgen separat.

Echte Bildtests: siehe [Vision-Benchmark](Vision-Benchmark.md). Über `Start-Lab.ps1 -Action Vision` oder Menüpunkt 9 starten. Router vorher stoppen; der Benchmark startet beide Vision-Profile selbst und synchronisiert am Ende.

## Interaktiver Router-Vision-Smoke-Test

Bestehenden Router geordnet beenden, Repository synchronisieren und Router
mit `Start-Lab.ps1 -Action Router` neu starten. Überschreibt keine
GPU-Einstellungen; kontrolliere die Powerlimit-Zeile beim Start.
In einem zweiten Terminal:

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Test-RouterVision.ps1
```

Der Test verwendet denselben PNG-Hash, Prompt und dieselben Request-
Samplingparameter wie der Standalone-Benchmark über den realen
HTTPS-Router, ohne Zertifikatsvalidierung zu deaktivieren. Ein Text-Warm-up
lädt das Modell vor der Messung. Der bestehende Python-Scorer prüft
alle 17 Felder; angezeigt werden serverseitige Decode-Rate, Prompt-Tokens,
Wall-Time, MTP-Akzeptanz und Qualität. Standardmässig MTP-Vision; optional
`-Model Bonsai-2.5-27B-Vision` für die Variante ohne MTP.
`-PlanOnly` prüft Fixture und Request-Plan ohne Netzwerkzugriff.
Der Smoke-Test ist eine lokale Einzelmessung ohne GPU-Sampler und ohne
Experiment-Publikation, nicht die vollständige Benchmark-Matrix.
Während des Tests keine anderen Chat-Anfragen absetzen.

## Coding-Qualitätsbenchmark

Siehe [Coding-Benchmark](Coding-Benchmark.md). Der HTTPS-Router bleibt aktiv; Docker muss Linux-Container ausführen können. Coding-Code und Rohantworten werden ausserhalb der publizierten Session abgelegt.
