# Automatische Experiment-Veröffentlichung

Lab Manager Option 5 startet Diagnostics mit drei Durchläufen je Profil, Text und Vision, Draft 2–4, ohne Chaining. Nach Abschluss wird das lokale ZIP erstellt und ausgewählte Textdateien werden unter research/Experiments/Diagnostics/<Session> veröffentlicht.

Der Publisher verlangt einen sauberen Git-Status, main und das erwartete origin-Repository. Maximal 20 MiB Quelldaten je Experiment. Die Dateien erhalten einen zusätzlichen .txt-Suffix zur einfachen Lesbarkeit; das Manifest enthält SHA256 und Originalgrösse. Lokale Rohdaten bleiben erhalten. Keine automatische Löschung.

Nur synthetische Testdaten veröffentlichen. Keine privaten Chatlogs, Zugangsdaten oder produktiven Prompts. Die GPU-XML-Dateien und Router-Logs werden nicht veröffentlicht. Die Filter sind keine vollständige Geheimnisprüfung.

Manuell: `pwsh -NoProfile -ExecutionPolicy Bypass -File ./scripts/Publish-Experiment.ps1 -SessionPath ./LocalData/Tuning/2026-12-17_01-35-49`

Opt-out: Start-Diagnostics.ps1 -NoPublish. CollectOnly wird nie automatisch veröffentlicht. Publisher -NoPush erstellt nur den lokalen Commit. Bei fehlgeschlagenem Push bleibt der Commit lokal; nach Konfliktprüfung normal pushen, niemals force pushen.

Ein abgeschlossener Diagnoseablauf kann fehlgeschlagene Einzeltests enthalten; Results.csv ist massgeblich. Automatische Rotation und vollständige Telemetriereparatur sind noch nicht implementiert.
