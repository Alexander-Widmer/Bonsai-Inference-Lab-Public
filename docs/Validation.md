# Automatisierte Validierung

GitHub Actions nutzt einen gehosteten Windows-Runner, nicht die lokale
BuildRunner-VM. Geprüft werden PowerShell-Parser, Python-Kompilierung,
Analyzer-Unit-Tests, Modellkonfigurations-Tests und hardwarefreie Context-Plan-Tests. Keine Modelle, keine GPU,
keine produktiven Scripts werden ausgeführt.

## Router-Preset-Format

llama.cpp erlaubt eine führende Zeile `version = 1` ausserhalb der Sektionen.
Ein direkter Aufruf von Python ConfigParser erzeugte in Workflow #47 deshalb
MissingSectionHeaderError. Der Validator
[tests/Test-ModelConfiguration.py](../tests/Test-ModelConfiguration.py)
liest die Version für die Prüfung über eine künstliche Präambel-Sektion;
die echte Models.ini wird nicht umgeschrieben.

Getestet werden Version, Sektionen, Modellpfade als GGUF-Strings, positive
Kontextgrössen, je ein Inferenzslot im Baseline-Setup und die MTP-Draft-Optionen.
Negative Tests decken falsche Version, fehlende und doppelte Sektionen sowie
ungültige Draft-Zahlen ab. Das ist eine projektspezifische strukturelle
Validierung, kein vollständiger llama.cpp-INI-Parser.

## Laufzeitprüfung

Hardware-Integration, echtes Laden der Modelle, Router-Smoke-Tests,
Vision- und Coding-Qualität erfordern die lokale Testumgebung. Syntax und
Strukturtests ersetzen diese Prüfungen nicht.
