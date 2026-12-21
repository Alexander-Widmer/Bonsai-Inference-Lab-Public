# Modellkonfiguration

Quelle: [config/Models.ini](../config/Models.ini). Workstation-Baseline.

| Profil | Kontext | MTP Draft | Vision |
|---|---:|---:|---|
| Bonsai-2.0-27B (Legacy, kein Benchmark) | 16384 | – | Nein |
| Bonsai-2.5-27B | 32768 | – | Nein |
| Bonsai-2.5-27B-MTP | 16384 | 1 | Nein |
| Bonsai-2.5-27B-Vision | 16384 | – | Ja |
| Bonsai-2.5-27B-MTP-Vision | 16384 | 1 | Ja |

Global: 99 GPU-Layer angefordert, parallel=1, Flash Attention, Jinja,
Q8_0 Target-K/V, top-p 0.95, top-k 20, min-p 0.
Temperatur 1.0 bleibt für reine Textprofile und Legacy bestehen. Beide
Vision-Presets überschreiben sie mit 0.0 (gleiche Sampling-Temperatur
wie der erfolgreiche Vision-Benchmark).

MTP: draft-mtp, maximal 1 Draft-Token, Q4_0 Draft-K/V, Window 2048.
Die Änderung von Draft 2 auf Draft 1 folgt dem
[Vision-Sweep vom 17.12.2026](../research/Reports/2026-12-17-MTP-Vision.md).
Kein Chaining in den Vergleichstests. Der Launcher entfernt LLAMA_MTP_CHAIN
für den Router-Kindprozess und stellt den ursprünglichen Wert beim Ende wieder her.
Geerbte LLAMA_ARG_* Variablen werden als mögliche Abweichungen gemeldet
(nur Namen, keine Werte), nicht automatisch gelöscht.

Die Beibehaltung von 16384 Tokens ist vorläufig; keine Empfehlung für
maximale tatsächliche Kontextbelegung aus diesen Kurzprompt-Messungen.
Tuning V3 erlaubt unterschiedliche Modi, Draft-Zahlen, Kontextgrössen und
Draft-Windows; siehe [Betrieb](Operations.md).

Absolute Pfade sind an C:\LocalAI\Bonsai27B gebunden (Workstation);
das Repository enthält keine Modelle oder privaten TLS-Schlüssel.

## Vision-Workstationprofil für die WebUI

Bevorzugtes Modell: `Bonsai-2.5-27B-MTP-Vision`. Die Hardwareparameter
entsprechen dem Standalone-Vision-Benchmark (16K, Q8_0 Ziel-K/V, Q4_0 Draft-K/V,
Draft 1, Fenster 2048, Flash Attention, 99 GPU-Layer angefordert, 1 Slot).
[100/200-W-Messungen](../research/Reports/2026-12-17-Vision-Powerlimit.md):
59.95 t/s im Mittel bei 100 W, 88.75 t/s im einzelnen 200-W-Run
(Decode, nicht End-to-End). Die GPU-Leistung wird extern eingestellt;
der Router protokolliert lediglich Powerlimit und Taktraten beim Start.

Die WebUI kann gespeicherte Requestparameter verwenden, die Server-Defaults
überschreiben. Für eine möglichst vergleichbare Chatmessung neue Unterhaltung,
genau dieses Modell, Temperatur 0, top-p 0.95, top-k 20, min-p 0, Seed 42,
max. 4096 Ausgabetokens wählen, soweit die Einstellungen verfügbar sind.
Keine zusätzlichen Tools, Systemprompts oder alten Chatkontext während
eines Vergleichs. Normale Chats dürfen davon abweichen. Die tatsächliche
Decode-Rate hängt u.a. von Kontext, Sampling, Draft-Akzeptanz, GPU-Profil
und Hintergrundlast ab. WebUI-Streaming und Promptverarbeitung beeinflussen
die wahrgenommene Gesamtzeit; kein fester t/s-Wert wird garantiert.
