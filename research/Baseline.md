# Referenzmessungen – 17.12.2026

Je 2048 Ausgabetokens, drei Wiederholungen. GPU-Powerlimit 50 %, VM mit 24 GB RAM im Hintergrund. Textprompt, kein Bildtest.

| Modell | Run 1 | Run 2 | Run 3 | Mittelwert t/s |
|---|---:|---:|---:|---:|
| 2.0 | 38.29 | 37.74 | 37.41 | 37.81 |
| 2.5 | 37.45 | 37.24 | 37.39 | 37.36 |
| 2.5 MTP | 40.50 | 40.59 | 34.77 | 38.62 |
| 2.5 Vision | 37.55 | 36.97 | 37.01 | 37.18 |
| 2.5 MTP Vision | 32.04 | 16.90 | 16.84 | 21.93 |

Mittelwerte aus gerundeten Einzelwerten. Kontextgrössen unterscheiden sich zwischen Profilen. Ursachen der MTP-Vision-Einbrüche sind ungeklärt.
