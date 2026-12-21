# Disaster Recovery

1. Privates Repository klonen.
2. Windows, NVIDIA-Treiber, PowerShell und Python installieren.
3. Exakt dokumentierten llama.cpp-Build und GGUF-Modelle aus verifizierten Quellen beziehen (Versionsmanifest noch offen).
4. Produktivstruktur C:\LocalAI\Bonsai27B wiederherstellen und versionierte Scripts deployen.
5. Lokale TLS-Zertifikate neu erstellen und vertrauen; private Schlüssel nicht in Git speichern.
6. Models.ini auf vorhandene Modellpfade prüfen.
7. Router, Vision, MCP, Monitoring und Benchmark einzeln validieren.
8. Hardwareprofil erst nach Stabilitätstest übernehmen.

Git allein ist noch kein vollständiges Backup: Modellartefakte, Runtime und gegebenenfalls lokale Secrets separat sichern. Automatisierter Installer noch nicht implementiert.
