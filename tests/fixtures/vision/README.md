# Vision fixture v1 — Technical Dashboard

Original synthetic technical screenshot (1280 × 800 RGB PNG, 65,039 bytes).
No external artwork, real logs, or personal data. All values are deliberately synthetic.

- [Image](TechnicalDashboard-v1.png): use identical PNG bytes in every run.
- [Prompt](TechnicalDashboard-v1.prompt.txt): send this text and the image only.
- [Reference answers](TechnicalDashboard-v1.expected.json): hold back from the model; used by the automated scorer.
- [Generator](Generate-TechnicalDashboard.py): optional provenance/recreation
  (Pillow and DejaVu fonts required; the committed PNG is authoritative).

17 independently scored fields: exact alphanumeric OCR, numerical OCR,
table lookup, color/position, C# syntax repair, and simple arithmetic.
Keep JSON parsing, field accuracy and response completeness separate from performance.
An empty or truncated final response cannot pass quality validation.
The fixture is intended for the vision-capable Bonsai 2.5 profiles; it is
not a performance result. Run the benchmark via `scripts/Benchmark-Vision.ps1`; see [Vision benchmark](../../../docs/Vision-Benchmark.md) for the procedure and scoring rules.

SHA-256: `476855ee8327406b3f31fe58ed8380f8da04ad84e8f6c56fff5e7ba044737d9d`
