# V12 findings and V13 rationale

Evidence: V12 static build `2026-12-17_23-58-52`; V12 paired comparison `2026-12-18_00-22-09`. The isolated change was `PTQ1_0_PT_ROWS_34` from 4 to 2, with only `ggml-cuda.dll` differing from the source reference. The 36 backend cases passed, all 12 paired output and draft-count comparisons matched, and all eight vision requests scored 17/17 fields.

| Workload | Reference mean t/s | Rows2 mean t/s |
|---|---:|---:|
| Short | 55.67 | 53.75 |
| Long | 67.89 | 65.23 |
| Vision | 48.19 | 64.64 |

Vision mean paired gain was 38.43% (ratio of aggregate means 34.14%). Candidate vision results were consistently 63.64–65.88 t/s, while reference results varied from 39.25 to 57.43 t/s. The first two paired gains were around 15%; the later gains were around 62% as the reference slowed. Mean vision wall time moved from 20.3475 to 16.26575 s. Do not attribute the entire gain to the tile change. Text slowed in this experiment; the overall decision remains `NO_CLEAR_IMPROVEMENT`, no deployment.

Static gate3 stack reduced from 72 to 0 bytes, gate4 from 608 to 0. Register counts changed from 168 to 163 (gate3), remained 168 (gate4), and changed 168 to 162 / 167 in the gate-free fused controls. V13 measures the corresponding dynamic counters on both existing isolated binaries, with explicit shape uncertainty, before pursuing a hybrid tile specialization. No firmware, overclocking or productive preset changes.
