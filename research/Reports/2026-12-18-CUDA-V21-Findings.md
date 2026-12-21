# CUDA V21 — no-replay differential decision

Source: Tuning session `2026-12-18_19-09-25`, commit `07f7b5a309fd593183dac63a7a96e2d7d950fded`.

| Metric | Gate34 | Rows2 | Change |
|---|---:|---:|---:|
| Large Control3, pair 1 (µs/call) | 1013.384 | 1595.771 | +57.47% |
| Large Control3, pair 2 (µs/call) | 998.078 | 1600.202 | +60.33% |
| Plain3, pair 1 (ms sum) | 625.384 | 407.956 | −34.77% |
| Plain3, pair 2 (ms sum) | 612.930 | 408.176 | −33.41% |

All six cross-runtime requests match prompt/completion token counts, hashes,
draft and acceptance counts. Both Control3 differential pairs have 3,008
large incremental launches per runtime; Plain3 has 6,815 incremental
calls per pair/runtime. Mean Control3 latency change +58.90%; mean total
differential kernel sum change +30.97%. Both captures report a 100 W cap.
Peak sampled temperatures: 53.09 / 52.62 °C; peak VRAM 7663 / 7615 MiB.

Rows2 globally is rejected as a Control3 optimization. Selectively testing
unfused Plain3, retaining Gate34 and four-row Control3, is justified by the
two matching differential observations. This is hypothesis generation,
not causation: Rows2 also changes other kernels, profiling has overhead,
and summed kernel time is not native wall time. No 70 t/s claim.
Proceed with native V22 A/B, exact output and backend gates, no automatic deployment.
