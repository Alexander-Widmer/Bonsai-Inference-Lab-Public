# Performance V4 — 2026-12-17 workstation sweep

Source: [immutable experiment](../Experiments/Tuning/2026-12-17_14-49-29/PerformanceSummary.md.txt), commit 0cd2992. All 36 requests completed (18,432 generated tokens). Native text completion, 20/2,797 prompt tokens, 512 generated tokens per request, 2 repetitions, temperature 0, seed 42. RTX 3060 Ti 8,192 MiB, 100 W configured power limit, driver 621.24, build 12303 (ba8becbe8). No production preset changes.

| Profile | Short t/s | Long t/s | Short tokens/J* | Long tokens/J* | Peak sampled active VRAM MiB |
|---|---:|---:|---:|---:|---:|
| baseline | 60.88 | 63.42 | 0.625 | 0.402 | 7706 |
| ctx8192 | 58.51 | 61.53 | 0.598 | 0.386 | 7428 |
| ctx12288 | 56.82 | 60.05 | 0.579 | 0.378 | 7568 |
| window512 | 55.99 | 58.85 | 0.570 | 0.372 | 7704 |
| window1024 | 55.66 | 59.47 | 0.567 | 0.376 | 7702 |
| draft2 | 55.30 | 64.80 | 0.563 | 0.394 | 7751 |
| ubatch128 | 55.74 | 58.47 | 0.565 | 0.366 | 7372 |
| batch1024 | 55.64 | 59.30 | 0.568 | 0.375 | 7679 |
| baseline-end | 55.65 | 59.22 | 0.567 | 0.374 | 7673 |

*Retrospective GPU request-energy estimates reconstructed from raw relative sample arrival times and rounded request durations using trapezoidal integration, not original summary values. All 36 raw traces start exactly at recorded t=0; the previous strict inequality erroneously required a sample strictly before the start. With inclusive boundary handling all traces pass coverage and gap checks. Fix adds 650 ms pre-request lead time and regression tests; no historical files rewritten. These are estimated GPU-only end-to-end energy values, not wall power or decode energy.

## Findings
- Opening baseline 60.88/63.42 t/s, closing identical baseline 55.65/59.22 t/s (-8.58%/-6.63%). Active samples (GPU utilization >=90%, within measured request) show mean temperature 43.04 -> 54.45 °C, graphics clock approximately 977 -> 895 MHz, and power 93.69 -> 95.11 W; consistent with warmup/clock/power behavior, not proof of thermal throttling. Order confounds profile comparisons.
- Draft2 long reached 64.80 t/s (+2.16% vs opening, +9.42% vs closing), peak 64.84; short 55.30. Long end-to-end 37.03 tokens/s versus opening 37.13, due to lower prompt throughput. Draft acceptance 63.95% short / 87.10% long vs baseline 76.78% / 93.92%. Different but repeatable output in both workloads; correctness not assessed.
- 8K saves 278 MiB of peak active VRAM compared to opening baseline, but is measured earlier than steady-state profiles; retains exact output on this narrow fixture. Microbatch 128 saves 334 MiB but changes long output, and lowers prompt rate. Reduced context has capacity cost; do not select solely for speed.
- Window512/1024 and batch1024 offer no convincing speed gain beyond drift. No production replacement.
- Next: repeat focused draft2 and ctx8192 with 3+ repetitions, reverse variant order, establish thermal steady state before measurements, examine repeat drift, include separate real vision/long-chat tests before adopting any change. Instrumentation fix requires workstation verification.

## Verification
Five analyzer/unit tests pass locally, including equality at request boundaries. Replaying all 36 raw GPU CSVs through the corrected energy function yields valid estimates. Windows timing after the fix not yet tested.
