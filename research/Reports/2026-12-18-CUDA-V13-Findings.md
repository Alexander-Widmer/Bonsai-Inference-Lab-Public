# V13 findings — paired PTQ1_0 kernel counters

Source: [completed V13 experiment](../Experiments/Tuning/2026-12-18_11-55-39/PerformanceSummary.md.txt),
commit `bd5e3a010a509fbfb19cc672ce6703dabfcbcd36`.

24 successful captures (three reference/candidate pairs per target), 12/12
compatible launch-geometry pairs, 12/12 candidate durations lower. Compatible
geometry is not proof of identical tensor identity. Nsight Compute samples are
kernel replay measurements, not native whole-model throughput.

| Target | Reference mean µs | Rows2 mean µs | Duration reduction | Speedup |
|---|---:|---:|---:|---:|
| control3 | 28.50 | 27.64 | 3.0% | 1.03x |
| control4 | 32.57 | 29.81 | 8.5% | 1.09x |
| gate3 | 126.47 | 107.17 | 15.3% | 1.18x |
| gate4 | 587.98 | 128.34 | 78.2% | 4.58x |

Mean local-memory load/store sectors per capture fell from 544,125/391,770
to zero for gate3 and from 4,200,645/3,482,400 to zero for gate4.
Gate4 register usage remained 168, but stack allocation fell from 608 to
zero bytes/thread. Mean DRAM read fell from 121.27 to 39.64 MB and write
from 109.39 to 0.45 MB. Long-scoreboard stall metric declined from 79.17
to 15.58; SM throughput metric rose from 15.44% to 59.57%.
Gate3 stack fell from 72 to zero, registers from 168 to 163.

Across 432 recorded GPU samples: power cap 100 W throughout, sampled
power 20.55–75.54 W, temperature 36.16–47.09 °C, max VRAM 7970 MiB.
Profiling replay and sampling mean these are not native power averages.

## Interpretation
The data strongly support eliminating local-memory traffic in the selected
gate kernels. They do not establish whole-model acceleration. V12's
all-three/four-column rows2 candidate achieved 53.75 vs 55.67 t/s short,
65.23 vs 67.89 t/s long, and 64.64 vs 48.19 t/s vision; the vision reference
was variable, while tested output hashes, draft counts and 17/17 fields matched.
Changing all variants is thus not justified by gate-only counter gains.

V14 tests two narrower hypotheses: rows2 only for gate3/gate4, or only gate4.
Both retain the original tile for controls and other column counts. Isolated
end-to-end comparisons, numerical gates and later native profiling must
establish whether either variant is actually better. No production changes,
no hardware/firmware changes and no guaranteed 80–90 t/s.
