# V10 — PTQ1_0 hardware-counter findings and source-build decision

## Evidence

- [V9 static binary audit](../Experiments/Tuning/2026-12-17_20-56-56)
- [V10 gate3 recovered capture](../Experiments/Tuning/2026-12-17_21-47-55)
- [V10 control3 partial recovery](../Experiments/Tuning/2026-12-17_21-52-49)
- [V10 gate4/control4 fresh captures](../Experiments/Tuning/2026-12-17_21-54-21)

SM_86, RTX 3060 Ti, existing 100 W limit, unchanged production DLL
SHA-256 `bc6b31d699e502f404803c1e8efa5e94745985bbe0524fc5d5ff8cc95c9d2828`.
The last four captures completed (two per variant, eight replay passes
each); early request termination was intentional. Their observed GPU
samples retained the 100 W limit, with at most 72.16 W and 36.62 °C observed.
These sampled maxima are not guaranteed instantaneous maxima.

| Selected kernel | Captures | Mean kernel µs | Local load sectors | Local store sectors | Long scoreboard % | DRAM throughput % |
|---|---:|---:|---:|---:|---:|---:|
| control3 | 1 (partial campaign) | 29.312 | 0 | 0 | 22.92 | 57.02 |
| gate3 | 1 (recovered) | 396.256 | 522360 | 413535 | 58.34 | 33.04 |
| control4 | 2 | 34.224 | 0 | 0 | 17.72 | 49.07 |
| gate4 | 2 | 601.088 | 4200645 | 3482400 | 78.39 | 87.61 |

The four-column gate reports approximately 8.21× as many local-memory
sectors as the three-column gate in these selected launches. At 32 bytes
per sector, the sums correspond to 28.56 and 234.47 MiB respectively of
sector-equivalent traffic. They do **not** represent unique allocation
size, actual DRAM bytes or VRAM overflow. Local-memory loads/stores are
observed dynamically, consistent with V9 stack and LDL/STL observations.
They do not alone identify which source variable was spilled or whether
all the traffic was compiler register spilling. The high long-scoreboard
percentages are consistent with memory dependencies.

Gate4 individual durations were 623.872 and 578.304 µs; control4
36.928 and 31.520 µs. The gate variants have 1451 blocks × 128 threads;
the controls have 640 blocks × 128 threads, with different shared
memory and work. Do not interpret their duration ratios as isolated
gate overhead. Replayed counter timings are not unprofiled timings and
neither recovered capture is a full repeat campaign. No new tokens/s
claim is supported by V10.

Prior V7 traces measured 7488 calls of gate3 and 64 calls of gate4 per
trace. Gate3 accounted for about 86.4% of the combined additional gate3
and gate4 kernel duration in the slower trace. Prioritize the frequently
executed gate3 while also treating the severe gate4 local traffic.

## Source audit

The build-reported revision resolves in the
[PrismML fork](https://github.com/PrismML-Eng/llama.cpp/tree/ba8becbe83fc7026ead9775f9f9696b576f64417).
The relevant source file is
[mmvq-ptq1_0.cuh](https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh)
at the pinned blob `577ac774bef1fba836c064c764314bcc477d0d72`.

- Lines 101–243: `ptq1_0_pt_block_dot<ncols,nrows>` has per-column
  scales, per-column/per-row integer and float accumulators and unrolled
  row/column loops. This is a candidate for high live-register pressure,
  not a proven source mapping of the observed local-memory operations.
- Lines 285–308: `PTQ1_0_PT_ROWS_34` defaults to 4;
  `PTQ1_0_PT_MINB_34` defaults to 3 and influences launch bounds for
  three/four columns. These existing compile-time knobs are the first
  supported source-level experimental variables.
- Lines 313–316 and 354–391: gate-enabled fusion has additional partial
  sums and executes separate weight dot products. Preserve the existing
  reduction, integer correction, FMA sequence and epilogue arithmetic.
- Lines 407–529: keep the existing epilogue behavior; do not substitute
  approximate arithmetic to obtain a throughput result.

Do not modify both compile-time variables simultaneously. Do not apply a
global register cap as the first intervention: reduced registers can
increase spills. Do not change the Ada-only prefetch policy, model
weights, cache precision, speculative acceptance, clocks or power.

## Decision: V11 before testing source changes

Compile the **unmodified** full pinned revision in isolation. The vendor
binary includes native SM86 code already, so SM86-only compilation is
not in itself a speedup. It gives a controlled reference for a later
single-variable source experiment and avoids building unused architectures.
The newly installed CUDA 13.5/MSVC 19.52 is distinct from vendor build
provenance (runtime reports MSVC 19.44); the reference cannot be assumed
byte-identical or equally fast. First verify the generated CUDA binaries
and static resource observations, then run backend and model-correctness
checks in a separately controlled stage, followed by unprofiled A/B
throughput, energy and acceptance comparisons. No production deployment.
