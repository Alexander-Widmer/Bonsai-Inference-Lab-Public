# V11.1/V11.2 — validated local SM86 reference

Evidence: [2026-12-17_23-36-00](../Experiments/Tuning/2026-12-17_23-36-00/PerformanceSummary.md.txt),
commit `662f7b8`. Build: [2026-12-17_22-31-12](../Experiments/Tuning/2026-12-17_22-31-12/PerformanceSummary.md.txt).
RTX 3060 Ti, 8 GiB, 100 W, draft1/p-min 0.00, 16k context.

- 18/18 selected CPU-reference graph checks (12 required distinct
  shapes). All 12 measured requests passed, six valid A/B pairs and
  six exact output SHA256 matches. Vision 17/17 fields in each of
  four requests, all with finish reason stop.
- Runtime binaries and shared model/projector fingerprints stayed
  unchanged. Both sets of loaded modules verified. No production deployment.
- All sampled power limits were 100 W; maximum sampled temperature
  52.97 °C. Actual power samples reached 100.36 W; sampled values are
  not guaranteed instantaneous maxima or a whole-system power measurement.

| Workload | Vendor mean t/s | SM86 mean t/s | Paired mean delta | Vendor t/J | SM86 t/J |
|---|---:|---:|---:|---:|---:|
| Short | 57.09 | 56.45 | -1.08% | 0.59329 | 0.58542 |
| Long | 61.65 | 60.40 | -1.96% | 0.38620 | 0.38153 |
| Vision | 61.03 | 60.57 | -0.75% | 0.41293 | 0.41914 |

Vision prompt throughput was 188.43 → 201.02 t/s (+6.68%), average
request duration 17.1875 → 16.828 s (-2.09%), and GPU tokens/J +1.51%.
Vision peak sampled VRAM 7993 → 7944 MiB. Acceptance remained identical
for both runtimes: 75.86% short, 93.92% long, 91.96% vision.

The smaller local DLL does **not** demonstrate a steady-state decode gain.
Only two paired rounds, increasing temperature and different CPU backend
builds/cuBLAS fingerprints make small differences uncertain.
The successful source build and exact paired outputs are a qualified
experimental reference, not a proof that all model outputs are equivalent.
CPU-reference graph checks do not independently prove kernel dispatch.

Next: V12 changes only `PTQ1_0_PT_ROWS_34` (4 → 2) in the pinned source,
builds the CUDA target using the same toolchain and stages only the new
CUDA DLL into a private copy of this V11 runtime. V12 uses candidate vs
reference, four pairs, both numerical gates, exact equivalence checks and
verified CUDA dependencies. Default draft2/p-min 0.25 is fixed across
both sides; optional unchanged draft1 is a separate experiment.
No hardware modifications or production deployment.
