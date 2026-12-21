# V22 — native Plain3 A/B: performance bimodality

Build session 2026-12-18_19-43-54, comparison 2026-12-18_20-07-42,
published commit 3c7dead777bba9be3a5e0168ec76cf55be61575a.
Source: PerformanceSummary.json, Results.csv and all 24 GPU CSVs.

| Workload | Gate34 mean t/s | V22 mean t/s | Gate34 slow runs | V22 slow runs |
|---|---:|---:|---:|---:|
| Short | 48.28 | 47.93 | 1/4 | 1/4 |
| Long | 46.46 | 56.21 | 2/4 | 1/4 |
| Vision | 69.58 | 47.43 | 0/4 | 2/4 |

All 24 requests completed, 12/12 exact paired output hashes and token/draft
counts, eight Vision 17/17 and 18/18 backend cases per runtime. All cap
samples met 100 W, peak temperature 54.34 C, peak VRAM 7735 MiB.
Decision NO_CLEAR_IMPROVEMENT. Do not deploy V22.

For diagnosis only, split by the observed separation at 40 t/s. Means of
request-level active-sample means (GPU utilization >=90%, samples inside
request wall time; no weighting by sample count):

| Regime | Runs | Mean active W | Mean core MHz | Mean memory utilization % | Mean allocated VRAM MiB |
|---|---:|---:|---:|---:|---:|
| Slow | 7 | 83.14 | 1741.70 | 18.35 | 7637.32 |
| Fast | 17 | 94.40 | 1129.07 | 47.24 | 7704.66 |

The slow runs occur on both binaries, despite higher core clocks and lower
power; simple clock starvation is not consistent with these observations.
The mixed aggregate ratios (+73% paired long delta, +34% paired short)
are dominated by mismatched regimes and do not demonstrate a kernel win.
Fast-only descriptive means: short 58.05 vs 57.33; long 68.72 vs 67.71;
vision 69.58 vs 67.69 t/s. This is post-hoc grouping, not a replacement
for the full results or statistically valid treatment effects.

Hypothesis: near-capacity VRAM allocation or Windows WDDM memory movement
may contribute to the slow state; no page-fault data yet. Test smaller
context allocations without changing KV precision or runtime in V23.
