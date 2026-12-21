# CUDA Systems node-mode ABBA — fast and slow Draft 2 states (2026-12-17)

## Provenance and controls

Four successful node-mode Systems captures in order 1, 2, 2, 1, on the same RTX 3060 Ti, runtime build 12303 ba8becbe8, driver 621.24, Nsight Systems 2026.6.1. All recorded artifact hashes, prompt hash, seed 42, temperature 0 and flags other than draft max match. As in the earlier node comparison, captures include cold load, native completion and idle; kernel sums are not wall time and can overlap. No production runtime/preset changed.

| Session | Commit | Draft | Generation t/s | Prompt t/s | Request s | Peak VRAM MiB | Peak temp C |
|---|---|---:|---:|---:|---:|---:|---:|
| [20-06-51](../Experiments/Tuning/2026-12-17_20-06-51) | e439943 | 1 | 56.6953 | 65.1882 | 4.844 | 7864 | 42.72 |
| [20-08-38](../Experiments/Tuning/2026-12-17_20-08-38) | fbedf9a | 2 | 56.5136 | 68.1938 | 4.828 | 7900 | 43.28 |
| [20-10-24](../Experiments/Tuning/2026-12-17_20-10-24) | 87cc5aa | 2 | 43.3143 | 34.2976 | 6.500 | 7797 | 44.28 |
| [20-12-10](../Experiments/Tuning/2026-12-17_20-12-10) | 00313af | 1 | 56.3846 | 69.6311 | 4.859 | 7716 | 43.59 |

All requests returned 20 prompt tokens and 256 completion tokens. Draft 1 outputs match one another and prior short runs (102/152 accepted); Draft 2 outputs likewise match one another and prior short runs (137/234 accepted). Draft 1 and Draft 2 output hashes differ. Draft 1 spans 0.55% of its mean generation rate; the adjacent Draft 2 run is 23.36% slower than the fast Draft 2 run. This is evidence against draft maximum or acceptance rate **alone** explaining the slowdown.

## Same-profile diagnostic comparison (Draft 2 only)

| Metric | Fast 20-08-38 | Slow 20-10-24 |
|---|---:|---:|
| Kernel instances | 157141 | 157141 |
| Distinct reported kernel names | 65 | 65 |
| Graph launch count | 1375 | 1375 |
| CUDA API calls | 38633 | 38633 |
| Kernel total ms | 4285.852 | 6003.734 |
| Stream synchronization calls | 7051 | 7051 |
| Stream synchronization ms | 4227.272 | 5871.005 |
| GPU memory operation total ms | 1370.523 | 1382.809 |
| PTQ1_0 matrix-vector share (at least, top 30) | 76.70% | 86.04% |

The same dominant kernel names have identical reported invocation counts:

| Kernel specialization | Calls per run | Fast sum ms | Slow sum ms | Ratio | Fast median us | Slow median us |
|---|---:|---:|---:|---:|---:|---:|
| mul_mat_vec_ptq1_0_pt<3,4,true,true> | 7488 | 1229.919 | 3244.383 | 2.638 | 160.990 | 413.247 |
| mul_mat_vec_ptq1_0_pt<4,4,true,true> | 64 | 37.925 | 354.578 | 9.349 | 586.399 | 5457.524 |
| mul_mat_vec_ptq1_0_pt<2,4,true,true> | 63 | 6.286 | 6.282 | 0.999 | 99.200 | 99.136 |
| mul_mat_vec_ptq1_0_pt<4,4,true,false> | 128 | 8.766 | 8.545 | 0.975 | 66.112 | 64.928 |

The two slow entries account arithmetically for +2331.117 ms of the net +1717.882 ms increase (135.70%); other work offsets part of the increase. The <4,4,true,true> duration range is completely disjoint: 563.519–675.103 us fast vs 5393.396–6917.105 us slow. The <3,4,true,true> median shifts substantially, whereas the reported <2,4,true,true> calls and <4,4,true,false> calls barely change. The prior association with Draft 2 is therefore conditional: Draft 2 also has a fast state and the anomaly is not universal for its kernel names. No invariant grid/block dimensions or live argument values have yet been established.

## Telemetry

All samples show a 100 W limit (186, 185, 185, 186 samples). Active subset: GPU utilization >=90% and reported power >=95 W (sparse samples, not necessarily decode-only).

| Session | Samples in subset | Core MHz range | Core mean MHz | Mean draw W | Memory clock MHz | Mean memory utilization % |
|---|---:|---:|---:|---:|---:|---:|
| 20-06-51 | 8 | 945–1080 | 1014.375 | 99.345 | 6801 | 66.500 |
| 20-08-38 | 8 | 975–1095 | 1021.875 | 99.470 | 6801 | 62.125 |
| 20-10-24 | 10 | 1590–1650 | 1623.000 | 99.698 | 6801 | 46.600 |
| 20-12-10 | 8 | 870–1035 | 973.125 | 99.175 | 6801 | 65.500 |

The slow state correlates with higher observed graphics clocks and lower sampled memory activity. The fast Draft 2 trace has higher peak VRAM than the slow one (7900 vs 7797 MiB), so a simplistic peak VRAM explanation does not fit this pair. Neither paging nor workload-dependent boost behavior is excluded. The high clock may be a consequence or a marker of the change in workload execution, not necessarily a cause. Equal power cap does not establish equal voltage/frequency profile. No kernel-specific clocks, memory counters, WDDM residency events, or shape evidence are available in these published summaries.

## Investigation decision

Do not change draft presets, clocks, voltage, power limit, firmware, or runtime based on these results. Do not repeat GPU workloads simply to collect the same aggregates. Next use the existing local `ProfilingPrivate/2026-12-17_20-08-38` and `ProfilingPrivate/2026-12-17_20-10-24` Nsight traces to compare per-invocation launch geometry (grid, block, registers/shared memory where recorded), timing, stream/context, and phase. Export only compact non-sensitive summary data; keep binary traces, SQLite and logs local. This can be done without another GPU profiling run. After matching the geometry and phase, consider source audit or a separately validated narrowly targeted Compute capture, with no new power or clock controls. Assess throughput and energy changes with uninstrumented V5 experiments and quality tests, not these instrumented cold traces.

See [previous graph-node comparison](2026-12-17-CUDA-Systems-Node-Comparison.md).
