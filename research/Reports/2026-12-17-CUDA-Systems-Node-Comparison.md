# CUDA Systems graph-node comparison — 2026-12-17

## Provenance

- [Draft 1](../Experiments/Tuning/2026-12-17_19-59-40) (7caa147).
- [Draft 2](../Experiments/Tuning/2026-12-17_20-01-26) (0f29b54).

Both completed with explicit CUDA graph node tracing (Nsight Systems 2026.6.1), RTX 3060 Ti (driver 621.24), runtime build 12303 ba8becbe8, context 16384, draft window 2048, q8_0 target KV, q4_0 draft KV, p-min 0, seed 42 and temperature 0. Artifact hashes and prompt hash match; only the advertised draft maximum differs in the flags. Each returned 20 prompt and 256 completion tokens. The output hashes differ between profiles but match their respective earlier short graph-mode runs; this is not a correctness assessment. All 186 GPU samples in each run report a 100 W limit. Both traces cover cold model loading, prefill, decode and idle; durations below are aggregate activity sums, not isolated decode time or uninstrumented V5 rates.

## Results

| Metric | Draft 1 | Draft 2 |
|---|---:|---:|
| Generation tokens/s (instrumented) | 56.1434 | 43.6056 |
| Prompt tokens/s (instrumented) | 73.2357 | 32.6039 |
| Request wall seconds | 4.859 | 6.500 |
| Draft accepted / proposed | 102/152 | 137/234 |
| Acceptance | 67.11% | 58.55% |
| CUDA GPU kernel calls | 196198 | 157141 |
| Total GPU kernel duration (ms) | 4378.696 | 6011.031 |
| CUDA graph launches | 1647 | 1375 |
| CUDA API total (ms) | 6371.914 | 7903.909 |
| cudaStreamSynchronize calls | 6206 | 7051 |
| cudaStreamSynchronize duration (ms) | 4338.824 | 5919.779 |
| GPU memory operation duration (ms) | 1429.648 | 1346.089 |
| Peak sampled VRAM (MiB) | 7708 | 7913 |
| Peak sampled temperature (C) | 43.25 | 44.38 |

Draft 2 has 19.91% fewer kernel instances and 16.51% fewer graph launches, but its summed kernel duration is 37.28% higher and instrumented generation rate is 22.33% lower. CUDA stream synchronization duration is 36.44% higher; this is a waiting-time observation, not an independent additive cause of GPU execution time. Kernel/API/memory totals can overlap.

## Kernel investigation

The three largest entries for both profiles are PTQ1_0 matrix-vector kernels. The published top-30 entries alone account for at least 76.38% (draft 1) and 86.25% (draft 2) of the summed kernel duration under the `mul_mat_vec_ptq1_0_pt` name.

| Largest kernel variant | Calls | Total ms | Mean us | Median us | Share of kernel time |
|---|---:|---:|---:|---:|---:|
| Draft 1: mul_mat_vec_ptq1_0_pt<2,4,true,true> | 9791 | 1269.318 | 129.641 | 125.023 | 28.99% |
| Draft 2: mul_mat_vec_ptq1_0_pt<3,4,true,true> | 7488 | 3261.360 | 435.545 | 422.591 | 54.26% |

These are different template specializations, not identical operations. The observed per-call mean is 3.36x and median 3.38x higher for the draft 2 dominant entry. Its aggregate difference (+1992.042 ms) exceeds the total kernel-duration increase (+1632.335 ms), with reductions elsewhere.

The previously suspicious identical demangled name `mul_mat_vec_ptq1_0_pt<4,4,true,true>` remains visible with 64 calls in each trace:

| Statistic | Draft 1 | Draft 2 |
|---|---:|---:|
| Total ms | 38.529 | 368.365 |
| Median ms | 0.596 | 5.660 |
| Min ms | 0.580 | 5.600 |
| Max ms | 0.919 | 6.516 |

The ratio of aggregate durations is 9.56x, consistent with the earlier graph-mode long and short associations. The disjoint observed duration ranges argue against one isolated outlier in these reports. Matching names and counts do not establish matching tensor/launch shapes, phase, or values. No source-level root cause has yet been identified.

## Important clock confound

The same 100 W cap does **not** imply identical GPU frequency, voltage, or Afterburner state. Filtering telemetry to power >=95 W and GPU utilization >=90% gives 8 samples for draft 1 and 10 for draft 2:

| Sampled active subset | Draft 1 | Draft 2 |
|---|---:|---:|
| Core clock mean MHz | 969.375 | 1618.5 |
| Core clock range MHz | 900–1035 | 1575–1635 |
| Memory clock MHz (all selected) | 6801 | 6801 |
| Mean draw W | 99.4075 | 99.54 |
| Mean memory utilization % | 65.75 | 46.60 |

These sparse samples mix phases and are not kernel-specific. Voltage/frequency curve was not recorded. Draft 2 was slower despite higher observed core frequency; the frequency difference prevents a matched-clock causal conclusion. High VRAM use alone is not proof of paging or shared-memory spill. The reported GPU memory operations include model loading; no isolated PCIe paging measurement is present.

## Next experiment

1. Keep the intended Afterburner profile applied before and during all trials. Do not change clocks, voltage, power cap, driver, runtime, or production presets. Repeat short node traces in 1,2,2,1 order; inspect per-trial clocks and output hashes. Reverse order helps diagnose time drift, but workload-dependent boost can still differ.
2. In the private Nsight timeline inspect the dominant <2,4,true,true> vs <3,4,true,true> kernels and the repeated <4,4,true,true> anomaly: compare actual grid/block dimensions, phase, timing and context. Export compact shape/phase evidence before making any source-level inference. The existing published aggregate summaries do not establish those dimensions.
3. After matching actual runtime source and launches, use targeted Nsight Compute counters for memory throughput, instruction mix, registers, occupancy and stalls, with a separately validated server-based Compute path. Do not bypass the current CLI flag preflight or alter administrative security policy.
4. Judge any optimization with uninstrumented V5 trials, energy measurements and quality tests. No router preset or binary changed in this analysis.

Earlier reference: [short graph comparison](2026-12-17-CUDA-Systems-Short-Comparison.md).
