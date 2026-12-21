# CUDA Systems short-prompt follow-up — 2026-12-17

Experiments: [Draft 1](../Experiments/Tuning/2026-12-17_19-52-31) (c3104c2), [Draft 2](../Experiments/Tuning/2026-12-17_19-54-14) (c29c7a2). Both completed, same artifact hashes and reported flags except draft max, 20 prompt and 256 completion tokens, 100 W cap at every one of 183 samples per run. The user reported enabling MSI Afterburner 50% around the time of this test series; exact undervolt curve and when applied are not independently captured. Do not claim identical voltage/frequency profiles. Output hashes differ, therefore workloads have equal token counts but not identical generated token sequences.

| Metric | Draft 1 | Draft 2 |
|---|---:|---:|
| Proposed draft tokens | 152 | 234 |
| Accepted | 102 | 137 |
| Acceptance | 67.11% | 58.55% |
| Reported GPU kernel calls | 8830 | 9002 |
| Summed reported kernel ms | 223.384 | 600.458 |
| CUDA API calls | 36782 | 38633 |
| cudaGraphLaunch calls | 1647 | 1375 |
| cudaStreamSynchronize ms | 4454.656 | 5987.858 |
| GPU mem operation calls | 4999 | 5493 |
| GPU mem operation ms | 1395.040 | 1392.342 |
| Sampled max VRAM MiB | 7889 | 7864 |
| Sampled peak draw W | 100.10 | 99.99 |
| Sampled peak temp C | 43.16 | 44.41 |

Same demangled kernel entry mul_mat_vec_ptq1_0_pt<4,4,true,true>, 64 reported calls in each trace: 39.864 vs 376.076 ms, 9.43x; +336.212 ms accounts arithmetically for 89.16% of the +377.074 ms summed reported kernel duration. This reproduces the large association with draft max across two prompt regimes, but cannot establish causality or matching launch shapes. Published short-run hashes differ; input/activation values or sequence histories may differ too. No short-run t/s recorded in manifests.

## Important profiling limitation

The original V6 launch did not explicitly set CUDA graph trace granularity. NVIDIA documents graph-level as the default when available; graph-level capture omits underlying node activities. The very small summed visible kernel time compared to the stream synchronization time and large cudaGraphLaunch count motivates node tracing. Do not treat previous top-30 report or summed kernel time as a complete census of GPU execution. The default-mode behavior should be confirmed on the actual installed profiler. Source: https://docs.nvidia.com/nsight-systems/UserGuide/ (CUDA Graph Trace).

Next: explicit node-mode pair at the same unchanged cap, short prompt/256 tokens, with newly recorded API prompt/decode timings, request wall time, and CSV distribution fields when present. Node profiling has additional overhead; compare only matching trace modes. Inspect trace timeline before attributing events to decode. Preserve raw traces locally. No production config edits or claims of a throughput winner.
