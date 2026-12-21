# V8 — memory and synchronization audit findings

Date: 2026-12-17. [V8 experiment](../Experiments/Tuning/2026-12-17_20-31-31) ([publication commit a9c1069](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab/commit/a9c106957a675dce66b62e1b919f24c7cf9a1ef8)); [V7 findings](2026-12-17-CUDA-Offline-V7-Findings.md). V8 completed on the workstation, using the same SHA-256-identified original traces and SQLite exports as V7. No new GPU execution. Fast and slow Draft 2 sources respectively: 20:08:38 and 20:10:24; native generation 56.51 and 43.31 t/s, same 256 completion tokens, output and draft acceptance.

## Observations

| Metric | Fast | Slow | Slow minus fast |
|---|---:|---:|---:|
| CUDA memcpy records | 5488 | 5488 | 0 |
| memcpy bytes (all recorded copies) | 6612851748 | 6612851748 | 0 |
| Summed memcpy duration ms | 1365.193 | 1377.798 | +12.605 |
| Summed memset duration ms | 5.329 | 5.012 | -0.318 |
| CUDA runtime records (all) | 38633 | 38633 | 0 |
| cudaGraphLaunch calls | 1375 | 1375 | 0 |
| Summed cudaGraphLaunch duration ms | 215.715 | 230.602 | +14.886 |
| cudaStreamSynchronize calls | 7051 | 7051 | 0 |
| Summed cudaStreamSynchronize duration ms | 4227.272 | 5871.005 | +1643.734 |
| First-to-last recorded kernel span ms | 5114.690 | 6778.809 | +1664.119 |
| Recorded kernel interval union ms | 4282.164 | 5996.938 | +1714.773 |
| Gaps in kernel interval union ms | 832.525 | 781.871 | -50.654 |

The summed recorded copy duration rises by only 0.923%; both copy categories have identical record counts and bytes, and there is zero recorded GPU memcpy/memset interval overlap with either target variant in both traces. These findings do not support explicit CUDA copy traffic as the main explanation for the large slowdown. Copy duration is summed, not necessarily critical-path wall time.

The total first-to-last kernel span increases by 1664.119 ms while the union of kernel execution intervals increases by 1714.773 ms. The gaps actually shrink by 50.654 ms. Thus the arithmetic change is localized to longer recorded kernel intervals, not more elapsed gaps between recorded kernels. The union is a trace-derived time measure, not an SM-utilization measurement or proof that kernels are executing instructions throughout their intervals.

The host runtime records the same 7051 stream synchronization calls. NVIDIA's [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html) specifies that cudaStreamSynchronize waits for stream work to complete. The added summed host wait (1643.734 ms) closely tracks the added recorded kernel span. This is consistent with waiting on slower GPU work; it does not establish that synchronization calls cause the kernel slowdown. Median API sync duration is 913 ns versus 901 ns, p95 1.096 versus 1.033 ms, maximum 168.255 versus 301.041 ms. Equal counts do not prove equal dependency/scheduling behavior.

| Target specialization | Fast interval union ms | Slow interval union ms | Delta ms | Fast / slow summed overlap with recorded CUDA sync ms |
|---|---:|---:|---:|---:|
| PTQ1_0 <3,4,true,true> | 1229.919 | 3244.383 | +2014.465 | 1153.717 / 3079.206 |
| PTQ1_0 <4,4,true,true> | 37.925 | 354.578 | +316.653 | 20.851 / 284.086 |

The two targets alone add 2331.117 ms of interval-union time (they are disjoint in both traces). Other work offsets part of the increase. Sync overlaps are temporal only and may count overlapping events separately. Never add the API wait and overlapping GPU work as independent delays.

## Remaining unknowns

WDDM DMA/queue events, unified-memory CPU/GPU fault events, allocation/residency events and separate driver API activity are not recorded/exported in these traces. Absence is not evidence that paging, WDDM preemption, GPU residency pressure or related driver scheduling did not occur. No actual hardware performance counters or per-kernel power/clock data were collected. The findings do not establish a hardware defect or driver restriction. Full trace includes initialization and lacks proven decode-only phase boundaries; these are comparisons of one matched fast/slow pair, not a throughput estimate.

## Next step

Proceed to V9 offline binary/source audit of the exact installed ggml-cuda.dll and its sm_86 code, first verifying SHA-256 against the V7 manifest and locating the matching build revision/source. Identify the two exact PTQ specializations, compare static instruction/resource differences against other same-register variants, and keep raw binary disassembly local. Static code cannot explain a run-to-run timing difference by itself; use it to select hypotheses for later narrowly targeted, separately validated profiling (e.g. instruction/memory stalls, achieved throughput and scheduling/residency evidence if available). Keep the 100 W cap and production settings unchanged; no firmware changes, no driver bypass and no speculative kernel patch before evidence.
