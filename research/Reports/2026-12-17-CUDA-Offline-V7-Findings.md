# V7 offline trace result — identical launch signatures, different kernel duration

Date: 2026-12-17. [V7 result](../Experiments/Tuning/2026-12-17_20-22-27); source pair [fast Draft 2](../Experiments/Tuning/2026-12-17_20-08-38) and [slow Draft 2](../Experiments/Tuning/2026-12-17_20-10-24). See [ABBA](2026-12-17-CUDA-Systems-ABBA.md).

## Validation

The actual workstation SQLite exports passed V7's strict kernel census and top-list cross-check against the same V6 reports. The V7 completion marker records an offline SQLite operation, not a new GPU run. Source trace and SQLite hashes, identical artifact/prompt/output hashes and matching request evidence are recorded in RunManifest.json.txt. Each source contains 157141 kernel instances; 40674 are PTQ1_0 matrix-vector instances. The 31 recorded PTQ launch signatures, their counts, geometry counts and ordered signature hashes match; optional columns match and register/static/dynamic shared memory metadata is complete. Ordered signature fingerprint: 018c1415d1e48b5bbb0d985ff86a5e1fa77d4ea58eb610ea5839ac24565c13b8. Tied records do not establish strict issue order, and the hash covers these PTQ signatures, not all CUDA work.

| Metric | Fast | Slow |
|---|---:|---:|
| Full summed kernel time ms | 4285.852 | 6003.734 |
| PTQ matrix-vector summed time ms (all 12 named variants) | 3300.477 | 5178.221 |
| Share of full summed kernel time | 77.01% | 86.25% |
| Non-PTQ matrix-vector remainder ms | 985.375 | 825.513 |

The PTQ matrix-vector family adds 1877.745 ms while the remainder subtracts 159.863 ms. This explains the +1717.882 ms net change arithmetically, not necessarily causally.

## Exact suspicious launch signatures

| Field | PTQ<3,4,true,true> | PTQ<4,4,true,true> |
|---|---:|---:|
| Grid | 1451 x 1 x 1 | 1451 x 1 x 1 |
| Block | 128 x 1 x 1 | 128 x 1 x 1 |
| Registers/thread | 168 | 168 |
| Static shared memory B | 0 | 0 |
| Dynamic shared memory B | 11808 | 15744 |
| Recorded sharedMemoryExecuted B | 65536 | 65536 |
| Recorded localMemoryPerThread B | 0 | 0 |
| Recorded localMemoryTotal B | 37355520 | 67239936 |
| Calls per trace | 7488 | 64 |
| Fast median us | 160.990 | 586.399 |
| Slow median us | 413.247 | 5457.524 |
| Slow/fast sum ratio | 2.638 | 9.349 |

Each column is identical across the fast and slow trace for that specialization (excluding measured duration). Local memory metadata is not a measured local-memory-access counter and cannot establish register spilling or explain the slowdown. Both signatures report one device, context and stream within each trace. The <3,4,true,true> group reports 64 distinct graph node IDs per trace; <4,4,true,true> has no recorded graph node IDs. The latter anomaly is not limited to recorded graph-node launches. The relative time ranges (seconds from first kernel, **not request or proven prefill/decode timestamps**) are:

- <4,4,true,true>: fast 0.5414–0.5998; slow 0.5141–0.8886.
- <3,4,true,true>: fast 0.6247–5.0606; slow 0.9154–6.7484.

Both top variants have one observed launch signature per trace. The <4,4,true,true> fast range 563.519–675.103 us and slow range 5393.396–6917.105 us do not overlap.

Importantly, **168 registers/thread alone is not a sufficient explanation**: six other <4,4,...> groups also report 168 registers/thread, run in the same early relative interval, and are slightly faster in the otherwise slow trace (sum ratios 0.943–0.981). For the 3,4 variants with fusion booleans (true,false) and (false,false), the slow trace is likewise faster (sum ratios 0.759 and 0.747). The slowdown is selective, not a uniform slowdown across all PTQ work.

## Boundaries and next step

V7 establishes matching observed launch geometry and resource metadata for PTQ matrix-vector work. It does not measure dynamic input arguments, weight addresses, GPU residency/paging, achieved occupancy, actual memory throughput, instruction paths, scheduler stalls, or per-kernel clock/power state. Sparse earlier nvidia-smi samples show a correlation between the slow trace and higher graphics clock/lower memory activity, not a causal mechanism. Do not infer a driver restriction, GPU defect, or firmware issue.

Next preferred investigation: audit existing local traces for recorded context scheduling, memory transfers and residency-related events, explicitly noting missing tables/evidence; identify the exact runtime fork/source matching ggml-cuda.dll and inspect the compiled sm_86 variants using existing CUDA binary analysis tooling. Compare the fused (true,true) path with other same-register variants, without guessing what template booleans mean before checking source. If additional hardware counters are required, design a narrowly targeted, separately validated Compute experiment at the unchanged cap. No further GPU workload is needed for the offline audit. Do not modify voltage, power limit, clocks, binaries, or router presets on the basis of these results.
