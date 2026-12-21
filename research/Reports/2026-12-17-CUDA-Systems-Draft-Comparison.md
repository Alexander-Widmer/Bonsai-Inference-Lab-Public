# CUDA Systems — paired Draft 1 vs Draft 2 (2026-12-17)

Sources: [Draft 1](../Experiments/Tuning/2026-12-17_19-44-00) (b3ceb16), [Draft 2](../Experiments/Tuning/2026-12-17_19-48-06) (5f0881d). Both completion markers true. Runtime build, artifact hashes, driver, sampling settings, prompt hash, context, KV types, draft window and power-limit settings match; only --spec-draft-n-max changes from 1 to 2. These are cold whole-process traces, not warm repeated throughput measurements.

| Metric | Draft 1 | Draft 2 | Change |
|---|---:|---:|---:|
| Prompt tokens | 2797 | 2797 | equal |
| Completion tokens | 128 | 128 | equal |
| Output SHA256 | ed5ce0be... | ed5ce0be... | exact match |
| Draft proposals | 67 | 96 | +43.28% |
| Accepted draft tokens | 60 | 78 | +30% |
| Draft acceptance | 89.55% | 81.25% | -8.30 percentage points |
| CUDA kernel calls | 18715 | 20043 | +7.10% |
| Summed kernel time (ms) | 5209.121 | 5663.827 | +8.73% |
| CUDA API calls | 54841 | 57944 | +5.66% |
| Summed API duration (ms) | 8783.081 | 9779.844 | +11.35% |
| cudaGraphLaunch API calls | 714 | 551 | -22.83% |
| cudaStreamSynchronize duration (ms) | 4320.002 | 5169.778 | +19.67% |
| GPU memory operations | 3443 | 3547 | +3.02% |
| Summed GPU memory operation duration (ms) | 1342.927 | 1405.808 | +4.68% |
| Max sampled VRAM (MiB) | 7895 | 7737 | -158 MiB |
| Max sampled GPU temperature (C) | 44.06 | 44.12 | +0.06 C |
| Max measured GPU draw (W) | 100.05 | 100.08 | +0.03 W |
| Samples | 183 | 183 | equal |

Every sampled power limit is 100 W. Sampled peak VRAM is not a proof of actual peak allocation or absence of paging. The nominal headroom at the sampled maxima is 297 and 455 MiB respectively. Neither run publishes server generation/prompt throughput in its manifest. The previous Draft 1 console values are separately documented; no Draft 2 t/s comparison can be made from these published data.

## Specific kernel anomaly

| Exact reported kernel entry (abbreviated template signature) | Calls D1/D2 | Summed ms D1 | Summed ms D2 |
|---|---:|---:|---:|
| mul_mat_q<ggml_type 143,128,false,ggml_prec 30,false> | 2400/2400 | 3432.281 | 3451.901 |
| gated_delta_net_cuda<128,false,true,true,false> | 480/528 | 658.063 | 671.372 |
| mul_mat_vec_ptq1_0_pt<4,4,true,true> | 64/64 | 39.620 | 358.259 |

The last exact demangled report name matches across runs. Summed duration rose 9.04x (mean per call 0.619 to 5.598 ms); its +318.639 ms accounts arithmetically for 70.08% of the +454.706 ms total summed kernel duration. This does not establish a 9x regression for identical launch shapes, input dimensions or operating conditions; inspect individual events, grid/block dimensions and phase placement. The top-30 truncation means family subtotals are incomplete. Identical top-entry name and count alone cannot establish causality. Summed durations can overlap and are not request wall time. Synchronization can include GPU wait.

## Next action

- Persist API-returned prompt/decode timing fields in future manifests. For this run, inspect existing local log for timing lines if available.
- Reproduce the anomaly with short prompt and 256 output tokens, Draft 1 and Draft 2, at the unchanged 100 W cap. Separate startup, prefill and decode in the trace before claiming the anomaly is decode-specific. Repeat to assess variance. Original long workload remains baseline evidence.
- For subsequent phase-aware export, retain per-launch duration distribution and grid/block dimensions for the exact named kernel; investigate selected launches with a validated server-based Nsight Compute path. CLI compatibility remains unresolved.
- No production configuration change or new performance winner is justified by these two instrumented captures alone.
