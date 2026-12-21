# First CUDA Systems trace — 2026-12-17

Source: [published V6 experiment](../Experiments/Tuning/2026-12-17_19-44-00), commit b3ceb16. Workstation RTX 3060 Ti, 8192 MiB, driver 621.24, existing 100 W cap; runtime build 12303 (ba8becbe8), Nsight Systems 2026.6.1. The isolated server used the V5 baseline MTP settings (draft max 1, window 2048, target context 16384, target KV q8_0, draft KV q4_0). Capture: 90 s, cold startup, one native long request, idle and shutdown. This is not the V5 warmed throughput workload.

## Validation

- Published completion marker: true. 128 completion tokens, 2797 prompt tokens, 60 accepted / 67 draft tokens (89.55%). Console supplied separately: prompt 517.44 t/s, generation 61.54 t/s, 65 graph reuses, zero graph reallocations. These console timing numbers are not present in the published manifest.
- Manifest MTP log marker false; the published positive draft counters and separately supplied server log confirm MTP activity. The boolean alone is not evidence of disabled MTP.
- 183 GPU samples spanning 92.562 s. Every reported power limit 100 W; peak measured draw 100.05 W, peak GPU temperature 44.06 C, peak reported dedicated memory usage 7895 / 8192 MiB (96.37%, 297 MiB nominal headroom). Among 14 samples with GPU utilization >= 80%, mean draw 94.81 W, graphics clock range 750–1365 MHz, VRAM 7654–7726 MiB. This threshold is descriptive, not an exact inference phase or a valid request energy measurement.

## Kernel census

18,715 recorded GPU kernels, 66 unique report entries, summed duration 5209.121 ms. Top five entries account for 85.50% of summed kernel duration.

| Kernel entry (abbreviated) | Calls | Summed ms | Share |
|---|---:|---:|---:|
| mul_mat_q, ggml_type 143 | 2400 | 3432.281 | 65.89% |
| gated_delta_net_cuda | 480 | 658.063 | 12.63% |
| fwht_cuda_block | 1536 | 129.467 | 2.49% |
| unary_gated_op_kernel | 873 | 122.080 | 2.34% |
| flash_attn_ext_f16 | 96 | 111.922 | 2.15% |
| quantize_mmq_q8_1 | 2400 | 110.796 | 2.13% |

The leading two entries sum to 78.52%. Several named mul_mat_vec_ptq1_0_pt variants are present; exact meaning of the numeric ggml_type 143 and kernel implementation must be verified against this build's source. Do not equate the long whole-process census with decode-only cost.

## Host API and GPU memory operations

54,841 API calls, 38 reported names, summed duration 8783.081 ms. cudaStreamSynchronize: 6189 calls, 4320.002 ms (49.19%); cudaLaunchKernel: 20543 calls, 2584.668 ms (29.43%); cudaMemcpyAsync: 2958 calls, 1454.787 ms (16.56%). Synchronization duration can include waiting for GPU work; it is not automatically avoidable CPU overhead.

3443 GPU memory operations, summed duration 1342.927 ms. H2D: 2422 calls, 1310.023 ms (97.55% of memory-operation duration); D2H: 536 calls, 28.379 ms (2.11%); memset: 485 calls, 4.525 ms (0.34%). The capture includes initial model transfers. This cannot establish ongoing VRAM eviction, transfer sizes, PCIe saturation or shared memory spill. API, GPU kernel and memory-operation sums have different scopes and can overlap; never add them as elapsed wall time.

## Next experiment

1. Preserve this successful trace as the baseline; leave production presets, driver and GPU cap unchanged.
2. Run the same Systems capture with draft max 2 and p-min 0.00. Compare the same long workload, exact token counts, output digest, draft acceptance and kernel/transfer distribution.
3. Add phase-aware analysis of the local binary trace / SQLite export, distinguishing load, prefill and decode. Capture a short-prompt, longer-output workload to reduce prefill dominance. Do not publish raw traces by default.
4. Only after identifying actual decode hotspots, run selective Nsight Compute on the observed kernels with a validated server launch path; the workstation's standalone CLI does not expose the required draft window. Check achieved occupancy, SM/DRAM throughput, stalls and instruction mix. Do not infer Tensor Core usage, bandwidth saturation, or power-throttling causality from these aggregates alone.
5. Validate any change in repeated unprofiled V5 runs at the same 100 W cap. No winner automatically deployed.
