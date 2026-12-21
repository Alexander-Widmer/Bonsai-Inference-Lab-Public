# Performance V5 / CUDA profiling V6

## Scope and safety

Use the existing Bonsai 2.5 MTP text artifact and RTX 3060 Ti with its existing 100 W cap. No driver, firmware, MSI profile, clock lock, production runtime, model or router preset is modified. Experiments are sequential and use the same mutex as the coding benchmark. The scripts reject other known inference/profiler processes and occupied router/benchmark ports. No processes are automatically stopped except the experimental process they own. Stop the router in its original console, stop the monitor for controlled measurements, and let running Docker/VM/build jobs finish. Do not launch the Python files directly on the workstation; use the PowerShell wrappers.

Reference V4 experiment: [2026-12-17_15-15-49](../research/Experiments/Tuning/2026-12-17_15-15-49). Draft 2 with the long prompt reached 65.821 mean / 65.999 peak generation t/s; draft 1 reached 63.014 at the opening control. Closing control was 59.504 (−5.57%); for the short prompt it fell from 60.337 to 55.395 (−8.19%). The result is promising but drift confounds a simple opening-baseline comparison. Outputs for draft 2 differed from draft 1; this is not a correctness assessment.

## V5 — MTP probability-threshold experiment

The fixed control uses draft max 1, context 16384, draft window 2048, q8_0 target KV and q4_0 draft KV. Test draft max 2 with `--spec-draft-p-min` 0.00, 0.10, 0.25, 0.50, 0.75 and 0.90. These are probability-threshold settings advertised by the runtime, **not** an implemented adaptive policy. Their actual effect with this fork and its default sampling backend is unverified: identical acceptance or output across settings can mean the threshold does not affect this code path. Inspect runtime provenance and repeat promising results before drawing conclusions. There is no chained-draft experiment.

Each randomized round contains a control, all requested variants in seeded random order, and another control. Each server is restarted and generates a 128-token warm-up; short and long deterministic text requests are ordered randomly within each visit. The sampling seed remains 42 and temperature 0. Same fixed 512 output-token workload, ignore EOS and disabled prompt-cache request as V4. Default: 2 rounds, 32 measured requests, 16 warm-ups. V5 Vision mode additionally loads the projector, but does not process images. Real image quality is tested separately.

Control interpolation is linear by **profile visit sequence** within a round, not by elapsed time; the mean paired percentage is relative to the surrounding controls, only for successful requests with equal prompt counts. Drift above 5% is a warning, not a correction. Report paired counts, request duration, generation/prompt rates, acceptance when present, output hashes and valid GPU-only energy using the V4 500 ms sampler. Record before/after temperature and optional cumulative SW Power Capping delta (microseconds) outside the timed request. The counter window includes sampler margins and query overhead; it may include unrelated GPU work and does not measure decode-only power capping. A reset or unsupported counter is null, never zero. Fixed warm-up plus temperature logging do not guarantee thermal equilibrium. Inherited LLAMA_ARG_*, LLAMA_MTP_CHAIN, GGML_CUDA_* and CUDA_VISIBLE_DEVICES are removed **only for experimental child processes**, with removed variable names logged. This is an intentional isolation difference from V4.

Default start from the repository (normal PowerShell 7, not admin):

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
Get-Process llama-server -ErrorAction SilentlyContinue
nvidia-smi --query-gpu=name,power.limit --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-PerformanceV5.ps1 -PlanOnly
# Small pilot, six measurements plus three warm-ups:
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-PerformanceV5.ps1 -Profiles 'draft2-p025' -Runs 1
# Full default sweep, after successful pilot:
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-PerformanceV5.ps1
```

Use `-Runs 3 -Seed 123` for confirmation; `-Profiles 'draft2-p000,draft2-p050'` restricts the matrix. `-NoPublish` disables publication. The GPU power cap is checked before and after runs and sampled during timed requests; no power-setting commands are issued.

## V6 — actual CUDA kernels, separate instrumented runs

V6 Systems now directly profiles the same standalone `llama-server.exe` and all V5 inference flags, including `--spec-draft-window 2048` and `--parallel 1`. The workstation CLI does not advertise the draft window, so silently omitting it would invalidate the comparison. Nsight starts a loopback-only server on port 8081 (no production router changes) and captures CUDA events for a fixed 90 seconds, then terminates its target with the Windows `--kill=true` option. A single cold native `/completion` request uses the same prompt and sampling settings as V5 and must return the requested token count. The output hash and available draft counters are recorded, not the generated text. The trace includes model load, prefill, decode and idle; it is neither V5 warm-server throughput nor an isolated decode trace. Record explicit MTP markers and counters; missing evidence remains inconclusive. The launch checks installed runtime and profiler help before starting. If any required flag is absent, stop without publishing. The existing Compute path still requires the standalone CLI and may reject this installation; do not remove the window flag to force it. A server-based Compute path needs separate validation.

Run Nsight Systems first (normal PowerShell):

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV6.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV6.ps1 -Tool Systems -Workload Short -Draft 1
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV6.ps1 -Tool Systems -Workload Long -Draft 2
```

CPU sampling and context-switch tracing are off; CUDA API, kernel and memory trace are recorded when available. Capture is bounded to 128 generated tokens by default and 90 seconds of Systems collection plus report finalization. Wait until the report is finalized; startup and idle are included in the trace. The script checks that a nonempty CUDA kernel report exists, exports summary CSVs, and records the top 30 entries by summed duration and the total/instance count. Summed durations can overlap and do not equal wall time. GPU telemetry during profiling is diagnostic only, not an energy benchmark.

### CUDA graph node capture and timing evidence

Systems defaults to explicit `-GraphTrace Graph` (the earlier captures used the profiler default). Graph-level capture omits underlying node activities; the kernel census is therefore not a full accounting of all graph-contained kernels. Use `-GraphTrace Node` for a separate, higher-overhead study of individual node activity. Do not compare graph-mode vs node-mode timings as an optimization result. Both modes retain the same model flags and 90 s collection limit. If the profiler does not advertise the graph trace option, the preflight aborts.

The native completion manifest now records optional API prompt/generation milliseconds and tokens/sec plus measured HTTP request wall seconds. Missing or invalid optional API timing is null. Summary JSON includes average, median, minimum, maximum and standard deviation fields where present in the NVIDIA CSV. The node-level trace remains local, as before. No claim of phase separation is made by the aggregate reports.

```powershell
foreach ($Draft in 1, 2) {
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV6.ps1 -Tool Systems -GraphTrace Node -Workload Short -MaxTokens 256 -Draft $Draft
    if ($LASTEXITCODE -ne 0) { break }
}
```

Open the local trace with `Invoke-Item '<printed private path>\trace.nsys-rep'` (file association required). Identify the actual kernel names in the report. The existing Compute example is conditional on a compatible CLI with all required settings; the current workstation CLI is known to fail that preflight. Administrator privileges are required on this workstation because the normal user encountered ERR_NVGPUCTRPERM. Do not change global security settings. Example placeholder, replace with a regex matching a real observed demangled kernel:

```powershell
# In a separate administrative PowerShell 7:
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV6.ps1 `
    -Tool Compute -Kernel 'REPLACE_WITH_OBSERVED_KERNEL_REGEX' -LaunchCount 1 -NoPublish
```

Use `-LaunchSkip` to select a later matching invocation. Max three profiled launches per run. Nsight Compute replay may serialize/perturb kernels, change cache conditions and take substantial time. `--clock-control none`, `--cache-control none` and dynamic pipeline boost avoid explicit clock locks and cache flushes; replay can still perturb results. Metric CSV parsing is intentionally limited to named numeric fields; errors and empty reports fail closed. The timeout terminates only the launched experimental process tree. If a child survives an interrupted capture, inspect it and stop it manually before another experiment. No automatic publication from the recommended elevated test; publish from the normal user session after reviewing the local result.

Official documentation:
- https://docs.nvidia.com/nsight-systems/UserGuide/
- https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html

## Publication and limitations

Both use `LocalData/Tuning/<timestamp>`, the existing PerformanceSummary.json/md schema entry point and `Publish-Experiment.ps1` on completion. V5 stores Results.csv plus bracketed telemetry; V6 stores a compact report summary and profiler GPU telemetry (not inference Results.csv). Raw logs, prompt output, SQLite and binary Nsight reports remain in ignored `LocalData/PerformancePrivate` or `LocalData/ProfilingPrivate`, outside the published session. Unsupported flags, process failure, missing profiler report or failed telemetry stop before completion; no automatic publication. To retry a complete session after a Git-only failure: `./scripts/Publish-Experiment.ps1 -SessionPath '<completed path>'`.

Neither script deploys a winner or alters kernel code. Validate output quality before changing presets. The Python tests exercise planning, counter parsing, paired calculations, report parsers, and analyzer compatibility without GPU access; actual installed Windows tooling, runtime flags and profiler CSV layouts still require workstation validation.
