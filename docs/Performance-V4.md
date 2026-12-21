# Performance V4 — 100 W workstation

## Objective

Improve sustained inference and GPU energy efficiency on the RTX 3060 Ti (8 GiB), without changing the existing 100 W power limit, undervolt, driver, firmware, runtime or production router presets. Bonsai 2.0 is excluded. Coding correctness remains a separate benchmark; this experiment is not a coding-quality score.

Reference: the earlier HTTPS router vision test achieved 61.9522 generation tokens/s, 282.1444 prompt tokens/s and 17/17 correct fields. The coding suite also demonstrated workload-dependent throughput. Neither score is directly comparable against native fixed-length completion in V4.

## Runtime audit

The current installation manifest records llama.cpp build 12303 (ba8becbe8), MSVC 19.44.35230.0 and CUDA 13 DLLs. The actual installed executable is checked anew, rather than assuming the manifest is still current. The script records runtime version, SHA-256 of server, CUDA DLL, implementation DLL, model and (in Vision mode) projector, driver version, GPU name, VRAM and power limit. Hashing happens before measurements. Full runtime help and child-server logs stay local.

PrismML documents PTQ1_0 as its CUDA-oriented ternary format: https://github.com/PrismML-Eng/Bonsai-demo/blob/main/MODEL-FORMATS.md. Upstream CUDA implementation discussion: https://github.com/ggml-org/llama.cpp/pull/29676 (not evidence of the installed binary’s kernel selection or expected speed on Ampere). A ternary weight representation does not imply every operator, activation, accumulator or KV cache is ternary. For example, the current target/draft KV formats are q8_0/q4_0, and the projector is BF16. The runtime audit does not establish which CUDA kernels execute or which instructions they use. Do not assume a generic FP16 Tensor Core benchmark represents this workload.

A future source-level audit should identify the exact fork and matching revision, inspect the PTQ1_0 dispatch and small-batch verification paths, and use a separate Nsight Systems kernel trace (not a timed result) to determine where time is spent. If source/build provenance can be matched, test an isolated SM86 build against the original artifact; do not overwrite Runtime. No custom CUDA code, clock manipulation, driver patch or speculative bypass is installed by V4.

## Experiment matrix

All profiles use Bonsai 2.5 27B MTP PTQ1_0, one slot, GPU layers 99, flash attention on, q8_0 target and q4_0 draft caches, no inherited llama argument environment variables and no explicitly enabled chained drafts. Only one flag changes relative to baseline in each variant. Batch sizes not overridden use the installed runtime defaults.

| Profile | Context | Draft max | Draft window | Other |
|---|---:|---:|---:|---|
| baseline | 16384 | 1 | 2048 | runtime defaults |
| ctx8192 | 8192 | 1 | 2048 | |
| ctx12288 | 12288 | 1 | 2048 | |
| window512 | 16384 | 1 | 512 | |
| window1024 | 16384 | 1 | 1024 | |
| draft2 | 16384 | 2 | 2048 | |
| ubatch128 | 16384 | 1 | 2048 | physical batch 128 |
| batch1024 | 16384 | 1 | 2048 | logical batch 1024 |
| baseline-end | 16384 | 1 | 2048 | closing control |

Two deterministic synthetic text workload inputs (short and longer), 512 generated tokens each, temperature zero, seed 42, ignore EOS, cache_prompt disabled, native /completion. Two runs per profile and workload, 36 measured requests plus nine warm-up requests. Exact prompt SHA-256s are recorded. Native completion excludes chat-template overhead; cache disabling is requested, not proof of identical internal cache behavior. Vision mode additionally loads the projector but still uses the same text prompts: it measures the resident-projector cost, not image processing. Validate actual image input separately using Test-RouterVision.ps1.

## Workstation

Use PowerShell 7 from the repository. Keep the existing MSI profile applied. Stop the router gracefully in its console and finish any benchmark before starting; close the live monitor and idle Docker/VM/build runners for a controlled measurement (do not stop active builds). No automatic shutdown of unrelated apps.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
Get-Process llama-server -ErrorAction SilentlyContinue
nvidia-smi --query-gpu=name,power.limit --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-PerformanceV4.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-PerformanceV4.ps1 -Mode Text
```

Optional standalone audit (no inference; no automatic upload):

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-PerformanceV4.ps1 -AuditOnly
```

A smaller sweep automatically brackets selected variants with the opening and closing baselines:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-PerformanceV4.ps1 -Profiles "window512,ctx8192" -Runs 3
```

After text measurements, use `-Mode Vision` to compare the projector-loaded configuration. Use `-NoPublish` to retain the results locally. A non-100 W cap, unsupported runtime flag, server/HTTP failure or unavailable GPU telemetry stops the experiment; partial files remain local. An incomplete generation is recorded rather than counted as a successful run. Do not run the Python script directly alongside other inference processes. The launcher shares the coding benchmark mutex; the temporary HTTP server is bound to loopback port 8081 and shut down after each profile.

Restart the production router only after the sweep returns:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\Start-Lab.ps1 -Action Router
```

## Interpretation and sync

Completed sessions: `LocalData/Tuning/<timestamp>`. Results.csv is updated after each run; RuntimeAudit.json and RunManifest.json capture setup. PerformanceSummary.md/json separate workloads, record baseline deltas, exact output hashes/matches and GPU energy where coverage is valid. Closing baseline indicates drift; repeat promising profiles in reversed order and with longer runs before adopting anything. Inspect output match differences; they are a warning, not evidence of functional regression or correctness.

GPU-only energy is estimated by trapezoidal integration of one nvidia-smi stream per request, at 500 ms intervals using monotonic sample-arrival timestamps. It includes prompt plus decode plus request overhead; it is neither wall-socket energy nor decode-only energy. If samples do not bracket the request, cover at least 80% internally, or gaps exceed 1.5 seconds, the energy estimate is omitted. The cap is rechecked before profiles and after requests. Sampled cap does not exclude brief excursions between samples. Comparing sampler-on/off runs, actual GPU timestamp cadence, and total system power are follow-up experiments.

Automatic publication uses the existing Publish-Experiment.ps1 flow after completion. It stores CSV telemetry, manifests and the workload-aware analysis in research/Experiments/Tuning; private raw server logs and help remain in ignored LocalData/PerformancePrivate. A failure before completion does not auto-publish. No production configuration changes or automatic winner deployment. If sync alone fails, retry the existing publisher against the completed session.

Tests: `python tests/Test-AnalyzeExperiment.py` covers the matrix, baseline controls, energy and publication analyzer; `python tests/Test-ModelConfiguration.py` verifies existing configurations. Windows/CUDA execution requires the workstation. 
