# V18 — Differential Gate34 CUDA workload and manual validation

## V17 findings (2026-12-18)

Published evidence: [2026-12-18_16-07-34](../research/Experiments/Tuning/2026-12-18_16-07-34/PerformanceSummary.json.txt).
All 24 scored requests and 28 warmups completed.

| Target K/V | Long t/s | Short t/s | Long GPU tokens/J | Long draft acceptance | Long peak VRAM MiB |
|---|---:|---:|---:|---:|---:|
| Q8/Q8 | 64.44 | 55.44 | 0.3812 | 89.34% | 7963 |
| Q4/Q8 | 51.42 | 50.48 | 0.3318 | 65.22% | 7795 |
| Q8/Q4 | 54.61 | 52.39 | 0.3463 | 71.63% | 7728 |

Both candidates lost long generation throughput against the paired
anchor in both rounds. Keep Q8/Q8, 16k context, draft2, p-min 0.25,
draft Q4/Q4 and the validated Gate34 build. The lower draft acceptance
is associated with the slower variants, not proof of the sole cause.
No candidate is deployed. Peak sampled allocated memory does not
establish paging or bandwidth saturation. The 70 t/s sustained target
is still open.

## Next experiment

Trace the existing isolated Gate34 runtime with Nsight Systems CUDA
graph node tracing. No new compilation, NCU replay, firmware,
clock controls, changed power cap, model weights or production edits.
V18 reuses the exact V15 artifact/dependency checks, V4 GPU sampler,
100 W manual cap and driver 621.24; the temperature cutoff is 80 C.

A single bounded 300-second capture uses the fixed long native text
prompt, deterministic sampling, cache_prompt=false and ignore_eos=true.
Two 256-token warmups, followed by the mirrored 1 / 128 / 128 / 1
completion schedule, with at least five seconds of idle time between
requests. One-token requests may legitimately produce zero drafts.
All six completions must meet their token budgets. Before each request,
require at least 70 seconds remaining (60-second HTTP timeout plus
10-second capture margin). Finalization is bounded by 60 additional
seconds measured from the original capture start.

### Capture deadline correction (2026-12-18)

The initial run 2026-12-18_16-46-59 completed five requests in
20.72 / 28.17 / 16.27 / 22.25 / 22.16 seconds (109.57 seconds total),
then the sixth connection reset. Six five-second gaps plus startup
and validation make the original 150-second deadline insufficient;
expiry is the probable cause, not yet confirmed from the private
profiler log. The corrected 300-second capture preserves the entire
schedule, all guards and strict attribution checks. The incomplete
run must not be published or mixed with a new capture. No automatic
retry is performed.

Offline, the exported SQLite CUDA kernel activity is grouped at idle
gaps of at least two seconds. Require a unique terminal contiguous
alignment with the host request windows under a common origin offset
(with 100 ms boundary tolerance); ambiguous/missing groups are rejected.
The startup groups are excluded. The two pairs subtract the one-token
(prefill-dominated) request from the 128-token request, and normalize
signed kernel times and call-count deltas by 127 extra emitted tokens.
Report the top incremental kernel names in each pair, the total summed
kernel time and its union (overlapping kernels counted once), prompt
counts, matched hashes for same-length probes and draft counters.
The result is an approximate differential census, **not** an exact
prefill/decode phase marker, native throughput score or hardware
counter profile. First-token generation and differing graph execution
paths remain part of the reference. Do not blindly optimize a single
kernel based on one pair. Next steps require agreement between pairs
and independent unprofiled A/B timing and quality checks.

## Run

Stop inference, preview, and any other profiler at their original
consoles. Keep the existing 100 W setting applied manually. No admin
needed for the CUDA tracing configuration used here.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV18.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV18.ps1
```

Allow approximately 6–12 minutes for capture, hashing and offline export
(depending on report size and workstation speed).
If the capture or attribution fails, inspect the private logs, do not
retry blindly. Private logs, raw responses, trace reports and SQLite
remain in ignored LocalData/ProfilingPrivate. Only completed summaries,
manifest and telemetry are published via the existing sync.
The trace may be large; do not commit it. No automatic deployment.
Use -NoPublish to retain summaries locally.

## Validation policy

As of 2026-12-18 the existing GitHub workflow is manual-only
(workflow_dispatch); ordinary pushes, pull requests and automated
experiment publications do not trigger it. Repository Actions are
disabled by the owner. No runner registration or re-enabling is needed.
Offline validation on a trusted local checkout remains available:
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\tests\Test-Syntax.ps1
python -m compileall -q scripts tests
python .\tests\Test-CudaDifferentialV18.py
```

Do not connect a persistent personal runner to untrusted public
pull requests. A future public repository can use reviewed, explicitly
requested validation without exposing the workstation.
