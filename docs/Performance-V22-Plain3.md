# V22 — Gate34 + Plain3-only tiling (SM86)

## Decision from V21

Session `2026-12-18_19-09-25` (commit `07f7b5a`): six exact request matches,
two comparable 128-minus-1-token differences. Large Control3 averaged
1.006 ms (Gate34) vs 1.598 ms (Rows2), +58.90% latency. Total differential
kernel time increased +30.97% on average. The plain three-column variant
instead fell from 625.384/612.930 ms to 407.956/408.176 ms across 6,815 incremental
calls each (−34.77%/−33.41%). These are instrumented, signed differential
kernel sums, not durations on the native request critical path. No native
speedup or proof of the specific tensor follows from this observation.

## Single change

The V22 candidate builds from the pinned pristine V11 checkout using the exact
same compiler configuration and CUDA compile commands, reproduces the
verified Gate34 source patch, then changes one template tuple. Both
fusion booleans are propagated to the common constexpr row selector.
The launch grid, dynamic shared memory, runtime switch guard and graph
fusion guard use that same policy. Static SM86 resource auditing must
find exactly these six three/four-column templates:

| Columns | Fusion | Gate | Gate34 rows | V22 rows |
|---:|---:|---:|---:|---:|
| 3 | 0 | 0 | 4 | 2 |
| 3 | 1 | 0 | 4 | 4 |
| 3 | 1 | 1 | 2 | 2 |
| 4 | 0 | 0 | 4 | 4 |
| 4 | 1 | 0 | 4 | 4 |
| 4 | 1 | 1 | 2 | 2 |

All other column policies are unchanged. The original and patched source
Git hashes are pinned; builds are isolated, with only ggml-cuda.dll
changed relative to the pinned Gate34 runtime. No model conversion or
retraining. No profiling replay. No firmware, driver, clocks, voltage,
power setting, production file or router preset changes.

## Workstation

Stop router/preview/profilers normally, ensure no other GPU workload, and
keep the existing 100 W limit. Keep the V11 and Gate34 private builds and
V21 LocalData session. Use the original CUDA/MSVC toolchain. From the repo:

```powershell
git pull --ff-only
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Experiment-CudaV22.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Experiment-CudaV22.ps1 -Jobs 2 -Runs 4
```

The full command builds (CPU only; can take a while), validates both
runtimes with 18 CPU-reference/backend cases each, then runs four balanced
pairs of each of short text, long text, and vision (24 measured requests).
Same draft2 / p-min .25, model, projector, context, sampling and vision
fixture as the reference. Logs include native decode/prompt throughput,
wall time, energy, temperatures, VRAM, output hashes and draft counters.
All pairs must match token counts, draft counts, output hashes and 17/17
vision fields. The existing V12 screening rules require ≥3% paired mean
long decode gain, every long pair positive, and no >3% mean decode or
energy regression in any workload. Four pairs are only a screen; a
positive result needs independent sustained confirmation before deployment.

To build without GPU execution, use `-Jobs 2 -BuildOnly`. Resume the
completed build (use its printed session, not the V21 session):
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Experiment-CudaV22.ps1 -CandidateSession 'YYYY-MM-DD_HH-MM-SS' -Runs 4
```

The existing experiment sync publishes completed summaries and telemetry;
private source/build and raw runtime logs remain in LocalData. Use
`-NoPublish` to disable sync. GitHub Actions remains manual-only and
repository Actions settings are not modified.

Offline validation: `python tests/Test-CudaPlain3V22.py`. Actual CUDA
compilation, dispatch and native runtime equivalence require the workstation.
