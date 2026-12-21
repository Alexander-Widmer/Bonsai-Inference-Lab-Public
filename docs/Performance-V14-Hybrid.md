# V14 — Isolated gate-specific SM86 tiling

## Objective
V13 showed a large kernel-local improvement from two-row tiling, particularly for
the fused four-column gate. V12 applied the tile to all three/four-column paths;
its text results did not improve despite a promising vision result. V14 isolates
the gate path while retaining the original non-gate implementation.

| Kernel | V11 reference | V12 | V14 gate34 | V14 gate4 |
|---|---:|---:|---:|---:|
| 3 columns, plain or bias-only | 4 | 2 | 4 | 4 |
| 3 columns, fused gate | 4 | 2 | 2 | 4 |
| 4 columns, plain or bias-only | 4 | 2 | 4 | 4 |
| 4 columns, fused gate | 4 | 2 | 2 | 2 |

All other column counts and the one-column architecture-specific path retain
the original rule. No model, precision, power limit, sampling, compile flags,
production binaries or router presets are changed. The SM86-only candidate
changes two pinned source files: `mmvq-ptq1_0.cuh` and `mmvq.cu`.
The kernel-template selection, CTA geometry, shared-memory calculation and
graph fusion eligibility use the same row policy. The changed shared-memory
requirement may itself change fusion eligibility; native dispatch must therefore
be validated in a subsequent trace if the candidate is promising.

The experiment clones the locally validated V11 source without sharing objects,
verifies the original and patched Git blobs, checks compiler versions and all
186 CUDA compile commands, builds only the ggml-cuda target and audits native
SM86 resources for six exact specializations. Only ggml-cuda.dll is replaced
in a new isolated copy of the reference runtime. The original V11 and vendor
runtime are retained. The two variants are separately built and independently
compared with V11, not with one another.

## Workstation
Requires the existing V11 reference build, its reports, the completed local V13
session `2026-12-18_11-55-39`, CUDA 13.5, the same x64 MSVC compiler/toolchain
and driver 621.24. The V13 evidence hashes are pinned to the published
experiment manifest. At least 15 GiB of free disk space is checked before each
build. Stop other inference, profilers, monitoring and competing workloads for
the benchmark. Manually verify the existing 100 W limit after any reboot.
No automatic power or clock adjustment. Avoid gaming during measurement.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
nvidia-smi --query-gpu=name,power.limit,driver_version --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Experiment-CudaV14.ps1 -Variant gate34 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Experiment-CudaV14.ps1 -Variant gate34 -Jobs 2
```

After reviewing the first result, run the narrower variant if needed:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Experiment-CudaV14.ps1 -Variant gate4 -Jobs 2
```

Each variant has its own build and comparison sessions. Build runtime depends on
the workstation; the existing 4-hour build deadline remains. Optional
`-BuildOnly` does not execute GPU workloads; resume the printed build session
with `-Variant gate34 -CandidateSession '<timestamp>'` (matching variant).
`-Runs 2` is an optional smoke test, not a promotion result. By default four
rounds (24 measured requests, 16 server starts) alternate reference/candidate
order across identical short, long and real-image vision workloads. Draft 2,
p-min 0.25 and 100 W remain fixed. No Nsight replay during timing.

## Validation and publication
- Reference and candidate each run 18 numerical backend cases (12 required
  tensor shapes; 18 operation/shape checks). Both sets must match.
- All 12 measured request pairs must match prompt, completion and draft token
  counts, exact output hashes and all 17 vision fields.
- Report generation speed, wall time, prompt speed, peak VRAM and GPU energy.
- Screening: at least 3% paired mean long-generation improvement, all long
  pairs positive, no workload mean generation or efficiency regression over 3%.
  A promising result is a recommendation to replicate, not to deploy.
- Existing experiment sync publishes completed build/comparison summaries;
  private source/build/runtime logs and binaries remain in LocalData.
  Use `-NoPublish` to suppress sync. Interrupted work is not marked complete.
- No model-quality retest beyond the specified numerical/vision/response
  equivalence checks; CUDA dispatch and stability still require workstation runs.

The Python plan/parser tests and host C++ constexpr policy checks are offline;
the actual CUDA compilation and GPU validation must run on the workstation.
