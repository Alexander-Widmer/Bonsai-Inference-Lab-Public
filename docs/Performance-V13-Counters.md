# V13 — paired PTQ row-tile hardware counters

This experiment does not compile, deploy or replace any runtime. It compares the exact unmodified V11 source runtime with the existing V12 rows2 DLL from build `2026-12-17_23-58-52`, after the successful numerical and output equivalence gates in comparison `2026-12-18_00-22-09`. Use the original workstation and retain both `LocalData/BuildPrivate` and `LocalData/Tuning` sessions. The production router stays untouched. The RTX 3060 Ti and its existing 100 W limit are required; no driver, clock, cache or firmware settings are changed.

## Run

Close competing inference and profiling processes normally first. Use administrative PowerShell 7 (as for V10), with CUDA 13.5 and Nsight Compute on PATH. Check the cap with `nvidia-smi --query-gpu=name,power.limit --format=csv`.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV13.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV13.ps1 -Targets gate3 -Runs 1
```

Only after the two-capture smoke has succeeded, run the full matrix:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV13.ps1 -Targets all -Runs 3
```

The full schedule has 24 captures (4 variants x 2 binaries x 3 repeats). One matched invocation per isolated server per capture. Capture time is bounded to 300 s plus cleanup/import; the smoke usually takes minutes but the full run can take considerably longer. No automatic retries. `-NoPublish` keeps completed results local. Raw reports, CSV and profiler logs remain in `LocalData/ProfilingPrivate`; completed compact summaries and GPU samples use the existing experiment publisher. Partial runs are not published automatically. `-LaunchSkip` changes the matching invocation ordinal (0 by default); do not mix different skip values in a comparison.

## Interpretation

The native short text completion uses V12's draft2/p-min .25 flags; NCU ends the request deliberately after one selected launch. It is not a full completion benchmark or a direct vision capture. Match exact mangled symbols, including the ROWS template parameter. Record local load/store sectors, duration, optional SM/DRAM/scoreboard metrics, launch dimensions, registers and shared bytes. The row tile parameter is **not** the number of rows per CTA. The pinned source (`ba8becbe`, `ggml/src/ggml-cuda/mmvq-ptq1_0.cuh`) selects rows per CTA from blocks per row, column count and row tile; the dynamic shared-memory size plus grid width allow a set of possible logical shapes to be inferred. Report intersections of those sets, not a claimed exact tensor or semantic identity. Conditional percentage deltas are descriptive only and omitted for incompatible geometry, mismatched units or zero denominator. Kernel replay and clock/cache state can distort timing. A lower local-memory counter alone does not prove a throughput benefit, register spilling or the cause of the V12 vision observation. The next experiment should be chosen based on paired evidence, not the fastest single sample.
