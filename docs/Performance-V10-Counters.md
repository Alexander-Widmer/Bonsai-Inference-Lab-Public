# V10 — targeted CUDA hardware-counter profiling

## Why V10

The [completed V9.1 audit](../research/Experiments/Tuning/2026-12-17_20-56-56)
identified two gate-fused PTQ kernels with local-memory load/store
instructions and stack space. The matched V7/V8 traces involved the same
kernel signatures but sharply different durations. V10 tests whether the
selected kernels actually generate local-memory traffic, with supporting
cache, throughput, occupancy and instruction-dependency stall metrics
where supported. This is a diagnostic study, not a speed benchmark and
not a causal fast/slow classification.

References: [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/),
[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/),
[Compute Triage](https://docs.nvidia.com/nsight-compute/ComputeTriage/).
The CLI queries metrics before the first capture. Missing required
local load/store sector counts or kernel duration abort; unavailable
optional counters stay absent or null, never zero.

## Workstation procedure

Finish other inference, profiling, gaming, and performance tests first.
Close the live monitor during the controlled experiment. Retain the
existing 100 W GPU cap and usual driver; do not change TDR, firmware,
voltage, clocks or GPU performance-counter permissions. Use the elevated
PowerShell already validated with the NCU smoke test. A regular PowerShell
is sufficient for plan-only.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only

nvidia-smi --query-gpu=name,power.limit --format=csv
Get-Process llama-server,ncu,nsys -ErrorAction SilentlyContinue

pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV10.ps1 -PlanOnly
```

If any server or profiler is running, close it normally before continuing.
The launcher refuses occupied ports 8080/8081 or active inference/profilers.
First capture **one** three-column gate kernel, then inspect the result:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Profile-CudaV10.ps1 `
    -Targets gate3 -Runs 1
```

Only after this integration test passes, run the four-variant matrix:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Profile-CudaV10.ps1 `
    -Targets all -Runs 2
```

Targets: gate3, gate4, control3, control4 (gate-disabled but fusion-enabled).
The round order is seeded (42); each sample uses a new isolated server.
Default launch skip is zero. Optional -LaunchSkip 0..32 selects a later
matching invocation, with the same limit of one profiled launch per
process. It does not establish a decode-only phase. Do not auto-retry on
driver, replay, or memory errors.

## V10.1 — recover compressed reports (2026-12-17)

The first workstation capture (`2026-12-17_21-09-30`, gate3) reached the
exact requested mangled kernel and completed eight replay passes. NCU
2026.4 exported `gate3-r1.ncu-repz` (1,923,253 bytes), but V10 expected
only `.ncu-rep` and stopped before reading the counters. NVIDIA introduced
compressed reports in Nsight Compute 2025.4. V10.1 accepts both report
formats without renaming or decompressing them manually.

Recover the existing smoke capture before doing any more profiling:

```powershell
git pull --ff-only
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Profile-CudaV10.ps1 `
    -RecoverSession '2026-12-17_21-09-30'
```

After the smoke import succeeds, the interrupted matrix can be recovered
as an explicitly labeled subset:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Profile-CudaV10.ps1 `
    -RecoverSession '2026-12-17_21-09-58' -AllowPartialRecovery
```

Recovery invokes NCU's offline report import only. It does not start
llama-server, change GPU settings, collect new hardware counters, or
require elevation. It validates the original manifest, saved 100 W
telemetry, archived provenance, profiler version, completed replay log,
exact kernel and launch geometry. The original session stays intact;
the new session records report and source-log hashes and publishes the
compact counters via the existing sync. Use `-NoPublish` to keep it local.
Only import each source once successfully; a partial recovery does not
complete the original matrix. The original HTTP outcome and post-capture
DLL hash were not persisted by the failed run and are not inferred.

The NCU warning about backing up device memory to system memory during
kernel replay describes profiling overhead; it is not evidence that
unprofiled inference spills into Windows shared GPU memory. The large
metric-discovery dump and binary reports remain in ignored private logs.

### V10.2 — native Windows CSV encoding

The recovery at `2026-12-17_21-16-12` successfully exported the report's
raw CSV, but strict UTF-8 decoding failed on byte `0x92`. V10.2 first
checks Unicode encodings, then uses strict Windows-1252 for a non-UTF-8
export (recording the chosen encoding and original byte hash). Swiss
apostrophe thousands grouping is supported only when every group has
exactly three digits and the separator is consistent. No ambiguous decimal
commas, instance lists or malformed numeric data are silently converted.
The original report, kernel identity, launch geometry and mandatory
counter checks remain unchanged. Re-run the **original** recovery command
above, not a new GPU capture or recovery of the failed recovery session.
The actual workstation CSV still needs to pass validation; synthetic tests
cover UTF-8, UTF-16 and Windows-1252 including byte `0x92`.

## Validation and scope

The actual V9.1 symbol hashes and V7/V8 source manifests are checked.
The Runtime EXE, DLLs and model must match the source artifact hashes.
The driver and power limit are verified, and the V7 short native workload,
Draft 2, context and sampling parameters are retained. No production
preset is changed.

NCU receives the full exact mangled kernel name, individual CUDA graph
nodes, kernel replay, one matching launch, clock control none, cache
control none, explicit dynamic Tensor Core boost state instead of NCU's
default stable setting, config-file off and a requested metric list
(rather than the full set). NCU controls the number of necessary replay
passes; one selected launch is not necessarily one replay pass.
The tool terminates its own temporary target after collecting that
launch. The HTTP request is expected to disconnect: there is deliberately
no validated completed model output or tokens/s measurement. A startup-only
match before the server health check is rejected; a report after health
and request is still not proof of which inference phase was captured.
If no match is found or the target hangs, capture is bounded to approximately
five minutes plus cleanup, and the owned process tree is stopped. Reports
are accepted only with one matching full symbol, valid V7 launch geometry
and numeric mandatory counters. A nonzero profiler exit or reported error
aborts. If a process remains after failure, inspect it before restarting;
do not terminate unrelated processes.

Local memory in CUDA is thread-private address space, not Windows shared
GPU memory. Measured sector counters can reflect spilling or other
compiler-generated local storage. Cache state, live addresses and
replay perturbations matter. Comparisons across different geometries
must not be attributed solely to gate or column count. The study does
not measure WDDM residency/preemption and cannot establish the cause of
the former fast/slow runs by itself. Do not compare instrumented timing
with standard t/s benchmarks.

## Data, sync and tests

The report and raw CSV, help output, query results and profiler log stay
under ignored LocalData/ProfilingPrivate/<session>. Only compact counter
summaries, hashes, manifest, completion marker and GPU telemetry go to
LocalData/Tuning and the existing experiment publisher. -NoPublish
retains summaries locally. Failed sessions are not automatically
published; inspect their private logs and any PartialCounters.json.
After the smoke test, use the normal sync workflow if Git credentials
are unavailable in the elevated shell.

```powershell
python .\tests\Test-CudaHardwareCounters.py
```

Synthetic CSV/plan regression tests are run in CI; the actual NCU capture
requires workstation validation. The V10 provenance checks have also been
exercised with the published V6–V9 summary files, reconstructing the
original CRLF V7 digest exactly where Git normalized line endings.
