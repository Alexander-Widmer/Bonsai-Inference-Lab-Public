# V7 — Offline CUDA trace comparison

V7 compares already completed V6 Systems **node-mode** captures of the same workload and profile. It does not start llama-server, launch CUDA kernels, attach a profiler, query GPU counters, or modify clocks, voltage, power limits, firmware, binaries or router presets. No administrator session is required.

## First target: the fast and slow Draft 2 pair

See the [ABBA report](../research/Reports/2026-12-17-CUDA-Systems-ABBA.md).

Run from normal PowerShell 7 on the workstation:

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
python .\scripts\Compare-CudaTracesV7.py --fast 2026-12-17_20-08-38 --slow 2026-12-17_20-10-24
```

Optional `--no-publish` keeps the result local. Other completed matching V6 node sessions may be selected by timestamp. Both original traces must still be present in `LocalData/ProfilingPrivate/<session>/trace.nsys-rep`. If `trace.sqlite` is already present, V7 reads it in SQLite read-only mode. Otherwise it executes only `nsys export --type sqlite --force-overwrite=false <existing trace>` to create the SQLite export, with a bounded timeout. No profiling is involved. Python standard library only; no CUDA SDK or Docker needed to analyze an existing SQLite file.

## Evidence and fail-closed behavior

- Read both source manifests, Completed.json and kernel summaries. Require matching declared runtime, profiler, artifact hashes, flags, device, workload, sampling and output evidence. Require equal output hashes and prompt/completion/draft counts.
- Inspect SQLite columns before use. Resolve demangled names via StringIds; require timestamp and grid/block dimensions. Preserve available register count, static and dynamic shared memory, local memory, shared memory size, launch type and cache configuration. Missing optional fields are represented as null. Only PTQ1_0 matrix-vector kernels are grouped; all recorded kernel counts and summed durations are checked against the original published report, including individual PTQ top-list counts/durations. If the counts do not match, stop before completing or publishing a session.
- Group by exact recorded name and geometry/resource signature. Compare grid/block count distributions independently of optional resource metadata. Record min/median/p95/max/mean and total duration, first/last time relative to first kernel, and distinct stream/context/device/graph-node counts where available. Process-specific identifiers are not compared across sessions or published. The ordered fingerprint includes only observed PTQ names and signature data, not timestamps or IDs; tied timestamps may be ambiguous. A matching fingerprint is not proof of identical execution.
- Save hashes of original trace and SQLite inputs; check the SQLite file hash again after reading. This identifies the analyzed local artifacts, not a cryptographic link to V6 before V7.
- Use an entirely new session under `LocalData/Tuning/<timestamp>`. Save only summary JSON/Markdown, manifest and completion marker. Reuse the existing publisher/analyzer for sync to the private GitHub repository. No source session is edited. No raw SQLite, binary traces, per-invocation data, logs, prompts or generated answers are uploaded by this script.
- If publication alone fails, retry `./scripts/Publish-Experiment.ps1 -SessionPath '<completed output path>'`. If parsing or provenance validation fails, keep the source files and inspect the exact error; do not relax the validation merely to force a result.

## Interpretation and validation

A different launch signature count can explain a difference in work but does not establish causality. Matching geometry, register and shared-memory metadata narrows the investigation; it does not establish identical tensor addresses, memory residency, data values, GPU clocks or instruction paths. Full-trace timing includes cold startup, prefill, decode and idle; relative times start at the first recorded CUDA kernel. Without explicit phase annotations, no decode-only attribution is made. Nsight Systems activity metadata is not a substitute for a measured hardware counter or Nsight Compute occupancy report. Summed kernel durations can overlap.

```powershell
python .\tests\Test-CudaTraceComparison.py
```

Tests use synthetic SQLite traces (matching geometry with different duration, optional metadata and geometry differences, bad schema and census, provenance rejection, export-only fallback, and an end-to-end offline no-publish run). The real Windows Nsight SQLite exports still require validation on the workstation.

Official reference: [NVIDIA Nsight Systems Post-Collection Analysis Guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html). The export schema is version-dependent; V7 checks required columns instead of assuming full coverage.
