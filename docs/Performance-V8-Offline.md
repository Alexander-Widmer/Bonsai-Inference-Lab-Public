# V8 — offline CUDA memory and scheduling evidence

## Purpose

The V7 analysis found identical recorded PTQ launch signatures but much longer
duration for two selected specializations in the slow Draft 2 trace. V8
audits the exact same SQLite exports for recorded memory transfers,
synchronization and residency/scheduling evidence before any further GPU work.

## Workstation

Use the local V7 session created at 20:22:27, which refers to the fast
20:08:38 and slow 20:10:24 V6 node traces. The original trace and SQLite files
must remain in LocalData/ProfilingPrivate. Do not regenerate or replace them
for this comparison.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
python .\scripts\Analyze-CudaMemoryV8.py --v7-session 2026-12-17_20-22-27
```

No administrator, CUDA workload, Nsight capture, new instrumentation,
network access for analysis, clock/power adjustment or router changes are
required. Use `--no-publish` to skip the existing Experiment Sync.
Only summary files in the new LocalData/Tuning session are published.
Original reports, databases, addresses and process IDs are not published.
The script fails closed if the source manifests, trace hashes or kernel
censuses do not match or SQLite sidecars are present. Close applications
writing to the trace exports. Never delete sidecars to bypass this guard.

## Metrics and limitations

- Exact target variants: PTQ1_0 <3,4,true,true> and <4,4,true,true> as
  identified in V7. Verify each per-name count and total time and the
  complete kernel census. Time origin is the first recorded kernel.
- CUDA memcpy: operation counts, summed duration, quantiles, byte totals,
  numeric copyKind and migrationCause codes as recorded. A missing byte
  count makes the corresponding category total unknown. Codes are not
  decoded into semantic labels without checking the export schema.
- Memset, CUDA synchronization, selected CUDA runtime and driver API
  families; unsupported schemas are labelled, not silently estimated.
- Temporal overlap with the union of the two target variants (separately).
  Summed per-event overlap can exceed the union duration if events overlap
  each other. No causal relationship or byte-level proportional attribution
  is inferred. GPU event/API durations are not wall times.
- Inventory of WDDM, unified-memory, allocation and GPU metrics tables, with
  row counts and available columns. This does not interpret scheduler or
  residency event types. Missing tables and present-but-empty tables are
  distinct and neither proves the absence of paging or memory pressure.
- Kernel interval union and gaps are not a GPU utilization measurement.
  Source traces cover the full capture, including initialization, not
  phase-delimited decoding. No new GPU counters are collected.

The report is an evidence audit, not a diagnosis of a driver defect.
Use the resulting data to decide whether offline binary/source inspection
is sufficient or if a narrowly targeted new measurement is justified.

## Validation

```powershell
python .\tests\Test-CudaMemoryAudit.py
python .\tests\Test-CudaTraceComparison.py
```

Synthetic SQLite tests cover interval unions, event categories, missing and
empty counters, unknown bytes, partial schemas, byte-for-byte input
preservation, V6/V7 provenance and end-to-end offline output. Tests do not
require an NVIDIA GPU or proprietary trace files. Actual workstation
exports still need one V8 run. The previous V7 run already validated the
kernel census on those exact source files.
