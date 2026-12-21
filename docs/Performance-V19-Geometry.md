# V19 — Gate34 launch geometry census

## Why this is an offline experiment first

The completed V18 trace [2026-12-18_16-58-52](../research/Experiments/Tuning/2026-12-18_16-58-52/PerformanceSummary.json.txt)
contains six aligned requests, 464,660 kernel records in those requests,
matching output hashes for repeated lengths, and a constant sampled 100 W
limit. The three largest signed incremental kernel-time contributors are:

| PTQ template (ncols, ROWS, fusion, gate) | Mean ms/extra token | Pair A delta calls | Pair B delta calls |
|---|---:|---:|---:|
| (3,4,1,0) Control3 | 24.423 | 6016 | 6016 |
| (3,2,1,1) Gate3 | 8.307 | 3008 | 3008 |
| (3,4,0,0) Plain3 | 4.907 | 6815 | 6815 |

Combined: 84.05% of the net signed differential kernel time, not a
measured fraction of native decode latency. The aggregate differential
time itself varies (39.60 / 49.96 ms per extra token); prefill and
instrumentation can influence subtraction.

V13 already measured the Control3 first matching launch on the short
workload ([source](../research/Experiments/Tuning/2026-12-18_11-55-39/PerformanceSummary.json.txt)).
For the 4-row reference that geometry was grid 640x1x1, block 128x1x1,
168 registers/thread, zero static shared and 4704 dynamic shared bytes.
The possible logical shape was 48 blocks per row and 5113–5120 rows.
The 2-row runtime was 6.03%, 2.65%, and 0.23% faster for those three
replays, with zero measured local load/store sectors for both.
These ~28 microsecond launches cannot be assumed representative of
V18's much larger differential duration of ~516 microseconds per
positive incremental Control3 call (a signed ratio, not a kernel latency).
V19 therefore identifies the actual launch geometries first instead of
blindly repeating a first-launch NCU profile or recompiling.

## Run on the workstation

The original V18 raw trace and SQLite must still exist in
LocalData/ProfilingPrivate/2026-12-18_16-58-52, along with the original
completed LocalData/Tuning session. Both binary trace hashes are pinned.
No new trace export, profiler, model loading, GPU access, or admin
rights required. Normal PowerShell is enough.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
python .\scripts\Analyze-CudaGeometryV19.py --plan-only
python .\scripts\Analyze-CudaGeometryV19.py
```

Re-hashes original files and reproduces the complete V18 joined census
and paired summary before grouping the three exact template variants
by grid, block, registers/thread and static/dynamic shared memory.
All per-request target-name totals must match the original census.
Reports short/long calls and sums, signed differences per pair,
normalized mean time, and exact V13 reference geometry equivalence.
A recommended Control3 shape requires equal positive differential
call counts and positive time differences in both mirrored pairs.
Negative differences remain visible; missing metadata, changed hashes
or ambiguous V18 attribution fail closed. No raw CUDA records, source
addresses, raw model responses or private binaries are published.
Only completed aggregate reports use the established sync; use
`--no-publish` for offline-only execution.

Next: compare the 4-row and already-built 2-row Control3 variants using
matched inferred logical geometry in the long workload, retaining
the existing Gate34 policy for any eventual targeted source patch.
Use actual counters and repeated unprofiled A/B tests before asserting
a speedup. Even identical launch geometry does not prove identical
live tensor, phase, memory residency or instruction path. No
production changes or automatic deployment. The 70 t/s target remains
unproven. Unit tests exercise synthetic traces, not the workstation DB.
