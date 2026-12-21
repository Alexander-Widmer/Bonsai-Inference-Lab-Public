# V20 — Large Control3 hardware counters

V19 ([published result](../research/Experiments/Tuning/2026-12-18_17-57-09/PerformanceSummary.json.txt))
separates two previously conflated Control3 launch geometries:

| Geometry | Dynamic shared bytes | Mean time per launch (V18 node trace) | Calls per 128-token probe |
|---|---:|---:|---:|
| Smaller (V13 geometry) | 4704 | 42.04 μs | 3008 |
| Larger (V20 target) | 13152 | 989.12 μs | 3008 |

Both have grid 640×1×1, block 128×1×1 and 168 registers/thread in
Gate34. The larger group contributes 23.427 ms per extra token in the
signed V18 differential, not native generation latency. The ratio of the
two kernel times is not evidence of inefficiency: the inferred logical
work differs. V20 profiles the already-built Gate34 (four-row Control3)
against the validated all-Rows2 binary (two-row Control3, 162 registers).
It does not yet build a hybrid Control3 patch.

## Workstation

The completed V18/V19 sessions and original V18 SQLite + nsys-rep, V11,
V12 and Gate34 builds and validation evidence must still exist locally.
Do not delete these private research artifacts. First inspect the offline
launch selection in a normal PowerShell:

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV20.ps1 -OrdinalOnly
```

This reproduces the pinned V18/V19 evidence, validates the published
V19 summary hash and counts exact matching kernel launches in trace
order, including any startup matches. The first large launch of the
first fresh-server 256-token request supplies the NCU filtered skip.
It also reports ordinal counts for the subsequent requests as diagnostic
information, not as additional live profiles.

Stop router, preview and any other inference/profiler processes. Confirm
100 W manually and run **in an elevated PowerShell**:

```powershell
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV20.ps1 -Runs 1
```

Two isolated captures. Only if both complete and match the geometry,
run three alternating pairs for repeatability:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV20.ps1 -Runs 3
```

Each capture uses a fresh server, native long text, the V18 prompt,
256 requested tokens, draft2/p-min .25, fixed seed and deterministic
sampling; one exact mangled-symbol replay, inherited bounded NCU
timeout, no clock/cache override. The request is intentionally
interrupted by NCU after the selected kernel. NCU matching order may
differ from Systems GPU execution order or between binaries. A matching
symbol alone is insufficient: imported counters must have the exact
expected grid, block, registers and shared bytes. The Rows2 geometry
is predicted from both feasible Gate34 logical shapes; it may include
additional possible shapes. Neither shape proves tensor identity.
No automatic retry if the launch is wrong; keep the private report.
Do not use a larger arbitrary skip. A failed capture may require a
separate candidate trace to establish the correct launch ordinal.

Uses existing verified binaries and DLL dependencies, validates GPU,
driver, models and 100 W limit, collects 500 ms GPU telemetry and rejects
invalid cap/temperature samples (>=80°C); temperature is checked before
and after profiling, not a real-time hardware safety cutoff.
No firmware, voltage, clock, driver, production preset or runtime
changes. No automatic CI trigger. Reports and telemetry publish through
the existing sync only on successful completion; raw profiler files stay
under ProfilingPrivate. Use -NoPublish to retain results locally.

The tests exercise synthetic launch ordering and exact geometry guards.
The actual Windows trace, NCU metrics and capture selection still need
workstation validation. Counter deltas are descriptive replay results,
not proof of a native speedup. A source patch must subsequently pass
backend numerical, text/vision quality and sustained unprofiled A/B tests.

## V20.1 — first capture failure and minimal timing probe

Workstation session `2026-12-18_18-29-33` reproduced the offline census:
skip 1, zero startup matches, large-kernel ordinal 1 in all four longer
requests. GPU preflight 100 W / 36.38°C. NCU attached and the model loaded;
the 2793-token prefill completed at 542.01 prompt t/s. NCU then reported
`Failed to prepare kernel for profiling` / `Unknown error on device 0`.
No profiler report was created and no inference/profiler process remained.
This is a profiler failure, not evidence of a failed model build, a
temperature problem, or a kernel replay timeout.

The NVIDIA [Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
describes memory save/restore and extra passes for larger metric sets.
Whether that caused this failure is unknown. Do not repeat the full capture
blindly. Test one Gate34 launch using only the duration metric and launch
metadata:

```powershell
git pull --ff-only
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV20.ps1 -Probe
```

Run from elevated PowerShell with the router stopped and 100 W manually
applied. All existing symbol, geometry, provenance and temperature
guards still apply. The probe has its own result kind, no Rows2 pair,
no spill or occupancy measurements, no automatic fallback. The metric
set is intentionally smaller, not a guarantee of one replay pass; the
reported pass count is retained. If it fails again, inspect the new
private log before considering a separate graph/replay diagnostic.
No hardware, driver, clocks, cache-control, or production changes.

## V20.2 — paired single-pass timing

The published V20.1 probe
[2026-12-18_18-35-37](../research/Experiments/Tuning/2026-12-18_18-35-37/PerformanceSummary.json.txt)
captured the expected Gate34 launch (640×1×1, 128×1×1, 168 registers,
13152 dynamic shared bytes) in one pass: 972896 ns. This is 1.64%
below the V18 node-trace mean 989.12 μs for that geometry, not an
optimization measurement. All 45 GPU samples reported the 100 W
limit; maximum sampled temperature 44.97°C. Peak sampled VRAM
7607 MiB. No Rows2 measurement yet.

Use a separate timing-only paired mode, without the full metric set.
For the first pair, run from an elevated PowerShell with the router
and other inference/profilers stopped and the existing 100 W cap
manually applied:

```powershell
git pull --ff-only
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV20.ps1 -TimingOnly -Runs 1
```

If both captures succeed and the geometries match, repeat with three
pairs, alternating reference/candidate order:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV20.ps1 -TimingOnly -Runs 3
```

Each capture uses a fresh isolated server, the unchanged long native
prompt, and only duration plus launch metadata. Require exactly one
reported replay pass, valid nanosecond durations and the runtime-specific
expected launch geometry. The Gate34-derived filtered skip is verified
for every capture; Rows2 may have a different launch order, in which
case stop rather than silently selecting the wrong launch. Same
possible logical dimensions do not establish identical tensor identity.
The paired percent change is Rows2 latency relative to Gate34, so negative
is faster. Report each pair, min/median/max, and whether all pairs favor
Rows2. No statistical significance claim with three samples, and no
inference throughput or spill measurements. A successful result is not
sufficient for deployment: a targeted hybrid patch and a separate
unprofiled numerical/text/vision quality and performance A/B remain
required. Retain raw reports privately and publish only the completed
aggregate via existing sync. All previous modes and safeguards remain.
