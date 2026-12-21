# V21 — Gate34 / Rows2 differential Systems traces

## Why stop using Compute for this comparison?

V20.1 completed a single Gate34 duration-only replay at 972896 ns
([published experiment](../research/Experiments/Tuning/2026-12-18_18-35-37/PerformanceSummary.json.txt)).
V20.2 session 2026-12-18_18-50-33 failed on Gate34 before Rows2 began,
despite the same minimal metric selection: NCU attached, the model
loaded, 2793-token prefill completed at 182.54 prompt t/s, then
`Failed to prepare kernel for profiling` / `Unknown error on device 0`.
No report was generated; no inference/profiler process remained.
The failure is intermittent even with minimal metrics. Its precise
cause is unknown. Neither failure nor successful single replay
establishes a hardware problem. No further blind NCU retries.

## Workstation procedure

Reuse V18's successful node-trace capture, without Compute Kernel
Replay or a new build. Each fresh isolated server uses the same
long native text prompt, 16k context, draft2/p-min .25 and six requests
(256, 256, 1, 128, 128, 1 tokens; first two warmups). The two captures
each have a bounded 300-second trace window, then offline SQLite export.
Allow about 10 minutes plus validation/export/sync.

Stop router, private preview, other inference and profilers. Apply the
existing 100 W cap manually; no GPU settings are changed by the script.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Profile-CudaV21.ps1
```

No automatic repeat. If the first complete comparison is useful,
counterbalance runtime order with `-Reverse` in a separate session.
Existing V11/V12/Gate34 build artifacts and validated comparison
evidence must still be present. `-PlanOnly` does not start a capture;
`-NoPublish` retains completed aggregate results locally.

## Analysis and interpretation

Reuse V18's verified request alignment and its two 128-minus-1-token
differentials per runtime. Check exact Control3 template and geometry
(640×1×1, 128×1×1, 13152 dynamic shared bytes, 0 static shared bytes,
168 registers in Gate34 or 162 in Rows2); retain the census of other
geometries for diagnosis. Reconcile all same-template geometry counts
and time sums with the aligned group totals. Compare signed kernel
time per extra token, mean time per incremental large-kernel call
and aggregate whole-trace kernel time differences. Report a comparable
aggregate only when exact output hashes, prompt/completion token counts,
draft/accepted counters match across the six requests and both mirrored
pairs show equal positive large-kernel call counts with no matching
launches in the one-token requests. Otherwise publish descriptive
completed diagnostics without claiming a matched speedup. Partial
capture failures do not sync.

This is an instrumented text experiment, not proof of native t/s gains,
the same tensor identity, exact decode phase or absence of spill.
All-Rows2 changes more than Control3, so a favorable result is not a
causal demonstration of a targeted Control3 patch. That would require
a separately built hybrid with numerical, text/vision quality and
sustained unprofiled performance validation.

Private raw responses, SQLite and .nsys-rep files stay under
ProfilingPrivate; compact summary, completion marker and sampled GPU
CSV files use the existing experiment sync. No production changes,
driver/firmware changes, clock changes or automatic CI. Unit tests
validate the analysis on synthetic traces; workstation capture is
not yet validated for Rows2.
