# V16 — MTP threshold screening on Gate34 (SM86)

## Why this experiment

[V15 sustained results](../research/Experiments/Tuning/2026-12-18_15-01-32/PerformanceSummary.json.txt)
demonstrated a substantial advantage for the complete draft2 / p-min 0.25
profile over draft1 / p-min 0.00, at the existing 100 W GPU cap:

| Native generation | Draft1 / 0.00 | Draft2 / 0.25 |
|---|---:|---:|
| Long mean t/s | 56.34 | 66.85 |
| Long minimum t/s | 56.14 | 64.66 |
| Short mean t/s | 53.00 | 57.87 |
| Long GPU tokens/J | 0.3559 | 0.3988 |
| Short GPU tokens/J | 0.5419 | 0.5912 |

The highest scored long request reached 70.72 t/s, but the final draft2
block averaged 65.06 t/s, requiring about a 7.60% relative gain
to reach 70. Peak sampled temperature was 57.88 C. All 863 active samples
(including warmup) indicated the software power cap; none indicated the
reported thermal/hardware slowdown or power brake reasons. These are
sampled observations, not proof of a sole bottleneck or a physical ceiling.

V15 changed two MTP settings together and output hashes differed between
profiles. V16 holds draft count, binary, model, KV settings, context,
temperature, seed, prompt cache policy and prompts fixed; only the
draft probability threshold changes. The V5 vendor threshold study
is not automatically transferable to the Gate34 runtime.

## Workstation

Stop production router, browser preview, other inference and profilers.
Do not benchmark while gaming or using a second GPU workload.
Keep the existing manually set 100 W power limit and driver 621.24.
No administrator rights required for the normal benchmark.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
nvidia-smi --query-gpu=name,power.limit,power.draw,temperature.gpu --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Experiment-EfficiencyV16.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Experiment-EfficiencyV16.ps1
```

No compilation, profiling replay, power/clock/fan configuration,
production preset edit, firmware update or deployment. The exact
previously built Gate34 candidate and verified model files must still
exist locally. The wrapper claims the same benchmark mutex and guards
ports/processes. Native server uses loopback 8081; original router
and preview must remain stopped. The cap, temperature, driver,
runtime dependencies and artifact hashes are checked, and an incomplete
run is not published. Existing temperature cutoff is 80 C.

## Protocol

- Text MTP model (no projector loaded), 16k context, fixed 512 generated
  tokens per request, deterministic sampling, disabled prompt caching.
- Draft max = 2; p-min = 0.10, 0.25 (V15 anchor), 0.50.
- Six blocks: 0.25 / 0.10 / 0.50 / 0.50 / 0.10 / 0.25.
- Four unscored long warmup requests per block, four additional
  conditioning requests before the first scored block (28 in total).
- Two long and two short scored requests per block, reversed workload
  order in the second round (24 scored in total).
- Total 52 requests, 26,624 generated tokens, plus six isolated server
  startups, file hashes and telemetry. Allow roughly 15–25 minutes
  depending on prefill, disk and workstations; this is an estimate.

Warmup and scores remain distinct. The mirrored schedule balances linear
order effects but cannot exclude carryover, nonlinear thermal effects
or Windows scheduling. Last-two-warmup temperature delta ≤1 C and rate
delta ≤3% are descriptive stability flags only. No automatic exclusion
or waiting for a target temperature; no assertion of thermal equilibrium.

## Reading the report

Per profile and workload: min/mean/max native generation, wall t/s,
prompt throughput, total GPU tokens/J (only when energy coverage exists),
draft acceptance, accepted and nonaccepted draft tokens per emitted token,
output equivalence vs anchor, peak VRAM and temperature. The native
timing denominator and wall/energy denominator are intentionally distinct.
Each candidate has two same-round comparisons against the anchor.
Report both rather than selecting a single peak. A promising candidate
must improve both round comparisons, preserve or improve GPU energy
efficiency, and be confirmed independently with longer and real Vision
workloads before deployment. A mean ≥70 alone is not stable ≥70;
the report also evaluates the minimum.

Draft-token counts are not CUDA kernel launch counts, and nonaccepted
draft counters are not a direct measure of wasted GPU time. If the
screening finds a credible candidate, repeat longer native requests,
then use separately instrumented Nsight Systems node traces with explicit
request/phase attribution to analyze kernel time per emitted token.
Profiler rates must not be used as native benchmark results.
Hash differences are not proof of broken quality nor evidence of quality
equivalence; coding and actual Vision fixtures are separate gates.

Results auto-sync through the existing experiment publisher (unless
`-NoPublish`); raw responses, module dumps and backend logs remain
in ignored LocalData/RuntimePrivate. Warmup metrics and GPU samples
are published alongside aggregate metrics, not raw model text.
No winner is promoted automatically.
