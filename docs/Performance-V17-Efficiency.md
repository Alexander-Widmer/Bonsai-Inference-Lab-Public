# V17 — Gate34 target KV cache efficiency

## V16 findings (2026-12-18)

Published session: [2026-12-18_15-47-32](../research/Experiments/Tuning/2026-12-18_15-47-32/PerformanceSummary.json.txt).
All 24 scored requests and 28 warmups completed, and all six blocks met
the descriptive final-two-warmup stability hint (not proof of equilibrium).

| p-min | Long mean t/s | Short mean t/s | Long GPU tokens/J | Short GPU tokens/J |
|---|---:|---:|---:|---:|
| 0.10 | 63.33 | 54.14 | 0.3798 | 0.5531 |
| 0.25 | 64.45 | 55.67 | 0.3843 | 0.5682 |
| 0.50 | 64.19 | 54.82 | 0.3816 | 0.5593 |

Neither candidate beat 0.25 in both rounds for either workload. Long
draft acceptance increased from 87.10% (0.10) to 91.27% (0.50), but
0.25 had the highest accepted drafts per emitted token (0.6387).
Both candidates changed the fixed-length text output hashes relative
to the anchor. Keep draft2 / p-min 0.25 for screening.

The first unscored long request reached 71.09 t/s at ~1086 MHz mean
active-request clock. The final anchor block averaged 63.93 t/s;
its two long runs had ~962 and ~944 MHz mean active-request clocks.
All but three of 1218 active samples across V16 reported the software
power cap (1215/1218); the supported software thermal, hardware thermal
and hardware power brake flags were inactive in those samples.
This is evidence of a sampled power-budget constraint, not proof
of the cause of every clock change.

V16 maximum GPU-wide sampled VRAM was 7909 MiB out of 8192 MiB
(283 MiB sampled headroom), maximum temperature 60.19 C.
Memory allocation alone does not establish VRAM paging, memory
bandwidth saturation or performance causality. The older V4 vendor
8k context test did not demonstrate a clear long-workload improvement
against the drifted closing control. V17 preserves the 16k context.

## New experiment

All profiles use the validated Gate34 runtime, exact same model,
100 W cap, driver 621.24, 16k context, draft2, p-min 0.25, draft
window 2048, flash attention, and q4_0 *draft* K/V. Only one
*target* KV-cache precision flag changes at a time:

| Profile | Target K | Target V |
|---|---|---|
| q8 (anchor) | q8_0 | q8_0 |
| q4k | q4_0 | q8_0 |
| q4v | q8_0 | q4_0 |

Mixed cache types are a runtime experiment, not an asserted supported
or faster configuration. Unsupported flags, startup failures,
missing telemetry or incomplete requests abort without publishing
a completed experiment. Check the private server log before retrying.

This is a memory/compute tradeoff: smaller quantized KV storage might
reduce residency pressure or memory traffic, but conversion overhead,
kernel selection and numeric differences can also reduce throughput.
No change to the quantized model weights, projector, clock profile,
power cap, original runtime, router presets or firmware.

Six mirrored blocks q8 / q4k / q4v / q4v / q4k / q8.
Same fixed-length short/long prompts as V16, 512 completion tokens
per request, identical sampling and cache policy, 28 unscored warmups,
24 scored native text requests, 26,624 generated tokens total; allow
roughly 15–25 minutes (estimate). Report GPU-only request energy,
prompt and generation speed, min/max, acceptance, output hashes,
peak sampled VRAM, minimum sampled headroom and sample-weighted
active-request clocks, as well as both round deltas.

A performance candidate must improve native generation speed and
GPU tokens/J against the same-round baseline in both rounds per
workload; missing energy is not a pass. A memory saving alone is
an independent finding, not proof of more performance. No profile
is automatically deployed, even if faster in both workloads.
Reduced KV precision needs separate real vision, coding and long-context
recall quality validation; matching text hashes alone do not suffice.
If neither candidate improves, keep q8_0 target cache and move to
phase-resolved CUDA trace attribution (do not use profiler replay
throughput as native speed).

## Run

Stop the router and preview via their original consoles, and stop
inference/profilers before proceeding. Leave the existing 100 W setting
applied manually. No admin needed.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Experiment-EfficiencyV17.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Experiment-EfficiencyV17.ps1
```

Same mutex, isolated loopback server, artifact and dependency guards,
sampled cap verification and temperature cutoff as V16. Completed
results sync via the existing publisher; raw responses and server/module
logs stay in ignored LocalData/RuntimePrivate. Use `-NoPublish` to
retain completed results locally. No automatic retry or deployment.
