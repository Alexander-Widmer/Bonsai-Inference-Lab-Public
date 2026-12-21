# V15 — Gate34 sustained efficiency and browser preview

## Findings and limits

V14 Gate34 and Gate4 both passed 18 numerical backend cases each and matched
all 12 paired outputs, including the vision fixture (17/17 fields). Gate4
alone eliminated the four-column gate stack but was not an improvement.
At 100 W, the measured mean generation rates were:

| Variant | Short | Long | Vision |
|---|---:|---:|---:|
| Gate34 | 56.59 | 66.93 | 66.43 |
| Gate4 | 54.73 | 64.61 | 58.48 |

These are separate A/B studies with their own references. Gate34's mean paired
long gain was +2.80%; Gate4's was -0.39%. Gate34's last three long runs averaged
65.86 t/s, needing +6.28% to reach 70. The active/high-power samples from
Gate34 long run 1 vs run 4 showed ~1045 vs ~991 MHz core clock, both ~99.5 W
and 6801 MHz memory clock. This suggests a power-budget/clock constraint;
it is not proof of temperature throttling or a hard performance ceiling.
Short text has lower acceptance than long text (64.17% vs 89.34% at draft2).

Sources:
- [Gate34](../research/Experiments/Tuning/2026-12-18_12-42-26/PerformanceSummary.md.txt)
- [Gate4](../research/Experiments/Tuning/2026-12-18_13-39-35/PerformanceSummary.md.txt)

## Browser preview

Production `StartRouter.ps1` continues to run the original vendor runtime,
with the existing draft1 preset. The pinned V11/Gate34 compiled server has
`LLAMA_BUILD_UI=OFF` and `LLAMA_OPENSSL=OFF`; its native WebUI and TLS are
not assumed available. Do not mix the vendor DLLs and the SM86 research
runtime. Instead, the preview uses the actual pinned Gate34 executable at
loopback HTTP port 8081 and a separate stdlib HTTPS frontend bound to
127.0.0.1:8082 using the existing certificate. No production config or
binary is overwritten. Stop active inference/profilers first and manually
verify 100 W. The preview shares the workstation accelerator with production,
so simultaneous processes are disallowed.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Experiment-EfficiencyV15.ps1 -Preview
```

Opens https://127.0.0.1:8082 in the browser. The default is Vision and
draft2/p-min 0.25, temperature 0, seed 42. Choose `-Mode text` for the
non-projector text profile, or `-Profile draft1` for draft1/p-min 0.
Stop with Ctrl+C before running the other profile or benchmark.
This is a small distinct chat client, not the vendor WebUI or a model
router. It supports text, local PNG/JPEG/WebP (Vision mode only), and
the actual reported timing fields after complete responses, not streaming.
No remote image URLs, arbitrary API routes or MCP/web tools. The local
backend is HTTP-only while the preview is running; do not expose it
outside the loopback interface. Existing certificate trust is required;
do not bypass browser TLS warnings. Raw backend logs are private and chats
are never uploaded by this script. Chat sessions are in browser memory only.

## Sustained diagnosis

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Experiment-EfficiencyV15.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Experiment-EfficiencyV15.ps1
```

No compilation. Both complete profiles use the exact same Gate34 DLL
from build session 2026-12-18_12-21-36, with published SHA-256 pinned in
the launcher and all other binaries verified against V11. Model weights
and dependencies also match prior evidence. No speculative chaining.
The ABBA order is draft2 / draft1 / draft1 / draft2. Each server block
warms with three fixed 512-token long requests, then measures four long
and two short requests. This gives 24 measured and 12 warmup requests;
warmup rows are excluded from the measured statistics. Both profiles
use the same text model, context, prompts, q8/q4 cache settings, temperature,
seed and disabled prompt cache. No image projector in this diagnosis.
The protocol does not assert a thermal equilibrium; inspect warmup and
measured temperature and clock trajectories. A fixed warmup is used
rather than manipulating fan/clock/power settings.

Record native generation and wall throughput separately, min/mean/max,
all-at-least-70, MTP acceptance, output equivalence, GPU tokens/J, peak
VRAM and temperature, clock and utilization. Optional clock-event reason
fields (power cap, software/hardware thermal slowdown, hardware power
brake) are enabled only if driver actually reports them. Active-sample
fractions are descriptive, not time-exact causal attribution. No Nsight
replay or application profiling overhead in the native timed requests
beyond the existing 500 ms nvidia-smi sampler. Later native Nsight
traces can investigate kernel dispatch if this screening indicates a
specific remaining bottleneck.

Draft count and p-min change jointly: the study compares complete prior
profiles, not isolated causal effects. Different draft counts are expected;
output SHA, prompt and completion count equality is reported independently.
This is a text efficiency diagnosis, not evidence of general coding quality
or Vision quality. No profile is promoted automatically.

The existing experiment sync publishes completed summaries and GPU logs,
private raw responses and runtime logs remain local. Use `-NoPublish`
to suppress the sync. The same cap and temperature checks are used.
Run without games or competing GPU workloads. Preview data are never
published; preview should not be used as a controlled benchmark.
