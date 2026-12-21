# V11.1 / V11.2 — numerical validation and isolated A/B comparison

The local, unmodified PrismML SM86 build from
`2026-12-17_22-31-12` compiled successfully. It has not yet been
validated by executing its kernels. This experiment is the next gate,
not a deployment or another build.

## Workstation

- Windows, RTX 3060 Ti, existing 100 W power limit, Python 3.12,
  PowerShell 7 and CUDA Toolkit 13.5.37 (same as the local build).
- Keep the completed V11 session and its `LocalData/BuildPrivate` binaries.
  The four audited binary fingerprints must match the published build.
- Stop the router, other inference jobs, profilers, and preferably the
  dashboard and other GPU-heavy workloads. Do not run games concurrently.
- No elevated terminal or GPU performance counters required by this test.
- No firmware, driver, clock, power-limit or production preset changes.
  The experiment refuses occupied ports and a mismatching power limit.
- No build, download of model weights, file replacement or automatic promotion.

From the repository root:

```powershell
git pull --ff-only
nvidia-smi --query-gpu=name,power.limit --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Benchmark-RuntimeV11.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Benchmark-RuntimeV11.ps1
```

The default runs both gates. To run only the numerical gate first, use
`-BackendOnly` (a later full run repeats the gate). For a second comparison
after a successful default, use `-Draft 2 -PMin '0.25'`. Other optional
parameters: `-Runs 4`, `-Tokens 1024`, `-VisionTokens 4096`,
`-NoPublish`. Do not change multiple factors in a single comparison.
The backend CPU-reference calculations can take several minutes;
each is limited to a single worker, with a 20-minute process timeout.
The full test also loads eight servers sequentially and performs twelve
measured requests (plus eight warmups); runtime depends on the workstation.

## Gate V11.1: numerical correctness

The existing source-built `test-backend-ops.exe` compares CUDA0 against
the CPU backend using the upstream reference path where available.
Select PTQ1_0 matrix-vector, row-tail and fused SwiGLU tests directly
from the pinned PrismML revision; require at least these 12 shapes:

| Operation | Shapes |
|---|---|
| Plain MUL_MAT | m=67, n=3 or 4, k=1024,5120,17408 (6) |
| MUL_MAT_VEC_FUSION | m=3 or 4, n=100, k=512 or 5120 (4) |
| Large fused gate | m=3, n=17408/k=5120 or n=5120/k=17408 (2) |

The exact regex, operation selection, and case parameters are in the
plan and manifest. In addition to a successful process exit, require
nonzero matching execution counts, all required shapes, and the CUDA0
success marker. A skipped/unsupported selected case or zero tests is not
a pass. This validates the graph result within the upstream numerical
tolerances; it does not prove which kernel was launched nor validate
every operation in the model.

## Gate V11.2: controlled runtime comparison

- Vendor DLL is checked against the V9 static baseline; the complete set
  of DLLs/executables in both runtime directories and the model/projector
  are hashed before and after the experiment.
- Run the exact source-built V11 directory without modifying
  `C:\LocalAI\Bonsai27B\Runtime`. Each server uses only its own
  executable directory and explicitly selected CUDA Toolkit/Windows
  directories on PATH. Inherited GGML, LLAMA and CUDA overrides are cleared.
- Verify the modules loaded by our own server PID after health.
  The GGML/llama/mtmd modules must belong to that runtime; external CUDA
  libraries may only come from the selected toolkit. Record fingerprints
  of the observed cuBLAS/CUDA runtime libraries. Module paths and raw
  responses stay private.
- Loopback-only HTTP port 8081, one server at a time; production HTTPS
  port 8080 is untouched. One independent 128-token warmup per server.
- Two balanced rounds by default: vendor/SM86 then SM86/vendor for each
  mode, with text/vision mode order also reversed. Four rounds are supported.
- Fixed short and long native text prompts from V4 (512 generated tokens
  each by default, no EOS early stop). Separately load the BF16 projector
  and send the actual existing TechnicalDashboard PNG with its fixed JSON
  extraction prompt. Vision requires all 17 fields and finish reason stop.
- Identical MTP flags, context 16384, one slot, q8_0 target KV, q4_0 draft
  KV, draft window 2048, default draft1/p-min 0.00. Deterministic sampling
  settings, seed 42 and disabled prompt-cache reuse for timed requests.
- Record generation and prompt throughput, exact token counts (including
  actually processed prompt tokens), wall time, draft counts/acceptance,
  output digest, energy estimates, peak VRAM/temperature and samples.
  A single `nvidia-smi` process per timed request, no kernel profilers.
  GPU energy is estimated from wall-time power samples including prompt
  evaluation; incomplete coverage yields no efficiency value.
- Power cap and temperature are checked between workloads; measured
  samples are also checked at request end. The 80 °C threshold is a
  between-request experimental stop condition, not a live safety system.
  No automatic hardware settings changes.
- A valid speed pair requires both successful results and equal prompt
  counts. Since vision generation can stop at different lengths, report
  completion counts and exact output matches separately. Different text
  hashes are reported, not treated as a general quality pass.

## Publication and interpretation

The standard experiment sync publishes compact Tuning summaries,
manifest, pass counts, output hashes and telemetry CSVs. Raw model
responses, module paths, server logs and backend logs stay in
`LocalData/RuntimePrivate/<session>` and are ignored by Git. Failed or
interrupted execution leaves local data and does not mark completion.
A completed experiment with a vision quality failure records that
failure; it excludes the affected pair rather than silently calling it
faster.

Vendor vs SM86 is a *whole-runtime* comparison: compiler versions,
build options and linked CUDA libraries can differ. It is not a causal
test of the architecture selection or stack size alone. A future
single-factor source experiment should compare with this unchanged SM86
reference, using the same toolchain, the same correctness gate and
paired workloads. Do not promote a candidate on static resource counts,
a short peak rate or text hashes alone.

Offline infrastructure: `python tests/Test-CudaRuntimeComparison.py`.
CI also checks the PowerShell plan. The real CUDA and model test must
be performed on the workstation; the offline suite cannot certify it.
