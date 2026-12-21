# V12 — PTQ1_0 row-tile experiment (SM86)

## Purpose

V11 compiled the unmodified PrismML source for the RTX 3060 Ti and passed
18 CPU-reference CUDA graph comparisons and every paired text/vision
request. It is the reference for V12, **not the vendor runtime**.

V10 found high local-memory traffic and scoreboard stalls in the selected
three- and four-column fused gate kernels. The pinned source already
has an explicit compile-time knob. V12 changes only the default in
`ggml/src/ggml-cuda/mmvq-ptq1_0.cuh`:

```diff
-#define PTQ1_0_PT_ROWS_34 4
+#define PTQ1_0_PT_ROWS_34 2
```

The row-per-item selector at lines 295–308 and both the host shared-memory
guard and launcher use this value for three/four-column tiles.
Fewer rows per item can lower live accumulator/pointer pressure, while
also reducing activation reuse and changing launch geometry. Neither
register counts nor throughput are guaranteed to improve. The one-,
two-, and five-to-eight-column tile rules are unchanged. MINB_34 stays 3.
No arithmetic, scales, FMA/reduction code, model, KV precision, clocks,
firmware, or power settings are changed.

## Start

Retain the completed V11 source, cache, compile database, resource dump,
reference binaries and local result summaries. The V12 build uses the
original toolchain (MSVC 19.52.37029.0, CUDA 13.5.37, original CMake/Ninja)
and at least 15 GiB free disk space. It does not download new weights.
Stop the router and competing GPU workloads (including the live monitor
for clean measurements), and retain the existing 100 W power cap.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
nvidia-smi --query-gpu=name,power.limit --format=csv

pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Experiment-CudaV12.ps1 -PlanOnly

pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Experiment-CudaV12.ps1 -Jobs 2
```

The default runs build, CPU-reference correctness gates, and the paired
unprofiled benchmark; publication occurs at the end of each completed
stage. The build uses the CPU and does not launch GPU kernels. Only the
ggml-cuda target and its dependencies are built, but this is a clean
CUDA compilation (not an incremental one); the previous full build
took about 26 min. Plan for tens of minutes, plus inference testing.
The script enters the Visual Studio x64 Developer PowerShell when needed.
The expected original tool versions must still be installed and on PATH.
No admin or GPU counter permission is required.

### Optional commands

- `-BuildOnly`: stop after static audit/publishing.
- `-CandidateSession 'YYYY-MM-DD_HH-mm-ss'`: reuse the completed V12
  build session (the *build* timestamp, not the benchmark timestamp).
  Revalidates all staged files. Does not recompile.
- `-Runs 2`: two paired rounds for a smoke test, not a winner decision.
- `-Draft 1`: same draft1/p-min 0.00 as V11, kept fixed on both sides.
  Default is draft2/p-min 0.25, the promising profile from V5;
  use this option as a separate comparison, not as a second variable
  changed only on the candidate side.
- `-NoPublish`: retain local results without Git sync.

When a build stage succeeds but inference fails, inspect the local
logs before using CandidateSession to retry. Never delete or replace V11
binaries to make the fingerprint checks pass.

## Controlled build

1. Verify the full published V11 runtime inventory, four build artifact
   hashes, reference CMake cache and compile-command hashes, source
   revision/blob hashes and original compiler/tool versions.
2. Clone the already-present pinned V11 source into an independent
   private directory with Git's no-local transport (no shared hardlinks).
   Configure the candidate from clean source with V11 options.
3. Compare all 186 CUDA compile-command records after normalization
   of only the source/build paths. Then apply precisely one header line
   with both original and patched Git blob hashes independently pinned.
   Verify one-file/one-line source diff, same compiler versions and
   same CUDA compile commands before/after the build.
4. Build ggml-cuda, enumerate SM86 ELF records and audit the six
   three/four-column, plain/fused/gated **ROWS=2** template variants.
   Compare their register/stack/shared/local metadata against the
   pinned V11 ROWS=4 resource records. Ambiguous or missing variants
   are rejected. Static values do not establish dynamic spill traffic.
5. Stage a private copy of the V11 binary inventory, substituting
   **only** the freshly built ggml-cuda.dll. Check all other binaries
   byte-for-byte. Keep the V11 binaries/source and production intact.
   Verify the production CUDA DLL remained unchanged.

## Numerical and performance validation

Both private runtimes must pass the same 18 selected CUDA graph checks
(12 distinct required shapes) with the reference CPU backend. Candidate
correctness failure stops before inference timing; failed/incomplete
runs retain logs locally and are not falsely marked complete.

Under the same 100 W cap, compare two runtimes, not the vendor binary:

- balanced AB/BA ordering; four rounds by default, 16 sequential server
  starts, 24 timed requests plus 16 warm-ups;
- one slot, 16k context, identical q8_0/q4_0 target/draft KV and window
  2048, default draft2/p-min 0.25 on both sides;
- actual fixed short/long text workloads (512 generated tokens) and
  real 17-field vision fixture using the verified BF16 projector;
- verify pinned model/projector hashes and CUDA dependencies, and loaded
  runtime DLL paths owned by each server. These checks occur outside
  the timed request. Identical non-CUDA binaries and identical observed
  CUDA library hashes remove the vendor-toolchain/library comparison
  confound; a new compilation may still differ in build metadata.
- record generation t/s, prompt t/s, wall time, prompt/processed token
  counts, draft/accepted tokens, output SHA256, 17-field vision score,
  sampled GPU cap, temperature, VRAM and estimated request GPU joules.
  No profilers in timed requests; no imputation of missing energy.
- require cap/temperature checks between requests and inspect every
  timed power sample. The 80 °C limit is a between-request stop check,
  not a real-time hardware protection mechanism.

An equivalence pass requires all pairs valid, identical text/vision
output hashes, matching completion/draft/accepted token counts and
vision PASS on both sides. This conservative screen distinguishes
changes in model output or speculative work from a kernel speed gain.
It is not a proof of global model equivalence or kernel dispatch.

A provisional `PROMISING_REPLICATE` requires four valid pairs per
workload, equivalence, at least +3% mean paired long generation
throughput and positive differences in all long pairs, no more than
3% mean decode or energy-efficiency regression in any workload,
and measured energy coverage. Two pairs are only a smoke test.
The thresholds are pragmatic screening choices, not a significance
test or permission to deploy. Results outside them are retained,
not discarded. A promising candidate needs repeated tests and a
separate profiler campaign to confirm kernel-level improvement.

## Outputs

```text
LocalData/BuildPrivate/<build-session>/
  src/ build/ runtime/ source.diff build.log resources.txt elf.txt
LocalData/RuntimePrivate/<comparison-session>/
  reference/backend.log rows2/backend.log
  per-server logs, raw responses and module paths
LocalData/Tuning/<build-session>/
  RunManifest.json PerformanceSummary.json PerformanceSummary.md Completed.json
LocalData/Tuning/<comparison-session>/
  RunManifest.json BackendSummary.json Results.csv
  per-request GPU CSVs PerformanceSummary.json PerformanceSummary.md Completed.json
```

Only completed, compact Tuning evidence is synced through the existing
experiment publisher. Private source, binaries, paths and logs stay local.
There is **no production deployment or automatic promotion**.

Offline infrastructure validation: `python tests/Test-CudaRows2Experiment.py`.
The GPU run, real compilation, PowerShell wrapper and Windows path checks
must be validated on the workstation; offline unit tests cannot certify them.
