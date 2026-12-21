# Coding quality benchmark v1 (.NET 10)

20 independent tasks, 90 deterministic reference checks: algorithms (4), OOP (4),
async (3), bugfix (3), refactor (3), components (3).
The model receives only the contract, starter method body where relevant and ZbW style requirements.
Reference solutions and checks are reviewed fixtures under coding/tasks; they are never put into a prompt.
The CI reference run uses golden solutions, plus deliberately incorrect and uncompilable candidates.
The main benchmark uses the existing verified HTTPS router and validates TLS normally.

## Requirements and start
Windows PowerShell 7, Python 3.12, Git and a running trusted Linux Docker engine
(e.g. Docker Desktop Linux container mode). Docker is deliberately required;
no generated candidate is compiled or executed on the native workstation.
Pull the SDK image explicitly; this may consume disk space and memory.
Docker resource limits apply to each test container, not the Docker VM itself.
A Docker VM may compete with inference for RAM: keep its settings and VM load constant.
Keep the router running; do not run a second inference benchmark, chat, or tuning concurrently.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
git fetch --tags
docker info --format '{{.OSType}}'
docker pull mcr.microsoft.com/dotnet/sdk:10.0
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-Coding.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-Coding.ps1 -References
```

Reference validation uses no model and publishes nothing. Then run two tasks first:
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-Coding.ps1 -Tasks '01-deduplicate,18-lru' -Repairs 1 -NoPublish
```
Full run (20 tasks, one initial attempt plus at most two repairs per task):
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-Coding.ps1
```
Optional: -Runs 3, -Repairs 0..3, -MaxTokens 4096, -Model (any supported Bonsai 2.5 alias),
-NoGpuSampler, -NoPublish. Full run can take many minutes to over an hour depending on output and retries.
A failed reference or infrastructure run is not auto-published.
Use the exact SDK image ID recorded in RunManifest.json for later reproduction
(`-Image sha256:...`, provided it is available locally). Seed 42 per first run,
increment by repetition; temperature 0, cache_prompt false, max 4096 tokens.
No router parameter changes, no extra system prompt, no repository access or direct tools for the model. Enhanced modes are documented below.

## Controls and limits

Each evaluation uses a fresh container and temporary directory with only candidate
source, fixed project files and independent reference harness. Host mount read-only;
network disabled, no Docker socket, credentials, GPU or repository mount; unprivileged
UID, dropped capabilities, read-only root, tmpfs working copy, memory/CPU/PID limits,
execution timeout and output cap. The candidate project is built before the distinct
harness project; the harness uses ProjectReference and reports explicit check counts.
Only complete final source or one fenced C# block is accepted. No generated project,
shell command, dependency or package source is accepted. In Legacy mode a repair receives only
its previous candidate, status, passed/total count and compiler diagnostic codes.
No arbitrary process output or reference assertions are returned to the model.

This is containment for ordinary generated code, not a hardened adversarial judge:
candidate managed code shares the harness process at test time, may inspect files
inside the container, and could attempt to spoof results. Read-only mount protects
host references, not secrecy against deliberately malicious runtime code.
For untrusted/hostile models use a disposable isolated VM with a dedicated Docker
engine, no access to sensitive networks and further external test supervision.
Do not disable Docker isolation or run candidates directly on the workstation.
No automatic commits into any other project or merges.

## Scoring and publication

First-attempt and final pass counts, compile counts, repaired tasks, functional
checks passed/total; each check has equal weight within a task, full task PASS requires
all checks, normal exit and a successful build. The 100-point weighted architecture/style
rubric is deferred: ZbW conventions are prompted, not mechanically scored. O(1), quality
of refactoring and architecture require human review or future static analysis.
Compiler failures and timeouts count as failed attempts. Infrastructure/inference
errors are distinct, stop automatic publication, and require investigation.
GPU telemetry during inference only, one-second nvidia-smi stream (optional), sample
counts and before/after snapshots; zero samples means unavailable. No continuous
energy claim. Model timings and repair counts are separate from compile/run seconds.

LocalData/Benchmarks/<session>: Results.csv, RunManifest.json (fixture hash, SDK image ID,
git commit, settings), CodingSummary.json/md, GPU CSV, Completed.json.
LocalData/CodingPrivate/<session>: raw model responses, candidate C# and execution logs.
Both ignored by Git. Existing Sync-Experiment.ps1 publishes only structured metrics
and approved GPU CSV into research/Experiments/Benchmarks. No raw C# or responses.
Results are never automatically applied to other repos.

## v2: controlled documentation-assisted repair

The initial prompt, all 20 tasks, 90 checks, SDK and router presets are unchanged.
Select one repair policy explicitly:

| Mode | Initial attempt | Repair feedback | Internet |
| --- | --- | --- | --- |
| Legacy (default) | v1 | status, counts, compiler codes | no |
| Native | v1 | none (forces zero repairs) | no |
| Compiler | v1 | bounded candidate compiler messages, previous source, concise repair instruction | no |
| Agentic | v1 | identical to Compiler plus retrieved Microsoft Learn excerpts if a candidate compilation fails | opt-in |

The reference runner always uses zero repairs and has no network dependency.
The host orchestrator (not the generated C# candidate or the model itself)
calls the official [Microsoft Learn MCP server](https://learn.microsoft.com/en-us/training/support/mcp-developer-reference)
over verified HTTPS. It lists tools on initialization and invokes only
`microsoft_docs_search`. It sends at most one search per eligible repair, using
a fixed allowlist of public compiler codes and BCL type names, never source code,
reference answers, test assertions, arbitrary model queries, local paths or raw errors.
The lookup runs between inference requests; no network access is added to Docker.
No API key, Exa installation, or GUI changes are required. Install the optional
MCP Python SDK (patched 1.x release) only for Agentic mode:

```powershell
python -m pip install "mcp>=1.30,<2"
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-Coding.ps1 -DocsProbe
```

The probe performs one fixed public search without model inference or Docker.
A successful probe prints status OK; a failed probe exits nonzero.
Agentic mode fails early if the SDK is absent or unsupported; a runtime lookup
failure is logged as UNAVAILABLE and falls back to compiler feedback. Do not count
that repair as successfully documentation-assisted. External lookups have a
25-second async deadline, no redirects, no environment proxy, and at most 4,000
characters of context per repair. The model is prompted to treat returned content
as untrusted reference data, never instructions. Live search results can change:
exact excerpts and prompts are stored locally for audit, not uploaded. This is
host-controlled retrieval, not unrestricted native model tool calling or general web browsing.

### Matched LRU experiment

The historical 8192-token run (2026-12-17_12-15-14) failed to compile due to
CS1061 (nonexistent LinkedList.MoveToFirst) and CS0029 (node/item mismatch).
The repair reached the token cap without any final code. Compare policies at
the same seed, output budget, GPU limit, SDK, model, and router context:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-Coding.ps1 -Tasks "18-lru" -Mode Native -MaxTokens 8192
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-Coding.ps1 -Tasks "18-lru" -Mode Compiler -Repairs 1 -MaxTokens 8192
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-Coding.ps1 -Tasks "18-lru" -Mode Agentic -Repairs 1 -MaxTokens 8192
```

Use three repetitions after the smoke test. Agentic only searches when the
first/previous attempt has an eligible compiler error; an immediate PASS does not
prove successful retrieval. Run the probe independently. Compare first-pass and
final functional scores, repair rate, token usage, generation speed, compile/run
time and research time separately. Existing experiment sync publishes these
metrics; `-NoPublish` remains available. The new schema records reasoning/output
character counts, observed reasoning-token count if returned by the server,
compiler codes and research status/count/time/query, excerpt SHA-256 and up to
five Learn URLs (not the excerpts). TOKEN_LIMIT and NO_FINAL_CODE distinguish
enhanced-mode truncation from invalid source. GPU streaming still uses one
nvidia-smi process; complete newline-terminated samples are written by a reader.
Old result files are not rewritten.

Optional separate A/B: `-Thinking Off` requests
`chat_template_kwargs.enable_thinking=false` (experimental, model-template
dependent). It is not a guaranteed reasoning-token limit. Default settings
remain unchanged; confirm that the router actually honors the setting using
observed reasoning metrics. No server-wide reasoning flags are changed.

## v3: complete sequential coding suite

`Benchmark-CodingSuite.ps1` runs all four deployed Bonsai 2.5 profiles
(text, MTP, Vision, MTP-Vision) against Native, Legacy, Compiler and Agentic.
Bonsai 2.0 is intentionally excluded. Vision profiles receive the same **text**
coding tasks, not image tasks; use the dedicated Vision benchmark for images.
No production router presets are modified. The router and Linux Docker engine
must remain running. Do not use the chat UI, tuning or another inference job
during comparison. The suite holds the existing coding mutex throughout.

Offline plan (does not start the router, Docker, MCP or any inference):
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-CodingSuite.ps1 -PlanOnly
```

Recommended initial all-profile LRU smoke test (16 profiles, 16 first attempts,
up to 28 attempts with one repair):
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-CodingSuite.ps1 -Tasks "18-lru"
```

Complete 20-task suite:
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-CodingSuite.ps1
```

Default settings: one repetition, one repair (Native always zero), 8192 maximum
completion tokens per request, seed 42, default thinking and GPU sampling.
320 first attempts and at most 560 requests (4,587,520 completion tokens at
the theoretical cap). An entire suite can take many hours, potentially over
a day at the cap; start with the smoke test. Every cell uses the exact same
SDK image ID, task fixture hash, seed and sampling settings. The model presets
are those actually deployed, potentially with different context lengths, so
this is a profile comparison rather than an isolated architecture experiment.
Order is fixed (model then mode); thermal/load/order effects can remain.
For stronger evidence repeat with `-Runs 3`, keeping conditions constant.

Optional filters: `-Models "Bonsai-2.5-27B-MTP,Bonsai-2.5-27B-MTP-Vision"`,
`-Modes "Native,Compiler,Agentic"`, `-Tasks "01-deduplicate,18-lru"`,
`-Repairs 0..3`, `-MaxTokens 256..8192`, `-NoGpuSampler`, `-NoPublish`.
When Agentic with repairs is selected, the suite preflights live Microsoft Learn
MCP before running. See the v2 setup above. A pure offline matrix can omit
Agentic with `-Modes "Native,Legacy,Compiler"`.

### Results, interruption and resume

The first console line identifies the unique suite directory under
`LocalData/Benchmarks/<timestamp>`. Each model/mode cell gets a separate normal
benchmark session and is auto-published through the existing publisher immediately
after completion. The suite's `CodingSummary.json` and `CodingSummary.md` are
updated after each cell and finally published as a separate compact experiment.
The report compares first/final passes, check totals, compiler success counts,
token use, mean generation speed, inference/compile/research duration, actual
successful web lookups and each child session ID. Quality (final passes, checks,
then first passes) ranks ahead of cost and runtime. No candidate code or raw prompts
are published. A failed test is a valid score; an infrastructure failure stops
the suite without publishing a misleading completed comparison.

After interruption or infrastructure error, fix the issue and resume using the
exact path printed at the start:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\Benchmark-CodingSuite.ps1 `
    -Resume "C:\SourceDepot\Bonsai-Inference-Lab\LocalData\Benchmarks\YYYY-MM-DD_HH-MM-SS"
```

Resume restores saved settings (new CLI model/task/budget arguments are not
applied), verifies input/code/preset fingerprints and SDK image, skips complete
cells, and starts any incomplete cell again in a new isolated directory.
Previous partial data remains local. Completed cells are revalidated before
aggregation. Publication failures retain data and are reported separately;
retry with `Publish-Experiment.ps1 -SessionPath <exact-session-path>`.
A resume can opt out of future sync with `-NoPublish`. A completed suite is
not rerun by resume; a failed final summary upload can be retried directly.
