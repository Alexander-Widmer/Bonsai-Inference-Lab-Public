# Bonsai Inference Lab

An independent research and development project focused on local LLM inference on older consumer hardware, energy-efficient CUDA optimization, and hybrid AI-assisted software development.

**Bo is our local AI coding agent.** We use Bo to review code, spot edge cases and draft tests. In our lab, Bo runs on Bonsai 2.5 27B with the Gate34 CUDA runtime on an RTX 3060 Ti.

**[Bo quick start](#bo-quick-start)** · [Windows runtime and models](#downloads-and-gate34-source) · [WSL2 build](docs/Gate34-WSL.md) · [CUDA architecture](#architecture)

## Performance highlights

On **21 December 2026**, we tested Ternary Bonsai 2.5 27B PTQ1_0 MTP on a Windows PC with an **RTX 3060 Ti, 8 GB VRAM**. At a 200 W power limit, a 1,024-token response took **49.50 seconds** with the official server defaults and **14.98 seconds** with our tuned Gate34 build. The official binary with our settings already finished in **15.63 seconds**.

[Server settings](#server-settings) · [Power and energy](#power-and-energy) · [CUDA source change](#cuda-source-change) · [Experiment history](#experiment-history) · [Verification](#reproduce-the-measurements)

## V43 benchmark · Bonsai 2.5 27B on an RTX 3060 Ti

![V43 decode rates at three caps. At 200 W the three profiles reached 24.00, 92.74 and 99.15 tokens per second.](research/V43/throughput.svg)

**Logs** · [54 requests](research/V43/results.csv) · [100 W GPU](research/V43/gpu-100W.csv) · [150 W GPU](research/V43/gpu-150W.csv) · [200 W GPU](research/V43/gpu-200W.csv) · [Settings and hashes](research/V43/configuration.json)

We tested three profiles. **A** ran the [official Windows CUDA 13.3 server](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12387-38ae4ab) with only the model and local endpoint specified. **B** kept those binaries and changed the settings. **C** kept B’s settings and used [our Windows build](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases/tag/v0.2.0-gate34-win-sm86).

| Power limit | A → B · settings | B → C · build change | A → C · complete setup |
|---|---:|---:|---:|
| 100 W | +166.16% | +3.84% | **+176.31%** |
| 150 W | +281.19% | +4.85% | **+299.66%** |
| 200 W | +286.36% | +6.96% | **+313.14%** |

At 200 W, **+313.14% means 4.13× the decode throughput**. Each column averages six within-round percentage changes against its own starting profile. Do not add the columns. B and C also differ in source revision, build environment and CUDA dependencies. [V42](#cuda-source-change) isolates the CUDA change.

**Scope.** We repeated one long text prompt sequentially. B and C returned identical output hashes in all 18 pairs. A differed every time. The comparison measures time for the same number of generated tokens. Whether the answers are equally good remains open, as does performance with concurrent users.

### Server settings

| Setting | A · official defaults | B and C · tuned | What changes |
|---|---|---|---|
| Server slots | 4 reported | 1 | One active request can use the configured context in a single slot. |
| Context per slot | 4,096 tokens | 16,384 tokens | More room for a long prompt and answer. |
| Multi-token prediction (MTP) | No draft counters reported | Draft up to 2, window 2,048, minimum probability 0.25 | The model proposes tokens for verification. Accepted proposals can advance generation by multiple tokens. |
| Key/value caches | Server defaults | Q8_0 for main K/V, Q4_0 for draft K/V | These settings control precision and storage for attention history. |
| Attention and offload | Server defaults | Flash Attention on, 99 GPU layers requested | Selects the attention implementation and requests GPU offload. Actual layer placement requires the server log. |

Across the tuned V43 requests the server reported 638 accepted drafts out of 767 proposals per request (83.2%). We changed these settings together. The data cannot assign a separate speedup to MTP, cache precision, offload or slot count.

![V43 at 200 W. Mean decode time fell from 42.63 seconds to 11.04 with tuning and 10.32 with Gate34.](research/V43/request-time.svg)

**Logs** · [PromptMs, DecodeMs and Seconds](research/V43/results.csv) · [200 W GPU trace](research/V43/gpu-200W.csv) · [Timing breakdown](research/V43/#where-the-time-went)

Most of the time saved came **after the prompt was processed**. With the official binary alone, changing settings saved 31.59 seconds of decoding and 2.27 seconds of prompt processing on average at 200 W. Request time also includes overhead. Model loading and warmup are excluded.

### Power and energy

![Measured GPU board power, graphics clock and temperature. The stock profile averaged about 68 W at every cap.](research/V43/hardware.svg)

**Logs** · [Clocks, VRAM and event counts](research/V43/telemetry.md) · [100 W](research/V43/gpu-100W.csv) · [150 W](research/V43/gpu-150W.csv) · [200 W](research/V43/gpu-200W.csv)

A power limit sets a ceiling. Increasing it from 100 to 200 W barely changed the default profile’s measured draw or speed. Gate34 rose from 96.5 to 148.6 W and from 66.95 to 99.15 tokens/s. At 200 W, the tuned profile used more board power while running but finished much sooner.

![Energy per request. Gate34 saved 39.6%, 37.9% and 34.2% against the defaults at 100, 150 and 200 W.](research/V43/energy.svg)

**Logs** · [EnergyJ and TokensPerJ](research/V43/results.csv) · [100 W](research/V43/gpu-100W.csv) · [150 W](research/V43/gpu-150W.csv) · [200 W](research/V43/gpu-200W.csv) · [Integration code](scripts/Verify-Gate34.py)

For this workload, **100 W** used the least GPU energy per Gate34 request. **150 W** came within 0.10 seconds of the 200 W mean request time while using about 124 J less. **200 W** delivered the highest mean decode rate. Energy covers GPU board power during the request only. It excludes the CPU, the rest of the system and idle time.

## CUDA source change

### Gate34 CUDA comparison · V42

What happens when both builds already use the same tuning? We compared [parent 751851b](https://github.com/Alexander-Widmer/llama.cpp/commit/751851bfd6e0cb217eadcb5d086b5affc391db66) with [candidate e288839](https://github.com/Alexander-Widmer/llama.cpp/commit/e2888392b4bacba381fca9846a67fe56316062fd). Only `ggml-cuda.dll` differed in the ten-file inventories. The model weights stayed identical.

![Eight example matrix rows split into two groups of four or four groups of two.](research/V42/row-groups.svg)

**Code and logs** · [Row selector](https://github.com/Alexander-Widmer/llama.cpp/blob/e2888392b4bacba381fca9846a67fe56316062fd/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh#L291-L313) · [Build and test flags](research/V42/configuration.json) · [Request log](research/V42/results.csv)

The fused operation computes both the up and gate projections. For **SM86 with three or four destination columns**, the patch groups two rows per work item when the default is four. At four columns, the temporary array shrinks from 16 floats to eight. Other architectures and ungated operations retain their existing selection. The [code walkthrough](research/V42/#from-the-selector-to-the-gpu) explains how the launch and shared-memory check agree.

![Mean paired decode improvement of 2.75%, 2.77% and 3.19%. Two of the 30 comparisons were slower.](research/V42/pairs.svg)

**Logs** · [60 requests](research/V42/results.csv) · [100 W GPU](research/V42/gpu-100W.csv) · [150 W GPU](research/V42/gpu-150W.csv) · [200 W GPU](research/V42/gpu-200W.csv) · [GPU summary](research/V42/telemetry.md)

Gate34 was faster in **28 of 30 pairs**. The mean paired gains were **+2.75%, +2.77% and +3.19%** at 100, 150 and 200 W. Both builds passed 18 targeted backend cases per cap. Every pair returned matching output hashes. V42 generated 2,048 tokens per request, twice V43’s output length. Keep their absolute rates separate.

These are application measurements. Smaller temporary arrays may change register use or scheduling. Establishing the cause requires kernel-level profiling of register allocation, spills, occupancy and execution time.

## Reproduce the measurements

[Offline verifier and Windows replay guide](research/Replay.md) · [V42 matched builds](research/V42/) · [V43 stock and tuned profiles](research/V43/)

Run `python scripts/Verify-Gate34.py` from the repository root to check all 114 requests against 6,731 telemetry rows without a GPU. The verifier recomputes paired changes and integrates GPU energy. Run `python scripts/Render-Gate34.py` to regenerate the timing, energy, telemetry, row grouping and paired comparison graphics from the checked-in data. The replay tool requires exact runtime fingerprints. The v0.2.0 ZIP contains the candidate. The matched V42 parent is a separate prerequisite.

## Bo quick start

Bonsai is the model that generates answers. Gate34 runs it on the GPU. The **Bo adapter** connects your coding assistant to that model through the Model Context Protocol (MCP). You can also use a different local model with an OpenAI-compatible chat endpoint.

For example, select a function in your editor and ask your MCP client:

> Ask Bo to review this function. Find one input that could break it and write a unit test for that case.

The public adapter passes along only the text the client sends. It cannot open files, run commands or change your repository. You decide which suggestions to apply and test. Model inference runs locally. If you use a hosted client, that service also receives the prompts and replies.

![Bo forwards scoped prompts to a local model and returns suggestions for review.](docs/architecture/bo-mcp.svg)

[Adapter source](adapters/bo/server.py) · [Offline and live checks](adapters/bo/check.py)

### 1. Install and test on Linux or WSL2

Use Bash and Python 3.11+ with `venv`. On Ubuntu, install `git` and `python3-venv` if needed. If you already cloned the repository, run the last command from its root.

```bash
git clone https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public.git
cd Bonsai-Inference-Lab-Public
bash bo.sh setup
```

Setup creates an isolated Python environment and runs an offline MCP test. No GPU, model or account is needed for this test. The initial dependency installation needs internet access.

### 2. Connect a running model

Start [Gate34 in WSL2](docs/Gate34-WSL.md) in another terminal, or use your own authenticated runtime in the same Linux environment. Keep the API on `127.0.0.1`.

| Your setup | Run from the repository root |
| --- | --- |
| Gate34 with default settings | `bash bo.sh check` |
| Another model or port | `bash bo.sh configure`, then `bash bo.sh check` |
| Repeat the offline test | `bash bo.sh test` |

The live check sends one synthetic prompt. Configuration stores the model alias, port and path to your local key file outside Git. Never enter the key itself in the configuration wizard.

### 3. Choose an MCP client

**Local client:** set the command to `/bin/bash` and pass the absolute path to [bo.sh](bo.sh) and `run` as two arguments. The server uses stdin and stdout.

**ChatGPT:** follow the [private tunnel setup](adapters/bo/README.md#3-optional-private-chatgpt-connection) for eligible workspaces. After installing the official tunnel client and provisioning your tunnel, run `bash bo.sh tunnel init`, `bash bo.sh tunnel doctor` and `bash bo.sh tunnel run`. Hosted clients receive prompts and responses. Keep sensitive material out of requests.

| Tool | Purpose |
| --- | --- |
| `ask_bonsai` | Get a short answer directly. |
| `start_bonsai_reasoning` | Start a longer task and receive a private ticket. |
| `get_bonsai_result` | Poll the ticket in the same running process. |

One generation runs at a time per process. Results expire ten minutes after completion and disappear on restart. Review generated code and run tests before merging.

[Adapter guide and limits](adapters/bo/README.md) · [Source](adapters/bo/server.py) · [Connection checks](adapters/bo/check.py)

## Reference system

- Windows, NVIDIA GeForce RTX 3060 Ti (8 GB VRAM), 64 GB RAM
- The original workstation baseline used 100 W and undervolting. V42 and V43 tested 100, 150 and 200 W power limits.
- llama.cpp, PrismML Bonsai 2.0/2.5 27B, MTP and vision

## Downloads and Gate34 source

**Build identification.** The Windows v0.2.0 pre-release contains the exact ten binaries tested in V42 and V43 profile C ([e288839](https://github.com/Alexander-Widmer/llama.cpp/commit/e2888392b4bacba381fca9846a67fe56316062fd)). Check the [measured binary hashes](research/V42/configuration.json) before comparing results.

**[Download Gate34 v0.2.0 for Windows x64 (SM86)](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases/download/v0.2.0-gate34-win-sm86/Gate34-Windows-x64-SM86-v0.2.0.zip)** · [Release notes](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases/tag/v0.2.0-gate34-win-sm86) · [SHA-256](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases/download/v0.2.0-gate34-win-sm86/SHA256SUMS.txt)

Experimental build for the RTX 3060 Ti. Install a compatible NVIDIA driver, CUDA 13.x with cuBLAS and the Visual C++ v14 x64 Redistributable. Extract the entire ZIP and follow README.txt. The basic text example uses the third model below.

For the MTP setup, download the first file. Add the BF16 projector for image inputs. Choose the third file instead of the first for standard text inference.

| Component | Official Prism ML download | Size |
|---|---|---:|
| Text with MTP | [Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf?download=true) | 6.23 GB |
| Vision projector (optional) | [Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf?download=true) | 0.93 GB |
| Text without MTP (alternative) | [Ternary-Bonsai-2.5-27B-PTQ1_0.gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf?download=true) | 5.99 GB |

All three files match the SHA-256 values in [InstallationManifest.json](InstallationManifest.json). Verify downloads with `Get-FileHash -Algorithm SHA256 <file>` or `sha256sum <file>`. The links track the [upstream model repository](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), so check for revisions if any hash differs. See [third-party notices](THIRD_PARTY_NOTICES.md).

**Gate34 is a CUDA backend change in llama.cpp.** It uses the original GGUF weights. The manifest describes the earlier Windows baseline and its runtime hashes do not identify a Gate34 build.

- [Earlier v0.1.0 source at e2f035b](https://github.com/Alexander-Widmer/llama.cpp/tree/e2f035b9211265f6e58a13156f2ba2855bf1d4d5) · [Two-file CUDA diff](https://github.com/Alexander-Widmer/llama.cpp/commit/e2f035b9211265f6e58a13156f2ba2855bf1d4d5)
- [WSL2 build guide](docs/Gate34-WSL.md) · [Build script](scripts/Gate34-Wsl.py) — the script checks out the upstream baseline and applies the changes itself. Do not apply the patch twice.
- [Lab releases](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases) — check for packaged builds. The source archive alone requires compilation.

## Architecture

### From a workload to a measurement

![The benchmark harness sends fixed workloads to llama.cpp. Responses and GPU telemetry feed the analysis.](docs/architecture/benchmark.svg)

[V42 log](research/V42/results.csv) · [V43 log](research/V43/results.csv)

The harness runs the same prompts against a reference and a candidate. The sampler records GPU activity alongside the model responses. Compare outputs first, then compare tokens per second. Missing power samples limit what a run can tell us about energy use.

### What Gate34 changes

![Gate34 selects two rows only for gated operations with three or four destination columns. Other operations retain their original row count.](docs/architecture/gate34.svg)

[V42 measurements](research/V42/results.csv) · [CUDA test settings](research/V42/configuration.json)

The current [SM86 patch](https://github.com/Alexander-Widmer/llama.cpp/commit/e2888392b4bacba381fca9846a67fe56316062fd) changes only the PTQ1_0 header. The parent already passes the gate state. The earlier [V14 experiment](scripts/Experiment-CudaV14.py) changes how the CUDA backend divides matrix work among GPU threads. In the PrismML fork, `mmvq.cu` passes the gate state to the PTQ1_0 row selector in `mmvq-ptq1_0.cuh`. Gate34 selects two rows per work item for gated operations with three or four destination columns. The launch configuration and shared-memory calculations must use the same selection.

For example, a gated operation with three destination columns takes the two-row path. The same shape without a gate keeps the baseline policy. The model weights are unchanged. The [V22 experiment](scripts/Experiment-CudaV22.py) separately explores the ungated three-column case. The V12 results below come from an earlier, broader experiment.

## Experiment history

| Date in workstation logs | Experiment | What we learned |
|---|---|---|
| 17 Dec 2026 | [First Windows baseline](research/Baseline.md) | MTP Vision averaged 21.93 tokens/s on a text prompt. Context sizes varied. This is not the denominator for V43. |
| 18 Dec | [V12 · broader two-row policy](research/Experiments/Tuning/2026-12-18_00-22-09/Analysis.md.txt) | Vision improved by 38.43% but long text regressed by 3.88%. A global change was unsuitable. |
| 18 Dec | [V14 · earlier Gate34 build](research/Experiments/Tuning/2026-12-18_12-42-26/Analysis.md.txt) | Four pairs per workload showed +2.80% on long text and +23.01% on vision. The result fell short of the original 3% long-text screening threshold. |
| 20 Dec | [V39 · power sweep](research/Experiments/Tuning/2026-12-20_01-34-28/Analysis.md.txt) | Recorded profiles averaged 65.90, 89.48, 97.07 and 99.85 tokens/s at nominal 100, 125, 150 and 175 W. These throughput runs did not score final answers. |
| 21 Dec | [V42 · matched CUDA builds](research/V42/) | Alternating which build ran first allowed a paired comparison at three caps. All 30 pairs are shown above. |
| 21 Dec | [V43 · official server control](research/V43/) | The official binary with tuned settings accounted for most of the difference from stock. |

These experiments answer different questions. Changes in prompts, build revisions, context sizes and output lengths rule out treating the table as one continuous speedup curve.

## AI-assisted development

Alexander Widmer used **GPT Astra** and **Bonsai 2.5 27B MTP** as coding assistants during development. Their work included assistance with CUDA changes, benchmark tooling and analysis. GPT Astra also helped prepare the documentation. The reported timings come from local hardware runs. The linked logs allow readers to check the calculations independently.

## Research milestones

- Automated benchmarks, GPU telemetry, context sweeps and controlled A/B experiments are operational.
- The original 50 tokens/s research target has been exceeded in controlled workloads at a 100 W GPU power limit.
- V11 SM86 backend validation passed 18 executed correctness cases.
- V12 compared row tiles of four and two using otherwise matched runtime binaries. All 12 paired outputs matched exactly.

### Selected V12 results

| Workload | V11 reference (tokens/s) | Rows2 candidate (tokens/s) |
|---|---:|---:|
| Short text | 55.67 | 53.75 |
| Long text | 67.89 | 65.23 |
| Vision | 48.19 | 64.64 |

Four valid pairs per workload; MTP draft length 2, p-min 0.25, 100 W GPU power limit. The vision improvement did not establish an overall improvement: text throughput regressed, and the candidate did not pass the promotion screening criteria. Exact output matches are equivalence diagnostics, not comprehensive model-quality validation.

See the [V12 experiment report](research/Experiments/Tuning/2026-12-18_00-22-09/Analysis.md.txt) and [initial baseline measurements](research/Baseline.md).

## Goals

- Reproducible installation and disaster recovery.
- Continued automated benchmarking, telemetry and parameter optimization.
- Check whether the observed rates above 90 tokens/s at 150 W hold on other tasks while preserving quality and energy efficiency.
- Local coding agent with GitHub Actions as a quality gate.
- Prepare validated, focused upstream contributions where appropriate.

See the [roadmap](ROADMAP.md) for outstanding work. Full installation documentation and release-readiness checks remain open.

Private keys, model weights and unsanitized diagnostic data must not be committed to this repository.

<sub>Contact: [widmer.opensource@proton.me](mailto:widmer.opensource@proton.me)</sub>
