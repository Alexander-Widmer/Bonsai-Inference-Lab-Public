# Bonsai Inference Lab

An independent research and development project focused on local LLM inference on older consumer hardware, energy-efficient CUDA optimization, and hybrid AI-assisted software development.

**Bo is our local AI coding agent.** We use Bo to review code, spot edge cases and draft tests. In our lab, Bo runs on Bonsai 2.5 27B with the Gate34 CUDA runtime on an RTX 3060 Ti.

**[Bo quick start](#bo-quick-start)** · [Windows runtime and models](#downloads-and-gate34-source) · [WSL2 build](docs/Gate34-WSL.md) · [CUDA architecture](#architecture)

## Gate34 CUDA comparison · V42

On one RTX 3060 Ti, the [SM86 change at e288839](https://github.com/Alexander-Widmer/llama.cpp/commit/e2888392b4bacba381fca9846a67fe56316062fd) improved mean paired decode throughput by **2.75% at 100 W, 2.77% at 150 W and 3.19% at 200 W**. Gate34 was faster in 28 of 30 pairs. Output hashes matched within all pairs. Only the CUDA DLL differed between the two runtime inventories.

[V42 measurements and GPU logs](research/V42/) · [Recompute the results or replay timed requests](research/Replay.md)

## V43 benchmark · Bonsai 2.5 27B on an RTX 3060 Ti

At a 200 W cap, tuned Gate34 averaged **99.15 tokens/s** versus **24.00 tokens/s** with PrismML server defaults. The same official binary reached **92.74 tokens/s** with tuning alone. The 4.13× overall speedup includes configuration and build differences.

![Mean decode throughput for PrismML defaults, PrismML tuned and Gate34 tuned at three power limits](research/V43/throughput.svg)

All 54 runs used one long prompt and generated 1,024 tokens each. Both tuned profiles produced identical text in every pair. The default profile produced different text, so answer quality remains unverified.

[Benchmark details and GPU logs](research/V43/) · [All 54 measurements](research/V43/results.csv) · [Configuration](research/V43/configuration.json)

## Bo quick start

Bonsai is the model that generates answers. Gate34 runs it on the GPU. The **Bo adapter** connects your coding assistant to that model through the Model Context Protocol (MCP). You can also use a different local model with an OpenAI-compatible chat endpoint.

For example, select a function in your editor and ask your MCP client:

> Ask Bo to review this function. Find one input that could break it and write a unit test for that case.

The public adapter passes along only the text the client sends. It cannot open files, run commands or change your repository. You decide which suggestions to apply and test. Model inference runs locally. If you use a hosted client, that service also receives the prompts and replies.

![Bo forwards scoped prompts to a local model and returns suggestions for review.](docs/architecture/bo-mcp.svg)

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

The harness runs the same prompts against a reference and a candidate. The sampler records GPU activity alongside the model responses. Compare outputs first, then compare tokens per second. Missing power samples limit what a run can tell us about energy use.

### What Gate34 changes

![Gate34 selects two rows only for gated operations with three or four destination columns. Other operations retain their original row count.](docs/architecture/gate34.svg)

The current [SM86 patch](https://github.com/Alexander-Widmer/llama.cpp/commit/e2888392b4bacba381fca9846a67fe56316062fd) changes only the PTQ1_0 header. The parent already passes the gate state. The earlier [V14 experiment](scripts/Experiment-CudaV14.py) changes how the CUDA backend divides matrix work among GPU threads. In the PrismML fork, `mmvq.cu` passes the gate state to the PTQ1_0 row selector in `mmvq-ptq1_0.cuh`. Gate34 selects two rows per work item for gated operations with three or four destination columns. The launch configuration and shared-memory calculations must use the same selection.

For example, a gated operation with three destination columns takes the two-row path. The same shape without a gate keeps the baseline policy. The model weights are unchanged. The [V22 experiment](scripts/Experiment-CudaV22.py) separately explores the ungated three-column case. The V12 results below come from an earlier, broader experiment.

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
- Target 80–90 tokens/s while preserving correctness and energy efficiency; this remains a research goal.
- Local coding agent with GitHub Actions as a quality gate.
- Prepare validated, focused upstream contributions where appropriate.

See the [roadmap](ROADMAP.md) for outstanding work. Full installation documentation and release-readiness checks remain open.

Private keys, model weights and unsanitized diagnostic data must not be committed to this repository.

<sub>Contact: [widmer.opensource@proton.me](mailto:widmer.opensource@proton.me)</sub>
