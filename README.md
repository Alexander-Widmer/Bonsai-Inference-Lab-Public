# Bonsai Inference Lab

An independent research and development project focused on local LLM inference on older consumer hardware, energy-efficient CUDA optimization, and hybrid AI-assisted software development.

## Reference system

- Windows, NVIDIA GeForce RTX 3060 Ti (8 GB VRAM), 64 GB RAM
- GPU power limit of 50% (100 W) and undervolting
- llama.cpp, PrismML Bonsai 2.0/2.5 27B, MTP and vision

## Downloads and Gate34 source

**[Download Gate34 for Windows x64 (SM86)](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases/download/v0.1.0-gate34-win-sm86/Gate34-Windows-x64-SM86.zip)** · [Release notes](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases/tag/v0.1.0-gate34-win-sm86) · [SHA-256](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases/download/v0.1.0-gate34-win-sm86/SHA256SUMS.txt)

Experimental build for the RTX 3060 Ti. Install a compatible NVIDIA driver, CUDA 13.x with cuBLAS and the Visual C++ v14 x64 Redistributable. Extract the entire ZIP and follow README.txt. The basic text example uses the third model below.

For the MTP setup, download the first file. Add the BF16 projector for image inputs. Choose the third file instead of the first for standard text inference.

| Component | Official Prism ML download | Size |
|---|---|---:|
| Text with MTP | [Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf?download=true) | 6.23 GB |
| Vision projector (optional) | [Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf?download=true) | 0.93 GB |
| Text without MTP (alternative) | [Ternary-Bonsai-2.5-27B-PTQ1_0.gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf?download=true) | 5.99 GB |

All three files match the SHA-256 values in [InstallationManifest.json](InstallationManifest.json). Verify downloads with `Get-FileHash -Algorithm SHA256 <file>` or `sha256sum <file>`. The links track the [upstream model repository](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), so check for revisions if any hash differs. See [third-party notices](THIRD_PARTY_NOTICES.md).

**Gate34 is a CUDA backend change in llama.cpp.** It uses the original GGUF weights. The manifest describes the earlier Windows baseline and its runtime hashes do not identify a Gate34 build.

- [Gate34 source at e2f035b](https://github.com/Alexander-Widmer/llama.cpp/tree/e2f035b9211265f6e58a13156f2ba2855bf1d4d5) · [Two-file CUDA diff](https://github.com/Alexander-Widmer/llama.cpp/commit/e2f035b9211265f6e58a13156f2ba2855bf1d4d5)
- [WSL2 build guide](docs/Gate34-WSL.md) · [Build script](scripts/Gate34-Wsl.py) — the script checks out the upstream baseline and applies the changes itself. Do not apply the patch twice.
- [Lab releases](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases) — check for packaged builds. The source archive alone requires compilation.

## Architecture

### From a workload to a measurement

![The benchmark harness sends fixed workloads to llama.cpp. Responses and GPU telemetry feed the analysis.](docs/architecture/benchmark.svg)

The harness runs the same prompts against a reference and a candidate. The sampler records GPU activity alongside the model responses. Compare outputs first, then compare tokens per second. Missing power samples limit what a run can tell us about energy use.

### What Gate34 changes

![Gate34 selects two rows only for gated operations with three or four destination columns. Other operations retain their original row count.](docs/architecture/gate34.svg)

The [V14 experiment](scripts/Experiment-CudaV14.py) changes how the CUDA backend divides matrix work among GPU threads. In the PrismML fork, `mmvq.cu` passes the gate state to the PTQ1_0 row selector in `mmvq-ptq1_0.cuh`. Gate34 selects two rows per work item for gated operations with three or four destination columns. The launch configuration and shared-memory calculations must use the same selection.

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

## Optional integration: Bo and MCP

Bo is the name we use for a local Bonsai model acting as a coding assistant. The [public Bo adapter](adapters/bo/README.md) connects a local OpenAI-compatible runtime to an MCP client over stdio. It includes installation scripts, an offline test, a live check and an optional tunnel launcher. Supply your own credentials. The private collaboration service stays separate.

![A hosted MCP client delegates a scoped task to a local tool server. Bo returns a draft for review and testing.](docs/architecture/bo-mcp.svg)

1. **Scope the task.** The lead assistant sends selected code and acceptance criteria through the Model Context Protocol (MCP). For example, ask Bo to draft a test for the ungated three-column case.
2. **Run locally.** A local tunnel client opens an outbound connection. The adapter forwards a bounded request to the local model. Short tasks return directly. Longer tasks return a ticket for polling in the same running process.
3. **Review the result.** The lead assistant checks the draft against the source and runs the relevant tests before accepting a change. Bo needs no direct repository write access for this workflow.

Local inference still involves a hosted client. Prompts and answers travel through that service. Share only the minimum required context, keep credentials outside prompts and version control, and keep the inference endpoint local.

## Goals

- Reproducible installation and disaster recovery.
- Continued automated benchmarking, telemetry and parameter optimization.
- Target 80–90 tokens/s while preserving correctness and energy efficiency; this remains a research goal.
- Local coding agent with GitHub Actions as a quality gate.
- Prepare validated, focused upstream contributions where appropriate.

See the [roadmap](ROADMAP.md) for outstanding work. Full installation documentation and release-readiness checks remain open.

Private keys, model weights and unsanitized diagnostic data must not be committed to this repository.
