# Bonsai Inference Lab

An independent research and development project focused on local LLM inference on older consumer hardware, energy-efficient CUDA optimization, and hybrid AI-assisted software development.

## Reference system

- Windows, NVIDIA GeForce RTX 3060 Ti (8 GB VRAM), 64 GB RAM
- GPU power limit of 50% (100 W) and undervolting
- llama.cpp, PrismML Bonsai 2.0/2.5 27B, MTP and vision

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

Bo is the name we use for a local Bonsai model acting as a coding assistant. This diagram describes an optional setup. The public repository contains the inference experiments and benchmarks. It does not include the private adapter, queue or tunnel configuration.

![A hosted MCP client delegates a scoped task to a local tool server. Bo returns a draft for review and testing.](docs/architecture/bo-mcp.svg)

1. **Scope the task.** The lead assistant sends selected code and acceptance criteria through the Model Context Protocol (MCP). For example, ask Bo to draft a test for the ungated three-column case.
2. **Run locally.** A local tunnel client opens an outbound connection. The adapter forwards a bounded request to the local model. Short tasks return directly. Longer tasks can be queued and retrieved later.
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
