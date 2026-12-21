# Bonsai Inference Lab

An independent research and development project focused on local LLM inference on older consumer hardware, energy-efficient CUDA optimization, and hybrid AI-assisted software development.

## Reference system

- Windows, NVIDIA GeForce RTX 3060 Ti (8 GB VRAM), 64 GB RAM
- GPU power limit of 50% (100 W) and undervolting
- llama.cpp, PrismML Bonsai 2.0/2.5 27B, MTP and vision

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
