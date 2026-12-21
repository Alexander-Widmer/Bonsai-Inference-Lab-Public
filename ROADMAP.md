# Roadmap

## Project objectives

- [ ] Verify the remaining source import against the local development environment.
- [x] Record the Windows baseline runtime, model filenames and SHA-256 checksums in [InstallationManifest.json](InstallationManifest.json).
- [ ] Refresh the manifest for each new runtime and verify downloads on a clean machine.
- [ ] Reproducible installer and disaster recovery.
- [x] Implement tuning and controlled A/B experiments.
- [x] Implement a coding benchmark with independent reference tests.
- [ ] Local orchestrator with isolated Git branches.
- [x] Provide manual [infrastructure checks](.github/workflows/validate.yml) on GitHub-hosted runners.
- [ ] Require passing checks and human approval before merging.

## Controlled experiments

- [x] Compare MTP draft lengths 1 and 2 for text and vision; publish raw data.
- [x] Switch workstation router MTP presets to draft length 1 at 16K context.
- [x] Automate context sweeps (8K, 16K, 24K, 32K).
- [x] Confirm CI and local router smoke tests for updated presets (61.95 tokens/s, 17/17).
- [x] Execute and evaluate the workstation context sweep.
- [ ] Collect long-context and shared-memory telemetry with controlled prompt lengths.
- [x] Create a reproducible vision fixture with 17 reference fields.
- [x] Implement automated multimodal benchmarking with a fixed PNG, strict JSON scoring and GitHub synchronization.
- [x] Execute workstation vision benchmarks and evaluate image analysis and MTP (6/6 PASS).
- [x] Investigate missing GPU telemetry and harden the sampler with explicit coverage status and fallback.
- [x] Validate GPU telemetry in STREAM mode and workstation VRAM samples in a controlled vision run.
- [x] Evaluate the preliminary 100/200 W vision comparison with GPU energy estimates.
- [ ] Repeat the 200 W run three times; optionally measure intermediate power limits.
- [ ] Add vision fixtures with varied image content and difficulty.
- [x] Implement coding quality benchmark v1: complete response, build, 20 tasks, 90 independent checks and bounded repair attempts.
- [ ] Execute the coding quality benchmark on the workstation with a real model.
- [ ] Add automated style and architecture checks alongside functional checks.

## CUDA research milestones — 2026-12-18

- [x] Exceed 50 tokens/s in controlled workloads at a 100 W GPU power limit.
- [x] Build an isolated V11 SM86 reference runtime and execute backend correctness checks (18/18).
- [x] Compare the vendor runtime against the V11 reference with paired workloads.
- [x] Isolate the V12 PTQ1_0 rows2 experiment against the V11 reference.
- [x] Complete four valid pairs per workload with exact output equivalence across all 12 pairs.
- [x] Record V12 screening results: 53.75 tokens/s short text, 65.23 long text and 64.64 vision; no clear overall improvement.
- [ ] Continue CUDA optimization without promoting candidates that fail screening criteria.
- [ ] Establish sustained 80–90 tokens/s with reproducible correctness and energy measurements.
- [ ] Expand numerical, model-quality and regression testing.
- [ ] Prepare a focused upstream contribution for PrismML.

See the [V12 paired experiment](research/Experiments/Tuning/2026-12-18_00-22-09/Analysis.md.txt) for methodology, results and limitations.

## Gate34 and power measurements

- [x] Add an isolated WSL build and loopback configuration for SM86.
- [x] Implement the [V39 power sweep](scripts/Experiment-PowerV39.py) with six planned power limits and 8,192-token streaming measurements.
- [x] Record [four profiles on 2026-12-20](research/Experiments/Tuning/2026-12-20_01-34-28/Analysis.md.txt) with 16 successful performance runs per profile. This measures throughput only.
- [ ] Validate the remaining power profiles, sustained throughput, energy coverage and output correctness independently.

## Windows benchmark evidence

- [x] Publish [V42](research/V42/) with matched runtime inventories, 30 pairs and GPU traces at three caps.
- [x] Publish [V43](research/V43/) with stock and tuned controls, 54 requests and the official release fingerprints.
- [x] Provide [offline verification and a standalone timing replay](research/Replay.md).
- [ ] Check the replay on a clean Windows SM86 system.
- [ ] Evaluate output quality on multiple independent tasks with reference answers. Stock and tuned V43 output hashes differ.
- [x] Publish [v0.2.0](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases/tag/v0.2.0-gate34-win-sm86) with all ten measured binaries and verify both asset digests.
- [ ] Verify the packaged e288839 runtime on a second machine.
- [ ] Submit the isolated SM86 header change upstream after release review.

## Public release review — 2026-12-21

- [x] Review five branch histories for upstream source excerpts and license markers. Document the ggml MIT text and external Bonsai 2 and 2.5 model terms in [third-party notices](THIRD_PARTY_NOTICES.md).
- [x] Scan the source snapshot and its 283-commit development history with Gitleaks 8.30.1. Both scans reported zero findings.
- [x] Create an independent repository from the default branch only. Development branches and their history are excluded.
- [x] Provide a [manual Gitleaks workflow](.github/workflows/release-audit.yml) to check future revisions.
