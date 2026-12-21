# V11 — isolated CUDA source reference build

## Goal and restrictions

After the [V10 hardware-counter findings](../research/Reports/2026-12-17-CUDA-Counters-V10-Findings.md),
build an unchanged reference from the exact PrismML-Eng/llama.cpp
revision `ba8becbe83fc7026ead9775f9f9696b576f64417`. Target architecture
SM86 (RTX 3060 Ti) only. V11 builds and statically audits binaries; it
does **not** start a server, load a model, run CUDA kernels, run backend
tests or modify the existing installation, presets, GPU firmware,
drivers, power limit or clocks. No administrator permissions required
for the build itself. No production DLLs are copied or replaced.

## Workstation preparation

Use PowerShell 7, the CUDA 13.5 toolkit (nvcc and cuobjdump), CMake, Ninja,
Git, Python 3.12 and the complete MSVC x64 C++ workload. These were
validated by the workstation smoke test. At least 15 GiB free on the
repository volume is required. The first run fetches the pinned public
source commit from GitHub; CMake fetch-content downloads are disabled.
Close inference and profiler processes normally before starting; the
launcher refuses an occupied inference port or benchmark mutex.
Normal non-elevated PowerShell is sufficient. Keep the same 100 W limit
for future GPU evaluations; this build requires no GPU load.

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only

pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Build-CudaV11.ps1 -PlanOnly

pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Build-CudaV11.ps1 -Jobs 2
```

The wrapper enters the installed x64 Visual Studio Developer Shell if
needed. Plan-only works without CUDA or a Visual Studio session and
creates neither files nor builds. Use `-NoPublish` for local-only builds.
`-Jobs 1` minimizes compilation pressure; the default of 2 is deliberate
for the legacy workstation. The build may take tens of minutes or longer
depending on compiler and machine load. The compilation timeout is four
hours; no automatic retry. Avoid benchmarking other workloads in parallel.

## Build contract

- Read-only check of the reference production CUDA DLL against the
  exact V9 SHA-256 and size before and after compilation.
- Fresh detached shallow source checkout at the full pinned commit;
  verify exact five key Git blob identities and a clean tree before and
  after compiling. No local source patches.
- Ninja Release, `CMAKE_CUDA_ARCHITECTURES=86-real`, CUDA and Flash
  Attention and CUDA graphs enabled, no NCCL. Explicit MSVC/nvcc tools,
  shared backends, non-native CPU build, UI/prebuilt UI and OpenSSL
  disabled for the experimental reference. The build must not be used
  as the HTTPS router. No installation step.
- No overrides of PTQ row tile, launch bounds or register count.
  `-Xptxas=-v` emits compiler resource diagnostics into private logs.
  Verify the cache and compilation commands and use cuobjdump to verify
  the generated DLL contains only SM86 ELF images and all six reference
  three/four-column PTQ variants.
- Build targets: `ggml-cuda`, `ggml-cpu`, `llama-server`,
  `test-backend-ops` (compiled only, not executed).
- Record toolchain versions, actual compiled artifact sizes and hashes,
  static register/stack/shared/local resource observations, and hashes
  of the private build configuration and compile database.
- Do not compare vendor vs locally built binaries as a controlled
  source-patch experiment. The build configuration, shallow Git history
  and compiler versions differ. A future candidate must use the same
  local reference configuration and tools.

## Outputs

```text
LocalData/
  BuildPrivate/<session>/
    src/                     # detached source tree
    build/                   # CMake cache, binaries and compile database
    git-*.log                # private
    configure.log
    build.log
    elf.txt
    resources.txt
  Tuning/<session>/
    RunManifest.json
    PerformanceSummary.json
    PerformanceSummary.md
    Completed.json
```

The existing experiment publisher syncs the compact summaries only,
after successful compilation and static audit. All private source,
binaries and raw build output remain excluded via the existing
`/LocalData/` rule. No raw compiler paths or logs are deliberately
published; version strings, selected kernel symbols and hashes are.
An interrupted build leaves its private logs and incomplete session for
diagnosis (no automatic publication). Check the corresponding
`configure.log` or `build.log` on errors. Do not change compilers or
disable compatibility checks as an automatic workaround.

Live tail from a second terminal, if desired:

```powershell
$Build = Get-ChildItem .\LocalData\BuildPrivate -Directory |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content (Join-Path $Build.FullName 'build.log') -Tail 20 -Wait
```

## Validation and next decision

`python tests/Test-CudaSourceBuild.py` exercises the plan, isolation,
pinned source hashes, CMake/architecture guards, resource parsing and
artifact validation without needing NVIDIA tools. A successful V11 run
is **not** a functional or performance result. It is the prerequisite
for a separately reviewed experiment using the existing
`PTQ1_0_PT_ROWS_34` or `PTQ1_0_PT_MINB_34` knob, one at a time, with
unchanged math, backend correctness and model output checks before
any timing. Never promote an untested build into production.
