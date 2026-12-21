# CUDA toolchain validation — 2026-12-17

Reported from the workstation by the operator (terminal output, not a scripted rerun):
- RTX 3060 Ti, compute capability 8.6, 38 SMs.
- Visual Studio Community 2026 18.12.2, MSVC 19.52.37029; missing native C++ libraries initially caused C1083 and NVCC host-target failure. Completing C++ components restored host and native SM86 smoke compilation. Host test PASS, GPU kernel 21 × 2 = 42 PASS.
- CUDA 13.5.37, CMake 4.4.4, Ninja 1.13.0, Nsight Systems 2026.6.1.251, Nsight Compute 2026.4.0.0, Compute Sanitizer 2026.4.0.0.
- Production ggml-cuda.dll contains 185 ELF entries each for sm_75, 80, 86, 89, 90, 120a and 121a (1295 total). Entries are not necessarily individual kernels. Native SM86 code is already present; architecture-only rebuilding is not evidence of a speedup.
- Nsight Systems CUDA trace: kernel Calculate(int*) 1440 ns, D2H 1632 ns, cudaMalloc API 63695323 ns (single cold-start invocation; may include initialization). CUDA trace and SQLite export passed without admin; CPU sampling/context switches disabled.
- Nsight Compute: normal user denied hardware counters (ERR_NVGPUCTRPERM); elevated PowerShell passed. 8 replay passes, 1.73 us, 2.08% achieved occupancy, 33.33% theoretical occupancy, 2.47% DRAM throughput, intentionally one block/one thread. Not a representative LLM workload. Local recommendations are not additive or transferable to Bonsai.
- Compute Sanitizer: attach timeout with initial, 120-second and explicit target-processes all attempts. No memory test was performed. Do not treat it as PASS. Deferred for measurement-only work; resolve and validate before any modified CUDA kernel is deployed.

No driver, firmware or production configuration changes are proposed. Existing 100 W cap retained; these smoke-test observations are not throughput or energy benchmarks. Next steps: V5 control-bracketed threshold sweep and V6 bounded Nsight traces on existing runtime; verify exact fork provenance before source changes.
