# V11 — unchanged source reference built for SM86

Evidence: [2026-12-17_22-31-12](../Experiments/Tuning/2026-12-17_22-31-12/PerformanceSummary.md.txt)
(commit `b0cb2ba`), after [V9 static analysis](2026-12-17-CUDA-Binary-V9-Findings.md)
and [V10 counter measurements](2026-12-17-CUDA-Counters-V10-Findings.md).

The exact unmodified PrismML revision
`ba8becbe83fc7026ead9775f9f9696b576f64417` was built in Release mode
with Ninja, two jobs, CUDA 13.5.37 and the local MSVC compiler.
Source and compile configuration were verified. Pipeline duration:
1566.844 s (26 min 6.844 s). 186 CUDA compile commands and 185 SM86 ELF
records were audited. The original production DLL was unchanged.

| Static metric | Vendor | Local SM86 |
|---|---:|---:|
| ggml-cuda.dll (approx. MiB) | 216 | 42 |
| control3 (false,false) registers | 164 | 166 |
| control3 (true,false) registers | 160 | 168 |
| gate3 registers | 168 | 168 |
| gate3 stack bytes | 80 | 72 |
| control4 (false,false) registers | 168 | 164 |
| control4 (true,false) registers | 168 | 168 |
| gate4 registers | 168 | 168 |
| gate4 stack bytes | 608 | 608 |

SM86-only compilation eliminates other architecture images and produces
a smaller binary; it does not eliminate the gate4 stack or establish a
steady-state inference speedup. The observed gate3 stack difference
(8 bytes) and register differences may be compiler/configuration
effects; the builds are not identical-toolchain equivalents.

**Status: BUILD/STATIC PASS. Numerical correctness and throughput not
yet measured.** No GGUF regeneration, production replacement or clock
changes. Next: V11.1 numerical graph tests and V11.2 isolated A/B
text and true vision benchmark at 100 W. Only after an accepted local
reference, test one software knob at a time on a separately built
candidate. The 80–90 t/s goal is a research target, not a measured result.
