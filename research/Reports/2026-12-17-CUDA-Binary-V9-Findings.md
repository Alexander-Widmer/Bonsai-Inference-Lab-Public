# V9 — PTQ1_0 SM_86 binary findings

Source: [V9.1 workstation session 20:56:56](../Experiments/Tuning/2026-12-17_20-56-56).
The read-only audit completed with the V7/V8-pinned DLL SHA-256.
All six template variants had two resource and SASS records, each with
one unique observed record. All six report REPEATED_SAME_OBSERVED_RECORDS.
This is observed text/resource equivalence, not loaded-cubin attribution.

| Variant (ncols, ROWS=4, fusion, gate) | REG | Stack bytes | Static slots | LDL | STL | V7 slow/fast |
|---|---:|---:|---:|---:|---:|---:|
| 3,false,false | 164 | 0 | 2264 | 0 | 0 | 0.747 |
| 3,true,false | 160 | 0 | 2448 | 0 | 0 | 0.759 |
| 3,true,true | 168 | 80 | 4304 | 24 | 19 | 2.638 |
| 4,false,false | 168 | 0 | 2472 | 0 | 0 | 0.949 |
| 4,true,false | 168 | 0 | 2680 | 0 | 0 | 0.975 |
| 4,true,true | 168 | 608 | 4984 | 191 | 158 | 9.349 |

The four-column gate variant has 7.6× stack space and 349 vs 43
static local-memory instruction slots (8.12×), but no increase in
registers versus the three-column gate variant. NVIDIA's
[Binary Utilities reference](https://docs.nvidia.com/cuda/cuda-binary-utilities/)
defines LDL/STL as local-memory loads/stores. Neither instruction slots
nor stack bytes show dynamic traffic or prove register spilling.

V7 measured 7488 calls of the three-column gate variant, 64 calls of the
four-column gate variant, the same counts in both traces. Their slow
runs added 2014.465 ms and 316.653 ms, respectively. The frequently
executed three-column variant is the larger aggregate target despite
the smaller slowdown factor. The [V8 report](2026-12-17-CUDA-Offline-V8-Findings.md)
retains the limitations of the source traces. Same unchanged binary does
not explain the fast/slow timing difference on its own.

Next: V10 targeted hardware-counter profiling with one selected launch
per isolated process. No production change and no source patch.
