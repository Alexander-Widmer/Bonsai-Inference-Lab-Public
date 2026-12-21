# V9 — offline CUDA SM_86 binary audit

## Purpose

The matched V6/V7/V8 traces indicate selective PTQ1_0 kernel slowdown rather
than additional recorded CUDA copy traffic or increased gaps between kernels.
V9 examines the exact installed, previously characterized ggml-cuda.dll for
static resource and instruction differences between six variants of the
three- and four-column PTQ kernel.

## Workstation command

```powershell
Set-Location C:\SourceDepot\Bonsai-Inference-Lab
git pull --ff-only
python .\scripts\Analyze-CudaBinaryV9.py --v8-session 2026-12-17_20-31-31
```

Requires the existing V6, V7 and V8 local summary sessions, Python 3.12+ and
the installed CUDA Toolkit's cuobjdump on PATH. The current DLL is the
pinned V7/V8 artifact (226528768 bytes, SHA-256
bc6b31d699e502f404803c1e8efa5e94745985bbe0524fc5d5ff8cc95c9d2828).
Use `--dll` to point to an identical archived copy if necessary. The script
does not need the original SQLite databases or an inference server.
It never loads the DLL for execution, runs a model, starts a GPU workload,
installs tools or alters the runtime, router, firmware, clocks or power.
No administrator rights are needed. Each cuobjdump invocation has a
15-minute timeout. Resource collection can take some CPU time; avoid
running it during a timed benchmark.

The command first checks the V6/V7/V8 manifests and V7 summary hash,
then verifies the DLL hash before and after read-only inspection. It uses
the documented cuobjdump architecture and function filters:
[NVIDIA CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/).

The resource scan is restricted to sm_86. The SASS dump requests all
unique raw mangled names belonging to the six selected template variants.
The parser requires explicit sm_86 section markers and at least one
resource record and disassembly for each template tuple. At least one
static REG/SHARED resource candidate per tuple must agree with V7.
This is not a complete ABI demangling or reproducible-build verification.
Missing entire variants, unknown instruction format, no compatible static
resources or a changed DLL prevent completion and publication.

### V9.1 — repeated fatbin records

The first workstation integration run (2026-12-17_20-49-31) stopped
during resource parsing at a duplicate SM_86 template match
(ptq4-4-false-false). The original one-record assumption was too strict;
the error does not establish that the underlying bytes are identical
or different.

V9.1 preserves every distinct resource and disassembly candidate and counts
repeat occurrences. It records both opcode-sequence and normalized full
disassembly-text SHA-256 fingerprints, including operands, predicates and
printed encoding words. It queries each unique full symbol once. The summary
classifies each tuple as:

- SINGLE_OBSERVED_RECORD: one resource record and one disassembly record
  for the same observed symbol.
- REPEATED_SAME_OBSERVED_RECORDS: one distinct resource and disassembly
  record for the same symbol, both seen the same number of times.
- AMBIGUOUS_CANDIDATES: different symbols, resources or disassembly bodies,
  unequal occurrence counts or missing individual disassembly symbols.
  All observed alternatives are retained, missing symbols are listed by
  SHA-256, and the variant-wide static fields remain null.

These are classifications of reported records, not proof of identical
cubin bytes or identification of the loaded module. Independently
filtered dumps do not establish per-cubin linkage. Do not select one
alternative arbitrarily for a performance conclusion.

Raw version text, resource inventory, disassembly and stderr are retained
under ignored LocalData/BinaryPrivate/<session>. Only compact summaries
are written under LocalData/Tuning/<session> and published by the existing
Experiment Sync. Use `--no-publish` to keep even the summaries local.

## Pinned source revision and template meaning

The V6 runtime reported version 0.7.0-dev, build 12303, commit ba8becbe8,
MSVC 19.44.35230.0. The short revision resolves in the PrismML fork to
[ba8becbe83fc7026ead9775f9f9696b576f64417](https://github.com/PrismML-Eng/llama.cpp/commit/ba8becbe83fc7026ead9775f9f9696b576f64417).
The source blob for
[mmvq-ptq1_0.cuh](https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh)
is 577ac774bef1fba836c064c764314bcc477d0d72.
This is the source revision reported by the runtime, not proof that all
local build flags or code bytes are reproduced by an independent build.

- [Lines 319–326](https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh#L319-L326):
  the four arguments are ncols, ROWS, has_fusion, has_gate.
- [Lines 313–316, 354–391](https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh#L313-L391):
  gate specialization adds a second weight dot-product path and doubles
  shared partial storage for the same shape. It is not valid to equate
  different observed launch shapes solely by boolean flags.
- [Lines 407–505](https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh#L407-L505):
  parallel reduction and the alternate four-accumulator epilogue are
  selected by a runtime invariant flag; gate fusion applies a GLU operation.
  V9 cannot tell which runtime branches were taken. Changing reduction
  order can affect numerical equivalence and speculative output.
- [Lines 285–308](https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh#L285-L308):
  source exposes compile-time PTQ1_0_PT_MINB_34 and PTQ1_0_PT_ROWS_34.
  They are research candidates, not runtime settings; V9 does not modify
  them or infer active compiler overrides.
- [Lines 537–566](https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh#L537-L566):
  host launcher computes actual geometry and gate/fusion flags, and only
  sets the L2 prefetch pointer to a non-null hint on Ada. Static disassembly
  can contain instructions for paths not taken on Ampere.

## Static comparison and limits

For both ncols=3 and ncols=4, ROWS=4: compare false/false, true/false,
true/true. Two true/true variants are the V7 hotspots; the four other
variants contextualize them, not all are same-register comparisons.
The 4-column controls report 168 registers/thread in V7; 3-column
controls report 164 and 160. V9 reports static register/stack/local/shared
resource metadata, exact opcode histograms, base opcode histograms,
predicated instruction slots and an opcode sequence fingerprint. This
counts disassembled slots (including NOP padding), not executed
instructions, hardware operations, stall cycles, live addresses, memory
traffic, occupancy or achieved throughput. Static stack/local resource
metadata alone does not show dynamic register spills.
An unchanged binary can't by itself account for different time on
identical launches; the output guides hypotheses for a separate controlled
experiment. No performance gain is claimed.

## Tests

```powershell
python .\tests\Test-CudaBinaryAudit.py
```

Synthetic resource/SASS fixtures test architecture filters, exact template
matching, identical and different repeated records, different symbols,
unequal record counts, malformed/duplicate instruction detection,
resource cross-checks, provenance, DLL hashing, and end-to-end output
with mocked cuobjdump. CI requires no GPU. The corrected parser still
requires workstation integration validation against the real CUDA Toolkit
output; no actual CUDA binary was available in the development environment.
