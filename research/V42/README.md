# V42 · Matched CUDA builds on SM86

The [candidate](https://github.com/Alexander-Widmer/llama.cpp/commit/e2888392b4bacba381fca9846a67fe56316062fd) changes the PTQ1_0 header on top of [751851b](https://github.com/Alexander-Widmer/llama.cpp/commit/751851bfd6e0cb217eadcb5d086b5affc391db66). With the default four-row tile, it selects two rows for fused gate operations with three or four destination columns on SM86. The runtime inventories differ only in ggml-cuda.dll.

| Cap and samples | Reference tok/s | Gate34 tok/s | Mean change | Median change | Tokens/J change | Decode wins |
|---|---:|---:|---:|---:|---:|---:|
| [100 W](gpu-100W.csv) | 66.51 | 68.31 | +2.75% | +3.06% | +2.39% | 9/10 |
| [150 W](gpu-150W.csv) | 97.33 | 100.01 | +2.77% | +3.19% | +2.77% | 9/10 |
| [200 W](gpu-200W.csv) | 100.58 | 103.78 | +3.19% | +3.39% | +2.47% | 10/10 |

The rates are arithmetic means. Changes are means or medians of within-pair percentages. GPU energy covers the entire request, including prompt processing. The power limit is a ceiling. Both builds passed the 18 executed backend checks at each cap. All 30 pairs matched on output SHA-256, prompt counts, generated counts and MTP draft and acceptance counts. All 60 requests are included.

## Protocol

Windows x64, GeForce RTX 3060 Ti 8 GB, driver 621.24, CUDA 13.5.37. Ternary Bonsai 2.5 27B PTQ1_0 MTP with the [same model and prompt as V43](../V43/). One fresh server per request, 128-token warmup, 2,797 prompt tokens, 2,048 generated tokens, greedy sampling and ignore_eos enabled. Each cap used five repetitions of reference/candidate then candidate/reference. This measures one repeated workload on one card. It does not demonstrate general answer quality, a speedup on every GPU, or a specific dispatch count.

- [Request-level timing, energy and output hashes](results.csv)
- [Runtime hashes, build options, CUDA test arguments and flags](configuration.json)
- [Verification and replay instructions](../Replay.md)

Match GPU rows to requests by cap and Sequence. Each trace retains relative seconds and drops the absolute clock timestamp. Output text and private logs are excluded.

## From the selector to the GPU

1. [Select the tile](https://github.com/Alexander-Widmer/llama.cpp/blob/e2888392b4bacba381fca9846a67fe56316062fd/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh#L291-L313). The additional branch requires a gate pointer, compute capability 8.6 (`cc == 860`), three or four destination columns and the four-row default. The SM61 two-column rule and the SM86 single-column rule remain separate.
2. [Check shared memory](https://github.com/Alexander-Widmer/llama.cpp/blob/e2888392b4bacba381fca9846a67fe56316062fd/ggml/src/ggml-cuda/mmvq.cu#L1968-L1979). The existing eligibility check calls the same selector with the gate enabled. It tests the resulting shared-memory requirement against the device limit.
3. [Launch the specialization](https://github.com/Alexander-Widmer/llama.cpp/blob/e2888392b4bacba381fca9846a67fe56316062fd/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh#L598-L644). Cases 3 and 4 select the compiled `<3, 2>` or `<4, 2>` variant when the selector returns two. Otherwise the default template remains in use.
4. [Compute the partial sums](https://github.com/Alexander-Widmer/llama.cpp/blob/e2888392b4bacba381fca9846a67fe56316062fd/ggml/src/ggml-cuda/mmvq-ptq1_0.cuh#L341-L397). The kernel uses `float dots[ncols][ROWS]` for the up calculation, stores the result, then reuses the array for the gate calculation. The partial sums are stored separately.

![Four-column example of the row grouping](row-groups.svg)

[Source diff](https://github.com/Alexander-Widmer/llama.cpp/commit/e2888392b4bacba381fca9846a67fe56316062fd) · [Test arguments](configuration.json) · [All measured requests](results.csv)

Holding other dimensions fixed, 1,024 rows form 256 groups of four or 512 groups of two. At three columns, the array goes from 48 to 24 bytes. At four it goes from 64 to 32 bytes. These are source-level sizes. The kernel also chooses rows per thread block and iterates over weight blocks. The simplified group count does not predict the number of GPU threads, blocks or physical registers.

## Reading the measurements

![All 30 within-pair changes in decode throughput](pairs.svg)

[Pair data](results.csv) · [100 W trace](gpu-100W.csv) · [150 W trace](gpu-150W.csv) · [200 W trace](gpu-200W.csv) · [GPU summary](telemetry.md)

The 100 W first pair and 150 W eighth pair were slower with Gate34. At 200 W all ten improved, from +2.06% to +4.37%. These end-to-end changes include other model operations. Measuring register pressure, achieved occupancy, memory stalls and kernel dispatch frequency would require additional profiling.

On 21 December 2026, GPU samples covered approximately 20:27–20:44, 21:12–21:25 and 21:40–21:53 in workstation time, respectively. At 200 W, the software thermal slowdown flag appeared in three reference samples and two Gate34 samples. The software power-cap flag appeared simultaneously in each of those samples. The traces establish neither sustained throttling nor its cause.
