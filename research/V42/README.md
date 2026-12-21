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
