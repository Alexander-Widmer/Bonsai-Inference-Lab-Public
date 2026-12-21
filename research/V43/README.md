# V43 · Windows server defaults vs tuned inference

At a 200 W power limit, Gate34 generated **99.15 tokens/s** compared with **24.00 tokens/s** for the default server. Applying the tuned settings to the official binary alone reached **92.74 tokens/s**. Most of the observed gain therefore came from changing the configuration. This experiment cannot isolate individual settings or CUDA kernel changes.

![Decode throughput at 100, 150 and 200 W for all three profiles](throughput.svg)

## Measurements

Each row averages six requests. Wall time covers prompt processing and generation, excluding server startup and warmup. Energy integrates sampled GPU board power during the request. The cap is a configured ceiling, not measured consumption.

| Cap (W) | Profile | Decode (tokens/s) | Wall time (s) | GPU energy (J) |
|---:|:---:|---:|---:|---:|
| 100 | A | 24.23 | 48.96 | 3365.14 |
| 100 | B | 64.49 | 21.71 | 2095.09 |
| 100 | C | 66.95 | 21.07 | 2032.25 |
| 150 | A | 24.18 | 49.14 | 3377.56 |
| 150 | B | 92.16 | 15.82 | 2168.83 |
| 150 | C | 96.63 | 15.08 | 2097.22 |
| 200 | A | 24.00 | 49.50 | 3376.57 |
| 200 | B | 92.74 | 15.63 | 2285.11 |
| 200 | C | 99.15 | 14.98 | 2221.61 |
## Profiles and limits

- **A · PrismML defaults** uses the [official Windows CUDA 13.3 release](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12387-38ae4ab) with model and loopback endpoint arguments only. The server reported four slots and a 4,096-token context per slot. A single request ran at a time.
- **B · PrismML tuned** uses the same binaries with one slot, 16,384 tokens of context, Flash Attention, Q8 KV cache and MTP drafting. See [the full configuration and hashes](configuration.json).
- **C · Gate34 tuned** uses the local Gate34 build with the same settings as B. The release, build and CUDA dependencies can also differ from B. The hashes identify the measured binaries.

The two tuned profiles returned matching output hashes in all 18 pairs. A differed from both in every pair. Throughput does not establish equivalent answer quality. This test covers one repeated prompt, one GPU and sequential requests. It does not measure concurrent serving or vision.

## Protocol and logs

Windows, NVIDIA RTX 3060 Ti (8 GB), driver 621.24, Ternary Bonsai 2.5 27B PTQ1_0 MTP GGUF. All profiles used the same sampling parameters, a fresh server, a 128-token warmup and a non-streaming /completion request with ignore_eos enabled. The 2,797-token prompt leaves room for 1,024 generated tokens under the default per-slot limit. Each cap used ABC, ACB, BAC, BCA, CAB and CBA in order. All 54 completed requests are included.

- [Request log](results.csv) with per-run timings, output hashes, draft counts, GPU memory and energy. Blank draft counters mean the server did not report them.
- GPU samples at [100 W](gpu-100W.csv), [150 W](gpu-150W.csv) and [200 W](gpu-200W.csv). Join on power cap and Sequence. Times are seconds relative to request start. Samples outside the request bracket the energy integration. Absolute timestamps and private server logs are omitted.
- [Machine-readable configuration](configuration.json) with prompt hash, sampling, tuned flags and binary fingerprints.

For each cap and round, divide the candidate Generation by the reference Generation, subtract one and multiply by 100. The mean paired decode changes were:

| Cap | B vs A | C vs A | C vs B |
|---:|---:|---:|---:|
| 100 W | +166.16% | +176.31% | +3.84% |
| 150 W | +281.19% | +299.66% | +4.85% |
| 200 W | +286.36% | +313.14% | +6.96% |

### Prompt construction (Python)

```python
warmup = "Write a detailed technical tutorial about implementing reliable bounded caches in C#. Include examples and performance considerations.\n"
prompt = "\n".join(
    f"Record {i:04d}: a cache stores keys, values, timestamps and recency; consider concurrency, validation, capacity and eviction."
    for i in range(96)
) + "\nExplain these records in a detailed C# engineering tutorial.\n"
```

## Build identity

Profile C used [e288839](https://github.com/Alexander-Widmer/llama.cpp/commit/e2888392b4bacba381fca9846a67fe56316062fd), the exact candidate inventory in [V42](../V42/). The older v0.1.0 package uses a different revision. See [verification and replay instructions](../Replay.md). The matched V42 comparison uses 2,048 output tokens and the same tuning on both sides. Keep those results separate from V43.
