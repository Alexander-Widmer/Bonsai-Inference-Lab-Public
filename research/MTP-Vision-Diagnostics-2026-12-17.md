# MTP Vision diagnostics – 2026-12-17

Source: Diagnostics/2026-12-17_01-01-49.zip, Tuning/2026-12-17_01-01-50. Runtime reference build 12303, ba8becbe8. Text prompt with vision projector loaded, target Q8_0, draft Q4_0, target context 16384, draft window 2048 (allocated 6400), 2048 output tokens, two runs.

| Draft | Run 1 t/s | Run 2 t/s | Mean t/s | Mean acceptance % | GPU W | GPU memory activity % | Process shared GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|2|31.51|29.61|30.56|55.17|93.8|33.9|1.22|
|3|5.36|5.16|5.26|60.97|64.8|7.4|1.56|
|4|32.68|32.48|32.58|45.75|95.7|30.0|1.63|
|5|26.37|27.87|27.12|33.78|97.4|29.0|1.74|
|6|25.73|21.51|23.62|24.59|97.4|30.4|1.62|

Acceptance calculated from API timings draft_n and draft_n_accepted. GPU averages are unweighted means of per-run sample averages; incomplete CSV rows excluded. System samples matched to run UTC intervals and GPU process counters matched by llama-server PID. GPU CSV capture is incomplete for some runs; averages are descriptive, not full-run energy estimates.

All five chained profiles failed during warm-up with the same assertion in src/models/qwen35.cpp:974:
GGML_ASSERT(ubatch.token && ubatch.embd && "MTP chain needs tokens and hidden rows") failed

HTTP error is a consequence of runtime failure. Keep chained off for this tested configuration. Text-only chained behavior is untested.

Draft 3 accepts 1323 of 2170 proposed tokens in both runs. Low acceptance is not an explanation. GPU utilization ~99.6%, memory activity ~7.4%, power ~64.8 W, graphics clock ~1764 MHz. No reported graph reallocations. Shared memory alone does not explain the anomaly (draft 4 uses more). Kernel shape or synchronization issue is a hypothesis, not established root cause.

Next: compare text and vision with draft 2,3,4, chained off; repeat in fresh processes and vary order in future tests. Do not change production preset yet. Diagnostics V1 also copied an older Benchmarks directory; keep sessions distinct. Raw archive remains local.
