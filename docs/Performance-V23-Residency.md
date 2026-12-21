# V23 — stability before further kernel patches

V22 had 24 completed requests, all backend checks and all exact output
matches. Seven runs were in a distinctly slower regime. Both binaries
exhibited it. Gate34's four Vision measurements remained 69.27–69.96 t/s;
the two fast Plain3 Vision requests were 67.38–67.99 t/s. V22 is not
promoted. See the V22 findings report.

V23 uses the existing pinned Gate34 SM86 runtime and tests only context
capacity (16384 vs 8192). KV precision, MTP draft2/p-min .25, models,
sampling, and the 100 W cap are unchanged. All servers load the projector,
including for text, to compare under VLM memory pressure. Four matched
rounds with balanced launch order and reversed workload order, eight
fresh processes, one long warmup per process, 24 measured requests.
The benchmark retains every slow measurement (<40 t/s, diagnostic threshold)
and checks exact hashes, counts, and Vision 17/17 against V22.

The server log must confirm the actual context size. Native completion
and image QA, GPU energy, frequency, utilization and VRAM telemetry are
recorded. Additional optional Windows GPU Process Memory samples record
dedicated, shared and committed bytes of the owned server process, summed
over reported adapters. Counter absence is represented as missing, not
zero. These are coarse process-memory accounting values, not proof of
physical residency, PCIe traffic, page faults, or a causal explanation.
The sampler runs only during each owned server's workload, for a bounded
duration; raw logs remain private. Its request window includes benchmark
sampling overhead, so the WDDM measurements are request-envelope
observations, not decode-only timings.

Run from the repo on the workstation with the current 100 W cap and no
other inference processes, profilers or game workloads. Keep the original
Gate34 build and V22 LocalData results. No additional installation or
administrator elevation is requested.

```powershell
git pull --ff-only
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Experiment-ResidencyV23.ps1 -PlanOnly
pwsh -NoProfile -ExecutionPolicy Bypass `
    -File .\scripts\Experiment-ResidencyV23.ps1
```

The existing sync publishes completed summary and sampled GPU telemetry.
Use -NoPublish to keep the results local. No build, hardware change,
driver setting, firmware change or production preset change occurs.
The 8K limit would reduce maximum conversation length if later selected;
it is strictly an experimental profile, not a new default. A positive
result requires independent replication and long-context validation.
If both contexts are stable or slow states remain, the run is diagnostic
rather than definitive; investigate driver residency/transfer traces
or other causes instead of assuming paging.
