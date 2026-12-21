# Validated HTTPS router baseline — 17.12.2026

Workstation: RTX 3060 Ti 8 GiB; Bonsai-2.5-27B-MTP-Vision.
Verified configuration commit: `4d6989dc4310f450a8f44f20848828e4aae2167c`.
Baseline tag intended: `workstation-router-baseline-2026-12-17` (lightweight, points to that exact configuration). GitHub Actions tag creation was denied by repository/App workflow permissions; the owner can create it from their authenticated checkout without changing permissions.

```powershell
git tag workstation-router-baseline-2026-12-17 4d6989dc4310f450a8f44f20848828e4aae2167c
git push origin refs/tags/workstation-router-baseline-2026-12-17
```
No force push; if the tag exists, verify its target before proceeding.

User-reported output from scripts/Test-RouterVision.ps1; warm-up excluded.
The UI separately displayed Loaded, 16384 context tokens and Vision support.
No raw HTTP capture or power telemetry was attached to this measurement.
Power limit therefore unconfirmed for this run.

| Metric | Value |
|---|---:|
| Generation t/s | 61.9522 |
| Prompt t/s | 282.1444 |
| Prompt tokens | 1379 |
| Completion tokens | 597 |
| Wall seconds | 14.627 |
| Draft tokens / accepted | 311 / 286 |
| Draft acceptance | 91.96% |
| Correct fields | 17/17 |
| Finish reason | stop |
| Quality | PASS |

Single real multimodal smoke test, not a sustained-load or long-context test.
Generation t/s excludes prompt processing; wall throughput is 40.81 completion t/s.
16K, Draft 1, Q8_0 target K/V, Q4_0 draft K/V, window 2048, chaining off, temperature 0.
No changes to production presets for the coding benchmark.
