# Verify and replay the Windows benchmarks

## Verify without a GPU

From a checkout of this repository use Python 3.10+ with the standard library.

```powershell
python scripts/Verify-Gate34.py
python scripts/Replay-Gate34.py 42 --plan
python scripts/Replay-Gate34.py 43 --plan
```

The verifier checks the schedules, paired hashes, power caps, GPU sample counts, energy integrals, throughput and shared build identity. It uses the observed server timing convention of (generated tokens minus one) divided by decode seconds. The energy check tolerates rounding of public request times. Hash comparisons check equality only. The raw answers are private, so this data cannot establish equal quality.

## Replay measured requests

The standalone script replays the timed workload and writes local CSVs and server logs under Gate34-Replays in your home folder. It does not install software, upload results, change power settings, or replace a production runtime. It checks the original binary fingerprints and model before execution. This is a separate replay tool, not a rerun of the original build, module audit or backend tests.

Use Windows x64 with an RTX 3060 Ti, nvidia-smi on PATH, CUDA 13.5 with CUDA_PATH set, the x64 VC++ runtime and the MTP GGUF linked in the [project README](../README.md). Close other inference processes. Set the desired cap manually. Use a trusted model and clean, separate runtime folders. Replace the example paths below.

For V43, download both untouched Windows ZIPs specified in [configuration.json](V43/configuration.json) into the same folder. The script verifies the archives before extracting the server and DLLs temporarily. Extract the [measured Gate34 v0.2.0 package](https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public/releases/download/v0.2.0-gate34-win-sm86/Gate34-Windows-x64-SM86-v0.2.0.zip) separately.

```powershell
$model = 'D:\Models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf'
$gate = 'D:\Bench\gate34'
python scripts/Replay-Gate34.py 43 --watts 100 --gate34 $gate --model $model --official D:\Bench\official
```

For V42 the reference folder must contain the matching parent build recorded in [V42 configuration](V42/configuration.json). The official V43 release cannot substitute for it. A means reference and B means Gate34 in this two-way replay.

```powershell
python scripts/Replay-Gate34.py 42 --watts 100 --gate34 $gate --model $model --reference D:\Bench\reference
```

Repeat at 150 and 200 W if supported. Let the card cool between caps. The replay stops if the configured limit differs or sampled temperature reaches 80 °C. It has been checked offline. Full Windows replay on a clean machine is pending.

## Original build method

Use the parent and candidate commits linked in [V42](V42/). In an x64 Visual Studio developer shell, configure the parent with Ninja and the recorded CMake options using CUDA 13.5.37. Build ggml-cuda, ggml-cpu, llama-server and test-backend-ops. Save the reference inventory, switch the same source tree to the candidate, then rebuild ggml-cuda in the same build directory. Copy the reference runtime and replace only ggml-cuda.dll. The backend_args array in V42 configuration contains the arguments for test-backend-ops.exe. Run them for each build. Local rebuilds can produce different hashes, including from embedded paths. The exact-build replay intentionally rejects such mismatches.
