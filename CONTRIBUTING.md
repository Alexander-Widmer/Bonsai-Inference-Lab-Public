# Contributing to Bonsai Inference Lab

Contributions to reproducible, energy-efficient local LLM inference research are welcome.

## Getting started

- Read the [README](README.md), [roadmap](ROADMAP.md) and relevant experiment documentation.
- Open an issue to discuss substantial changes before implementing them.
- Fork the repository and create a focused branch from main.
- Keep unrelated changes in separate pull requests.

## Engineering and research standards

- Use descriptive English identifiers, documentation and commit messages.
- Keep experiments isolated from production runtimes and hardware settings.
- Pin upstream revisions, model checksums, toolchain versions and relevant runtime parameters.
- Change one experimental variable at a time where practical.
- Report hardware, power limits, context size, sampling settings, workload, repetitions and measurement methodology.
- Distinguish prompt processing from generation throughput. Report regressions, failed experiments and limitations as well as improvements.
- Validate numerical correctness and output equivalence before interpreting performance gains. Equivalence checks are not comprehensive model-quality tests.
- Preserve reference builds and use controlled paired comparisons where applicable.
- Include relevant automated tests and document any hardware-dependent checks that could not be run.
- Do not automatically deploy experimental binaries or modify firmware, clocks or power settings.

## Data and security

- Never commit credentials, private keys, model weights, proprietary binaries, personal data or unsanitized diagnostic logs.
- Keep private build and runtime artifacts under ignored local directories.
- Publish only reviewed, sanitized research evidence.
- Report suspected security vulnerabilities privately rather than in public issues.

## Pull requests

Describe the motivation, implementation, test results, benchmark methodology, correctness checks, limitations and any regressions. Link related issues and experiment reports. Changes require maintainer review; passing automated checks alone does not establish release readiness.

## Licensing and upstream contributions

Contributions to original project code are expected to be compatible with the [MIT License](LICENSE). Preserve applicable third-party copyright and license notices. Do not submit material you lack permission to redistribute.

Bonsai Inference Lab is an independent research project. Contributions intended for PrismML or llama.cpp upstream should be prepared as focused changes against the appropriate upstream revision and follow that project's contribution requirements.
