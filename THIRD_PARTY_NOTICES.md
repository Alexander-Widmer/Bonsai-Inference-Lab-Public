# Third-Party Notices

The MIT license in the repository root applies to original Bonsai Inference Lab contributions. Third-party material remains subject to its respective licenses and copyright notices.

## llama.cpp / ggml

The research uses llama.cpp and ggml, including the PrismML fork.

- Upstream: https://github.com/ggml-org/llama.cpp
- PrismML fork: https://github.com/PrismML-Eng/llama.cpp
- Reference license: https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/LICENSE
- Copyright (c) 2023-2026 The ggml authors
- License: MIT

CUDA experiment scripts and tests use source anchors, excerpts and local
transformations of `ggml/src/ggml-cuda/mmvq.cu` and `mmvq-ptq1_0.cuh`.
The following notice covers those upstream portions, including historical
experiment variants. Keep it with copies or substantial portions of the code.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Prism ML models

The model repositories identify these GGUF releases as Apache-2.0.

- [Ternary Bonsai 2 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) · [License](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/blob/main/LICENSE)
- [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) · [Notice and MTP attribution](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/main/NOTICE.txt)

The installation manifest records filenames and hashes. Model weights,
MTP variants and vision projectors are external downloads. For redistribution
check the exact revision and file, retain applicable notices, include the
[Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0) and mark
modified files. The lab's MIT license does not relicense these artifacts.

## Toolchains and diagnostics

NVIDIA CUDA, cuBLAS and Nsight are external tools. Version strings, compiler
diagnostics and benchmark data describe the environment. No permission to
redistribute NVIDIA binaries is implied. Obtain runtime components from
their providers under the applicable terms.

## Review scope

The 2026-12-21 review covered the five branch histories available at the
time, including experimental source edits, tests and diagnostics. Recheck
new dependencies and any binary distribution separately before shipping.
