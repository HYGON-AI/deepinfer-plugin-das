# Third-party source notices

This repository is licensed under the [Apache License 2.0](LICENSE) and includes or adapts source from the following projects.
Existing source notices and SPDX identifiers are retained. This document does
not replace the license terms that apply to the corresponding source.

| Project | Revision | Files or adaptations | License copy |
|---|---|---|---|
| HYGON-AI/sglang-das / SGLang contributors | bdb08e8 | `hcu_quant_plugin/kernels/sglang_native_src/`, Indexer quantization and SGLang-derived numerical paths | [Apache-2.0](licenses/SGLang-Apache-2.0.txt) |
| FlashInfer team (inherited via `HYGON-AI/sglang-das`) | bdb08e8 | `hcu_quant_plugin/kernels/sglang_native_src/include/sgl_kernel/speculative/sampling.cuh` (unmodified) | [Apache-2.0](licenses/SGLang-Apache-2.0.txt) |
| DeepSeek-AI/deepinfer / DeepSeek contributors | 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01 | `channel_config.py` configuration mapping and DeepInfer-derived integration contracts | [Apache-2.0](licenses/DeepInfer-Apache-2.0.txt) |

The native source manifest identifies inherited file bytes and the FP4 RoPE
host-wrapper adaptation. `hcu_quant_plugin/kernels/sglang_native_src/include/sgl_kernel/speculative/eagle.cuh`,
`ngram.cuh`, and `sampling.cuh` are unmodified third-party sources inherited
from `HYGON-AI/sglang-das` (`bdb08e8`) and retain their original SGLang team and
FlashInfer team Apache-2.0 copyright notices without adding a HYGON header. The
plugin supplies HCU integration, format validation, layout handling and
execution policy around those sources. The original projects do not endorse this
deployment or its compatibility claims.

Documentation was newly written for DeepInfer with reference to the organization
and governance of Sherlolo/hcu-sglang-plugin at revision
7b1a7f5da393befe2d98718f4f57539a63e1a08f. See [source records](docs/sources.md).
Vendor binaries, model weights and external adapter source are not distributed
in this repository.
