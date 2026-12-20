<p align="center">
  <a href="https://github.com/yunjingyu/RiT-MTP"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rit-dark.svg">
    <img src="assets/rit-light.svg" width="360" alt="RiT-MTP">
  </picture></a><br>
  <a href="https://github.com/yunjingyu/RiT-MTP">https://github.com/yunjingyu/RiT-MTP</a>
</p>
<p align="center">
  <strong>Adaptive multi-token prediction for Qwen4-35B-A3B</strong><br>
  <sub>RiT-MTP 1.0 · C++20 / CUDA · Windows x64 · SM86 · <a href="https://github.com/yunjingyu">BaireDon</a></sub>
</p>
<p align="center">
  <a href="README.ko.md">한국어</a> &nbsp;·&nbsp;
  <a href="https://github.com/yunjingyu/RiT-MTP/releases/tag/v1.0.0"><strong>Download SDK</strong></a> &nbsp;·&nbsp;
  <a href="BUILD.md">Build &amp; integrate</a> &nbsp;·&nbsp;
  <a href="native/include/rit_mtp/">API</a> &nbsp;·&nbsp;
  <a href="LICENSE">License</a>
</p>

RiT-MTP is a standalone CUDA library that proposes several tokens for a host model to verify in one pass. Feedback from the host lets RiT-MTP adapt to each model over time.

## From a draft to a verified answer

| Stage | What the SDK provides |
|:--|:--|
| [Search](native/cuda/vocab.cuh) | A model-specific vocabulary index for finding candidate tokens. |
| [Score](native/cuda/mtp_head2.cu) | Token proposals and confidence scores for the host. |
| [Choose a prefix](native/include/rit_mtp/policy.hpp) | A proposed verification length based on the host’s cost estimates. |
| [Learn](native/include/rit_mtp/answer.hpp) | Per-model feedback from verified proposals, saved between sessions. |

**Basalt Ogre** integrates the library. The host owns model execution, verification, scheduling and the cost table. **RiT-KV** handles context compression independently.

## Use the SDK

Download the [Windows x64 SM86 release](https://github.com/yunjingyu/RiT-MTP/releases/tag/v1.0.0) or build from a checkout with `.\native\build.cmd`. Set `CMAKE_PREFIX_PATH` to the extracted SDK or `native/build/install`.

```cmake
find_package(RiTMTP 1.0 CONFIG REQUIRED)
target_link_libraries(my_engine PRIVATE RiTMTP::rit_mtp)
```

Supply a compatible model, a per-model index and a host adapter. The SDK targets 2,048 hidden dimensions. [Build and index instructions](BUILD.md) · [Integration guide in Korean](native/README.md)

## K4 replay on RTX 3090

The extraction check replayed **5,415 hidden states** from QB2 R8 with the same read-only learning profile. Against the integrated Ogre24 K4 implementation there were **zero differences** in draft IDs, confidence bits or decisions to continue, submit and select a prefix. This checks draft equivalence. End-to-end throughput depends on the host and workload.

## License and credits

[RiT-MTP Noncommercial Attribution License 1.0](LICENSE) covers the original standalone work. Display the supplied unaltered logo and the repository address together. Commercial use requires separate prior written permission. Retain the license, logo and notices with redistributed copies and identify changes.

[Inherited MIT notices](LICENSES/Basalt-MIT.txt) · [Distribution notice](native/NOTICE) · [Third-party licenses](THIRD_PARTY_LICENSES)

By [BaireDon](https://github.com/yunjingyu). Thanks to the Basalt, Basalt-Ampere, Strata and PolyStrata contributors. Development and documentation used AI assistance.
