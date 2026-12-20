# RiT-MTP on Windows

## RiT-MTP 1.0

For an existing C++ host, extract the [Windows x64 SM86 SDK](https://github.com/yunjingyu/RiT-MTP/releases/tag/v1.0.0) to a new directory. Use the directory containing `lib` and `include` as the CMake prefix. The SDK includes the static library, headers, CMake target, index builder, both logo variants and notices.

To build from source, use Visual Studio 2022 Build Tools with x64 C++, CUDA Toolkit 13.2, CMake 3.24 or newer, Ninja and Python 3. The helper uses the default Build Tools location and `CUDA_PATH_V13_2`.

```powershell
git clone --branch v1.0.0 https://github.com/yunjingyu/RiT-MTP.git
Set-Location RiT-MTP
.\native\build.cmd
$env:CMAKE_PREFIX_PATH = (Resolve-Path .\native\build\install).Path
```

The helper creates the SDK and its SHA-256 file in `native\build`. In a CMake host with C++20 and the CUDA toolkit available, link the target as follows. Replace `my_engine` with the name of the host target.

```cmake
find_package(RiTMTP 1.0 CONFIG REQUIRED)
target_link_libraries(my_engine PRIVATE RiTMTP::rit_mtp)
```

Basalt Ogre accepts `RIT_MTP_PREFIX` pointing at this prefix, or `RIT_MTP_ROOT` pointing at the source checkout. Other engines need their own adapter. See the [integration guide](native/README.md) and [public API](native/include/rit_mtp/).

### Prepare a model

Use a compatible Basalt v2 Qwen4-35B-A3B pack. The index builder needs Python, NumPy and PyTorch. From the checkout or SDK root, pass a model and a new, empty profile directory.

```powershell
python tools/index_pack.py MODEL.basalt PROFILE_DIR
```

Run the host with that profile directory as its working directory. `full.idx` must match the output head. Use a separate directory per model and one writer per directory. Keep indexes, learning files and weights private.

### Integrate a request

1. Check the output head type, allocate scratch space and pack the draft head using [head.hpp](native/include/rit_mtp/head.hpp). Select the slot before invoking its draft path.
2. Provide the host's verification costs to the [length policy](native/include/rit_mtp/policy.hpp). The host verifies the proposed tokens and commits the accepted prefix.
3. Report verified neural proposals, including the first rejected token. Exclude search extensions and unverified suffixes. Publish [updated tables](native/include/rit_mtp/answer.hpp) at answer boundaries, save the model's state and release the slot.

Keep the [logo and repository address](native/README.md) visible together and include [the license](LICENSE), [MIT notice](LICENSES/Basalt-MIT.txt), [distribution notice](native/NOTICE) and [third-party notices](THIRD_PARTY_LICENSES) when redistributing. Commercial use requires prior written permission.
