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
