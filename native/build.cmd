@echo off
setlocal
set "PATH=%PATH:"=%"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
set VSLANG=1033
set "CUDA_PATH=%CUDA_PATH_V13_2%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "INCLUDE=%CUDA_PATH%\extras\CUPTI\include;%INCLUDE%"
set "LIB=%CUDA_PATH%\extras\CUPTI\lib64;%LIB%"
cd /d "%~dp0" || exit /b 1
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="%~dp0build\install" || exit /b 1
cmake --build build --config Release || exit /b 1
cmake --install build --config Release || exit /b 1
python -B -X utf8 package.py
exit /b %ERRORLEVEL%
