@echo off
setlocal
cd /d "%~dp0.."
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5"
set "PATH=%CUDA_PATH%\bin;%PATH%"
if not defined CRA_ARCH set "CRA_ARCH=61"
if not defined CRA_JOBS set "CRA_JOBS=4"
set VSLANG=1033
if not defined VSCMD_VER (
    for /f "usebackq tokens=*" %%i in (`call "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -version "[17.0,18.0)" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%i\Common7\Tools\VsDevCmd.bat" -arch=x64
)
if not defined VSCMD_VER exit /b 1
cmake %CRA_CONFIG_FLAGS% -S . -B build-cra -G Ninja -DCMAKE_BUILD_TYPE=Release -DCRA_BUILD=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=%CRA_ARCH% -DGGML_NATIVE=ON -DGGML_CCACHE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF || exit /b 1
cmake --build build-cra --target cra-bitnet --parallel %CRA_JOBS%
