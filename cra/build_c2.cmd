@echo off
setlocal
cd /d "%~dp0.."
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5"
if not defined VSCMD_VER (
    for /f "usebackq tokens=*" %%i in (`call "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -version "[17.0,18.0)" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%i\Common7\Tools\VsDevCmd.bat" -arch=x64
)
if not defined VSCMD_VER exit /b 1
pushd build-cra
"%CUDA_PATH%\bin\nvcc.exe" -std=c++17 -arch=sm_61 -O3 ..\cra\lookup_c2.cu -o lookup_c2.exe
exit /b %ERRORLEVEL%
