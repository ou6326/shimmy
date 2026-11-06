@echo off
REM Build shimmy (release) with the llama.cpp CUDA backend on Windows.
REM
REM CUDA's MSBuild integration is often missing for the newest Visual Studio, which
REM makes the default "Visual Studio" CMake generator fail with "No CUDA toolset
REM found". This script uses Ninja inside a VS 2022 developer environment instead,
REM so nvcc is invoked directly (CUDA 12/13 support MSVC from VS 2022).
REM
REM Usage:  scripts\build-cuda.bat [extra cargo args]
REM   set CUDAARCHS=89   GPU architecture(s) to compile for (default 89 = RTX 40xx;
REM                      e.g. 86 = RTX 30xx, "86;89" for both). Fewer = faster build.
REM   set SHIMMY_CLEAN_LLAMA=1   force a fresh llama.cpp/CMake build (after toolchain changes)

setlocal

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo [build-cuda] vswhere.exe not found; install Visual Studio 2022 Build Tools.
    exit /b 1
)
set "VSPATH="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -version [17.0^,18.0^) -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -latest -property installationPath`) do set "VSPATH=%%i"
if not defined VSPATH (
    echo [build-cuda] Visual Studio 2022 with C++ tools not found.
    exit /b 1
)

where nvcc >nul 2>&1 || (
    echo [build-cuda] nvcc not found on PATH; install the CUDA Toolkit.
    exit /b 1
)
where ninja >nul 2>&1 || (
    echo [build-cuda] ninja not found on PATH.
    exit /b 1
)

REM vcvars64.bat itself calls vswhere without a path
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set CMAKE_GENERATOR=Ninja
if not defined CUDAARCHS set CUDAARCHS=89
echo [build-cuda] VS: %VSPATH%
echo [build-cuda] CUDAARCHS=%CUDAARCHS%

cd /d "%~dp0.."
if "%SHIMMY_CLEAN_LLAMA%"=="1" cargo clean -p llama-cpp-sys-2 --release
cargo build --release --features llama-cuda %*
