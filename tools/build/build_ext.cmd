@echo off
rem Compile native\exllamav3_ext.pyd for gfx1201. Run tools\build\setup_env.cmd once first.
rem Arguments go to build_ext.py: --clean (full rebuild), --no-install (build only, leave native\ alone).
rem The runtime folder path must not contain spaces (torch's ROCm include flags break on them); a junction
rem or subst drive without spaces works.
setlocal
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
if not "%ROOT%"=="%ROOT: =%" (echo [ERROR] path has spaces: %ROOT%. Use a junction or subst drive without spaces. & exit /b 1)
set "PY=%ROOT%\build\.venv\Scripts\python.exe"
if not exist "%PY%" (echo [ERROR] build\.venv missing. Run tools\build\setup_env.cmd first. & exit /b 1)

set "VSDIR="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" for /f "usebackq delims=" %%V in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%V"
if not defined VSDIR for %%E in (Community Professional Enterprise BuildTools) do if exist "%ProgramFiles%\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" set "VSDIR=%ProgramFiles%\Microsoft Visual Studio\2022\%%E"
if not defined VSDIR (echo [ERROR] Visual Studio 2022 with "Desktop development with C++" not found. & exit /b 1)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

rem The SDK tree inside the venv, by this path (rocm_sdk resolves links to the real path)
set "ROCM_HOME=%ROOT%\build\.venv\Lib\site-packages\_rocm_sdk_devel"
if not exist "%ROCM_HOME%\lib\llvm\bin\clang-cl.exe" (echo [ERROR] ROCm development tree incomplete: %ROCM_HOME%. Run tools\build\setup_env.cmd. & exit /b 1)
set "CXX=%ROCM_HOME%\lib\llvm\bin\clang-cl.exe"
set "PYTORCH_ROCM_ARCH=gfx1201"
set "DISTUTILS_USE_SDK=1"
if not defined MAX_JOBS set "MAX_JOBS=%NUMBER_OF_PROCESSORS%"
set "PATH=%ROOT%\build\.venv\Scripts;%PATH%"

"%PY%" "%~dp0build_ext.py" %*
exit /b %ERRORLEVEL%
