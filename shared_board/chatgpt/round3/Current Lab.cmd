@echo off
setlocal
pushd "%~dp0"
set "ENGINE=python"
if exist "%USERPROFILE%\.venvs\hybrid-circuit-gpu\Scripts\python.exe" set "ENGINE=%USERPROFILE%\.venvs\hybrid-circuit-gpu\Scripts\python.exe"
if defined CIRCUIT_PY set "ENGINE=%CIRCUIT_PY%"
"%ENGINE%" -I -B current_lab.py %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" if "%~1"=="" pause
popd
exit /b %RC%
