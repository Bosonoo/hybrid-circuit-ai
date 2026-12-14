@echo off
setlocal
set "PY=%USERPROFILE%\.venvs\hybrid-circuit-gpu\Scripts\python.exe"
if not exist "%PY%" (
    echo The project's Python environment was not found. See the chat README.
    pause
    exit /b 1
)
set "KMP_BLOCKTIME=0"
set "TORCHINDUCTOR_COMPILE_THREADS=1"
set "OMP_NUM_THREADS=1"
"%PY%" -I -B -u "%~dp0cg_chat.py" %*
if errorlevel 1 (
    echo Chat ended with an error. See the chat README.
    pause
    exit /b 1
)
