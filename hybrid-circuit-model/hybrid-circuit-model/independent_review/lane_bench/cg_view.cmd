@echo off
setlocal
set "PYW=%USERPROFILE%\.venvs\hybrid-circuit-gpu\Scripts\pythonw.exe"
if not exist "%PYW%" (
    echo The project environment is missing. See the chat README.
    pause
    exit /b 1
)
set "KMP_BLOCKTIME=0"
set "TORCHINDUCTOR_COMPILE_THREADS=1"
set "OMP_NUM_THREADS=1"
start "" "%PYW%" -I -B "%~dp0cg_view.py" %*
