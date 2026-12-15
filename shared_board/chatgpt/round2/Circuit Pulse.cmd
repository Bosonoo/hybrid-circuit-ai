@echo off
setlocal
set "deskpython=%USERPROFILE%\.venvs\hybrid-circuit-gpu\Scripts\python.exe"
if not exist "%deskpython%" set "deskpython=python"
"%deskpython%" -I -B "%~dp0pulse_desk.py" %*
if errorlevel 1 (
    echo.
    echo Circuit Pulse could not open. See PULSE_WORLD.md.
    pause
    exit /b 1
)
endlocal
