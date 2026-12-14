@echo off
setlocal
set "deskpython=%USERPROFILE%\.venvs\hybrid-circuit-gpu\Scripts\python.exe"
if not exist "%deskpython%" set "deskpython=python"
"%deskpython%" -I -B "%~dp0candidate_desktop.py" %*
if errorlevel 1 (
    echo.
    echo Circuit Companion could not open. See README.md beside this launcher.
    pause
    exit /b 1
)
endlocal
