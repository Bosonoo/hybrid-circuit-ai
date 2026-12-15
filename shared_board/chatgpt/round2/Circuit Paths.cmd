@echo off
setlocal
set "deskpython=%USERPROFILE%\.venvs\hybrid-circuit-gpu\Scripts\python.exe"
if not exist "%deskpython%" set "deskpython=python"
"%deskpython%" -I -B "%~dp0path_desk.py" %*
if errorlevel 1 (
    echo.
    echo Circuit Paths could not open. See CASCADE.md.
    pause
    exit /b 1
)
endlocal
