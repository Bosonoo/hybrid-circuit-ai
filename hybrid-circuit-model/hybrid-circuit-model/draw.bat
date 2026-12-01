@echo off
rem Double-click: the drawing test. The wave circuit plays on the board's jack, the PC's blue
rem LINE IN measures the real lines through the aux cable, and their pulse width and rate steer
rem a cursor round a circle and then a square in a page that opens in your browser.
rem Results: logs\draw.txt and logs\draw.png. If the board has lost its design, it loads it first.
setlocal
cd /d "%~dp0"
title Drawing test
call "%~dp0run.bat" draw
if "%ERRORLEVEL%"=="2" (
    echo.
    echo Loading the design into the board, then trying again...
    call "%~dp0run.bat" prog >nul
    call "%~dp0run.bat" draw
)
echo.
echo Results are in logs\draw.txt and logs\draw.png. You can close this window.
pause >nul
