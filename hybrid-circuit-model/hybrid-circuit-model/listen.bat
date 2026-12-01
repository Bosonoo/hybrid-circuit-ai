@echo off
rem Double-click: plays the wave circuit on the board's jack for about 45 s while the PC's
rem blue LINE IN records both lines through an aux cable, then scores it.
rem Results: logs\listen.txt, logs\listen.png. If the board has lost its design, it loads it first.
setlocal
cd /d "%~dp0"
title Listening to the board
call "%~dp0run.bat" listen
if "%ERRORLEVEL%"=="2" (
    echo.
    echo Loading the design into the board, then trying again...
    call "%~dp0run.bat" prog >nul
    call "%~dp0run.bat" listen
)
echo.
echo Results are in logs\listen.txt and logs\listen.png. You can close this window.
pause >nul
