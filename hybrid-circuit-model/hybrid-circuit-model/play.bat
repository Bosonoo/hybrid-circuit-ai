@echo off
rem Double-click to play the wave circuit on the jack in real time (needs LEDs on a jack breakout).
rem Type 00, 01, 10 or 11 (or q/a for line 1, w/s for line 2) in this window; x stops.
call "%~dp0run.bat" play %*
echo.
echo A summary is in logs\play.txt. You can close this window.
pause >nul
