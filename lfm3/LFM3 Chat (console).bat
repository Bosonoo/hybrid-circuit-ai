@echo off
rem Same app as the desktop shortcut, but with a console window so any errors stay visible.
cd /d "%~dp0"
".venv\Scripts\python.exe" app.py
pause
