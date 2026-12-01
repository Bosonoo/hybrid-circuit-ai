@echo off
rem First bring-up of the board on this PC, in order, stopping at the first problem:
rem   1. Python: if there is none, installs Python 3.12.10 from python.org for
rem      this user (no administrator rights needed) and adds it to PATH
rem   2. the Python packages: numpy, matplotlib, pyserial
rem   3. OSS CAD Suite in C:\oss-cad-suite: if missing, downloads the newest
rem      Windows build from GitHub (about 1 GB) and extracts it there
rem      (tools\get_oss_cad_suite.py; progress in logs\download.txt)
rem   4. run sim, run build, run prog (loads the design), run check
rem Steps already done are skipped, so it is safe to run again.
rem A summary goes to logs\bringup.txt and each step's output to logs\<step>.txt.
setlocal
set "HERE=%~dp0"
cd /d "%HERE%"
if not exist logs mkdir logs
set "LOG=%HERE%logs\bringup.txt"
if not defined OSS_CAD_SUITE set "OSS_CAD_SUITE=C:\oss-cad-suite"
>"%LOG%" echo Bring-up started %DATE% %TIME%
title Board bring-up

call :say "Step 1 of 7: Python"
call :find_python
if defined PYOK goto have_python
call :say "  No Python found. Downloading the Python 3.12.10 installer from python.org, 26 MB..."
set "PYDL=%USERPROFILE%\Downloads\python-3.12.10-amd64.exe"
curl.exe -L --fail --retry 3 -o "%PYDL%" "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
if errorlevel 1 (
    call :fail "the Python download failed"
    goto end
)
call :say "  Installing Python 3.12 for this user and adding it to PATH..."
start "" /wait "%PYDL%" /quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1 InstallLauncherAllUsers=0 Include_test=0
set "PATH=%LOCALAPPDATA%\Programs\Python\Launcher;%LOCALAPPDATA%\Programs\Python\Python312;%LOCALAPPDATA%\Programs\Python\Python312\Scripts;%PATH%"
call :find_python
if defined PYOK goto have_python
call :fail "Python could not be installed. Install it from python.org with Add python.exe to PATH ticked, then run this again."
goto end
:have_python
for /f "delims=" %%v in ('%PY% --version 2^>^&1') do call :say "  %%v"

call :say "Step 2 of 7: Python packages"
call "%HERE%run.bat" setup >nul
if errorlevel 1 (
    call :fail "the packages did not install; see logs\setup.txt"
    goto end
)
call :say "  numpy, matplotlib and pyserial are installed"

call :say "Step 3 of 7: OSS CAD Suite"
if exist "%OSS_CAD_SUITE%\environment.bat" (
    call :say "  already in %OSS_CAD_SUITE%"
    goto have_suite
)
%PY% "%HERE%tools\get_oss_cad_suite.py" C:\
set "RC=%ERRORLEVEL%"
type "%HERE%logs\download.txt" >>"%LOG%"
if not "%RC%"=="0" (
    call :fail "OSS CAD Suite could not be installed; see logs\download.txt"
    goto end
)
:have_suite

call :say "Step 4 of 7: run sim - the FPGA testbench"
call "%HERE%run.bat" sim >nul
findstr /b /c:"PASS" "%HERE%logs\sim.txt" >nul
if errorlevel 1 (
    call :fail "the testbench did not pass; see logs\sim.txt"
    goto end
)
call :say "  PASS"

call :say "Step 5 of 7: run build - takes a minute or two"
call "%HERE%run.bat" build >nul
if errorlevel 1 (
    call :fail "the build stopped; see logs\build.txt"
    goto end
)
if not exist "%HERE%fpga\bridge.bit" (
    call :fail "the build made no bridge.bit; see logs\build.txt"
    goto end
)
call :say "  fpga\bridge.bit is built"

call :say "Step 6 of 7: run prog - loading the design into the board"
call "%HERE%run.bat" prog >nul
if errorlevel 1 (
    call :fail "loading failed; see logs\prog.txt. Is the board on US1?"
    goto end
)
call :say "  loaded: LED D0 should blink and D1 stay lit"

call :say "Step 7 of 7: run check - is the board answering?"
call "%HERE%run.bat" check
if errorlevel 1 (
    call :fail "the board did not answer properly; see logs\check.txt"
    goto end
)
call :say ""
call :say "All done. The board is running the bridge design and answering."
call :say "Next, with LEDs on a jack breakout: run play"

:end
>>"%LOG%" echo Finished %DATE% %TIME%
echo.
echo This summary is saved in logs\bringup.txt. You can close this window.
pause >nul
exit /b

:find_python
set "PYOK="
py -3 --version >nul 2>nul
if not errorlevel 1 (
    set "PY=py -3"
    set "PYOK=1"
    goto :eof
)
python --version >nul 2>nul
if not errorlevel 1 (
    set "PY=python"
    set "PYOK=1"
)
goto :eof

:say
echo(%~1
>>"%LOG%" echo(%~1
goto :eof

:fail
call :say "PROBLEM: %~1"
exit /b 1
