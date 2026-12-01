@echo off
rem Windows helper for the hybrid circuit project. From this folder, in Command Prompt:
rem   run setup                  install the Python packages (numpy, matplotlib, pyserial, sounddevice)
rem   run sim                    FPGA testbench (needs OSS CAD Suite)
rem   run build                  build the FPGA design (fpga\bridge.bit)
rem   run prog                   load it into the board through US1 (until it is unplugged)
rem   run check                  is the board answering?
rem   run play                   the wave circuit on the jack in real time; steer it from the keyboard
rem   run listen                 play it while the PC's blue LINE IN records the lines, and score it
rem   run draw                   drawing test: the real lines (via LINE IN) steer a cursor round a circle and a square
rem   run calibrate open         sweep the lines (labels: open, loaded or firstlight)
rem   run waves                  the wave circuit tied to the real lines (needs the J2 wires)
rem Each run also saves its output in logs\, where Claude can read it.
rem OSS CAD Suite is looked for in C:\oss-cad-suite; set OSS_CAD_SUITE to change that.
setlocal
set "HERE=%~dp0"
cd /d "%HERE%"
if not exist logs mkdir logs
if not defined OSS_CAD_SUITE set "OSS_CAD_SUITE=C:\oss-cad-suite"
set "STEP=%~1"
if "%STEP%"=="" goto usage
set "LOG=%HERE%logs\%STEP%.txt"
if not "%~2"=="" set "LOG=%HERE%logs\%STEP%_%~2.txt"
set "PY=python"
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"

if /i "%STEP%"=="sim" goto fpga
if /i "%STEP%"=="build" goto fpga
if /i "%STEP%"=="prog" goto fpga
if /i "%STEP%"=="setup" goto setup
if /i "%STEP%"=="check" goto check
if /i "%STEP%"=="play" goto play
if /i "%STEP%"=="listen" goto listen
if /i "%STEP%"=="draw" goto draw
if /i "%STEP%"=="calibrate" goto calibrate
if /i "%STEP%"=="waves" goto waves
goto usage

:setup
%PY% -m pip install numpy matplotlib pyserial sounddevice > "%LOG%" 2>&1
goto show

:check
%PY% -m hil.check_board > "%LOG%" 2>&1
goto show

:play
rem Interactive, so its output goes to the screen; it writes its own summary to logs\play.txt.
%PY% -m hil.play %2 %3 %4 %5
exit /b %ERRORLEVEL%

:listen
%PY% -c "import sounddevice" >nul 2>nul || %PY% -m pip install sounddevice > "%HERE%logs\listen_setup.txt" 2>&1
%PY% -m hil.listen %2 %3 %4 %5
exit /b %ERRORLEVEL%

:draw
%PY% -c "import sounddevice" >nul 2>nul || %PY% -m pip install sounddevice > "%HERE%logs\listen_setup.txt" 2>&1
%PY% -m hil.draw %2 %3 %4 %5
exit /b %ERRORLEVEL%

:calibrate
if "%~2"=="" (
    echo Give a label: run calibrate open, run calibrate loaded or run calibrate firstlight
    exit /b 1
)
%PY% -m hil.calibrate --port auto --label %~2 > "%LOG%" 2>&1
goto show

:waves
%PY% -m hil.wave_tie --port auto --run runs\w1_final.npz > "%LOG%" 2>&1
goto show

:fpga
if not exist "%OSS_CAD_SUITE%\environment.bat" (
    echo OSS CAD Suite was not found in %OSS_CAD_SUITE%.
    echo Extract it there, or first type:  set OSS_CAD_SUITE=C:\path\to\oss-cad-suite
    exit /b 1
)
call "%OSS_CAD_SUITE%\environment.bat" >nul 2>nul
cd /d "%HERE%fpga"
if /i "%STEP%"=="sim" goto fpga_sim
if /i "%STEP%"=="build" goto fpga_build
fujprog bridge.bit > "%LOG%" 2>&1
goto fpga_done

:fpga_sim
iverilog -g2012 -o tb.vvp tb_bridge.v bridge_top.v lib.v > "%LOG%" 2>&1 && vvp tb.vvp >> "%LOG%" 2>&1
goto fpga_done

:fpga_build
yosys -q -p "synth_ecp5 -top bridge_top -json bridge.json" bridge_top.v lib.v > "%LOG%" 2>&1 && nextpnr-ecp5 --85k --package CABGA381 --json bridge.json --lpf ulx3s_bridge.lpf --textcfg bridge.config >> "%LOG%" 2>&1 && ecppack bridge.config bridge.bit >> "%LOG%" 2>&1
goto fpga_done

:fpga_done
set "RC=%ERRORLEVEL%"
cd /d "%HERE%"
goto report

:show
set "RC=%ERRORLEVEL%"

:report
type "%LOG%"
echo.
if "%RC%"=="0" (echo Done. Output saved in logs\.) else (echo Stopped with an error ^(code %RC%^). Output saved in logs\.)
exit /b %RC%

:usage
echo Usage: run setup ^| sim ^| build ^| prog ^| check ^| play ^| listen ^| draw ^| calibrate open^|loaded^|firstlight ^| waves
exit /b 1
