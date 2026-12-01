@echo off
rem Double-click: downloads the LiquidAI/LFM3-Omni-2B model from Hugging Face (about 4.5 GB)
rem into Claudes Folder\models\LFM3-Omni-2B. Safe to run again if it stops part way.
setlocal
cd /d "%~dp0"
title Downloading LFM3-Omni-2B
if not exist logs mkdir logs
set "PY=python"
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"
%PY% -c "import huggingface_hub" >nul 2>nul || %PY% -m pip install -U huggingface_hub > logs\model_pip.txt 2>&1
%PY% tools\get_model.py LiquidAI/LFM3-Omni-2B
echo.
echo Log: logs\model_download.txt. You can close this window.
pause >nul
