@echo off
setlocal
cd /d "%~dp0"
set "RUN_DIR=forecast_runs\ucddb_full_exploratory"
if exist "%RUN_DIR%\viewer.html" goto open
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
.venv\Scripts\python.exe -m pip install -e . pyedflib
if errorlevel 1 goto failed
.venv\Scripts\python.exe scripts\download_ucddb.py private_data\ucddb
if errorlevel 1 goto failed
.venv\Scripts\python.exe scripts\ucddb_full.py private_data\ucddb private_data\ucddb\full_converted
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m sleepforecast train --manifest private_data\ucddb\full_converted\manifest.json --out "%RUN_DIR%"
if errorlevel 1 goto failed
:open
start "" "%CD%\%RUN_DIR%\viewer.html"
echo Opened real-data exploratory viewer. This is separate from RUN_DEMO.bat.
pause
exit /b 0
:failed
echo Real-data setup failed. Copy the error above so we can fix the exact step.
pause
exit /b 1
