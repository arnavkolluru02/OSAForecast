@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
py -3.11 -m venv .venv
if not errorlevel 1 goto install
py -3.12 -m venv .venv
if errorlevel 1 goto failed
:install
.venv\Scripts\python.exe -m pip install -e .
if errorlevel 1 goto failed
if exist "forecast_runs\demo\models\report.json" goto results
.venv\Scripts\python.exe -m sleepforecast demo
if errorlevel 1 goto failed
:results
explorer "forecast_runs\demo\models"
echo Demo finished. These results use artificial data only.
pause
exit /b 0
:failed
echo Setup or demo failed. Read the error above. Python 3.11 or 3.12 is required.
pause
exit /b 1
