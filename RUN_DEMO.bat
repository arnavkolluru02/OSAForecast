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
if exist "forecast_runs\demo_explained_v2\models\viewer.html" goto results
if exist "forecast_runs\demo_explained_v2" goto existing
.venv\Scripts\python.exe -m sleepforecast demo --out forecast_runs/demo_explained_v2
if errorlevel 1 goto failed
:results
start "" "%CD%\forecast_runs\demo_explained_v2\models\viewer.html"
echo Visual report opened in your browser. These results use artificial data only.
pause
exit /b 0
:existing
echo forecast_runs\demo_explained_v2 already exists without a complete viewer.
echo Rename that folder and run this launcher again; existing data will not be overwritten.
pause
exit /b 1
:failed
echo Setup or demo failed. Read the error above. Python 3.11 or 3.12 is required.
pause
exit /b 1
