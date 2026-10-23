# OSAForecast

Can an AI model use subtle changes in EEG and ECG activity to predict an obstructive sleep apnea event before it begins?

This project uses five minutes of past EEG/ECG measurements to predict a new apnea onset 30–60 seconds ahead. It includes one small primary classifier and two comparisons that test whether EEG and temporal changes help. It runs on a CPU.

**Status:** Working research software tested on artificial data. Real prediction accuracy has not been established. No real-data trained forecasting model is included.

## Start here (Windows / VS Code)

Open this folder in VS Code, choose Terminal → New Terminal, and run these commands one at a time:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m sleepforecast demo
```

Or double-click **RUN_DEMO.bat**. The launcher sets up the environment and runs the same synthetic demo. Python 3.11 or 3.12 must already be installed.

Open **forecast_runs/demo/models/report.json** for results and **combined_test_predictions.csv** for individual predictions. Demo results concern artificial signals only. To repeat the demo, use a new output folder with `--out forecast_runs/demo2`.

## Your real recordings later

See [Data requirements](docs/FORECAST_DATA.md) for synchronized EEG/ECG and precise apnea-onset labels, and [Training and prediction](docs/FORECASTING.md) for commands. Arbitrary hospital exports need mapping to the documented input format.

- `src/sleepforecast/`: forecasting code
- `tests/`: timing and leakage checks
- `docs/`: method and data requirements
- `private_data/`: your local recordings (excluded from Git)
- `forecast_runs/`: generated results (excluded from Git)

There is one project and one main branch. No old detection models or old results are included.
