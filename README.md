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

Open **forecast_runs/demo/models/viewer.html** in your browser to inspect the EEG and ECG traces, candidate features, risk, and later annotated OSA onset for held-out examples. The first demo run creates the viewer; if you already ran an older demo, use a new output folder with `--out forecast_runs/demo2` and open its `models/viewer.html`. **report.json** contains aggregate window results, and **combined_test_predictions.csv** contains all individual test predictions. Demo results concern artificial signals only.

The viewer shows up to 240 test predictions to stay portable. Orange event markers are retrospective labels, never input to the forecast. The feature panel lists measured inputs; it does not yet show SHAP explanations. The model now includes alpha/delta ratio and tests a fourth variant without that ratio to measure whether it adds value beyond alpha and delta separately.

## Your real recordings later

See [Data requirements](docs/FORECAST_DATA.md) for synchronized EEG/ECG and precise apnea-onset labels, and [Training and prediction](docs/FORECASTING.md) for commands. Arbitrary hospital exports need mapping to the documented input format.

- `src/sleepforecast/`: forecasting code
- `tests/`: timing and leakage checks
- `docs/`: method and data requirements
- `private_data/`: your local recordings (excluded from Git)
- `forecast_runs/`: generated results (excluded from Git)

There is one project and one main branch. No old detection models or old results are included.
