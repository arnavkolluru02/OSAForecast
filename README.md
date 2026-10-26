# OSAForecast

Can an AI model use subtle changes in EEG and ECG activity to predict an obstructive sleep apnea event before it begins?

This project uses five minutes of past EEG/ECG measurements to predict a new apnea onset 30–60 seconds ahead. It includes one small primary classifier and two comparisons that test whether EEG and temporal changes help. It runs on a CPU.

**Status:** Working research software tested on artificial data. Real prediction accuracy has not been established. No real-data trained forecasting model is included.

## Start here (Windows / VS Code)

If you cloned the repository, open it in VS Code and run `git pull` in its terminal to get updates. Double-click **RUN_DEMO.bat** or run `.\RUN_DEMO.bat` in that terminal. It creates `forecast_runs/demo_explained_v2/models/viewer.html` and opens the visual report in your browser. Later runs reopen this report. Older generated `viewer.html` files are not refreshed by `git pull`.

Alternatively, open the new folder in VS Code, choose Terminal → New Terminal, and run these PowerShell commands one at a time:

```powershell
.\RUN_DEMO.bat
```

Python 3.11 or 3.12 must already be installed. The launcher refreshes the installed project code if `.venv` already exists.

Open **forecast_runs/demo_explained_v2/models/viewer.html** in your browser to move through the EEG and ECG recording, zoom from 15 seconds to 15 minutes, click model warnings or labeled onsets, inspect candidate feature trends, and add/download your own review markers. The page links to event results, rejected window audit, grouped risk explanations, and a real-data guide. **report.json** contains aggregate window results, **provenance.json** contains rejected window counts and reasons, and **combined_test_predictions.csv** contains individual test predictions. Older demo results do not change automatically. Demo results concern artificial signals only.

The viewer embeds up to three test recordings to stay portable; the CSV and report still cover all test recordings. It displays combined EEG+ECG risk and ECG-only risk together. Orange event markers are retrospective labels, never input to the forecast. Pink markers are notes you add and can download as CSV. The report counts matched event warnings, lead times, and false alerts per scored hour. Alert thresholds are selected on validation people under the same example false-alert budget; actual test rates can differ. The viewer shows grouped model attribution relative to a training reference profile. These shares are model accounting, not proof of cause, and correlated EEG features may make them unstable. The model includes alpha/delta ratio and tests a fourth variant without that ratio.

Read [the study protocol](docs/STUDY_PROTOCOL.md) before interpreting or changing the outcome, warning rule, or participant split. Real-data EDF conversion is available as `import-edf` when the optional `pyedflib` package is installed; respiratory-event annotations still need independent mapping and validation.

## Your real recordings later

See [Data requirements](docs/FORECAST_DATA.md) for synchronized EEG/ECG and precise apnea-onset labels, and [Training and prediction](docs/FORECASTING.md) for commands. Arbitrary hospital exports need mapping to the documented input format.

- `src/sleepforecast/`: forecasting code
- `tests/`: timing and leakage checks
- `docs/`: method and data requirements
- `private_data/`: your local recordings (excluded from Git)
- `forecast_runs/`: generated results (excluded from Git)

There is one project and one main branch. No old detection models or old results are included.
