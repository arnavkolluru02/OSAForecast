# OSAForecast: forecasting obstructive-apnea onset

## Research question and status

**Can an AI model use subtle changes in EEG and ECG activity to predict an
obstructive sleep apnea event before it begins?**

This runnable implementation makes that question testable on unseen people.
It does not establish that prediction succeeds: no real forecasting model has
been trained in this iteration. The synthetic demo verifies software only.
HRV-like ECG measurements are inputs, not a future prediction target. The only
output task is future OSA onset. 

## Exact timing

At cutoff `t` seconds after recording start:

| Component | Interval | Meaning |
|---|---|---|
| Input | `[t-300, t)` | Previous five minutes of synchronized EEG/ECG |
| Minimum lead | 30 seconds | Inputs stop before the future target interval |
| OSA target | `[t+30, t+60)` | At least one new scored obstructive-apnea onset |
| Prediction stride | 30 seconds | One forecast per usable history |

Intervals are half-open. The model predicts an onset within a range, not the
exact second. An onset in the first 30 seconds after cutoff is not itself a
positive unless another onset occurs in the target range. Existing apnea is not
retrospectively excluded using future knowledge; the main target includes
recurrent onsets and windows with ongoing events. A separate report describes
windows without annotated active OSA at cutoff. That is an evaluation subset,
not a deployed current-event detector.

## Small model, necessary comparisons

The primary combined EEG/ECG classifier uses histogram gradient boosting:
80 iterations, at most seven leaves per tree, fixed regularization, CPU-only.
No TensorFlow, GPU, CNN, RNN, LSTM, or BiLSTM is needed. These are conservative
engineering defaults, not a claim of globally optimal hyperparameters.

Features are relative delta/theta/alpha/beta EEG power, alpha/delta ratio with a small denominator floor, ECG-derived median heart
rate, RR RMSSD and standard deviation, HR range, rejected-RR fraction, and each
feature's change between the first and last 30 seconds of the history. The
lightweight ECG detector provides approximate RR features, not certified
normal-beat HRV. Signal quality and detector agreement need review on each dataset.

Three small comparisons test the hypothesis:

1. **ECG-only:** does EEG add useful predictive information?
2. **Without changes:** do explicit temporal-change features add useful information?
3. **Without alpha/delta ratio:** does the derived ratio add anything beyond its component bands?

There are four boosted classifiers, each with a validation-only sigmoid
calibrator. The combined model is the prespecified primary model regardless of
test scores. No architecture sweep or test-driven winner selection. The ablation
tests these particular measured changes; it does not identify physiological
causation or exhaust every possible form of subtle signal information.

## Run in VS Code on Windows

Open the repository folder, then Terminal -> New Terminal. Use Python 3.11/3.12:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_forecast.py -v
.\.venv\Scripts\python.exe -m sleepforecast demo
```

Open `forecast_runs/demo/models/report.json`. Artificial signals deliberately
contain engineered precursors; high synthetic scores are not scientific evidence.
Repeat with a new output directory: `python -m sleepforecast demo --out forecast_runs/demo2`.

macOS/Linux: `python3 -m venv .venv`, `source .venv/bin/activate`, then use `python`
in place of the Windows executable.

## Train using your later dataset

Prepare files using [FORECAST_DATA.md](FORECAST_DATA.md), then:

```powershell
.\.venv\Scripts\python.exe -m sleepforecast train --manifest private_data/manifest.json --out forecast_runs/study1
```

To change the forecasting horizon explicitly:

```sh
python -m sleepforecast train --manifest private_data/manifest.json --out forecast_runs/study2 --gap 60 --horizon 30 --history 300
```

Keep the question fixed before inspecting test performance. Arbitrary hospital
files need an adapter matching their channels, units, timestamps and event
annotations. CSV and the common NPZ contract are supported; EDF/WFDB exporters
are not yet implemented. Missing precise onset labels cannot be inferred from
coarse positive epochs. Coarse sleep-epoch labels are not silently repurposed.

Outputs include four model bundles, test predictions for each comparison,
`report.json`, and `provenance.json` with input hashes and timing. Data are loaded
one recording at a time and feature rows remain in memory; very large cohorts
may need chunked import/caching. No automatic downloads or private-data uploads.

## Predict from additional unlabeled recordings

```powershell
.\.venv\Scripts\python.exe -m sleepforecast predict --manifest private_data/new_manifest.json --model forecast_runs/study1/combined.joblib --out forecast_runs/new_predictions.csv
```

The inference manifest only needs signal paths and record/participant IDs.
Output rows give cutoff, future interval, probability, and validation-threshold
alert. The `.audit.json` sidecar records skipped signal windows. Invalid histories
are omitted, never converted to negative predictions. Forecasts use only samples
before each cutoff even when the input file contains later samples.

Load only your trusted joblib files (pickle-based), using the same sklearn version
as training. Synthetic demo models are blocked on real-data manifests; train on
real labeled data first.

## Leakage prevention and evaluation

All nights from one person must belong to one explicit train/validation/test
split. Models fit training people. Calibration and the alert threshold use
validation people; the threshold is the largest meeting 80% validation-window
sensitivity. Test people are reserved for evaluation. Calibration and threshold
share validation data, so its sensitivity is not an unbiased performance estimate.
Automatic row-wise early stopping is disabled.

All signal processing uses the available history only. Causal filters reset per
history; spectrum estimates and peak thresholds use completed past data. There is
no full-record normalization, no future signal lookahead, and no sleep-stage or
annotation input. This is batch inference at defined cutoffs, not a benchmarked
real-time monitoring service. Do not apply future-aware preprocessing upstream.

Reports contain window AP, AUROC, Brier score, confusion matrix, precision,
sensitivity, specificity, prevalence baseline, participant bootstrap intervals,
paired AP differences for EEG/change contribution, and event-matched warning
coverage, lead time, and false alerts per scored hour. The combined and ECG-only
models additionally use a shared example validation budget of one false alert
per scored hour; thresholds differ and held-out rates may differ. Four-group
model attribution is displayed relative to training medians; it is not causal.
Missing OSA labels are
masked; records explicitly declare scoring coverage. Duplicate participant splits
and identical signal files across splits are rejected. Two usable people per
split are only a software minimum; credible research needs many more people,
events, nights, and independent-site validation. A one-class test set cannot
establish discrimination. Cluster intervals are exploratory with few people.

These include retrospective event matches, but external validation, device/domain shift
checks, reviewed detector quality, and prospective testing remain before any useful
early-warning claim. The program reports evidence; it does not automatically turn
a good test score into a clinical conclusion. It is not a diagnostic device.

## Method references

- [scikit-learn: data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [Histogram gradient boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html)
- [PhysioNet: RR intervals and HRV](https://archive.physionet.org/tutorials/hrv/)
  distinguishes normal-to-normal HRV from raw RR features.
