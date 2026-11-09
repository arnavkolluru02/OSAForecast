# OSAForecast

A research model testing whether five minutes of past **EEG + ECG** can forecast a new **obstructive sleep apnea onset 30–60 seconds ahead**. The primary model is histogram gradient boosting; ECG-only and feature ablations are comparisons.

**Status (2026-11-09):** A new exploratory run on the first 30 labeled Challenge 2018 nights has completed (18 train, 6 validation, 6 held-out test people). On 5,445 test windows, EEG+ECG average precision was **0.0446** versus **0.0953** for ECG-only; test prevalence was **0.0608**. At the validation-selected example budget of one false alert per hour, both warned about **0 of 338** eligible test onsets. The prior 25-person UCDDB run also remains exploratory. A separate 90-night run using records 31–120 found EEG+ECG AP **0.0981** versus ECG-only **0.0656** on 18 new held-out people; at the validation-selected alert threshold, EEG+ECG warned on **32/532** eligible onsets with **1.89 false alerts/hour** (above the nominal 1/hour budget on test). These different exploratory cohorts disagree about EEG's contribution. **No full-cohort or independent external validation has been completed.** This is research software, not a clinical alert.

Plain-language results: [UCDDB pilot and full cohort](docs/UCDDB_PILOT.md). Datasets and their roles: [SOURCES.md](SOURCES.md). Full timing and evaluation method: [docs/FORECASTING.md](docs/FORECASTING.md).

## The app (for researchers and reviewers)

On Windows, run `RUN_DEMO.bat` to open the portable visual report for **artificial data**. If you have downloaded and processed UCDDB locally, `RUN_REAL_DATA.bat` opens its separate exploratory report. The viewer shows past signal windows, forecast probabilities, labeled onsets, matched warnings, and downloadable predictions. The saved synthetic tab is a software reference, not an accuracy benchmark.

## One command / one object

```powershell
.\RUN_DEMO.bat
.\RUN_REAL_DATA.bat
```

The second command downloads 25 UCDDB records, converts them, extracts past-only features, trains, and evaluates. It can take substantial time and disk space. Existing downloads are reused. Do not interrupt while feature extraction is running; the next stage prints training/evaluation progress and produces `forecast_runs/ucddb_full_exploratory/viewer.html`.

```powershell
.\.venv\Scripts\python.exe -m sleepforecast train --manifest private_data\ucddb\full_converted\manifest.json --out forecast_runs\ucddb_full_exploratory
```

## Pipeline (individual steps)

```powershell
.\.venv\Scripts\python.exe -m pip install -e . pyedflib
.\.venv\Scripts\python.exe scripts\download_ucddb.py private_data\ucddb
.\.venv\Scripts\python.exe scripts\ucddb_full.py private_data\ucddb private_data\ucddb\full_converted
.\.venv\Scripts\python.exe -m sleepforecast train --manifest private_data\ucddb\full_converted\manifest.json --out forecast_runs\ucddb_full_exploratory
```

The model uses only `[t-300,t)` as input and predicts a newly scored obstructive apnea in `[t+30,t+60)`. It does not train on future signals, apnea annotations as features, or the teammate's cardiac outcome labels. Training, calibration/alert selection, and test people are separate. See [the study protocol](docs/STUDY_PROTOCOL.md).

## Datasets

| Dataset | Teammate's use | Appropriate use for this exact forecast |
|---|---|---|
| PhysioNet/CinC Challenge 2018 | Main sleep cohort; apnea/hypopnea forecast and cardiac analyses | **Candidate next training cohort** after independently mapping event types, timestamps, EEG/ECG channels and quality. First 30 training nights imported and evaluated; full 994-night cohort remains untrained. |
| MIT-BIH Polysomnographic Database (SLPDB) | External sleep ECG, QRS/beat tests | 30-second respiratory labels do not establish an exact onset 30–60 seconds ahead; useful for signal checks or a separately defined coarse target. |
| MIT-BIH Arrhythmia; INCART | BeatNet training and external testing | Cardiac beat classification only; no appropriate synchronized EEG and obstructive onset target. |
| MIT-BIH AF | AFNet | Atrial-fibrillation task only. |
| NSR, NSR2, CHF, CHF2, SDDB | Heart-risk signature | Cardiac-risk task only. |
| SHHS | Planned, access request | Potential future external study after authorized access and label audit. |
| UCDDB | Not in teammate's model | Existing **exploratory** OSAForecast dataset; historical result retained for transparency, not pooled into proposed Challenge 2018 training. |

See [SOURCES.md](SOURCES.md) for the direct dataset links. The teammate's `apnea_forecast` predicts apnea **or hypopnea in the next 30 seconds** using a 60-second history. Its published summary is **not** a result for this project's obstructive-only 30–60-second task. Their code uses person-grouped five-fold validation and an external SLPDB check; it does not implement a 75%-from-one-dataset/25%-from-another training blend.

## Safeguards

- Keep participants separate across training, validation and test; never split windows from one person across sets.
- Keep the obstructive-only target and 30–60-second lead time fixed before evaluation. Report null or negative EEG contribution honestly; no positive correlation is imposed.
- Verify Challenge 2018 annotation semantics and timestamps against example recordings before converting; its arousal label is **not** the apnea onset label.
- No zero-phase whole-record preprocessing, centered windows crossing the cutoff, or future-aware normalization.
- Select alert threshold on validation people only; test people remain untouched. Report event recall, false alerts per scored hour, prevalence and uncertainty alongside window metrics.
- Keep raw data and generated model files locally under ignored `private_data/` and `forecast_runs/`; do not commit patient recordings.
- The [30-night CSV](results/challenge2018_30_exploratory.csv), [separate 90-night CSV](results/challenge2018_90_exploratory.csv), and historical [UCDDB CSV](results/ucddb_exploratory_summary.csv) separate the two runs. The first 30 Challenge 2018 records are a convenience subset from one source, not an independent-site test.

To reproduce the 30-night run, install `wfdb`, run `python scripts/challenge2018_subset.py --n 30`, then `python -m sleepforecast train --manifest private_data/challenge2018/converted/manifest.json --out forecast_runs/challenge2018_30_exploratory`. See [DATASET_PLAN.md](docs/DATASET_PLAN.md) for expansion and validation.

For the disjoint 90-night run: `python scripts/challenge2018_subset.py --start 30 --n 90 --out private_data/challenge2018/converted_30_119`, then `python -m sleepforecast train --manifest private_data/challenge2018/converted_30_119/manifest.json --out forecast_runs/challenge2018_90_exploratory`. The published Bahrami/Forouzanfar ECG repository expects a preprocessing pickle not included in its public code and uses sample-stratified folds in the inspected script; its reported accuracy is not replicated here. [Paper](https://pubmed.ncbi.nlm.nih.gov/35301676/) · [Code](https://github.com/mahsaabahrami/Forecasting-Sleep-Apnea)
