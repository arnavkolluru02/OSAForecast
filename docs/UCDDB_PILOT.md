# Real-data feasibility pilot: UCDDB

Source: PhysioNet St. Vincent's University Hospital / University College Dublin
Sleep Apnea Database v1.0.0, DOI 10.13026/C26C7D. Download the `.rec` and
`_respevt.txt` files for the eight record IDs in `scripts/ucddb_pilot.py` into
`private_data/ucddb/`. These are real adult sleep studies, with C3-A2 EEG,
ECG and individually timed respiratory events. The separate Lifecard ECG file
is *not* used because its clock alignment needs independent verification.

Install `pip install -e . pyedflib`, then:

```sh
python scripts/ucddb_pilot.py private_data/ucddb private_data/ucddb/converted
python -m sleepforecast train --manifest private_data/ucddb/converted/manifest.json --out forecast_runs/ucddb_pilot
```

The script subtracts the `.rec` EDF start clock from each event clock, allowing
for midnight rollover. Only `APNEA-O` is the OSA positive; central/mixed apnea,
hypopnea and periodic breathing are distinct non-target events. Windows near
`POSSIBLE` annotations are withheld from scoring. The fixed person splits are
four training, two validation and two test subjects. Keep generated data and
model artifacts in the ignored `private_data/` and `forecast_runs/` directories.

**Limitations:** This eight-person split is a pipeline test, with very few
obstructive events in test. EDF physical dimensions are `NV` with unusual
calibration fields. The adapter interprets this literally, but amplitude and
ECG beat timing must be checked against original acquisition documentation or
expert-reviewed traces. No clinical HRV or model performance claim should use
this run without that check. Event scoring coverage is provisionally the full
recording except uncertain events; confirm with the scoring source. Review
alignment against airflow and respiratory effort traces before interpreting
lead time. The dataset excludes known cardiac disease, so it cannot establish
forecasting of associated arrhythmias. Larger independent cohorts and a locked
test protocol are required for generalization.

For a larger follow-up, the PhysioNet 2018 Challenge has EEG, ECG and timed
obstructive event annotations in its *training* partition, but its target
arousal vector is not the OSA onset label. The public test labels are withheld.
NSRR SHHS is another prospect subject to its data-access agreement. Do not mix
datasets without harmonizing labels, sampling and patient splits.
