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

The first eight-person pilot produced 6,478 feature windows. The two test
participants had five scored obstructive apneas. Under the example validation
budget of at most one false alert per hour, both models selected a threshold
of 1.0 and issued no test warnings. Window average precision was 0.00416 for
EEG+ECG and 0.00324 for ECG alone, with a test positive-window prevalence of
0.00278. These descriptive values are too unstable to rank the models.

For a broader *exploratory* run, obtain all 25 records and use
`scripts/ucddb_full.py` with the same two directory arguments, then train on
its manifest in a new output directory. The full split is fixed in that
script (15 train, five validation, five test). Because the pilot results have
already been inspected, the full-cohort run is not a pristine confirmation.

The 25-person run produced 20,234 usable windows. The raw annotations contained
216 obstructive apneas (82 training, 27 validation, 107 test); 105 test events
were eligible for retrospective warning scoring. At the validation-selected
example budget of at most one false alert per hour, both models selected
threshold 1.0 and warned about **0/105** eligible test events, with zero false
alerts over 33.1 scored test hours. Window average precision was 0.0231 for
EEG+ECG versus 0.0324 for ECG-only (positive-window prevalence 0.0252), and
AUROC was 0.415 versus 0.588. The participant-bootstrap interval for the
average-precision difference includes zero. This exploratory run offers no
evidence of improved forecasting from EEG. A threshold of 1.0 is effectively
a no-warning model, not a desirable clinical result. Revisit calibration,
label timing, signal quality, and alert policy on a *new development cohort*
before evaluating a locked version on an independent dataset; do not tune on
these test participants.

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
