# OSA forecasting input contract — schema version 1

This is an adapter contract, not automatic support for arbitrary datasets.
The pipeline accepts NPZ recordings and includes synchronized CSV import.
EDF/WFDB/hospital exports need conversion with the actual channel names, clocks,
units and event taxonomy. EEG/ECG alone do not provide independent apnea labels.

For a single EDF/REC file containing both signals, install the optional EDF
reader with `python -m pip install pyedflib`, then list exact channel names:

```powershell
python -m sleepforecast import-edf --edf private_data/night.rec
python -m sleepforecast import-edf --edf private_data/night.rec --eeg-channel "C3-A2" --ecg-channel "ECG" --out private_data/night.npz
```

This converter accepts V/mV/uV physical units, preserves each channel's native
sample rate, and rejects differing durations. It does not align separate files,
repair gaps, map event annotations, or verify channel time offsets. Review the
EDF header and a small waveform sample before trusting the output. Event onset
labels still need a separate normalized CSV and explicit scoring coverage.

## Signals

One NPZ per recording, written with `numpy.savez_compressed`:

- `eeg`: 1D numeric array, one documented EEG derivation, in volts.
- `ecg`: 1D numeric array, one documented ECG lead, in volts.
- `eeg_fs`, `ecg_fs`: scalar sample rates in Hz, each >=80.

Different native sample rates are supported. Channels must start at the same
physical instant (time zero), use continuous uniform sampling, and have equal
duration within one sample. Align channels before export. Do not concatenate
across gaps; preserve missing samples as NaN so their histories are rejected.
Verify units, channel identity, and clock drift. Save site/device/montage and
preprocessing provenance alongside source data. Do not apply future-aware
full-record filtering or normalization before import. The 80 Hz lower bound is a
software limit, not an endorsement of signal quality for precise beat timing.

A synchronized CSV with one common time column can be imported:

```sh
python -m sleepforecast import-csv --csv private_data/record.csv --time-column seconds --eeg-column C3_A2 --ecg-column ECG --eeg-to-volts 0.000001 --ecg-to-volts 0.001 --out private_data/record.npz
```

These factors assume EEG microvolts and ECG millivolts; use your actual units.
Times must start at zero and be uniformly spaced. Gaps are rejected.

## Events (training/evaluation only)

```csv
start_s,end_s,kind
405.2,429.8,osa
612.0,630.0,central_apnea
```

Use seconds relative to signal time zero. `osa` means an independently scored
obstructive-apnea episode with actual onset/end. Other accepted categories are
`central_apnea`, `hypopnea`, `other`; they do not count as OSA positives. Map source
labels explicitly, including mixed events, and document the decision. Unknown
spellings are rejected to avoid misclassifying labels as negative. A header-only
CSV is valid for genuinely scored event-free recordings.

The manifest's `osa_scored_intervals` identifies where event scoring is complete.
Unscored periods are not negatives. One interval must cover cutoff through the
whole OSA forecast horizon for that row to have a usable target. Merge contiguous
scored intervals if needed. Exact onset timing is required; a positive 30-second
epoch alone is insufficient for a precise pre-onset forecasting claim.

## Manifest

```json
{
  "schema_version": 1,
  "synthetic": false,
  "records": [
    {
      "record_id": "participant01_night01",
      "subject_id": "participant01",
      "split": "train",
      "signals": "participant01_night01.npz",
      "events": "participant01_night01_events.csv",
      "osa_scored_intervals": [[0, 28800]]
    }
  ]
}
```

Paths are relative to this JSON file. Add distinct people for `train`,
`validation`, and `test`. Every night from the same person must have a consistent
subject ID and split, including across hospitals. The software cannot recognize
a person assigned multiple different IDs. Use pseudonymous IDs, not names/MRNs.
Split before inspecting model scores. At least two usable people per split and
both classes in training/validation are required; much larger cohorts are needed
for scientific conclusions. Test needs observed outcomes; one class yields no
AP/AUROC estimate. Default labeled windows need six minutes of recording; inference
needs five minutes of history. No future HRV or reviewed-beat labels are required.

Inference manifests omit split, events and scored intervals; include signals and
record/subject IDs. Use `synthetic: false` for real recordings.

## Ask the provider for

Synchronized continuous EEG and ECG; native sample rates, units and channel
names; precise independently scored OSA onset/end and scoring coverage; stable
deidentified person/night IDs; gaps/artifacts and device/site metadata. Airflow,
respiratory effort and oxygen channels can support independent respiratory
scoring; this model's inputs remain EEG and ECG. Reviewed beats are useful for
checking the lightweight ECG detector but are not required training labels.
