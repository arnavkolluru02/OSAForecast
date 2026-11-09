# Reproducing the teammate's data approach for OSAForecast

## What was actually supplied

The teammate ZIP contains source code, a README, methods and dataset citations. It does not contain raw PSGs, annotations, model weights or a ready-made training CSV. The linked Drive result was unavailable to this workspace. The ZIP's apnea forecast is a **different outcome**: any apnea/hypopnea in the next 30 seconds, from 60 seconds of history. Its five-fold GroupKFold is grouped by subject. The claimed 75%/25% cross-database training recipe is not present in the supplied code.

## Training decision

Use Challenge 2018 as the prospective development cohort for the existing obstructive-only forecast **only after** auditing its respiratory event annotations, onset precision, subject identity, channel timing, units, missingness and scorer coverage. Create train/validation/test participants before feature extraction; reserve a locked test group and a genuinely independent external cohort. Keep UCDDB's previous results separately; do not reuse its inspected test subjects to tune the new model. SLPDB's 30-second labels are insufficient for an exact 30–60-second onset endpoint unless a separate coarse-label experiment is explicitly defined.

The arrhythmia, AF and cardiac-risk datasets in the teammate repository do not contain the synchronized EEG plus exact obstructive-onset labels for this endpoint. Pooling them as forecast negatives or positives would introduce target errors, not improve sample size. SHHS needs an access request.

## Conversion gate

1. Download Challenge 2018 PSG training records and per-record annotation files under `private_data/challenge2018/`; record source version, checksums, patient IDs and license terms.
2. Manually inspect several EDF/WFDB records and event XML against the original PSG clock. Distinguish obstructive apnea, central/mixed apnea and hypopnea; do not use the arousal vector as an apnea label. Confirm event coverage and clock rollover.
3. Convert synchronized EEG/ECG to the manifest contract in `docs/FORECAST_DATA.md`, with one participant per split. Reject unparseable events, ambiguous labels, missing coverage, invalid channels and timing mismatches; log counts.
4. Run the existing past-only extraction/training with a development cohort; audit event eligibility, prevalence, signal scale and a handful of waveforms against original records. Freeze choices before a new test.
5. Report event detection at the validation-set false-alert budget, window AP/AUROC, prevalence, participant uncertainty and ECG-only comparison. A negative or null EEG effect remains a valid result. Validate on another independently scored cohort before making an early-warning claim.

## Current blockers

The supplied ZIP has no raw recordings. We downloaded the first 30 Challenge 2018 labeled training nights directly from PhysioNet and converted their WFDB respiratory events. The fixed manifest has 18 train, 6 validation and 6 test people. It produced 26,381 usable windows and the metrics in `results/challenge2018_30_exploratory.csv`. This subset is ordered by the public RECORDS file, from one source, and has not been externally validated; the remaining 964 nights and SHHS are not trained. The event mapping and signal scale still need independent manual waveform/annotation review before scientific interpretation. The UCDDB CSV remains a separate historical result. Do not describe the teammate's metrics as ours.
