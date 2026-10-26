# Prespecified research protocol for a future real-data study

This document fixes a software evaluation plan. A clinical collaborator must review
event definitions, intended use, and a tolerable false-alert rate before any
patient outcome claims. Synthetic runs validate the code only.

## Question and time axis

At cutoff t, use EEG/ECG samples in [t-300,t) to forecast an independently
scored obstructive-apnea onset in [t+30,t+60), every 30 seconds. Mixed apnea,
central apnea, and hypopnea are not positives without a prespecified mapping.
All signal processing, normalization, stage inputs (if ever added), and any
quality gate must use information available by t. A label-dependent analysis
excluding windows with ongoing OSA is retrospective and not an online gate.

## Cohort and quality

Use deidentified participant and night IDs, source device, montage, sample rates,
clock/offset information, channel units, full scored respiratory-event intervals,
scoring coverage, artifacts and sleep-stage annotations if available. Log rejected
windows, reviewed R peaks or a beat-detection agreement audit, EEG clipping/flat
periods, and missed or unscored intervals. EDF import converts signals only;
never infer apnea labels from EEG/ECG or coarse epoch classifications.

## Splits and model selection

Keep every night of each person in one split. Training fits features and model;
validation fits calibration and selects alert thresholds; a locked test group is
opened once. Prefer an external-site or later cohort for final validation.
Prespecify primary combined vs ECG-only comparison. The 1 false alert/scored
hour budget in this code is a *software example*, not a clinical acceptance
criterion: clinical partners should choose one before seeing held-out results.
On validation recordings, each model chooses its own threshold under that same
budget, maximizing events warned about. Report achieved rates on test recordings.
Tiny validation sets quantize these rates and may select an unhelpfully strict
threshold. Do not tune on the test set to fix this.

## Event evaluation

An alert at t can match one onset in [t+30,t+60). Suppress further alerts within
60 seconds; match each onset once. A warning without a matching onset is false.
Compute monitored hours as the union of scored target intervals for usable
cutoffs, including negatives. Report event recall, false alerts/scored hour,
median lead, window average precision, probability calibration, coverage, and
paired patient-level uncertainty. Stratify descriptively by sleep stage,
recording quality, severity, previous event proximity, and site when available.
Change the matching or eligibility policy only with an explicitly new analysis.

## Explanation and limitations

The viewer's four grouped Shapley contributions sum from the training-median
reference risk to the combined forecast risk. They use synthetic hybrid feature
profiles; correlation between alpha, delta, and their ratio means the displayed
shares can be unstable and do not demonstrate biological mechanisms. Compare
explanation stability across patients and alternative reference profiles before
clinical interpretation. Review false warnings and missed events with experts.

No model architecture or metric can be declared optimal without independent
real-data evaluation. A positive finding requires clinically useful warning
coverage at a tolerable false-alert rate and reliable transfer to new patients.
