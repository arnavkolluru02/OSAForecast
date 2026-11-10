# OSAForecast: held-out error audit and next-study protocol

**Date:** November 9, 2026. **Status:** analysis of saved held-out predictions; no model retraining or new test-set optimization. The prior 994-night evaluation is frozen.

## Research question and completed study

Can five minutes of earlier EEG and ECG forecast a newly scored obstructive sleep apnea (OSA) onset 30–60 seconds ahead in unseen people, and does EEG improve warning performance over ECG alone?

The PhysioNet/CinC 2018 labeled training cohort was split by recording/person into 696 train, 100 validation, and 198 held-out test nights. Across all partitions there were 891,933 feature windows. The test predictions contain 177,199 windows, with 4,501 positive target windows (2.54%). Window positives and distinct onset events are different units: the event-matching report evaluated 4,618 eligible onsets. These findings are same-source retrospective validation, not an external hospital or prospective assessment.

| Frozen test measure | EEG + ECG | ECG only |
|---|---:|---:|
| All-window average precision (AP) | 0.04307 | 0.04113 |
| All-window AUROC | 0.63713 | 0.61433 |
| All-window AP difference | +0.00194 (95% participant-bootstrap interval −0.00463 to +0.00487) | Reference |
| Onsets warned at sensitivity-oriented validation threshold | 1,797 / 4,618 (38.9%) | 1,737 / 4,618 (37.6%) |
| False alerts per monitored hour at that threshold | 37.20 | 39.04 |
| Onsets warned at validation-selected target of ≤1 false alert/hour | 0 / 4,618 | 0 / 4,618 |

The strict budget selected threshold 1.0, meaning no test alerts. The sensitivity-oriented threshold is approximately 0.0301 for EEG+ECG; its test window precision is 3.22%, despite 77.3% window sensitivity. These window metrics must not be confused with the event-matching rates above.

## Focused error audit

This audit uses the saved paired test prediction CSV and report; the compressed results package does not contain raw waveforms or per-event annotations. Thus it can quantify window behavior but cannot adjudicate individual annotation times or ECG/EEG artifacts. Such record-level inspection requires reacquiring the source recordings and labels.

1. **An event was already active in some forecast windows.** Of 177,199 test windows, 3,108 (1.75%) had an OSA event active at the input cutoff; 1,152 of 4,501 positive target windows (25.6%) came from that subgroup. This is a materially different situation from warning before an event while the patient is event-free. It is not by itself proof of future-signal leakage, because only past signals were used, but it can make the headline task easier to misinterpret.
2. **Event-free analysis remains modest.** In the 174,091 windows with no OSA active at cutoff, 3,349 (1.92%) had a positive future target. EEG+ECG AP was 0.03129 and AUROC 0.62879; ECG-only AP was 0.02994 and AUROC 0.60906. AP difference was +0.00136 with an exploratory 200-replicate participant bootstrap interval of −0.00316 to +0.00335. There is no conclusive EEG increment in this subgroup.
3. **Risk ranking exists, but probabilities overstate risk.** For EEG+ECG, the highest predicted-risk decile of event-free windows had a 3.83% observed positive rate versus 1.92% overall, while its mean predicted probability was 7.34%. Across all event-free windows, mean predicted probability was about 3.71% versus 1.92% observed. This is a calibration warning, not a new threshold selected for use.
4. **Performance varies between nights.** Thirty-two of 198 test nights had no positive event-free target window, so within-night AP is undefined there. Among the other 166, median within-night EEG+ECG AP was 0.0304 (interquartile range 0.0122–0.0771). The ten nights with the most positives contributed 883 of 3,349 event-free positive windows (26.4%). This distribution means pooled window statistics can be driven by high-event nights.

## Answer supported by this study

Earlier EEG and ECG carry modest information about future onset in this same-source cohort. Neither tested operating point yielded a useful warning system: one generated tens of false alerts per hour, and the stricter one generated no alerts. EEG did not conclusively improve AP over ECG alone. The result is predictive association, not an ECG or EEG causal effect and not a claim of clinically useful detection.

## Next-study protocol (prospective specification before new evaluation)

**Immediate record-level audit.** Reacquire a small, prespecified sample of true-positive, false-positive, and missed-onset nights from the original source. Verify WFDB respiratory annotation pairing and timestamps, signal units and quality, onset proximity to an ongoing event, and how the 60-second alarm cooldown matches recurring events. Log the inclusion rules and any adjudication; do not use these same test cases to tune a new model and then claim an untouched test.

**Target revision.** Make an event-free cutoff the primary eligible state, with an explicit refractory rule after a prior OSA event and a fixed [t+30, t+60) target. State how hypopnea, central/mixed apnea, missing ECG beats, and unscored intervals are handled. Keep the original target/results archived; label this as version 2.

**Development and operating point.** Use only development participants to fit and calibrate a small ECG-only baseline and EEG+ECG model. Predefine a clinically interpretable alert budget, for example ≤1 false alert per monitored hour, and show the entire event sensitivity versus false-alert-rate curve on validation participants. Check calibration by person and event burden. Compare against simple prevalence, recent-event-history and signal-quality baselines. Document a frozen threshold before final evaluation.

**Independent evaluation.** Obtain a separately sourced labeled cohort with synchronized ECG, EEG, and precise obstructive-onset timestamps and access rights. If no compatible cohort is available, report development and internal validation honestly; the 989 public Challenge 2018 test records have hidden labels and cannot provide this exact onset evaluation. Do not repeatedly select a design using the exposed 198-night test result and call those nights independent again. An external test should report event sensitivity, false alerts per scored hour, AP, AUROC, calibration, participant-level intervals, and subgroup results. No clinical deployment claim follows without further validation.

## Reproducibility and limitations

Input artifacts: `OSAForecast-994-night-results.zip` (`paired_test_predictions.csv`, `report.json`, four model bundles). The audit's event-free counts, AP/AUROC, decile summaries and bootstrap difference were computed from the paired CSV; frozen event warning counts and full-cohort intervals came from the report. Bootstrap resamples participants with replacement (200 replicates, seed 31); intervals are exploratory. The analysis is retrospective and same-source. The source was originally an arousal challenge, so respiratory-event timing and scoring should be independently audited before stronger conclusions.
