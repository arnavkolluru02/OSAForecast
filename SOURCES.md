# Sources

Dataset roles were checked against the teammate's supplied `SOURCES.md`, `README.md`, and `docs/METHODS.md` on 2026-11-09. Sources listed here are not automatically incorporated into OSAForecast training.

| Dataset | Link | Teammate's role | OSAForecast status |
|---|---|---|---|
| PhysioNet/CinC Challenge 2018 | https://physionet.org/content/challenge-2018/1.0.0/ | Main PSG cohort, apnea/hypopnea and cardiac analyses | First 30 training nights downloaded, converted, trained and evaluated; full cohort pending |
| MIT-BIH Polysomnographic Database | https://physionet.org/content/slpdb/1.0.0/ | Sleep ECG external/QRS test | Coarse 30-second annotations; no precise onset target verified |
| MIT-BIH Arrhythmia | https://physionet.org/content/mitdb/1.0.0/ | BeatNet training/testing | Different target |
| St Petersburg INCART | https://physionet.org/content/incartdb/1.0.0/ | BeatNet external test | Different target |
| MIT-BIH Atrial Fibrillation | https://physionet.org/content/afdb/1.0.0/ | AFNet | Different target |
| Normal Sinus Rhythm | https://physionet.org/content/nsrdb/1.0.0/ | Healthy cardiac controls | Different target |
| Normal Sinus Rhythm RR Interval | https://physionet.org/content/nsr2db/1.0.0/ | Healthy cardiac controls | Different target |
| BIDMC Congestive Heart Failure | https://physionet.org/content/chfdb/1.0.0/ | Heart-failure cohort | Different target |
| CHF RR Interval | https://physionet.org/content/chf2db/1.0.0/ | Heart-failure cohort | Different target |
| Sudden Cardiac Death Holter | https://physionet.org/content/sddb/1.0.0/ | Cardiac-risk cohort | Different target |
| SHHS / NSRR | https://sleepdata.org/datasets/shhs | Planned access request | Not available without authorized access |
| UCDDB | https://physionet.org/content/ucddb/1.0.0/ | Not used by teammate | Historical exploratory training; excluded from proposed new cohort |

PhysioNet platform: Goldberger AL et al., *Circulation* 2000;101:e215–e220, DOI 10.1161/01.CIR.101.23.e215. Cite each dataset's own reference and terms on its landing page when presenting results.
