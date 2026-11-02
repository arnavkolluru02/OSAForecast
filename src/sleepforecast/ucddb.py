"""Explicit adapter for PhysioNet UCDDB .rec and _respevt.txt files.

The EDF physical unit is frequently recorded as NV with implausible calibration.
Use this adapter for a feasibility pilot only until the waveform scale is checked.
"""
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import os
import zipfile

import numpy as np


EVENT = re.compile(r"^(\d\d:\d\d:\d\d)\s+(APNEA-[OCM]|HYP-[OCM]|POSSIBLE|PB EVENT)\s+(?:PB\s+)?(\d+)\s+")
KINDS = {"APNEA-O": "osa", "APNEA-C": "central_apnea",
         "APNEA-M": "other", "HYP-O": "hypopnea", "HYP-C": "hypopnea",
         "HYP-M": "hypopnea", "PB EVENT": "other", "POSSIBLE": "other"}


def convert_record(rec, annotation, out_dir):
    import pyedflib
    rec, annotation, out_dir = Path(rec), Path(annotation), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with pyedflib.EdfReader(str(rec)) as f:
        names = f.getSignalLabels()
        if names.count("C3A2") != 1 or names.count("ECG") != 1:
            raise ValueError(f"Expected unique C3A2 and ECG in {rec}: {names}")
        eeg_i, ecg_i = names.index("C3A2"), names.index("ECG")
        units = [f.getPhysicalDimension(i) for i in (eeg_i, ecg_i)]
        if [u.upper() for u in units] != ["NV", "NV"]:
            raise ValueError(f"Unexpected physical units in {rec}: {units}")
        fs = [float(f.getSampleFrequency(i)) for i in (eeg_i, ecg_i)]
        if min(fs) < 80:
            raise ValueError("Sampling below the model minimum")
        # EDF's NV dimension is interpreted literally; its calibration needs
        # external verification before physiological amplitude claims.
        eeg, ecg = [f.readSignal(i).astype(np.float32) * 1e-9 for i in (eeg_i, ecg_i)]
        start, duration = f.getStartdatetime(), float(f.getFileDuration())
    if abs(len(eeg)/fs[0]-len(ecg)/fs[1]) > max(1/fs[0], 1/fs[1]):
        raise ValueError("EDF channels differ in duration")
    rows, rejected, ambiguous = [], [], []
    for line in annotation.read_text(errors="replace").splitlines():
        if not re.match(r"^\d\d:\d\d:\d\d\s+", line):
            continue
        m = EVENT.match(line)
        if not m:
            rejected.append(line)
            continue
        clock, label, length = m.groups()
        t = datetime.combine(start.date(), datetime.strptime(clock, "%H:%M:%S").time())
        if t < start:
            t += timedelta(days=1)
        begin = (t-start).total_seconds()
        end = begin + int(length)
        if begin < 0 or end > duration:
            rejected.append(line)
            continue
        rows.append((begin, end, KINDS[label]))
        if label == "POSSIBLE":
            ambiguous.append((begin, end))
    if rejected or not rows:
        raise ValueError(f"Unparsed/out-of-bounds respiratory events in {annotation}: {rejected[:3]}")
    rows.sort()
    target = out_dir / rec.stem
    destination = target.with_suffix(".npz")
    temporary = target.with_name(target.name + ".partial.npz")
    # Validate the archive before publishing it: a truncated conversion must
    # never silently enter a manifest as a complete night.
    for attempt in range(3):
        np.savez_compressed(temporary, eeg=eeg, ecg=ecg,
                            eeg_fs=fs[0], ecg_fs=fs[1])
        try:
            with zipfile.ZipFile(temporary) as archive:
                if archive.testzip() is not None:
                    raise zipfile.BadZipFile("NPZ checksum mismatch")
            break
        except zipfile.BadZipFile:
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise ValueError(f"Could not write a verified NPZ for {rec}")
    os.replace(temporary, destination)
    with target.with_name(target.name + "_events.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("start_s", "end_s", "kind"))
        writer.writerows(rows)
    # A POSSIBLE event is explicitly uncertain. Avoid treating its vicinity
    # as a confirmed non-OSA outcome in any forecast horizon.
    coverage = []
    cursor = 0
    for begin, end in sorted(ambiguous):
        left, right = max(0, begin-60), min(duration, end+60)
        if left > cursor:
            coverage.append([cursor, int(left)])
        cursor = max(cursor, int(right)+1)
    if cursor < duration:
        coverage.append([cursor, int(duration)])
    return {"record_id":rec.stem, "subject_id":rec.stem,
            "signals":target.name + ".npz", "events":target.name + "_events.csv",
            "osa_scored_intervals":coverage,
            "audit":{"events":len(rows), "obstructive_apneas":sum(k=="osa" for _,_,k in rows),
                     "start_clock":start.time().isoformat(), "duration_s":duration,
                     "edf_units":units, "sample_rates":fs}}


def make_manifest(root, out_dir, split):
    root, out_dir = Path(root), Path(out_dir)
    records = []
    for record_id, subset in split.items():
        record = convert_record(root / f"{record_id}.rec",
                                root / f"{record_id}_respevt.txt", out_dir)
        record["split"] = subset
        records.append(record)
    spec = {"schema_version":1, "synthetic":False, "records":records}
    (out_dir/"manifest.json").write_text(json.dumps(spec, indent=2))
    return spec
