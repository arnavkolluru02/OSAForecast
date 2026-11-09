"""Download and convert a fixed, subject-disjoint Challenge 2018 subset.

Exploratory cohort only; this is not the full 994-record study or external validation.
Requires wfdb and curl. Raw files remain local and are never committed.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess

import numpy as np
import wfdb

BASE = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0"
MAP = {"resp_obstructiveapnea": "osa", "resp_centralapnea": "central_apnea",
       "resp_mixedapnea": "other", "resp_hypopnea": "hypopnea"}


def fetch(url, destination):
    if destination.exists() and destination.stat().st_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "300",
                    "-o", str(temporary), url], check=True)
    temporary.replace(destination)


def convert(raw, out, record):
    stem = raw / record / record
    h = wfdb.rdheader(str(stem))
    eeg = next(i for i, name in enumerate(h.sig_name) if name in ("C4-M1", "C3-M2", "F4-M1", "F3-M2"))
    ecg = h.sig_name.index("ECG")
    if h.units[eeg].lower() not in ("uv", "µv") or h.units[ecg].lower() != "mv":
        raise ValueError(f"Unexpected units for {record}: {h.units[eeg]}, {h.units[ecg]}")
    a = wfdb.rdann(str(stem), "arousal")
    opened, events = {}, []
    for sample, note in zip(a.sample, a.aux_note):
        time = float(sample / h.fs)
        if note.startswith("(") and note[1:] in MAP:
            if note[1:] in opened:
                raise ValueError(f"Overlapping event marker: {record} {note}")
            opened[note[1:]] = time
        elif note.endswith(")") and note[:-1] in MAP:
            name = note[:-1]
            if name not in opened:
                raise ValueError(f"Unpaired event marker: {record} {note}")
            start = opened.pop(name)
            if not 0 <= start < time <= h.sig_len / h.fs:
                raise ValueError(f"Invalid event bounds: {record} {name}")
            events.append((start, time, MAP[name]))
    if opened:
        raise ValueError(f"Missing/unpaired respiratory annotations: {record}")
    signals = wfdb.rdrecord(str(stem), channels=[eeg, ecg]).p_signal
    if not np.isfinite(signals).all():
        raise ValueError(f"Nonfinite samples: {record}")
    out.mkdir(parents=True, exist_ok=True)
    # WFDB returns calibrated physical units. Convert microvolts/millivolts to V.
    np.savez(out / f"{record}.npz", eeg=(signals[:, 0] * 1e-6).astype("f4"),
             ecg=(signals[:, 1] * 1e-3).astype("f4"), eeg_fs=h.fs, ecg_fs=h.fs)
    with (out / f"{record}_events.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("start_s", "end_s", "kind"))
        w.writerows(events)
    return {"record_id": record, "subject_id": record, "signals": f"{record}.npz",
            "events": f"{record}_events.csv", "osa_scored_intervals": [[0, h.sig_len / h.fs]],
            "audit": {"events": len(events), "osa": sum(k == "osa" for _, _, k in events),
                      "eeg": h.sig_name[eeg], "ecg": h.sig_name[ecg], "fs": h.fs}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("private_data/challenge2018/raw"))
    ap.add_argument("--out", type=Path, default=Path("private_data/challenge2018/converted"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--start", type=int, default=0,
                    help="Zero-based starting record in the public training RECORDS list")
    a = ap.parse_args()
    if a.n < 6 or a.start < 0:
        ap.error("At least six subjects required")
    fetch(BASE + "/RECORDS", a.raw / "RECORDS")
    ids = [line.split("/")[1] for line in (a.raw / "RECORDS").read_text().splitlines()
           if line.startswith("training/")][a.start:a.start + a.n]
    if len(ids) != a.n or len(set(ids)) != len(ids):
        raise ValueError("Unexpected RECORDS list")

    def download(record):
        for ext in ("hea", "arousal", "mat"):
            fetch(f"{BASE}/training/{record}/{record}.{ext}", a.raw / record / f"{record}.{ext}")
        print("Downloaded", record, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(download, record) for record in ids]):
            future.result()
    records = []
    for i, record in enumerate(ids):
        entry = convert(a.raw, a.out, record)
        entry["split"] = "train" if i < int(.6 * len(ids)) else "validation" if i < int(.8 * len(ids)) else "test"
        records.append(entry)
        print("Converted", record, entry["split"], entry["audit"], flush=True)
    (a.out / "manifest.json").write_text(json.dumps({"schema_version": 1, "synthetic": False,
                                                       "records": records}, indent=2))
    print("Manifest:", a.out / "manifest.json")


if __name__ == "__main__":
    main()
