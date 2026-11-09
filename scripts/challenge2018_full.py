"""Resumable, storage-bounded import of all labeled Challenge 2018 training nights.

The public 989-record test partition has no event labels. The 994 training
records are assigned to new fixed person-level splits, with the last 198
held out. All previously inspected first 120 records stay in development.
"""
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import wfdb

BASE = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0"
KINDS = {"resp_obstructiveapnea": "osa", "resp_centralapnea": "central_apnea",
         "resp_mixedapnea": "other", "resp_hypopnea": "hypopnea",
         "resp_partialobstructive": "other", "resp_cheynestokesbreath": "other",
         "resp_hypoventilation": "other"}
ROOT = Path("private_data/challenge2018_full")
RAW = ROOT / "raw"
OUT = ROOT / "converted"


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size:
        return
    temp = dest.with_name(dest.name + ".partial")
    for attempt in range(8):
        result = subprocess.run(["curl", "-fsSL", "--retry", "3", "--retry-all-errors",
                                 "--retry-delay", "3", "--max-time", "600", "-o", str(temp), url],
                                stdout=subprocess.DEVNULL)
        if result.returncode == 0:
            break
        time.sleep(min(60, 5 * (attempt + 1)))
    else:
        raise RuntimeError(f"Download repeatedly failed: {url}")
    if not temp.stat().st_size:
        raise ValueError(f"Empty download {url}")
    temp.replace(dest)


def convert(record):
    stem = RAW / record / record
    header = wfdb.rdheader(str(stem))
    eeg = next(i for i, n in enumerate(header.sig_name)
               if n in ("F3-M2", "F4-M1", "C3-M2", "C4-M1"))
    ecg = header.sig_name.index("ECG")
    if header.units[eeg].lower() not in ("uv", "µv") or header.units[ecg].lower() != "mv":
        raise ValueError(f"Unexpected units in {record}: {header.units[eeg]}, {header.units[ecg]}")
    ann = wfdb.rdann(str(stem), "arousal")
    opened, events = {}, []
    for sample, note in zip(ann.sample, ann.aux_note):
        time = float(sample / header.fs)
        if "resp_" in note and note.strip("()") not in KINDS:
            raise ValueError(f"Unrecognized respiratory annotation {note} in {record}")
        if note.startswith("(") and note[1:] in KINDS:
            if note[1:] in opened:
                raise ValueError(f"Nested {note} in {record}")
            opened[note[1:]] = time
        elif note.endswith(")") and note[:-1] in KINDS:
            kind = note[:-1]
            if kind not in opened:
                raise ValueError(f"Unpaired {note} in {record}")
            start = opened.pop(kind)
            if not 0 <= start < time <= header.sig_len / header.fs:
                raise ValueError(f"Out-of-bounds event in {record}")
            events.append((start, time, KINDS[kind]))
    if opened:
        raise ValueError(f"Unclosed respiratory annotations in {record}")
    signals = wfdb.rdrecord(str(stem), channels=[eeg, ecg]).p_signal
    if signals.shape != (header.sig_len, 2) or not np.isfinite(signals).all():
        raise ValueError(f"Invalid signal array in {record}")
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / (record + ".npz")
    temp_archive = OUT / (record + ".partial.npz")
    np.savez_compressed(temp_archive, eeg=(signals[:, 0] * 1e-6).astype("f4"),
                        ecg=(signals[:, 1] * 1e-3).astype("f4"),
                        eeg_fs=header.fs, ecg_fs=header.fs)
    with np.load(temp_archive, allow_pickle=False) as check:
        if len(check["eeg"]) != header.sig_len or len(check["ecg"]) != header.sig_len:
            raise ValueError(f"Failed archive verification for {record}")
    temp_archive.replace(archive)
    events_path = OUT / (record + "_events.csv")
    with events_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("start_s", "end_s", "kind"))
        writer.writerows(events)
    return {"record_id": record, "subject_id": record,
            "signals": archive.name, "events": events_path.name,
            "osa_scored_intervals": [[0, header.sig_len / header.fs]],
            "audit": {"events": len(events), "osa": sum(k == "osa" for _, _, k in events),
                      "eeg": header.sig_name[eeg], "ecg": header.sig_name[ecg],
                      "fs": header.fs, "duration_s": header.sig_len / header.fs}}


def main():
    fetch(BASE + "/RECORDS", RAW / "RECORDS")
    lines = (RAW / "RECORDS").read_text().splitlines()
    records = [s.split("/")[1] for s in lines if s.startswith("training/")]
    if len(records) != 994 or len(set(records)) != 994:
        raise ValueError("Expected 994 distinct labeled training records")
    # This split is locked before inspecting any of records 120..993. The
    # first 120 subjects have already been examined in exploratory runs.
    split = {rid: "train" if i < 696 else "validation" if i < 796 else "test"
             for i, rid in enumerate(records)}
    def process(rid):
        meta = OUT / (rid + ".json")
        if meta.exists():
            entry = json.loads(meta.read_text())
            if not (OUT / entry["signals"]).exists() or not (OUT / entry["events"]).exists():
                raise ValueError(f"Incomplete cached record {rid}")
        else:
            for ext in ("hea", "arousal", "mat"):
                fetch(f"{BASE}/training/{rid}/{rid}.{ext}", RAW / rid / f"{rid}.{ext}")
            entry = convert(rid)
            entry["split"] = split[rid]
            meta.write_text(json.dumps(entry, indent=2))
        if entry["record_id"] != rid or entry["split"] != split[rid]:
            raise ValueError(f"Inconsistent cached split for {rid}")
        # Keep the header and annotation, but remove the bulky MAT only after
        # verified NPZ and event CSV are published with their metadata.
        (RAW / rid / (rid + ".mat")).unlink(missing_ok=True)
        return entry

    entries = {}
    errors = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(process, rid): rid for rid in records}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                entry = future.result()
            except Exception as exc:
                errors[futures[future]] = str(exc)
                print(f"[{i}/994] FAILED {futures[future]}: {exc}", flush=True)
                continue
            entries[entry["record_id"]] = entry
            print(f"[{i}/994] {entry['record_id']} {entry['split']} osa={entry['audit']['osa']}", flush=True)
    if errors:
        raise ValueError(f"{len(errors)} records failed: {errors}. Re-run to resume")
    (OUT / "manifest.json").write_text(json.dumps({"schema_version": 1,
        "synthetic": False, "records": [entries[rid] for rid in records]}, indent=2))
    print("Ready:", OUT / "manifest.json", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Stopped safely: {exc}. Re-run the same command to resume.", file=sys.stderr)
        raise
