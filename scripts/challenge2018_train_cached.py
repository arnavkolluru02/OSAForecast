"""Resumable parallel feature extraction followed by fixed full-cohort training.

Run after challenge2018_full.py publishes its manifest. No split is changed or
chosen based on held-out performance.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import pandas as pd

from sleepforecast.core import Timing, build
from sleepforecast.model import train

MANIFEST = Path("private_data/challenge2018_full/converted/manifest.json")
CACHE = Path("private_data/challenge2018_full/feature_cache")
OUTPUT = Path("forecast_runs/challenge2018_994_locked")


def extract(record):
    rid = record["record_id"]
    dest = CACHE / (rid + ".csv.gz")
    audit = CACHE / (rid + ".json")
    if dest.exists() and audit.exists():
        return rid
    single = CACHE / (rid + ".manifest.json")
    # Both paths are absolute, so the mini manifest resolves the same files.
    entry = record.copy()
    for key in ("signals", "events"):
        entry[key] = str((MANIFEST.parent / record[key]).resolve())
    single.write_text(json.dumps({"schema_version": 1, "synthetic": False,
                                  "records": [entry]}))
    frame, meta = build(single, Timing())
    temporary = CACHE / (rid + ".partial.csv.gz")
    frame.to_csv(temporary, index=False, compression="gzip")
    temporary.replace(dest)
    audit.write_text(json.dumps(meta["records"][0]))
    return rid


def main():
    if not MANIFEST.exists():
        raise FileNotFoundError("Finish scripts/challenge2018_full.py first")
    raw = MANIFEST.read_bytes()
    spec = json.loads(raw)
    records = spec["records"]
    if len(records) != 994 or {k:sum(r["split"] == k for r in records)
                                for k in ("train", "validation", "test")} != {
                                    "train": 696, "validation": 100, "test": 198}:
        raise ValueError("Incomplete or unexpected locked full manifest")
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(extract, record): record["record_id"] for record in records}
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            if i % 25 == 0 or i == len(records):
                print(f"Extracted {i}/{len(records)} records", flush=True)
    frames = [pd.read_csv(CACHE / (r["record_id"] + ".csv.gz")) for r in records]
    frame = pd.concat(frames, ignore_index=True)
    audits = [json.loads((CACHE / (r["record_id"] + ".json")).read_text())
              for r in records]
    meta = {"schema_version": 1, "timing": vars(Timing()), "synthetic": False,
            "records": audits, "manifest_sha256": hashlib.sha256(raw).hexdigest()}
    print(f"Training on {len(frame)} past-only windows", flush=True)
    report = train(frame, meta, OUTPUT, manifest_path=MANIFEST)
    from sleepforecast.visual import create_viewer
    create_viewer(frame, MANIFEST, OUTPUT)
    print(report["status"], OUTPUT / "report.json", flush=True)


def follow_import():
    """Cache complete nights while the importer acquires later nights."""
    CACHE.mkdir(parents=True, exist_ok=True)
    submitted = {}
    finished = set()
    with ProcessPoolExecutor(max_workers=4) as pool:
        while not MANIFEST.exists() or len(finished) < 994:
            for path in MANIFEST.parent.glob("tr*.json"):
                rid = path.stem
                if rid in submitted:
                    continue
                try:
                    entry = json.loads(path.read_text())
                except json.JSONDecodeError:
                    continue  # Importer is still publishing this metadata.
                submitted[rid] = pool.submit(extract, entry)
            for rid, future in submitted.items():
                if future.done() and rid not in finished:
                    future.result()  # Stop on a real extraction failure.
                    finished.add(rid)
                    if len(finished) % 25 == 0:
                        print(f"Cached features for {len(finished)} nights", flush=True)
            time.sleep(5)
    main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow-import", action="store_true")
    args = parser.parse_args()
    follow_import() if args.follow_import else main()
