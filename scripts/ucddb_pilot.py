"""Prepare a fixed eight-person UCDDB feasibility split from downloaded files.

Run: python scripts/ucddb_pilot.py private_data/ucddb private_data/ucddb/converted
Then: python -m sleepforecast train --manifest private_data/ucddb/converted/manifest.json --out forecast_runs/ucddb_pilot
"""
import sys
from sleepforecast.ucddb import make_manifest


SPLIT = {"ucddb002":"train", "ucddb003":"train", "ucddb005":"train",
         "ucddb006":"train", "ucddb007":"validation", "ucddb008":"validation",
         "ucddb009":"test", "ucddb010":"test"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python scripts/ucddb_pilot.py RAW_DIR OUTPUT_DIR")
    spec = make_manifest(sys.argv[1], sys.argv[2], SPLIT)
    for r in spec["records"]:
        print(r["record_id"], r["split"], r["audit"])
