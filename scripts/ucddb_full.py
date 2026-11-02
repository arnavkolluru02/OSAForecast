"""Exploratory full-cohort split; run only after obtaining all 25 UCDDB .rec/event files.

The first eight subjects were used in a pilot, so this cohort analysis is not
an untouched external validation, even when later record IDs are held out.
"""
import sys
from sleepforecast.ucddb import make_manifest


IDS = ["002", "003", "005", "006", "007", "008", "009", "010", "011", "012",
       "013", "014", "015", "017", "018", "019", "020", "021", "022", "023",
       "024", "025", "026", "027", "028"]
SPLIT = {"ucddb" + n: ("train" if i < 15 else "validation" if i < 20 else "test")
         for i, n in enumerate(IDS)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python scripts/ucddb_full.py RAW_DIR OUTPUT_DIR")
    spec = make_manifest(sys.argv[1], sys.argv[2], SPLIT)
    for r in spec["records"]:
        print(r["record_id"], r["split"], r["audit"])
