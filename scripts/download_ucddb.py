"""Download only UCDDB PSG EDF and event files; resume by file size."""
from pathlib import Path
import sys
from urllib.request import urlopen

from ucddb_full import IDS

BASE = "https://physionet.org/files/ucddb/1.0.0/"


def download(name, directory):
    target = directory / name
    with urlopen(BASE + name, timeout=120) as source:
        size = int(source.headers.get("Content-Length", "0"))
        if target.exists() and size and target.stat().st_size == size:
            print("Already downloaded:", name, flush=True)
            return
        temporary = target.with_name(name + ".partial")
        with temporary.open("wb") as out:
            while chunk := source.read(1024 * 1024):
                out.write(chunk)
        if size and temporary.stat().st_size != size:
            raise ValueError(f"Incomplete download: {name}")
        temporary.replace(target)
    print("Downloaded:", name, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/download_ucddb.py OUTPUT_DIR")
    path = Path(sys.argv[1]); path.mkdir(parents=True, exist_ok=True)
    for n in IDS:
        for suffix in (".rec", "_respevt.txt"):
            download("ucddb" + n + suffix, path)
