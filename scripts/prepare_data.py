"""Decompress published datasets and verify the actual training JSON bytes."""

import argparse
import gzip
import hashlib
from pathlib import Path
import os
import shutil

ROOT = Path(__file__).resolve().parents[1]
HASHES = {
    "gc": "98ca9d18109864888372e2c41e0b7c1e052dcc5687f932563191439d100e61d7",
    "mc": "44a36924720afb184b56890bf480dfea8e91813886b91b2e0161137c3ac530b0",
    "mf": "eb9d41693a50112c0ee4db2f2a0ea182dbc860809fd569ce60bc2eaa4375a128",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=list(HASHES), default=list(HASHES))
    a = p.parse_args()
    for ds in a.datasets:
        dst = ROOT / "data/processed" / f"{ds}.json"
        if dst.exists():
            if sha(dst) != HASHES[ds]:
                raise RuntimeError(
                    f"Existing JSON differs: {dst}; preserve it and use a clean checkout"
                )
        else:
            tmp = dst.with_suffix(".partial.json")
            try:
                with (
                    gzip.open(dst.with_suffix(".json.gz"), "rb") as src,
                    tmp.open("xb") as out,
                ):
                    shutil.copyfileobj(src, out)
                assert sha(tmp) == HASHES[ds], f"Checksum mismatch: {ds}"
                os.replace(tmp, dst)
            finally:
                if tmp.exists():
                    tmp.unlink()
        print(ds, HASHES[ds])


if __name__ == "__main__":
    main()
