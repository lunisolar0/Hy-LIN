"""Download checksum-verified accepted release assets and extract without overwriting results."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    **{f"scores-{ds}": f"hylin-accepted-scores-{ds}.zip" for ds in ["gc", "mc", "mf"]},
    "checkpoints": "hylin-accepted-checkpoints.zip",
    "auxiliary-text": "hylin-accepted-auxiliary-text.zip",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", nargs="+", choices=list(ASSETS), required=True)
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT,
        help="Extraction root; archives create results/ beneath it",
    )
    p.add_argument("--cache", type=Path, default=ROOT / ".downloads")
    p.add_argument(
        "--base-url",
        default="https://github.com/lunisolar0/Hy-LIN/releases/download/accepted-r2",
    )
    p.add_argument("--download-only", action="store_true")
    a = p.parse_args()
    a.output = a.output.resolve()
    a.cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "artifacts/release_assets.json").read_text())
    for key in a.assets:
        name = ASSETS[key]
        meta = manifest[name]
        archive = a.cache / name
        if not archive.exists():
            temp = archive.with_suffix(".partial")
            headers = {"User-Agent": "HyLIN-reproduction"}
            offset = temp.stat().st_size if temp.exists() else 0
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(
                a.base_url.rstrip("/") + "/" + name, headers=headers
            )
            with urllib.request.urlopen(req, timeout=120) as src:
                mode = "ab" if offset and src.status == 206 else "wb"
                with temp.open(mode) as dst:
                    for block in iter(lambda: src.read(1024**2), b""):
                        dst.write(block)
            assert (
                temp.stat().st_size == meta["bytes"] and sha(temp) == meta["sha256"]
            ), name + " checksum failed"
            os.replace(temp, archive)
        assert (
            archive.stat().st_size == meta["bytes"] and sha(archive) == meta["sha256"]
        ), name + " checksum failed"
        if not a.download_only:
            with zipfile.ZipFile(archive) as z:
                for item in z.infolist():
                    dst = (a.output / item.filename).resolve()
                    assert dst.is_relative_to(a.output) and not item.is_dir(), (
                        "Unexpected archive path"
                    )
                    assert ((item.external_attr >> 16) & 0o170000) != 0o120000, (
                        "Symlink in archive"
                    )
                    if dst.exists():
                        h = hashlib.sha256()
                        with z.open(item) as src:
                            for b in iter(lambda: src.read(1024**2), b""):
                                h.update(b)
                        if sha(dst) != h.hexdigest():
                            raise RuntimeError(
                                f"Existing result differs: {dst}; choose a clean --output directory"
                            )
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(item) as src, dst.open("xb") as out:
                        for b in iter(lambda: src.read(1024**2), b""):
                            out.write(b)
        print("VERIFIED", name, meta["sha256"], flush=True)


if __name__ == "__main__":
    main()
