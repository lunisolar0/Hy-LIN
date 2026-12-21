"""Cold-cache real-text encoder/graph smoke test on a 512-record MF prefix."""

from pathlib import Path
import argparse
import json
import sys
import tempfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from hy_lin.data import prepare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    rows = json.loads((ROOT / "data/processed/mf.json").read_text())[:512]
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="hylin-text-") as tmp:
        tmp = Path(tmp)
        data = tmp / "mf_prefix.json"
        data.write_text(json.dumps(rows))
        cache = tmp / "new_cache/graph.pt"
        assert not cache.parent.exists()
        b = prepare(data, cache, 42, 20, 15, torch.device(a.device))
        assert b["emb"].shape == (512, 384) and torch.isfinite(b["emb"]).all()
        train = b["train_idx"]
        owner = b["owners"]
        assert (owner[b["val_idx"]] >= 0).all() and (owner[b["test_idx"]] >= 0).all()
        for key in ["train_knn", "val_knn", "test_knn"]:
            assert (
                b[key].shape[1] == 20
                and (b[key] >= 0).all()
                and (b[key] < len(train)).all()
            )
        assert not (b["train_knn"] == torch.arange(len(train))[:, None]).any()
        report = {
            "passed": True,
            "input_records": 512,
            "embedding_shape": list(b["emb"].shape),
            "retained_counts": {
                k: len(b[k + "_idx"]) for k in ["train", "val", "test"]
            },
            "n_dev": b["n_dev"],
            "application_cache_absent_before_prepare": True,
            "scope": "Actual frozen MiniLM text encoding and graph preparation on MF prefix; no benchmark metric claim",
        }
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "preprocessing_smoke.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
