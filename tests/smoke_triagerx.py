"""Exercise the real full-30 head-training entry on synthetic frozen features.

No pretrained extraction or benchmark performance claim is made by this smoke test.
Requires about 3 GiB free GPU memory (or a substantially slower CPU run).
"""

from pathlib import Path
import argparse
import importlib.util
import json
import tempfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location(
        "accepted_triagerx", ROOT / "scripts/secondre/triagerx_full30.py"
    )
    tx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tx)
    with tempfile.TemporaryDirectory(prefix="hylin-triagerx-") as tmp:
        result = Path(tmp)
        owners = np.arange(24, dtype=np.int64) % 4
        texts = ["toy bug report for smoke test"] * 24
        tr = np.arange(16)
        va = np.arange(16, 20)
        te = np.arange(20, 24)
        tx.load_split = lambda ds, seed: (
            owners,
            texts,
            ["a", "b", "c", "d"],
            tr,
            va,
            te,
        )
        folder = result / "triagerx_features_full30/mf"
        folder.mkdir(parents=True)
        rng = np.random.default_rng(42)
        for sp, idx in [("tr", tr), ("va", va), ("te", te)]:
            np.save(
                folder / f"{sp}.npy",
                rng.normal(0, 0.1, (len(idx), 64, 4608)).astype("float16"),
            )
        signature = tx.feature_signature(
            owners, [tx.tx_clean(t) for t in texts], tr, va, te
        )
        (folder / "signature.json").write_text(json.dumps(signature))
        forward = tx.CNNHead.forward
        counts = {"train": 0, "eval": 0}

        def checked_forward(self, x):
            if not torch.is_grad_enabled():
                assert not self.training, "Prediction used training mode"
            counts["train" if self.training else "eval"] += 1
            return forward(self, x)

        tx.CNNHead.forward = checked_forward
        tx.main(
            [
                "--datasets",
                "mf",
                "--seeds",
                "42",
                "--results",
                str(result),
                "--device",
                a.device,
            ]
        )
        d = json.loads((result / "baselines/mf/seed42/triagerx.json").read_text())
        assert d["epochs_ran"] == len(d["history"]) == 30
        best = d["history"][0]
        for h in d["history"][1:]:
            if h["val_mrr"] > best["val_mrr"] + 1e-8:
                best = h
        assert best["epoch"] == d["best_epoch"]
        assert np.isfinite(
            np.load(result / "baselines/mf/seed42/triagerx_test_scores.npy")
        ).all()
        assert counts["train"] == 90 and counts["eval"] >= 90
        # Retry must restore missing canonical exports without retraining.
        target = result / "baselines/mf/seed42/triagerx_test_scores.npy"
        target.unlink()
        tx.main(
            [
                "--datasets",
                "mf",
                "--seeds",
                "42",
                "--results",
                str(result),
                "--device",
                a.device,
            ]
        )
        assert target.exists() and counts["train"] == 90
        report = {
            "passed": True,
            "epochs": 30,
            "selection": "validation MRR only",
            "prediction_mode": "eval asserted on every no-grad head forward",
            "forward_calls": counts,
            "canonical_export_recovery": True,
            "scope": "Real CNN/optimizer/scheduler/selection/export code on synthetic precomputed features; no benchmark retraining",
        }
        (a.out / "triagerx_smoke.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
