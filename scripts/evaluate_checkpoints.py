"""Restore archived Hy-LIN checkpoints and compare predictions to released scores."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from hy_lin.data import prepare
from hy_lin.model import HyLIN
from hy_lin.metrics import ranking_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--datasets", nargs="+", choices=["gc", "mc", "mf"], default=["gc", "mc", "mf"]
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "code/cache")
    p.add_argument(
        "--checkpoints",
        type=Path,
        help="Directory containing gc_s42/best.pt etc.; default results/hylin_runs",
    )
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--metric-atol",
        type=float,
        default=1e-4,
        help="Cross-device metric tolerance; all deltas and logit errors are reported",
    )
    p.add_argument(
        "--report", type=Path, default=ROOT / "results/validation/checkpoints.json"
    )
    a = p.parse_args()
    device = torch.device(a.device)
    torch.set_num_threads(4)
    rows = []
    for ds in a.datasets:
        for seed in a.seeds:
            b = prepare(
                ROOT / "data/processed" / f"{ds}.json",
                a.cache_dir / f"graph_{ds}_minilm_s{seed}_kb20_kd15_centroid.pt",
                seed,
                20,
                15,
                device,
            )
            model = HyLIN(
                n_dev=int(b["n_dev"]),
                text_dim=384,
                hidden=384,
                n_exp=2,
                n_imp=2,
                dropout=0.1,
                fusion="zscore",
            )
            model.gate_mode = "freq"
            model.valve_type = "bug"
            model.imp_query = "prop"
            ck = torch.load(
                (a.checkpoints or a.results / "hylin_runs") / f"{ds}_s{seed}/best.pt",
                map_location="cpu",
                weights_only=False,
            )
            model.load_state_dict(ck.get("model", ck))
            model.to(device).eval()
            # Match training's evaluate(): raw stored embeddings and full test batch.
            ix = b["train_idx"]
            tr = b["emb"][ix].to(device)
            pos = np.arange(len(b["test_idx"]))
            with torch.no_grad():
                logits = (
                    model.encode_queries(
                        tr,
                        b["owners"][ix].to(device),
                        b["train_knn"].to(device),
                        b["emb"][b["test_idx"][pos]].to(device),
                        b["test_knn"][pos].to(device),
                        b["dev_knn"].to(device),
                        b["dev_w"].to(device),
                        torch.log1p(b["train_counts"].to(device)),
                    )[0]
                    .cpu()
                    .numpy()
                )
            expected = np.load(
                a.results / "baselines" / ds / f"seed{seed}/hylin_test_scores.npy",
                mmap_mode="r",
            )[pos]
            err = float(np.max(np.abs(logits - expected)))
            labels = torch.from_numpy(
                np.load(
                    a.results / "baselines" / ds / f"seed{seed}/hylin_test_labels.npy"
                )
            )
            restored = ranking_metrics(torch.from_numpy(logits), labels)
            original = ranking_metrics(torch.from_numpy(np.array(expected)), labels)
            metrics = [
                "MRR",
                "HR@1",
                "HR@3",
                "HR@5",
                "HR@10",
                "NDCG@3",
                "NDCG@5",
                "NDCG@10",
            ]
            deltas = {k: restored[k] - original[k] for k in metrics}
            top1 = float(np.mean(logits.argmax(1) == expected.argmax(1)))
            assert (
                np.isfinite(logits).all()
                and top1 == 1.0
                and max(abs(x) for x in deltas.values()) <= a.metric_atol
            ), (ds, seed, top1, deltas)
            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "queries": len(pos),
                    "max_abs_error": err,
                    "logits_close_at_5e_4": bool(
                        np.allclose(logits, expected, atol=5e-4, rtol=5e-4)
                    ),
                    "top1_agreement": top1,
                    "metric_deltas": deltas,
                    "passed": True,
                }
            )
            print(ds, seed, "restored", err, flush=True)
            del model, b, tr, ck
            if device.type == "cuda":
                torch.cuda.empty_cache()
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(
        json.dumps(
            {
                "passed": True,
                "cells": rows,
                "metric_atol": a.metric_atol,
                "scope": "Full retained test sets, seed-specific graph and stored inputs; exact top1 agreement; eight metric differences checked against explicit tolerance; logits reported separately",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
