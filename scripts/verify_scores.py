"""Verify all 63 archived ranking matrices and reproduce seed-averaged query RR."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "query_statistics", ROOT / "scripts/secondre/query_statistics.py"
)
qs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--reference", type=Path, default=ROOT / "artifacts/accepted")
    p.add_argument(
        "--report", type=Path, default=ROOT / "results/validation/scores.json"
    )
    a = p.parse_args()
    cells = []
    for ds in ["gc", "mc", "mf"]:
        reference = None
        for method in qs.METHODS:
            per_seed = []
            for seed in [42, 43, 44]:
                d = a.results / "baselines" / ds / f"seed{seed}"
                z = np.load(d / f"{method}_test_scores.npy", mmap_mode="r")
                y = np.load(d / f"{method}_test_labels.npy")
                if reference is None:
                    reference = y.copy()
                assert np.array_equal(reference, y), (ds, method, seed, "labels")
                counts = np.load(
                    a.results / "baselines" / ds / f"seed{seed}/hylin_train_counts.npy"
                )
                assert z.shape == (len(y), len(counts)), (ds, method, seed, "shape")
                assert all(
                    np.isfinite(z[i : i + 1024]).all() for i in range(0, len(y), 1024)
                )
                rr = qs.reciprocal_ranks(z, y)
                per_seed.append(rr)
                recorded = json.loads(
                    (
                        a.reference / "baselines" / ds / f"seed{seed}/{method}.json"
                    ).read_text()
                )["test"]["MRR"]
                error = float(rr.mean() - recorded)
                assert abs(error) < 0.001, (ds, method, seed, error)
                cells.append(
                    {
                        "dataset": ds,
                        "method": method,
                        "seed": seed,
                        "shape": list(z.shape),
                        "finite": True,
                        "aligned_labels": True,
                        "cpu_tie_mrr_minus_recorded": error,
                    }
                )
            published = np.load(
                a.reference / "query_statistics" / f"{ds}_{method}_rr.npy"
            )
            np.testing.assert_allclose(
                np.mean(per_seed, axis=0), published, rtol=0, atol=1e-15
            )
        print(ds, "all 21 matrices verified", flush=True)
    report = {
        "passed": True,
        "cells": cells,
        "matrices": len(cells),
        "seed_averaged_query_RR_matches": 21,
        "scope": "Shape, labels, finite values, CPU fixed-tie MRR within 0.001 of recorded device metrics; all published per-query RR reproduced to 1e-15",
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
