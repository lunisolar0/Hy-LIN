"""Accepted query-paired inference: seed-averaged RR, 10,000 draws, Holm per dataset."""

from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
METHODS = ["hylin", "tfidf_svm", "deeptriage", "triagerx", "lightgcn", "cbtmf", "sclbt"]


def reciprocal_ranks(scores, labels):
    import torch

    gold = scores[np.arange(len(labels)), labels]
    u = torch.rand(len(labels), generator=torch.Generator().manual_seed(12345)).numpy()
    ranks = np.empty(len(labels), dtype=np.float64)
    for st in range(0, len(labels), 1024):
        z = scores[st : st + 1024]
        g = gold[st : st + 1024, None]
        ranks[st : st + 1024] = (
            1 + (z > g).sum(1) + np.floor(u[st : st + 1024] * (z == g).sum(1))
        )
    return 1 / ranks


def compare(rr, dataset, dataset_index):
    rows = []
    assert set(rr) == set(METHODS)
    assert len({len(v) for v in rr.values()}) == 1
    assert all(np.isfinite(v).all() and ((v > 0) & (v <= 1)).all() for v in rr.values())
    for method in METHODS[1:]:
        delta = rr["hylin"] - rr[method]
        test = wilcoxon(
            delta, zero_method="wilcox", alternative="two-sided", method="approx"
        )
        rng = np.random.default_rng(20261202 + dataset_index)
        boot = []
        for st in range(0, 10000, 100):
            boot.extend(
                delta[
                    rng.integers(0, len(delta), size=(min(100, 10000 - st), len(delta)))
                ].mean(1)
            )
        lo, hi = np.quantile(boot, [0.025, 0.975])
        blocks = np.array_split(np.arange(len(delta)), 100)
        sums = np.array([delta[b].sum() for b in blocks])
        sizes = np.array([len(b) for b in blocks])
        brng = np.random.default_rng(20271202 + dataset_index)
        bi = brng.integers(0, 100, size=(10000, 100))
        blo, bhi = np.quantile(sums[bi].sum(1) / sizes[bi].sum(1), [0.025, 0.975])
        rows.append(
            {
                "dataset": dataset,
                "baseline": method,
                "n_query": len(delta),
                "delta_mrr": float(delta.mean()),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "block_ci95_low": float(blo),
                "block_ci95_high": float(bhi),
                "block_count": 100,
                "wilcoxon_p": float(test.pvalue),
                "bootstrap_draws": 10000,
                "seed": 20261202 + dataset_index,
            }
        )
    prev = 0
    for i, v in enumerate(sorted(rows, key=lambda x: x["wilcoxon_p"])):
        prev = max(prev, min(1, (len(rows) - i) * v["wilcoxon_p"]))
        v["holm_p"] = prev
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results",
        help="Training output root; contains baselines/",
    )
    p.add_argument(
        "--rr-dir",
        type=Path,
        help="Use published seed-averaged per-query RR instead of full score matrices",
    )
    p.add_argument("--out", type=Path, default=ROOT / "results/query_statistics")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for di, ds in enumerate(["gc", "mc", "mf"]):
        rr = {}
        reference = None
        for method in METHODS:
            if a.rr_dir:
                rr[method] = np.load(a.rr_dir / f"{ds}_{method}_rr.npy")
            else:
                cells = []
                for seed in [42, 43, 44]:
                    d = a.results / "baselines" / ds / f"seed{seed}"
                    z = np.load(d / f"{method}_test_scores.npy", mmap_mode="r")
                    y = np.load(d / f"{method}_test_labels.npy")
                    if reference is None:
                        reference = y.copy()
                    assert np.array_equal(y, reference), (
                        ds,
                        method,
                        seed,
                        "query labels differ",
                    )
                    assert z.shape[0] == len(y) and all(
                        np.isfinite(z[i : i + 1024]).all()
                        for i in range(0, len(y), 1024)
                    )
                    cells.append(reciprocal_ranks(z, y))
                rr[method] = np.mean(cells, axis=0)
            np.save(a.out / f"{ds}_{method}_rr.npy", rr[method])
        rows.extend(compare(rr, ds, di))
        print(ds, "complete", flush=True)
    protocol = "RR averaged within each query over 3 seeds; fixed torch CPU tie RNG12345; paired percentile bootstrap10000 queries; sensitivity bootstrap100 contiguous retained-test-order blocks,10000 resamples; two-sided Wilcoxon; Holm within dataset over six baselines"
    (a.out / "final.json").write_text(
        json.dumps({"protocol": protocol, "rows": rows}, indent=2) + "\n"
    )
    with (a.out / "final.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
