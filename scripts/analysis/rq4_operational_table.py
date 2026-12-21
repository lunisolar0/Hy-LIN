"""Aggregate recommendation-frequency and quota diagnostics across three seeds.
Assignment-rank means condition on successful assignments; completion is explicit.
No deployment, calendar-time arrival, or workload-reduction claim is inferred.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "results" / "operational"
TAB = ROOT / "tables"
SEEDS = (42, 43, 44)
DATASETS = ("gc", "mc", "mf")
METHODS = ["tfidf_svm", "deeptriage", "triagerx", "lightgcn", "cbtmf", "sclbt", "hylin"]


def gold_share(dataset: str) -> dict:
    base = ROOT / "results" / "baselines" / dataset / "seed42"
    labels = np.load(base / "hylin_test_labels.npy")
    counts = np.load(base / "hylin_train_counts.npy")
    n = counts[labels]
    return {
        "low": float((n < 5).mean()),
        "mid": float(((n >= 5) & (n < 20)).mean()),
        "high": float((n >= 20).mean()),
        "n_query": len(labels),
    }


def main() -> None:
    rows = []
    for dataset in DATASETS:
        gold = gold_share(dataset)
        reports = [json.loads((OPS / f"{dataset}_s{s}.json").read_text()) for s in SEEDS]
        entries = [(m, [r["methods"][m] for r in reports]) for m in METHODS if all(m in r["methods"] for r in reports)]
        entries.append(("RANDOM", [r["random_control"] for r in reports]))
        neg_src = reports[0].get("neg_control_source", "?")
        for name, cells in entries:
            low = [c["M1"]["share_by_band"]["low"] for c in cells]
            mid = [c["M1"]["share_by_band"]["mid"] for c in cells]
            high = [c["M1"]["share_by_band"]["high"] for c in cells]
            l1 = [abs(c["M1"]["share_by_band"][b] - gold[b]) for c in cells for b in ("low", "mid", "high")]
            l1 = [sum(abs(c["M1"]["share_by_band"][b] - gold[b]) for b in ("low", "mid", "high")) for c in cells]
            # 该方法**自身**分数行内打乱后的阴性对照 L1（逐方法核对"阴性对照远大于全部方法"）
            own_null = []
            for rep in reports:
                bym = rep.get("random_control", {}).get("M1_by_method", {})
                if name in bym:
                    sb = bym[name]
                    own_null.append(sum(abs(sb[b] - gold[b]) for b in ("low", "mid", "high")))
            own_null_l1 = round(statistics.mean(own_null), 5) if own_null else ""
            cov = [c["M1"]["unique_devs_covered"] for c in cells]
            gini = [c["M2"]["10"]["gini_workload"] for c in cells]
            zero = [c["M2"]["10"]["zero_work_devs"] for c in cells]
            rank = [c["M2"]["3"]["assign_rank_mean"] for c in cells]
            assigned = [c["M2"]["3"]["assigned"] for c in cells]
            assert all(c["M2"]["3"]["assign_rank_n"] == c["M2"]["3"]["assigned"] for c in cells)
            rows.append({
                "dataset": dataset,
                "method": name,
                "m1_low": round(statistics.mean(low), 5),
                "m1_mid": round(statistics.mean(mid), 5),
                "m1_high": round(statistics.mean(high), 5),
                "m1_l1_to_gold": round(statistics.mean(l1), 5),
                "gold_low": round(gold["low"], 5),
                "gold_mid": round(gold["mid"], 5),
                "gold_high": round(gold["high"], 5),
                "unique_devs": int(statistics.mean(cov)),
                "cap10_gini": round(statistics.mean(gini), 5),
                "cap10_gini_sd": round(statistics.pstdev(gini), 5),
                "cap10_zero_work": round(statistics.mean(zero), 1),
                "assign_rank_mean": round(statistics.mean(rank), 2),
                "cap3_assigned": int(statistics.mean(assigned)),
                "cap3_unassigned": gold["n_query"] - int(statistics.mean(assigned)),
                "cap3_completion_fraction": statistics.mean(assigned) / gold["n_query"],
                "assign_rank_denominator": "successful assignments only",
                "assign_rank_sd": round(statistics.pstdev(rank), 2),
                "neg_control_source": neg_src,
                "own_null_l1": own_null_l1,
                "n_seeds": len(cells),
            })
    out = TAB / "rq4_operational.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    for dataset in DATASETS:
        print(f"== {dataset}")
        for r in rows:
            if r["dataset"] != dataset:
                continue
            print(f"  {r['method']:10s} low={r['m1_low']:.4f} L1_gold={r['m1_l1_to_gold']:.4f} "
                  f"cov={r['unique_devs']:4d} gini10={r['cap10_gini']:.3f} zero10={r['cap10_zero_work']:.0f} "
                  f"rank3={r['assign_rank_mean']:.1f}")


if __name__ == "__main__":
    main()
