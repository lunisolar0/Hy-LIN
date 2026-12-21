"""RQ4 Beyond Golden Label：尾部可达性 + 决策位流行度。

只读已落盘的逐查询分数矩阵，不训练、不改口径。两个问题：
1) 尾部可达性：当真实负责人属于低频带（训练缺陷 <5）时，模型能否把他排到第一 / 前十；
2) 决策位流行度：首位被推荐的开发者，其训练频数分布是否比基线更偏向热门。

输出 tables/rq4_tail_exposure.csv（出图见 rq4_tail_figure.py）。
"""
from __future__ import annotations

import csv
import os
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("HXL_ROOT", str(Path(__file__).resolve().parents[2])))
RES = ROOT / "results"
TAB = ROOT / "tables"
FIG = ROOT / "docs" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

DATASETS = ("gc", "mc", "mf")
SEEDS = (42, 43, 44)
DS_NAME = {"gc": "GC", "mc": "MC", "mf": "MF"}
METHODS = [
    ("tfidf_svm", "TF-IDF+SVM"),
    ("deeptriage", "DeepTriage"),
    ("triagerx", "TriagerX"),
    ("lightgcn", "LightGCN"),
    ("cbtmf", "CBT-MF"),
    ("sclbt", "SCL-BT"),
    ("hylin", "Hy-LIN"),
]


def cell(dataset: str, method: str, seed: int) -> dict:
    base = RES / "baselines" / dataset / f"seed{seed}"
    labels = np.load(base / f"{method}_test_labels.npy")
    scores = np.load(base / f"{method}_test_scores.npy")
    counts = np.load(base / "hylin_train_counts.npy")
    order = np.argsort(-scores, axis=1)
    top1 = order[:, 0]
    rank = np.argmax(order == labels[:, None], axis=1) + 1
    gold_n = counts[labels]
    low = gold_n < 5
    n1 = counts[top1]
    return {
        "low_top1": float((n1 < 5).mean()),
        "nonpop_top1": float((n1 < 20).mean()),
        "median_top1_n": float(np.median(n1)),
        "low_gold_top1": float((rank[low] == 1).mean()),
        "low_gold_top10": float((rank[low] <= 10).mean()),
        "hr1": float((rank == 1).mean()),
        "n_low_gold": int(low.sum()),
        "n_query": int(labels.size),
    }


def aggregate() -> list[dict]:
    rows = []
    for dataset in DATASETS:
        for method, label in METHODS:
            cells = [cell(dataset, method, seed) for seed in SEEDS]
            row = {"dataset": dataset, "method": method, "label": label, "n": len(cells)}
            for key in ("low_top1", "nonpop_top1", "low_gold_top1", "low_gold_top10", "hr1"):
                vals = [c[key] for c in cells]
                row[key] = round(statistics.mean(vals), 6)
                row[key + "_sd"] = round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0
            row["median_top1_n"] = round(statistics.mean(c["median_top1_n"] for c in cells), 1)
            row["n_low_gold"] = cells[0]["n_low_gold"]
            row["n_query"] = cells[0]["n_query"]
            rows.append(row)
    return rows


def main() -> None:
    rows = aggregate()
    out = TAB / "rq4_tail_exposure.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")



if __name__ == "__main__":
    main()
