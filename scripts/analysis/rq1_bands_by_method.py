"""RQ1 稀疏度分带：**逐方法**的 low/mid/high MRR（此前只有 Hy-LIN 自己有分带）。

为什么必须有这张表
------------------
RQ1 的主张是"谁强、强在哪种稀疏度"，而目前只有 Hy-LIN 的 metrics.json 里自带分带，
基线侧没有同口径数字。于是正文只能说"Hy-LIN 在低频更好"，却拿不出"文本/PLM 基线
在低频塌到什么程度"的对照——这恰恰是回应"要不要 LLM 基线"时最有力的证据：
如果最强的 transformer 文本基线（TriagerX）在 low(<5) 档也塌，那么"再加一个 LLM 也只是
换一种文本先验"的说法就有了实测支撑，而不只是观点。

口径（必须与主表一致）
--------------------
- 直接读各方法已落盘的逐查询打分矩阵 `<method>_test_scores.npy` 与 `_test_labels.npy`，
  用 `code/hy_lin/metrics.py::ranking_metrics` 计算（同一套并列名次处理），**不重训**；
- 分带按**金标签开发者的训练集样本数**：low <5、mid 5–19、high ≥20（与全文阈值一致）；
- `hylin_train_counts.npy` 是切分派生量（与方法无关），用作分带依据；
- 三种子聚合 mean±SD；deeptriage 只有 seed42，n 列如实写 1，不插值。

输出 `tables/rq1_bands_by_method.csv`。用法：`python scripts/analysis/rq1_bands_by_method.py`
"""
from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from hy_lin.metrics import ranking_metrics  # noqa: E402

RES = ROOT / "results" / "baselines"
TAB = ROOT / "tables"
DATASETS = ("gc", "mc", "mf")
SEEDS = (42, 43, 44)
METHODS = ("tfidf_svm", "deeptriage", "triagerx", "lightgcn", "cbtmf", "sclbt", "hylin")
BANDS = {
    "all": lambda c: np.ones_like(c, dtype=bool),
    "low(<5)": lambda c: c < 5,
    "mid(5-19)": lambda c: (c >= 5) & (c < 20),
    "high(>=20)": lambda c: c >= 20,
}


def cell_rows(dataset: str, method: str, seed: int) -> dict[str, dict] | None:
    d = RES / dataset / f"seed{seed}"
    fs, fl = d / f"{method}_test_scores.npy", d / f"{method}_test_labels.npy"
    fc = d / "hylin_train_counts.npy"
    if not (fs.exists() and fl.exists() and fc.exists()):
        return None
    scores = torch.from_numpy(np.load(fs)).float()
    labels = torch.from_numpy(np.load(fl)).long()
    counts = np.load(fc).astype(np.float64)
    if scores.shape[0] != labels.shape[0]:
        return None
    gold_counts = counts[labels.numpy()]
    out = {}
    for name, fn in BANDS.items():
        m = fn(gold_counts)
        if m.sum() == 0:
            continue
        out[name] = ranking_metrics(scores[torch.from_numpy(m)], labels[torch.from_numpy(m)])
    return out


def main() -> None:
    agg: dict[tuple[str, str, str], list[dict]] = {}
    for ds in DATASETS:
        for method in METHODS:
            for seed in SEEDS:
                got = cell_rows(ds, method, seed)
                if not got:
                    continue
                for band, m in got.items():
                    agg.setdefault((ds, method, band), []).append(m)

    rows = []
    for (ds, method, band), vals in sorted(agg.items()):
        mrrs = [v["MRR"] for v in vals]
        rows.append({
            "dataset": ds, "method": method, "band": band, "n_seeds": len(mrrs),
            "MRR": round(statistics.mean(mrrs), 4),
            "SD": round(statistics.stdev(mrrs), 4) if len(mrrs) > 1 else 0.0,
            "HR@10": round(statistics.mean([v["HR@10"] for v in vals]), 4),
            "n_query": int(statistics.mean([v["n"] for v in vals])),
        })
    TAB.mkdir(parents=True, exist_ok=True)
    with (TAB / "rq1_bands_by_method.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 摘要：低频档上各方法的表现（正文/回复信最常引用的那几行）
    print("=== low(<5) 档 MRR（越靠前越好） ===")
    for ds in DATASETS:
        sub = [r for r in rows if r["dataset"] == ds and r["band"] == "low(<5)"]
        sub.sort(key=lambda r: -r["MRR"])
        print(f"[{ds}] " + " · ".join(f"{r['method']} {r['MRR']:.4f}" for r in sub))
    print(f"\n表 -> {TAB/'rq1_bands_by_method.csv'}（{len(rows)} 行）")


if __name__ == "__main__":
    main()
