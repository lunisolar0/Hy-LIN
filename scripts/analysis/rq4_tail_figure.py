"""RQ4 Beyond Golden Label 出图：尾部可达性 + 容量约束替补成本。

面板 A：低频金标签 top-10 命中率（当正确答案是长尾时，能否进入前十）；
面板 B：容量约束（c=3）下的指派位次均值（替补成本，对数轴；越小越好）。

数据来源：tables/rq4_tail_exposure.csv 与 tables/rq4_operational.csv。
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import apply as apply_figstyle  # noqa: E402  统一 Times New Roman 与字号
from figstyle import tidy_log_axis  # noqa: E402  对数轴去掉会缺字形的次刻度标签

ROOT = Path(os.environ.get("HXL_ROOT", str(Path(__file__).resolve().parents[2])))
TAB = ROOT / "tables"
FIG = ROOT / "docs" / "figures"
apply_figstyle()

DATASETS = ("gc", "mc", "mf")
DS_NAME = {"gc": "GC", "mc": "MC", "mf": "MF"}
LABELS = {
    "tfidf_svm": "TF-IDF+SVM",
    "deeptriage": "DeepTriage",
    "triagerx": "TriagerX",
    "lightgcn": "LightGCN",
    "cbtmf": "CBT-MF",
    "sclbt": "SCL-BT",
    "hylin": "Hy-LIN",
}
ORDER = ["tfidf_svm", "deeptriage", "triagerx", "lightgcn", "cbtmf", "sclbt", "hylin"]


def load(name: str) -> dict[tuple[str, str], dict]:
    with (TAB / name).open(encoding="utf-8") as handle:
        return {(r["dataset"], r["method"]): r for r in csv.DictReader(handle)}


def main() -> None:
    tail = load("rq4_tail_exposure.csv")
    ops = load("rq4_operational.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    colors = {"gc": "#1B4F72", "mc": "#C47B2B", "mf": "#2A9D8F"}
    width = 0.26
    xs = np.arange(len(ORDER))

    # 标注规则（两个面板完全一致）：
    #   每根条都标数值，同一套字号与放置规则；Hy-LIN 加粗，其余常规；
    #   数值一律画在条形端点外侧，不压在条形上。
    ax = axes[0]
    top_a = 0.0
    for si, ds in enumerate(DATASETS):
        mu = [float(tail[(ds, m)]["low_gold_top10"]) * 100 for m in ORDER]
        sd = [float(tail[(ds, m)]["low_gold_top10_sd"]) * 100 for m in ORDER]
        pos = xs + (si - 1) * width
        ax.bar(pos, mu, width=width, color=colors[ds], edgecolor="#333", linewidth=0.4,
               yerr=sd, capsize=2, label=DS_NAME[ds])
        top_a = max(top_a, max(mu))
        for x, m, method in zip(pos, mu, ORDER):
            ax.annotate(f"{m:.1f}", (x, m), textcoords="offset points", xytext=(0, 3),
                        ha="center", va="bottom", fontsize=9, color=colors[ds],
                        fontweight="bold" if method == "hylin" else "normal", rotation=90)
    ax.set_xticks(xs)
    ax.set_xticklabels([LABELS[m] for m in ORDER], rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Percent")
    ax.set_title("(a) Low-gold queries: top-10 hit rate", fontsize=12.5)
    ax.set_ylim(0, top_a * 1.34)

    ax = axes[1]
    rows = ORDER
    xs2 = np.arange(len(rows))
    top_b = 1.0
    bot_b = 1e9
    for si, ds in enumerate(DATASETS):
        mu = []
        for m in rows:
            r = ops.get((ds, m))
            mu.append(float(r["assign_rank_mean"]) if r else 1.0)
        pos = xs2 + (si - 1) * width
        ax.bar(pos, mu, width=width, color=colors[ds], edgecolor="#333", linewidth=0.4,
               label=DS_NAME[ds])
        top_b = max(top_b, max(mu))
        bot_b = min(bot_b, min(v for v in mu if v > 0))
        for x, m, method in zip(pos, mu, rows):
            ax.annotate(f"{m:.0f}", (x, m), textcoords="offset points", xytext=(0, 3),
                        ha="center", va="bottom", fontsize=9, color=colors[ds],
                        fontweight="bold" if method == "hylin" else "normal", rotation=90)
    ax.set_yscale("log")
    tidy_log_axis(ax, "y")
    ax.set_xticks(xs2)
    ax.set_xticklabels([LABELS[m] for m in rows], rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Mean candidate rank (log)")
    ax.set_title("(b) Successful assignments under quota 3", fontsize=12.5)
    ax.set_ylim(bot_b / 3.0, top_b * 3.0)
    # 两个面板共用同一套数据集配色，图例只放一次，避免"有的有、有的没有"
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[d], label=DS_NAME[d]) for d in DATASETS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.04), fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / "rq4_tail_reach.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote rq4_tail_reach.png")


if __name__ == "__main__":
    main()
