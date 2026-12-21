"""实验结果章节的补充图：名次分布、消融效应、双路分频带分工。

只读已落盘的结果（逐查询分数矩阵与 tables/*.csv），不训练、不重算指标口径。
图内文字沿用 chapter_figures.py 的英文标签惯例，说明文字写在论文正文里。
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import apply as apply_figstyle  # noqa: E402  统一 Times New Roman 与字号
from figstyle import tidy_log_axis  # noqa: E402  对数轴去掉会缺字形的次刻度标签
from variant_names import ABLATION  # noqa: E402  变体名的唯一来源

ROOT = Path(os.environ.get("HXL_ROOT", str(Path(__file__).resolve().parents[2])))
RES = ROOT / "results"
TAB = ROOT / "tables"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
apply_figstyle()

DATASETS = ("gc", "mc", "mf")
DS_NAME = {"gc": "GC", "mc": "MC", "mf": "MF"}
INK = "#1E3A4C"

RANK_BUCKETS = (
    ("rank 1", (1, 1), "#1B4F72"),
    ("rank 2", (2, 2), "#2E6DA4"),
    ("rank 3-5", (3, 5), "#8FB8D8"),
    ("rank 6-10", (6, 10), "#C47B2B"),
    ("rank > 10", (11, 10 ** 9), "#D9D9D9"),
)

METHODS = [
    ("tfidf_svm", "TF-IDF+SVM"),
    ("deeptriage", "DeepTriage"),
    ("triagerx", "TriagerX"),
    ("sclbt", "SCL-BT"),
    ("lightgcn", "LightGCN"),
    ("cbtmf", "CBT-MF"),
    ("hylin", "Hy-LIN"),
]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rank_buckets(dataset: str, method: str, seed: int = 42) -> list[float]:
    """返回某方法把金标签放在各名次区间的比例。"""
    base = RES / "baselines" / dataset / f"seed{seed}"
    labels = np.load(base / f"{method}_test_labels.npy")
    scores = np.load(base / f"{method}_test_scores.npy")
    order = np.argsort(-scores, axis=1)
    rows = np.arange(labels.shape[0])
    rank = np.argmax(order == labels[:, None], axis=1) + 1
    out = []
    for _, (lo, hi), _ in RANK_BUCKETS:
        out.append(float(((rank >= lo) & (rank <= hi)).mean()))
    return out


def figure_rank_distribution() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        bottoms = np.zeros(len(METHODS))
        for bi, (name, (lo, hi), color) in enumerate(RANK_BUCKETS):
            vals = np.array([rank_buckets(dataset, m)[bi] for m, _ in METHODS])
            ax.bar(range(len(METHODS)), vals, bottom=bottoms, width=0.72,
                   color=color, edgecolor="white", linewidth=0.5, label=name)
            bottoms += vals
        ax.set_xticks(range(len(METHODS)))
        ax.set_xticklabels([lab for _, lab in METHODS], rotation=30, ha="right", fontsize=10)
        ax.set_title(DS_NAME[dataset])
        ax.set_ylim(0, 1)
        if dataset == "gc":
            ax.set_ylabel("Share of test queries")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout()
    fig.savefig(FIG / "rq1_rank_dist.png", bbox_inches="tight")
    plt.close(fig)


def figure_ablation() -> None:
    rows = read_csv(TAB / "rq2_ablation.csv")
    if not rows:
        return
    by_variant: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_variant[r["variant"]].append(float(r["delta"]))
    order = [
        "valve_none", "bug_graph_random", "bug_graph_node2vec", "fusion_repr",
        "implicit_only", "gate_mode_free", "dev_graph_overlap", "explicit_only",
        "imp_query_text",
    ]
    names, mus, sds, ns = [], [], [], []
    for key in order:
        if key not in by_variant:
            continue
        vals = by_variant[key]
        names.append(key)
        mus.append(statistics.mean(vals))
        sds.append(statistics.pstdev(vals) if len(vals) > 1 else 0.0)
        ns.append(len(vals))
    y = np.arange(len(names))
    colors = ["#C0504D" if m < 0 else "#9CC3E5" for m in mus]
    # 图里不出现 valve_none / bug_graph_random 这类下划线写法，改成可读名；
    # 名字统一来自 variant_names.py，保证正文、表、图三处口径一致。
    variant_label = {k: v.short for k, v in ABLATION.items()}

    # 面板 (b)：逐数据集的 ΔMRR 热力图（把原来表里的 gc/mc/mf 三列也带出来）
    ds_order = ("gc", "mc", "mf")
    per_ds: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        per_ds[(r["variant"], r["dataset"])].append(float(r["delta"]))
    heat = np.array([
        [statistics.mean(per_ds[(nm, ds)]) if per_ds.get((nm, ds)) else np.nan for ds in ds_order]
        for nm in names
    ])

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.8),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    ax.barh(y, mus, xerr=sds, color=colors, edgecolor="#333333", linewidth=0.4, capsize=2, height=0.62)
    ax.axvline(0, color="#222222", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([variant_label.get(nm, nm) for nm in names], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("$\\Delta$MRR (variant $-$ full model)")
    # 只标数值，不标 n：样本量在正文统一交代（全部九个数据集-种子单元），
    # 塞在标签里会和条形、误差线挤在一起互相遮挡。
    span = max(mus) - min(mus)
    for yi, m in enumerate(mus):
        ax.text(m + (sds[yi] + span * 0.020) * (1 if m >= 0 else -1), yi, f"{m:+.4f}",
                va="center", ha="left" if m >= 0 else "right", fontsize=9.5)
    ax.set_xlim(min(m-s for m,s in zip(mus,sds)) - span * 0.22, max(m+s for m,s in zip(mus,sds)) + span * 0.22)
    ax.set_title("(a) Mean $\\Delta$MRR over the nine dataset$\\times$seed cells", fontsize=12)

    ax = axes[1]
    vmax = float(np.nanmax(np.abs(heat)))
    im = ax.imshow(heat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(ds_order)))
    ax.set_xticklabels(["GC", "MC", "MF"], fontsize=10.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([variant_label.get(nm, nm) for nm in names], fontsize=9.5)
    for yi in range(len(names)):
        for xi in range(len(ds_order)):
            v = heat[yi, xi]
            if np.isnan(v):
                continue
            ax.text(xi, yi, f"{v:+.3f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > vmax * 0.55 else "#222222")
    ax.set_title("(b) $\\Delta$MRR per dataset", fontsize=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("$\\Delta$MRR", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "rq2_ablation.png", bbox_inches="tight")
    plt.close(fig)


def figure_dual_path() -> None:
    rows = read_csv(TAB / "rq2_bands.csv")
    if not rows:
        return
    agg: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        agg[(r["variant"], r["band"])].append(float(r["delta"]))
    variants = ["explicit_only", "implicit_only", "gate_mode_free"]
    bands = ["all", "low(<5)", "mid(5-19)", "high(>=20)"]
    # 图里不出现 valve_none / gate_mode_free 这类下划线写法，改成可读名
    variant_label = {
        "explicit_only": "Explicit path only",
        "implicit_only": "Implicit path only",
        "gate_mode_free": "Free gate mode",
    }
    colors = {"explicit_only": "#1B4F72", "implicit_only": "#C47B2B", "gate_mode_free": "#2A9D8F"}
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    width = 0.26
    xs = np.arange(len(bands))
    span = 0.0
    for i, variant in enumerate(variants):
        mus = []
        for band in bands:
            vals = agg.get((variant, band), [])
            mus.append(statistics.mean(vals) if vals else 0.0)
        span = max(span, max(abs(m) for m in mus))
        pos = xs + (i - 1) * width
        ax.bar(pos, mus, width=width, color=colors[variant], edgecolor="#333333",
               linewidth=0.4, label=variant_label[variant])
        # 数值竖排放在条形端点外侧，避免压住条形、也避免同一组内三根条互相叠字
        for x, m in zip(pos, mus):
            ax.annotate(f"{m:+.3f}", (x, m), textcoords="offset points",
                        xytext=(0, 4 if m >= 0 else -4), ha="center",
                        va="bottom" if m >= 0 else "top", fontsize=9, rotation=90)
    ax.axhline(0, color="#222222", linewidth=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["all", "low (<5)", "mid (5-19)", "high (>=20)"])
    ax.set_ylabel("$\\Delta$MRR (variant $-$ full model)")
    # 顶部/底部留白：竖排数值标签需要额外空间，负值一侧要留得更多
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - span * 0.60, hi + span * 0.95)
    ax.legend(frameon=True, framealpha=0.95, edgecolor="#CCCCCC", ncol=1,
              loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "rq2_dualpath.png", bbox_inches="tight")
    plt.close(fig)


def figure_stability() -> None:
    """训练稳定性：loss、val MRR、频率门三条曲线（9 个锁定 run）。"""
    runs = []
    for path in sorted((RES / "hylin_runs").glob("*/metrics.json")):
        data = json.loads(path.read_text())
        history = data.get("history") or []
        if history:
            runs.append(history)
    if not runs:
        return
    max_len = max(len(h) for h in runs)
    epochs = np.arange(1, max_len + 1)
    loss = np.full((len(runs), max_len), np.nan)
    val = np.full((len(runs), max_len), np.nan)
    gates = {band: np.full((len(runs), max_len), np.nan) for band in ("low(<5)", "mid(5-19)", "high(>=20)")}
    for i, hist in enumerate(runs):
        for j, rec in enumerate(hist):
            loss[i, j] = rec["loss"]
            val[i, j] = rec["val_mrr"]
            for band in gates:
                gates[band][i, j] = rec.get("gate", {}).get(band, np.nan)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.5))
    axes[0].plot(epochs, loss.T, color="#C9D6E0", linewidth=0.8)
    axes[0].plot(epochs, np.nanmean(loss, axis=0), color="#1B4F72", linewidth=1.8)
    axes[0].set_yscale("log")
    tidy_log_axis(axes[0], "y")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training loss")
    axes[0].set_title("Loss")

    axes[1].plot(epochs, val.T, color="#C9D6E0", linewidth=0.8)
    axes[1].plot(epochs, np.nanmean(val, axis=0), color="#1B4F72", linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation MRR")
    axes[1].set_title("Validation MRR")

    colors = {"low(<5)": "#C47B2B", "mid(5-19)": "#2A9D8F", "high(>=20)": "#1B4F72"}
    for band, mat in gates.items():
        axes[2].plot(epochs, np.nanmean(mat, axis=0), color=colors[band], linewidth=1.6, label=band)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Explicit-path gate")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Frequency gate by band")
    axes[2].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "rq2_stability.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    figure_rank_distribution()
    print("wrote rq1_rank_dist.png")
    figure_ablation()
    print("wrote rq2_ablation.png")
    figure_dual_path()
    print("wrote rq2_dualpath.png")
    figure_stability()
    print("wrote rq2_stability.png")


if __name__ == "__main__":
    main()
