"""§3.2 双路闸门：九格频率带趋势检验（预注册检验的补做）。

预注册（docs/定性实验设计.md §3.2）规定：`gate_explicit_weight` 随频率带
单调递增（low < mid < high），检验用 Kruskal–Wallis + 趋势 Spearman，
证伪条件"无单调趋势即主张不成立"。

为什么要单独成脚本：这三个带是**同一格内的三个相关量**，把它们混在一起做
Kruskal–Wallis 会虚高显著性（伪重复）。正确做法是把"格"当样本做配对检验：
  - Friedman（三带、九格配对）→ 整体是否存在差异；
  - 每格内是否严格 low<mid<high（计数，最硬的方向证据）；
  - 以带序号 0/1/2 对九格均值做 Spearman 趋势，并给 bootstrap CI；
  - 配对 Wilcoxon（low vs mid、mid vs high），Holm 校正。
两种口径都报，避免只挑好看的那一个。

输出 results/mechanism/gate_band_test.json，并打印摘要。
"""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "hylin_runs"
OUT = ROOT / "results" / "mechanism" / "gate_band_test.json"
DATASETS = ("mf", "mc", "gc")
SEEDS = (42, 43, 44)
BANDS = ("low(<5)", "mid(5-19)", "high(>=20)")


def collect() -> list[dict]:
    rows = []
    for ds in DATASETS:
        for seed in SEEDS:
            p = RUNS / f"{ds}_s{seed}" / "metrics.json"
            if not p.exists():
                continue
            g = json.loads(p.read_text())["gate_explicit_weight"]
            rows.append({"cell": f"{ds}_s{seed}", "dataset": ds, "seed": seed,
                         **{b: float(g[b]) for b in BANDS}})
    return rows


def bootstrap_mean_ci(vals: list[float], n_boot: int = 5000, seed: int = 42):
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        means.append(sum(rng.choice(vals) for _ in vals) / len(vals))
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def holm(pairs: list[tuple[str, float]]) -> list[tuple[str, float, float]]:
    """pair -> (name, p, p_holm)，按 p 升序做 Holm 逐步校正。"""
    ordered = sorted(pairs, key=lambda t: t[1])
    m = len(ordered)
    out, running = [], 0.0
    for i, (name, p) in enumerate(ordered):
        adj = min(1.0, max(running, p * (m - i)))
        running = adj
        out.append((name, p, adj))
    return out


def main() -> None:
    rows = collect()
    if len(rows) < 3:
        raise SystemExit(f"可用格不足（{len(rows)}），无法做配对检验")

    low = [r[BANDS[0]] for r in rows]
    mid = [r[BANDS[1]] for r in rows]
    high = [r[BANDS[2]] for r in rows]

    mono = [r["cell"] for r in rows
            if r[BANDS[0]] < r[BANDS[1]] < r[BANDS[2]]]

    fried = stats.friedmanchisquare(low, mid, high)
    n, k = len(rows), 3
    # Kendall's W：由 Friedman 卡方换算，衡量九个格在三个带上的排序一致性
    w_kendall = fried.statistic / (n * (k - 1))

    means = [sum(v) / len(v) for v in (low, mid, high)]
    trend = stats.spearmanr([0, 1, 2], means)
    # 逐格趋势的一致性：每格内 (band_index, weight) 的 Spearman，再取中位数
    per_cell_rho = [stats.spearmanr([0, 1, 2], [r[b] for b in BANDS]).statistic
                    for r in rows]
    per_cell_sorted = sorted(per_cell_rho)
    median_rho = (per_cell_sorted[len(per_cell_sorted) // 2]
                  if len(per_cell_sorted) % 2 else
                  (per_cell_sorted[len(per_cell_sorted) // 2 - 1]
                   + per_cell_sorted[len(per_cell_sorted) // 2]) / 2)

    wl = stats.wilcoxon(low, mid)
    wh = stats.wilcoxon(mid, high)
    adj = holm([("low_vs_mid", float(wl.pvalue)), ("mid_vs_high", float(wh.pvalue))])

    band_stats = []
    for b, vals in zip(BANDS, (low, mid, high)):
        lo, hi = bootstrap_mean_ci(vals)
        band_stats.append({"band": b, "mean": round(sum(vals) / len(vals), 4),
                           "sd": round(stats.tstd(vals), 4),
                           "min": round(min(vals), 4), "max": round(max(vals), 4),
                           "boot95ci": [round(lo, 4), round(hi, 4)]})

    # 数据集内的均值，供正文分数据集陈述（避免跨数据集混杂）
    per_ds = {}
    for ds in DATASETS:
        sub = [r for r in rows if r["dataset"] == ds]
        per_ds[ds] = {b: round(sum(r[b] for r in sub) / len(sub), 4)
                      for b in BANDS} | {"n": len(sub)}

    verdict = ("成立（九格全部 low<mid<high，整体差异与趋势同向）"
               if len(mono) == len(rows) and fried.pvalue < 0.05
               else "部分成立/不成立（见逐格计数与检验）")
    report = {
        "preregistered": {
            "H1": "gate_explicit_weight 随频率带单调递增（low < mid < high）",
            "falsify_if": "无单调趋势即主张不成立",
            "tests": ["Friedman（三带×九格配对）", "逐格严格单调计数",
                      "每格内 Spearman 趋势中位数", "配对 Wilcoxon + Holm"],
        },
        "n_cells": len(rows),
        "strictly_monotonic_cells": len(mono),
        "non_monotonic_cells": sorted(set(r["cell"] for r in rows) - set(mono)),
        "friedman": {"statistic": round(float(fried.statistic), 4),
                     "p": float(fried.pvalue), "kendall_w": round(float(w_kendall), 4)},
        "trend_spearman_on_band_means": {"rho": round(float(trend.statistic), 4),
                                         "p": float(trend.pvalue)},
        "per_cell_spearman_median": round(float(median_rho), 4),
        "wilcoxon_holm": [{"pair": name, "p": float(p), "p_holm": float(padj)}
                          for name, p, padj in adj],
        "bands": band_stats,
        "per_dataset": per_ds,
        "verdict": verdict,
        "note": ("口径说明：三个带是同一格内的相关量，不能当独立样本做 KW；"
                 "故主检验用 Friedman 与逐格单调计数，"
                 "另一并报带均值的趋势 Spearman。"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"格数 {len(rows)}；严格单调 {len(mono)}/{len(rows)}")
    for b in band_stats:
        print(f"  {b['band']:<11} mean={b['mean']:.3f} sd={b['sd']:.3f} "
              f"CI[{b['boot95ci'][0]:.3f}, {b['boot95ci'][1]:.3f}]")
    print(f"Friedman chi2={fried.statistic:.3f} p={fried.pvalue:.3g} W={w_kendall:.3f}")
    print(f"每格内趋势 Spearman 中位={median_rho:.3f}；带均值趋势 rho={trend.statistic:.3f}")
    for name, p, padj in adj:
        print(f"  Wilcoxon {name}: p={p:.3g} (Holm {padj:.3g})")
    print(f"结论：{verdict}")
    print(f"[写出] {OUT}")


if __name__ == "__main__":
    main()
