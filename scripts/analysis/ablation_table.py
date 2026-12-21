"""汇总 C5 引导来源消融（text 锁定 / random / node2vec）成表。

text 行取自锁定基线的每格结果；random / node2vec 取自执行器的消融产物目录。
输出 tables/rq2_guide.csv。
"""
from __future__ import annotations

import os

import csv
import json
import statistics
from pathlib import Path

# 根目录允许用 HXL_ROOT 覆盖：A800 上的路径不同（/root/autodl-tmp/Hy-LIN），
# 写死本机路径会让 RQ2/RQ3 的消融与超参完全无法在远端执行。
ROOT = Path(os.environ.get("HXL_ROOT", str(Path(__file__).resolve().parents[2])))
RES = ROOT / "results"
# 消融产物由执行器写在 results/duty/hylin/<name>_<ds>_s<seed>/，不是旧脚本
# run_ablation.py 的 results/duty/ablation/（该目录从未被执行器产出过）。
# 指错目录时这里不会报错，只会静默少行——guide 表就只剩 text 一档，
# 而 R1-C5（引导来源消融）恰恰是随机/node2vec 两档给出的证据。
ABL = RES / "duty" / "hylin"
TAB = ROOT / "tables"
DATASETS = ("gc", "mc", "mf")
SEEDS = (42, 43, 44)
MODES = ("text", "random", "node2vec")


def cell(mode: str, ds: str, seed: int):
    if mode == "text":
        p = RES / "baselines" / ds / f"seed{seed}" / "hylin.json"
        if not p.exists():
            return None
        return float(json.loads(p.read_text())["test"]["MRR"])
    p = (RES / 'node2vec' / f'{ds}_s{seed}' / 'metrics.json') if mode == 'node2vec' else ABL / f"bug_graph_{mode}_{ds}_s{seed}" / "metrics.json"
    if not p.exists():
        return None
    return float(json.loads(p.read_text())["test"]["all"]["MRR"])


def main() -> None:
    rows = []
    for mode in MODES:
        for ds in DATASETS:
            vals = [cell(mode, ds, s) for s in SEEDS]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            rows.append({"mode": mode, "dataset": ds, "n": len(vals),
                         "MRR": round(statistics.mean(vals), 4),
                         "SD": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0})
    if not rows:
        print("没有可汇总的消融结果")
        return
    with (TAB / "rq2_guide.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # 九格均值（三数据集 × 三种子）
    print("=== guide ablation ===")
    for mode in MODES:
        vals = [cell(mode, ds, s) for ds in DATASETS for s in SEEDS]
        vals = [v for v in vals if v is not None]
        if vals:
            print(f"{mode:<9} n={len(vals):>2} 9-cell MRR {statistics.mean(vals):.4f}±{statistics.pstdev(vals):.4f}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
