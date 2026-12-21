"""锁定配置附近的局部因子设计（RQ3 / R2-11）。

单因素曲线只能说明「沿一个方向看是平的」，证不了「锁定点在一个平台上」。
这里在锁定点周围做 3×3×3 的局部因子设计（k_bug × k_dev × lr），回答两件事：
  1. 锁定点附近的主效应是否都平（即锁定点不是刀尖）；
  2. 因子之间有没有交互（单因素设计会完全看不见交互）。

只在 MF 上做（§1.5：MF 最小最完整，网格与探究都放这里），三种子。
水平由 configs/locked_model.json 在运行时推导，所以探究锁定换点后本脚本依然对齐。
每格落 val 与 test 两个 MRR + 代价；裁决与取舍看 val，test 只用于最终展示。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path

# 根目录允许用 HXL_ROOT 覆盖：A800 上的路径不同（/root/autodl-tmp/Hy-LIN），
# 写死本机路径会让 RQ2/RQ3 的消融与超参完全无法在远端执行。
ROOT = Path(os.environ.get("HXL_ROOT", str(Path(__file__).resolve().parents[2])))
# 用启动本脚本的解释器拉子进程：写死本机路径会让 RQ2/RQ3 在 A800 上直接 FileNotFoundError
PY = os.environ.get("HYLIN_PYTHON") or sys.executable
CFG = json.loads((ROOT / "configs" / "locked_model.json").read_text())
OUT = ROOT / "results" / "factor_design"
DATASET = "mf"
SEEDS = (42, 43, 44)


def levels() -> dict[str, list]:
    kb = int(CFG["k_bug"])
    kd = int(CFG["k_dev"])
    lr = float(CFG["lr"])
    return {
        "k_bug": sorted({max(5, kb // 2), kb, min(40, kb * 2)}),
        "k_dev": sorted({max(5, kd // 2), kd, min(30, kd * 2)}),
        "lr": sorted({round(lr / 3, 6), lr, round(lr * 3, 6)}),
    }


def cell_path(kb: int, kd: int, lr: float, seed: int) -> Path:
    return OUT / f"{DATASET}_kb{kb}_kd{kd}_lr{lr:g}_s{seed}.json"


def combo_tag(lv: dict[str, list]) -> list[tuple[int, int, float]]:
    return [(int(kb), int(kd), float(lr)) for kb, kd, lr in product(lv["k_bug"], lv["k_dev"], lv["lr"])]


def pending() -> list[tuple[int, int, float, int]]:
    lv = levels()
    return [(kb, kd, lr, s) for kb, kd, lr in combo_tag(lv) for s in SEEDS
            if not cell_path(kb, kd, lr, s).exists()]


def train_one(kb: int, kd: int, lr: float, seed: int) -> None:
    path = cell_path(kb, kd, lr, seed)
    if path.exists():
        return
    run = OUT / "runs" / f"{DATASET}_kb{kb}_kd{kd}_lr{lr:g}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "code" / "cache" / f"graph_{DATASET}_{CFG['encoder']}_s{seed}_kb{kb}_kd{kd}_{CFG['dev_graph']}.pt"
    cmd = [
        PY, "-m", "hy_lin.train",
        "--data", str(ROOT / "data" / "processed" / f"{DATASET}.json"),
        "--cache", str(cache),
        "--out", str(run),
        "--seed", str(seed),
        "--split", "chronological",
        "--encoder", CFG["encoder"],
        "--dev-graph", CFG["dev_graph"],
        "--hidden", str(CFG.get("hidden", 384)),
        "--k-bug", str(kb),
        "--k-dev", str(kd),
        "--exp-layers", str(CFG["exp_layers"]),
        "--imp-layers", str(CFG["imp_layers"]),
        "--dropout", str(CFG["dropout"]),
        "--lr", str(lr),
        "--weight-decay", str(CFG.get("weight_decay", 1e-4)),
        "--batch-size", str(CFG.get("batch_size", 2048)),
        "--epochs", str(CFG.get("epochs", 40)),
        "--patience", str(CFG.get("patience", 10)),
        "--tau", str(CFG.get("tau", 0.0)),
        "--freq-exponent", str(CFG.get("freq_exponent", 0.5)),
        "--fusion", CFG["fusion"],
        "--story", str(CFG.get("story", 0.5)),
        "--low-coef", str(CFG.get("low_coef", 0.35)),
        "--imp-query", CFG.get("imp_query", "prop"),
        "--gate-mode", CFG["gate_mode"],
        "--valve", CFG.get("valve", "bug"),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT / "code"))
    metrics = run / "metrics.json"
    if proc.returncode != 0 or not metrics.exists():
        print(f"FAIL kb={kb} kd={kd} lr={lr:g} seed={seed} code={proc.returncode}", flush=True)
        return
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    val = (payload.get("val") or {}).get("all", {}).get("MRR")
    test = (payload["test"]["all"]["MRR"])
    path.write_text(json.dumps({
        "dataset": DATASET, "seed": seed, "k_bug": kb, "k_dev": kd, "lr": lr,
        "val_mrr": val, "mrr": test,
        "locked_point": (kb == int(CFG["k_bug"]) and kd == int(CFG["k_dev"]) and abs(lr - float(CFG["lr"])) < 1e-12),
        "cost": payload.get("cost"),
    }, ensure_ascii=False), encoding="utf-8")
    # Retain checkpoints for independent artifact inspection.
    print(f"OK kb={kb} kd={kd} lr={lr:g} seed={seed} val={val} test={test:.4f}", flush=True)


def load_cells() -> dict:
    cells = {}
    for p in OUT.glob(f"{DATASET}_kb*_kd*_lr*_s*.json"):
        row = json.loads(p.read_text(encoding="utf-8"))
        cells[(row["k_bug"], row["k_dev"], row["lr"], row["seed"])] = row
    return cells


def summarize() -> None:
    """主效应与交互强度的粗分解（看 val）。主效应平 + 交互小 => 锁定点是平台点。"""
    cells = load_cells()
    if not cells:
        print("尚无格子", flush=True)
        return
    lv = levels()
    def mean_val(pred) -> list[float]:
        out = []
        for kb, kd, lr in combo_tag(lv):
            vs = [c["val_mrr"] for c in cells.values()
                  if (c["k_bug"], c["k_dev"], c["lr"]) == (kb, kd, lr) and c.get("val_mrr") is not None and pred(kb, kd, lr)]
            if vs:
                out.append(sum(vs) / len(vs))
        return out

    grand = sum(mean_val(lambda *_: True)) / max(1, len(mean_val(lambda *_: True)))
    print(f"\n== 局部因子设计（{DATASET}, {len(cells)} 格, 水平 {lv}）==", flush=True)
    for name, idx in (("k_bug", 0), ("k_dev", 1), ("lr", 2)):
        print(f"主效应 {name}:", flush=True)
        for val in lv[name]:
            sel = [sum(c["val_mrr"] for c in cells.values()
                       if (c["k_bug"], c["k_dev"], c["lr"])[idx] == val and c.get("val_mrr") is not None)
                   / max(1, len([c for c in cells.values()
                                 if (c["k_bug"], c["k_dev"], c["lr"])[idx] == val and c.get("val_mrr") is not None]))]
            print(f"   {val:>8}: {sel:.4f}", flush=True)
    locked = mean_val(lambda kb, kd, lr: kb == int(CFG["k_bug"]) and kd == int(CFG["k_dev"])
                      and abs(lr - float(CFG["lr"])) < 1e-12)
    print(f"锁定点 val = {locked[0] if locked else float('nan'):.4f}   全网格均值 = {grand:.4f}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(
        {"levels": lv, "n_cells": len(cells), "locked_val": locked[0] if locked else None,
         "grand_val": grand, "locked_config": CFG}, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        train_one(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    gpu = sys.argv[1] if len(sys.argv) > 1 else "0"
    parity = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if gpu != "-":
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    tasks = pending()
    mine = [t for i, t in enumerate(tasks) if i % 2 == parity]
    print(f"gpu {gpu} tasks {len(mine)}/{len(tasks)}", flush=True)
    for kb, kd, lr, seed in mine:
        train_one(kb, kd, lr, seed)
    if not pending():
        summarize()
        print("factor design 完成", flush=True)


if __name__ == "__main__":
    main()