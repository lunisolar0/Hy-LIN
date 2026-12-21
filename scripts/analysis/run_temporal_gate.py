#!/usr/bin/env python3
"""§6.1 时间衰减门对照（编辑点名项 R1-C7）。

协议（docs/实验设置.md §6.1）：
- 把频率门的 log(1+n) 换成按交付顺序指数衰减的计数 log(1+Σ exp(-λ·age))；
- λ 由验证集选一次；与时序切分同源（age 用 processed 行序，即交付顺序，见 §1.4）。

执行：GC × 种子{42,43,44} × λ∈{1.0,2.0}（λ=0 即锁定频率门，已有结果直接对照）。
落盘：results/duty/temporal/gc_l{lam}_s{seed}/metrics.json + summary.jsonl + verdict.json。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
OUT = ROOT / "results" / "duty" / "temporal"
LOG = ROOT / "results" / "logs" / "temporal_gate.log"
LOCKED = json.load(open(ROOT / "configs" / "locked_model.json"))
SEEDS = (42, 43, 44)
LAMBDAS = (1.0, 2.0)


def build_cmd(seed: int, lam: float) -> list[str]:
    cache = ROOT / "code" / "cache" / f"graph_gc_minilm_s{seed}_kb20_kd15_centroid.pt"
    out = OUT / f"gc_l{lam}_s{seed}"
    return [
        PY, "-m", "hy_lin.train",
        "--data", str(ROOT / "data" / "processed" / "gc.json"),
        "--cache", str(cache), "--out", str(out), "--seed", str(seed),
        "--encoder", LOCKED["encoder"], "--valve", LOCKED["valve"],
        "--dev-graph", LOCKED["dev_graph"], "--k-bug", str(LOCKED["k_bug"]),
        "--k-dev", str(LOCKED["k_dev"]), "--exp-layers", str(LOCKED["exp_layers"]),
        "--imp-layers", str(LOCKED["imp_layers"]), "--dropout", str(LOCKED["dropout"]),
        "--lr", str(LOCKED["lr"]), "--gate-mode", LOCKED["gate_mode"],
        "--fusion", LOCKED["fusion"], "--story", str(LOCKED["story"]),
        "--tau", str(LOCKED["tau"]), "--freq-exponent", str(LOCKED["freq_exponent"]),
        "--imp-query", LOCKED["imp_query"], "--epochs", str(LOCKED["epochs"]),
        "--patience", str(LOCKED["patience"]), "--low-coef", str(LOCKED["low_coef"]),
        "--batch-size", str(LOCKED["batch_size"]),
        "--weight-decay", str(LOCKED["weight_decay"]),
        "--gate-decay", str(lam),
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["PYTHONPATH"] = str(ROOT / "code")
    summary = []
    for lam in LAMBDAS:
        for seed in SEEDS:
            metrics = OUT / f"gc_l{lam}_s{seed}" / "metrics.json"
            if not metrics.exists():
                cmd = build_cmd(seed, lam)
                with open(LOG, "a") as fh:
                    fh.write(f"[{lam} s{seed}] run\n")
                rc = subprocess.call(cmd, cwd=ROOT / "code", env=env,
                                     stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
                if rc != 0 or not metrics.exists():
                    summary.append({"lambda": lam, "seed": seed, "status": f"fail rc={rc}"})
                    continue
            d = json.load(open(metrics))
            row = {
                "lambda": lam, "seed": seed, "status": "ok",
                "val_mrr": d["val"]["all"]["MRR"], "test_mrr": d["test"]["all"]["MRR"],
                "gate": d.get("gate_explicit_weight"),
                "wall_s": d.get("cost", {}).get("wall_s"),
            }
            summary.append(row)
            with open(OUT / "summary.jsonl", "w") as fh:
                for r in summary:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    # λ 由验证集选一次（三种子平均），测试集只报一次
    ok = [r for r in summary if r["status"] == "ok"]
    by_lam = {}
    for r in ok:
        by_lam.setdefault(r["lambda"], []).append(r)
    base = []
    for seed in SEEDS:
        p = ROOT / "results" / "hylin_runs" / f"gc_s{seed}" / "metrics.json"
        if p.exists():
            d = json.load(open(p))
            base.append({"seed": seed, "val_mrr": d["val"]["all"]["MRR"], "test_mrr": d["test"]["all"]["MRR"]})
    verdict = {"by_lambda": {str(k): v for k, v in by_lam.items()},
               "locked_no_decay": base}
    if ok and base:
        pick = max(by_lam, key=lambda k: sum(r["val_mrr"] for r in by_lam[k]) / len(by_lam[k]))
        n = len(by_lam[pick])
        test_mean = sum(r["test_mrr"] for r in by_lam[pick]) / n
        base_test = sum(r["test_mrr"] for r in base) / len(base)
        verdict.update({"chosen_lambda": pick,
                        "delta_test_vs_locked": round(test_mean - base_test, 4)})
    with open(OUT / "verdict.json", "w") as fh:
        json.dump(verdict, fh, ensure_ascii=False, indent=1)
    with open(LOG, "a") as fh:
        fh.write("TEMPORAL_DONE\n")


if __name__ == "__main__":
    main()
