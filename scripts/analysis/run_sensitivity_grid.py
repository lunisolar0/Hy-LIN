"""锁定配置上的单因素超参曲线。一次只改一个旋钮，三数据集 × 三种子。

已有且配置对得上的格子从 catalog 抄入。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# 根目录允许用 HXL_ROOT 覆盖：A800 上的路径不同（/root/autodl-tmp/Hy-LIN），
# 写死本机路径会让 RQ2/RQ3 的消融与超参完全无法在远端执行。
ROOT = Path(os.environ.get("HXL_ROOT", str(Path(__file__).resolve().parents[2])))
# 用启动本脚本的解释器拉子进程：写死本机路径会让 RQ2/RQ3 在 A800 上直接 FileNotFoundError
PY = os.environ.get("HYLIN_PYTHON") or sys.executable
# 锁点必须已落地且字段完整，否则明确失败——见 scripts/analysis/lock_guard.py
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from lock_guard import load_lock
CFG = load_lock(ROOT)
OUT = ROOT / "results" / "sensitivity_grid"
DATASETS = ("mf", "mc", "gc")
SEEDS = (42, 43, 44)
GRID = {
    "k_bug": [5, 10, 15, 20, 30, 40],
    "k_dev": [5, 8, 10, 15, 20, 30],
    "lr": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "dropout": [0.0, 0.1, 0.2, 0.3, 0.5],
}
# 锁定值一律从 configs/locked_model.json 读，不写死：写死会在探究换点后
# 拿旧锁点去比对 catalog，把不匹配的格子当成"已跑过"而错误复用。
LOCK = {key: CFG[key] for key in ("k_bug", "k_dev", "lr", "dropout")}
FLAG = {"k_bug": "--k-bug", "k_dev": "--k-dev", "lr": "--lr", "dropout": "--dropout"}


def token(axis: str, value: float) -> str:
    return f"{value:.0e}" if axis == "lr" else f"{value:g}"


def cell_path(axis: str, value: float, dataset: str, seed: int) -> Path:
    return OUT / f"{axis}_{token(axis, value)}_{dataset}_s{seed}.json"


def _matches(cfg: dict, axis: str, value: float) -> bool:
    if abs(float(cfg.get(axis, -999)) - float(value)) > 1e-12:
        return False
    for other, locked in LOCK.items():
        if other == axis:
            continue
        if abs(float(cfg.get(other, -999)) - float(locked)) > 1e-12:
            return False
    return (
        float(cfg.get("freq_exponent", -1)) == 0.5
        and int(cfg.get("exp_layers", -1)) == 2
        and int(cfg.get("imp_layers", -1)) == 2
        and cfg.get("gate_mode") == "freq"
        and cfg.get("valve") == "bug"
        and cfg.get("fusion") == "zscore"
    )


def seed_known() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((ROOT / "results" / "catalog.json").read_text())
    seen = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        seen[(row["phase"], row["variant"], row["dataset"], int(row["seed"]))] = row
    for axis, values in GRID.items():
        for value in values:
            for dataset in DATASETS:
                for seed in SEEDS:
                    path = cell_path(axis, value, dataset, seed)
                    if path.exists():
                        continue
                    for phase, variant in (
                        ("loss", "reweight"),
                        ("hp_verify", "kb5"),
                        ("hp_verify", "kd8"),
                        ("hp_verify", "kd30"),
                        ("hp_verify", "lr3e-4"),
                        ("hp_verify", "drop0"),
                        ("hp_verify", "drop0.2"),
                        ("hp_verify", "base"),
                    ):
                        row = seen.get((phase, variant, dataset, seed))
                        if row is None:
                            continue
                        cfg = row.get("config") or {}
                        if not _matches(cfg, axis, value):
                            continue
                        path.write_text(json.dumps({
                            "axis": axis, "value": value, "dataset": dataset, "seed": seed,
                            "mrr": row["mrr_all"], "source": f"{phase}/{variant}",
                        }), encoding="utf-8")
                        break


def pending() -> list[tuple[str, float, str, int]]:
    tasks = []
    for axis, values in GRID.items():
        for value in values:
            for dataset in DATASETS:
                for seed in SEEDS:
                    if not cell_path(axis, value, dataset, seed).exists():
                        tasks.append((axis, value, dataset, seed))
    return tasks


def train_one(axis: str, value: float, dataset: str, seed: int) -> None:
    path = cell_path(axis, value, dataset, seed)
    if path.exists():
        return
    run = OUT / "runs" / f"{axis}_{token(axis, value)}_{dataset}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, "-m", "hy_lin.train",
        "--data", str(ROOT / "data" / "processed" / f"{dataset}.json"),
        "--cache", str(ROOT / "code" / "cache" / f"graph_{dataset}_minilm_s{seed}_kb{int(value) if axis == 'k_bug' else CFG['k_bug']}_kd{int(value) if axis == 'k_dev' else CFG['k_dev']}_centroid.pt"),
        "--out", str(run),
        "--seed", str(seed),
        "--encoder", CFG["encoder"],
        "--dev-graph", CFG["dev_graph"],
        "--hidden", str(CFG.get("hidden", 384)),
        "--k-bug", str(int(value) if axis == "k_bug" else CFG["k_bug"]),
        "--k-dev", str(int(value) if axis == "k_dev" else CFG["k_dev"]),
        "--exp-layers", str(CFG["exp_layers"]),
        "--imp-layers", str(CFG["imp_layers"]),
        "--dropout", str(value if axis == "dropout" else CFG["dropout"]),
        "--lr", str(value if axis == "lr" else CFG["lr"]),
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
    proc = subprocess.run(cmd, cwd=str(ROOT / "code"), env={**os.environ, "HYLIN_MEM_FRACTION": "0.35"})
    metrics = run / "metrics.json"
    if proc.returncode != 0 or not metrics.exists():
        print(f"FAIL {axis}={value} {dataset} s{seed} code={proc.returncode}", flush=True)
        return
    mrr = json.loads(metrics.read_text())["test"]["all"]["MRR"]
    path.write_text(json.dumps({
        "axis": axis, "value": value, "dataset": dataset, "seed": seed,
        "mrr": mrr, "source": "train",
    }), encoding="utf-8")
    # Retain checkpoints for independent artifact inspection.
    print(f"OK {axis}={value} {dataset} s{seed} MRR={mrr:.4f}", flush=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        train_one(sys.argv[2], float(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "seed":
        seed_known()
        print(f"pending {len(pending())}", flush=True)
        return
    gpu = sys.argv[1]
    parity = int(sys.argv[2])
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    tasks = pending()
    mine = [t for i, t in enumerate(tasks) if i % 2 == parity]
    print(f"gpu {gpu} tasks {len(mine)}/{len(tasks)}", flush=True)
    for axis, value, dataset, seed in mine:
        train_one(axis, value, dataset, seed)
    if not pending():
        print('All cells complete; results retained for analysis.', flush=True)


if __name__ == "__main__":
    main()
