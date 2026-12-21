"""锁定配置下的显式层 × 隐式层 4×4。三数据集 × 三种子，只改层数。

层数范围 2026-10-20 由 5×5 收窄为 **4×4（Le、Li 各取 1–4 层）**：
原 5×5 = 225 格，实测最重格（mc, Le=5, Li=5）单格 52 分钟，
全网格约 56 卡时，是整条流水线唯一的长杆（其余各线都在 20 卡时以内），
按 4×4 收到 144 格（约 36 卡时）后，整体 ETA 从 30–34 小时降到约 22–26 小时。
**收窄是协议变更，已记录在 docs/定性实验设计.md §7.4**：层数上限由 5 改为 4，
1–4 层覆盖了"单层 / 双层 / 多层"三个区间，仍能回答
"层数是不是平台点、两个模块各自要不要更多层"，只是不再测 5 层。
已有的 5 层格不删除（已跑的保留，未跑的作废）。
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
OUT = ROOT / "results" / "layer_grid"
LAYERS = (1, 2, 3, 4)
DATASETS = ("mf", "mc", "gc")
SEEDS = (42, 43, 44)
KNOWN = (
    (1, 2, "interact_valve_prop", "bug__exp1"),
    (2, 2, "loss", "reweight"),
    (3, 2, "interact_valve_prop", "bug__exp3"),
    (2, 1, "backward", "imp1"),
)


def cell_path(dataset: str, exp: int, imp: int, seed: int) -> Path:
    return OUT / f"{dataset}_e{exp}_i{imp}_s{seed}.json"


# 决定"这个 run 是不是锁点本身"的超参键。层数单独比（网格要扫的就是层数），
# 其余必须与锁点逐项一致，否则复用的就不是同一个模型。
_LOCK_KEYS = (
    "k_bug", "k_dev", "dropout", "lr", "gate_mode", "fusion",
    "story", "tau", "freq_exponent", "imp_query", "valve", "dev_graph",
)


def _matches_lock(cfg: dict) -> bool:
    """run 的配置是否与当前锁点逐项一致。"""
    for key in _LOCK_KEYS:
        if key not in CFG:
            continue
        want, got = CFG[key], cfg.get(key)
        if want is None or got is None:
            continue
        try:
            if abs(float(want) - float(got)) > 1e-9:
                return False
        except (TypeError, ValueError):
            if str(want) != str(got):
                return False
    return True


def seed_known() -> None:
    """从探究台账里复用"已经等于锁点配置"的层数格子，不重训。

    两处必须改对，否则这个函数要么崩、要么复用错格子：

    1. 数据源是 results/runs.jsonl（时序口径的新台账，JSONL），
       不是 results/catalog.json —— 后者只存在于旧随机划分的归档目录里，
       时序口径下根本没有这个文件，直接 read_text() 会 FileNotFoundError。
    2. 必须按**当前锁点**逐项校验被复用的 run，而不是硬编码某个超参值。
       锁点会随探究结果变化（例如 loss 阶段胜出后 freq_exponent 改变），
       硬编码会把"配置不同"的格子当成同一格复用，网格里就混进了不同配置。
    """
    OUT.mkdir(parents=True, exist_ok=True)
    ledger = ROOT / "results" / "runs.jsonl"
    if not ledger.exists():
        return
    seen = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("status") != "ok":
            continue
        cfg = row.get("config") or {}
        ds, sd = cfg.get("dataset"), cfg.get("seed")
        if ds is None or sd is None:
            continue
        seen[(row.get("phase"), row.get("variant"), ds, sd)] = row
    for exp, imp, phase, variant in KNOWN:
        for dataset in DATASETS:
            for seed in SEEDS:
                path = cell_path(dataset, exp, imp, seed)
                if path.exists():
                    continue
                row = seen.get((phase, variant, dataset, seed))
                if row is None:
                    continue
                cfg = row.get("config") or {}
                if int(cfg.get("exp_layers", -1)) != exp or int(cfg.get("imp_layers", -1)) != imp:
                    continue
                # 与当前锁点逐项比对：只有完全一致的 run 才算"同一个锁点格子"
                if not _matches_lock(cfg):
                    continue
                test = (row.get("test") or {}).get("all") or {}
                mrr = test.get("MRR")
                if mrr is None:
                    continue
                path.write_text(json.dumps({
                    "dataset": dataset, "seed": seed,
                    "exp_layers": exp, "imp_layers": imp,
                    "mrr": mrr, "source": f"{phase}/{variant}",
                }), encoding="utf-8")


def pending() -> list[tuple[str, int, int, int]]:
    tasks = []
    for dataset in DATASETS:
        for exp in LAYERS:
            for imp in LAYERS:
                for seed in SEEDS:
                    if not cell_path(dataset, exp, imp, seed).exists():
                        tasks.append((dataset, exp, imp, seed))
    return tasks


def train_one(dataset: str, exp: int, imp: int, seed: int) -> None:
    path = cell_path(dataset, exp, imp, seed)
    if path.exists():
        return
    run = OUT / "runs" / f"{dataset}_e{exp}_i{imp}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, "-m", "hy_lin.train",
        "--data", str(ROOT / "data" / "processed" / f"{dataset}.json"),
        "--cache", str(ROOT / "code" / "cache" / f"graph_{dataset}_minilm_s{seed}_kb{CFG['k_bug']}_kd{CFG['k_dev']}_centroid.pt"),
        "--out", str(run),
        "--seed", str(seed),
        "--encoder", CFG["encoder"],
        "--dev-graph", CFG["dev_graph"],
        "--hidden", str(CFG.get("hidden", 384)),
        "--k-bug", str(CFG["k_bug"]),
        "--k-dev", str(CFG["k_dev"]),
        "--exp-layers", str(exp),
        "--imp-layers", str(imp),
        "--dropout", str(CFG["dropout"]),
        "--lr", str(CFG["lr"]),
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
        print(f"FAIL {dataset} exp={exp} imp={imp} seed={seed} code={proc.returncode}", flush=True)
        return
    mrr = json.loads(metrics.read_text())["test"]["all"]["MRR"]
    path.write_text(json.dumps({
        "dataset": dataset, "seed": seed,
        "exp_layers": exp, "imp_layers": imp,
        "mrr": mrr, "source": "train",
    }), encoding="utf-8")
    # Retain checkpoints for independent artifact inspection.
    print(f"OK {dataset} Lexp={exp} Limp={imp} seed={seed} MRR={mrr:.4f}", flush=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        train_one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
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
    for dataset, exp, imp, seed in mine:
        train_one(dataset, exp, imp, seed)
    if not pending():
        print('All cells complete; results retained for analysis.', flush=True)


if __name__ == "__main__":
    main()
