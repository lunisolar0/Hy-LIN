"""RQ2 §3.1 机制验证：学到的增强权重是否向高连接度开发者富集。

预注册（写在 docs/定性实验设计.md §3.1，测量前定死）：
  H0        增强权重与开发者 log(degree) 无关（ρ = 0）
  H1        增强权重随 log(degree) 上升（ρ > 0）
  证伪条件  ρ < 0.1 即机制主张不成立，照实报告

为什么必须离线重算，而不能直接读 metrics.json
--------------------------------------------
metrics.json 的 history 里那个 "select" 是**模型选择分数**
（val_mrr + low_coef * val_low，见 code/hy_lin/train.py），是个标量，
不是逐开发者的增强权重；开发者同质图的 dev_w 又是**构造**出来的
（centroid 相似度 softmax），同样不是学出来的。

真正"学出来"的增强权重是**阀权重** w：模型用学到的缺陷/开发者表示
经 MLP 得到每条候选边的开启概率，并在每条查询的 k_bug 条边上归一化
（code/hy_lin/model.py::valve_weights）。它没有落盘，但可以从
best.pt + 图缓存**离线重算**：best.pt 里有 dev_emb / valve MLP /
in_proj / bug_refine，缓存里有 emb / train_knn / owners / train_idx。

本脚本做三件事：
  1. 重算训练集上每条 (缺陷 -> 候选开发者) 边的学习阀权重；
  2. 按**被推荐的开发者**聚合（取其在所有训练边上收到的平均阀权重）；
  3. 与 log(1 + 训练集样本数) 做 Spearman 相关 + bootstrap 置信区间；
同时给出**固定权重对照**（构造的 dev_w 聚合值），
用以说明"富集"不是图构造方式自带的，而是学出来的。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from hy_lin.model import HyLIN  # noqa: E402


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)


def bootstrap_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(x[idx])) < 3:
            continue
        vals.append(spearman(x[idx], y[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_run(dataset: str, seed: int) -> tuple[dict, Path]:
    run_dir = ROOT / "results" / "hylin_runs" / f"{dataset}_s{seed}"
    metrics = run_dir / "metrics.json"
    if not metrics.exists():
        raise SystemExit(f"缺少 {metrics}")
    obj = json.loads(metrics.read_text(encoding="utf-8"))
    return obj, run_dir


def rebuild_model(cfg: dict, n_dev: int, text_dim: int) -> HyLIN:
    model = HyLIN(
        n_dev=n_dev,
        text_dim=text_dim,
        hidden=int(cfg.get("hidden", 384)),
        n_exp=int(cfg.get("exp_layers", 2)),
        n_imp=int(cfg.get("imp_layers", 2)),
        dropout=float(cfg.get("dropout", 0.1)),
        fusion=cfg.get("fusion", "zscore"),
    )
    model.uniform_valve = bool(cfg.get("uniform_valve", False))
    model.force_gate = cfg.get("force_gate")
    model.gate_mode = cfg.get("gate_mode", "freq")
    model.imp_query = cfg.get("imp_query", "prop")
    model.valve_type = cfg.get("valve", "bug")
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mf")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    obj, run_dir = load_run(args.dataset, args.seed)
    cfg = obj["config"]
    ds = args.dataset

    cache = ROOT / "code" / "cache" / f"graph_{ds}_minilm_s{args.seed}_kb{cfg['k_bug']}_kd{cfg['k_dev']}_centroid.pt"
    if not cache.exists():
        cands = sorted((ROOT / "code" / "cache").glob(f"graph_{ds}_*_s{args.seed}_*.pt"))
        if not cands:
            raise SystemExit(f"缺少图缓存：{cache}")
        cache = cands[0]
    bundle = torch.load(cache, map_location="cpu", weights_only=False)

    n_dev = int(bundle["n_dev"])
    emb = bundle["emb"].float()
    owners = bundle["owners"].long()
    train_idx = bundle["train_idx"].long()
    train_knn = bundle["train_knn"].long()
    dev_knn = bundle["dev_knn"].long()
    dev_w = bundle["dev_w"].float()
    train_counts = bundle["train_counts"].long().numpy()

    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model = rebuild_model(cfg, n_dev, emb.size(1))
    model.load_state_dict(ck["model"])
    model.eval()

    with torch.no_grad():
        h0 = model.project_bugs(emb[train_idx])          # 训练缺陷表示
        src = h0                                          # valve_type = bug
        w = model.valve_weights(h0, src, train_knn)      # [n_train, k_bug] 学习阀权重
        # 开发者同质图上"构造"的固定权重对照
        w_dev = model.valve_weights(model.dev_emb.weight, model.dev_emb.weight, dev_knn)

    # ---- 聚合到开发者：候选边的**接收开发者**是候选缺陷的负责人
    # （train_knn 索引的是缺陷，开发者要再经 owners 映射一次）
    train_owners = owners[train_idx]
    cand = train_owners[train_knn].reshape(-1)          # 每条边指向的开发者
    wt = w.reshape(-1)
    n_edges = cand.numel()
    acc = torch.zeros(n_dev, dtype=torch.float64)
    cnt = torch.zeros(n_dev, dtype=torch.float64)
    acc.index_add_(0, cand, wt.double())
    cnt.index_add_(0, cand, torch.ones(n_edges, dtype=torch.float64))
    learned = (acc / cnt.clamp(min=1)).numpy()

    # 固定权重对照：开发者同质图上每条边的目标开发者收到的平均权重
    acc2 = torch.zeros(n_dev, dtype=torch.float64)
    cnt2 = torch.zeros(n_dev, dtype=torch.float64)
    tgt = dev_knn.reshape(-1)
    acc2.index_add_(0, tgt, w_dev.reshape(-1).double())
    cnt2.index_add_(0, tgt, torch.ones(tgt.numel(), dtype=torch.float64))
    fixed = (acc2 / cnt2.clamp(min=1)).numpy()

    deg = train_counts.astype(np.float64)
    logdeg = np.log1p(deg)
    keep = (cnt.numpy() > 0) & (deg > 0)
    rho_learned = spearman(logdeg[keep], learned[keep])
    ci = bootstrap_ci(logdeg[keep], learned[keep], n_boot=args.boot, seed=args.seed)
    keep2 = (cnt2.numpy() > 0) & (deg > 0)
    rho_fixed = spearman(logdeg[keep2], fixed[keep2])

    report = {
        "cell": f"{ds}_s{args.seed}",
        "preregistered": {
            "H0": "学习到的增强权重与开发者 log(1+训练样本数) 无关（ρ=0）",
            "H1": "增强权重随 log(degree) 上升（ρ>0）",
            "falsify_if": "ρ < 0.1 即机制主张不成立",
        },
        "n_dev_considered": int(keep.sum()),
        "rho_learned_vs_log_degree": round(rho_learned, 4),
        "ci95_learned": [round(ci[0], 4), round(ci[1], 4)],
        "rho_fixed_control_vs_log_degree": round(rho_fixed, 4),
        "verdict": ("支持" if rho_learned >= 0.1 and ci[0] > 0 else
                    "不支持（照实报告）"),
        "note": ("fixed control 是构造出来的同质图权重；若 learned 的 ρ 明显高于 "
                 "control，才说明富集是学出来的而不是图构造自带的"),
        "weights": {
            "learned_mean_by_band": {
                "low": round(float(learned[(deg < 5) & keep].mean()), 6),
                "mid": round(float(learned[(deg >= 5) & (deg < 20) & keep].mean()), 6),
                "high": round(float(learned[(deg >= 20) & keep].mean()), 6),
            }
        },
    }
    out = ROOT / "results" / "mechanism" / f"graph_enhancement_{ds}_s{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[写出] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
