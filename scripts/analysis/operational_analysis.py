"""Descriptive recommendation-frequency and cumulative-quota simulation.
Queries follow retained test-file order, not verified calendar arrival times.
Quotas are never released. Assignment-rank means include successful assignments only;
completion and quota exhaustion are reported separately. The legacy makespan field is
maximum cumulative assignment count, not elapsed time. Row shuffling is a negative
control, not evidence that balanced recommendations are accurate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ROOT / "results" / "baselines"

# 频带口径必须与 hy_lin/metrics.py::sliced_metrics 完全一致，
# 否则 M1 的分频带结果无法和 RQ1 大表里的 L/H 列对齐。
LOW_MAX = 5      # 低频：训练样本 < 5
HIGH_MIN = 20    # 高频：训练样本 >= 20


def band_of(train_counts: np.ndarray, dev_idx: int) -> str:
    c = int(train_counts[dev_idx])
    if c < LOW_MAX:
        return "low"
    if c >= HIGH_MIN:
        return "high"
    return "mid"


def gini(x: np.ndarray) -> float:
    """基尼系数：0=完全均分，1=全部集中。用于量化工作量偏斜。"""
    x = np.asarray(x, dtype=float)
    if x.sum() <= 0:
        return float("nan")
    xs = np.sort(x[x >= 0])
    n = xs.size
    cum = np.cumsum(xs)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def entropy_share(counts: np.ndarray) -> float:
    """归一化熵：1=完全均分，0=全部集中。"""
    c = np.asarray(counts, dtype=float)
    if c.sum() <= 0:
        return float("nan")
    p = c / c.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(p)) if len(p) > 1 else 0.0)


def topk_assign(scores: np.ndarray, k: int) -> np.ndarray:
    """取每个 bug 的 top-k 开发者索引。"""
    idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    return idx


def m1_distribution(scores, labels, train_counts, k=3):
    """M1：推荐结果落在各频带的比例，以及多样性指标。"""
    recs = topk_assign(scores, k)
    band_ids = np.array([band_of(train_counts, d) for d in range(train_counts.shape[0])])
    flat = band_ids[recs.reshape(-1)]
    bands = ["low", "mid", "high"]
    share = {b: float((flat == b).mean()) for b in bands}
    # 每个开发者被推荐次数的不均衡程度
    per_dev = np.bincount(recs.reshape(-1), minlength=train_counts.shape[0])
    return {
        "share_by_band": share,
        "gini_recommended": gini(per_dev.astype(float)),
        "entropy": entropy_share(per_dev.astype(float)),
        "unique_devs_covered": int((per_dev > 0).sum()),
        "n_devs": int(train_counts.shape[0]),
    }


def m2_capacity_sim(scores, arrival_order, train_counts, capacity, n_dev=None):
    """M2：容量约束下的贪心派单。

    按保留测试文件顺序处理 bug；每个开发者最多接 capacity 个。
    贪心：取该 bug 排序最前、且未满负荷的开发者。

    这里**不能**按模型表现挑案例——派单结果完全由排序 + 容量决定，
    仿真器没有挑选的自由，这是它比案例研究可信的根本原因。
    """
    n_dev = n_dev or scores.shape[1]
    load = np.zeros(n_dev, dtype=np.int64)
    assigned = 0
    for i in arrival_order:
        row = scores[i]
        # 只在未满负荷的开发者里取最优
        avail = np.where(load < capacity)[0]
        if avail.size == 0:
            continue
        pick = avail[np.argmax(row[avail])]
        load[pick] += 1
        assigned += 1
    return {
        "makespan": int(load.max()),
        "mean_load": float(load.mean()),
        "zero_work_devs": int((load == 0).sum()),
        "gini_workload": gini(load.astype(float)),
        "zero_work_share": float((load == 0).mean()),
        "assigned": int(assigned),
        "query_count": int(len(arrival_order)),
        "completion_fraction": float(assigned / len(arrival_order)),
        "makespan_unit": "maximum cumulative assignment count, not elapsed time",
        "capacity": int(capacity),
    }


def assignment_rank(scores: np.ndarray, capacity: int) -> dict:
    """M2 增补：容量约束下的“指派位次”（替代成本）。

    按保留测试文件顺序处理 bug；对每个 bug 从排序第 1 名开始往下扫，
    跳过已满负荷的开发者，第一个未满者即被派单，其名次记为指派位次。
    含义：列表被当作替补圈使用时，平均要翻过多少个候选才能找到能接的人。
    该值越小，替补成本越低；它与准确率无关，因此不能替代 HR/MRR。
    """
    load = np.zeros(scores.shape[1], dtype=np.int64)
    ranks = []
    for i in range(scores.shape[0]):
        order = np.argsort(-scores[i], kind="stable")
        avail = np.where(load[order] < capacity)[0]
        if avail.size == 0:
            continue
        k = int(avail[0])
        ranks.append(k + 1)
        load[order[k]] += 1
    arr = np.asarray(ranks, dtype=float)
    return {"assign_rank_mean": float(arr.mean()), "assign_rank_median": float(np.median(arr)), "assign_rank_n": len(ranks), "unassigned_queries": scores.shape[0] - len(ranks)}


def negative_control(scores, seed=0):
    """阴性对照：逐行随机打乱分数，破坏模型信号但保留形状。"""
    rng = np.random.default_rng(seed)
    out = np.empty_like(scores)
    for i in range(scores.shape[0]):
        out[i] = rng.permutation(scores[i])
    return out


def _counts_from_cache(dataset: str):
    """从图缓存里取训练集频数（与结果格落盘的 train_counts 同一口径）。

    切分只由数据集本身决定（chronological split 按交付顺序切），
    与方法/编码器/超参无关，因此任意一格的缓存都能提供同一份频数。
    """
    import torch
    cache_dir = ROOT / "code" / "cache"
    for p in sorted(cache_dir.glob(f"graph_{dataset}_*.pt")):
        try:
            d = torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            continue
        tc = d.get("train_counts")
        if tc is None:
            continue
        return tc.cpu().numpy().astype(np.int64), f"训练集口径：图缓存 {p.name}"
    return None, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mf")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--capacities", default="1,3,10")
    ap.add_argument(
        "--neg-control-source",
        default="hylin",
        help="M3 阴性对照的分数源方法名。必须显式指定：早先取 methods 字典的第一个值，"
             "而 methods 来自 sorted(glob('*_test_scores.npy'))，字典序第一个恰是 cbtmf——"
             "cbtmf 一旦重跑（如 strict_v2），阴性对照数值会随之漂移，正文/回复信里的"
             "'阴性对照'就会与本次运行对不上。现固定为 hylin 并把来源写进报告，可复现。",
    )
    args = ap.parse_args()

    cell = BASELINES / args.dataset / f"seed{args.seed}"
    lab_p = cell / "lightgcn_test_labels.npy"
    if not lab_p.exists():
        raise SystemExit(f"缺少标签：{lab_p}")
    labels = np.load(lab_p)
    # 训练频带需要 train_counts。**必须用训练集口径的真值**：
    # 频带是按"该开发者在训练集里的样本数"划分的，若用测试标签频次近似，
    # 既与 RQ1 大表的 L/H 列对不齐，还会因为只覆盖测试集出现过的开发者
    # 而把 n_dev 弄小（索引越界直接崩）——曾经就这么崩过一次。
    # 同一 (数据集, 种子) 的切分与方法无关，所以任何一格落盘的
    # *_train_counts.npy 都是训练集口径的真值，直接复用即可。
    counts_p = None
    for cand in sorted(cell.glob("*_train_counts.npy")):
        counts_p = cand
        break
    if counts_p is None:
        counts_p = cell / "train_counts.npy"
    if counts_p.exists():
        train_counts = np.load(counts_p)
        counts_src = f"训练集口径：{counts_p.name}"
    else:
        # 回退：图缓存里也带着同一份 train_counts。
        # 切分只由（数据集）与 owners 决定，与方法、编码器、种子无关，
        # 所以不必等 RQ1 九格全部落盘就能做 M1/M2/M3。
        train_counts, counts_src = _counts_from_cache(args.dataset)
        if train_counts is None:
            raise SystemExit(
                f"缺少训练集频数：{cell}/*_train_counts.npy —— "
                "频带口径不能靠近似（设计 §4 M1 要求与 sliced_metrics 完全一致）")
    n_dev = len(train_counts)

    methods = {}
    for p in sorted(cell.glob("*_test_scores.npy")):
        methods[p.name.replace("_test_scores.npy", "")] = np.load(p)

    caps = [int(c) for c in args.capacities.split(",")]
    arrival = np.arange(len(labels))  # 保留文件顺序；真实时间顺序未经核验
    report = {
        "dataset": args.dataset, "seed": args.seed, "k": args.k,
        "counts_source": counts_src,
        "protocol": {
            "arrival_order": "retained test-file order; actual chronology unverified",
            "capacity": "cumulative assignments, no task completion/release model",
            "assignment_rank_denominator": "successful assignments only; failed queries reported separately",
            "completion": "full candidate access yields min(n_query,capacity*n_dev) assignments, independent of ranker",
            "load_balance": "descriptive, not a training objective or evidence of accuracy",
        },
        "methods": {},
    }
    # M3 阴性对照：分数源**显式指定**并写进报告，避免"字典序第一个方法"这类
    # 隐式依赖——否则任一方法重跑都会让阴性对照漂移，正文数字随之失效。
    src = args.neg_control_source
    if src not in methods:
        fallback = sorted(methods)
        src = fallback[0] if fallback else None
    if src is None:
        raise SystemExit("没有任何方法的分数矩阵，无法构造阴性对照")
    rng_sc = negative_control(methods[src], seed=args.seed)
    report["neg_control_source"] = src
    report["random_control"] = {
        "M1": m1_distribution(rng_sc, labels, train_counts, args.k),
    }
    # 逐方法各自的阴性对照 M1（行内打乱），用于核对"阴性对照远大于全部方法"这一断言
    report["random_control"]["M1_by_method"] = {
        name: m1_distribution(
            negative_control(sc, seed=args.seed), labels, train_counts, args.k
        )["share_by_band"]
        for name, sc in methods.items()
    }
    for cap in caps:
        m2 = m2_capacity_sim(rng_sc, arrival, train_counts, cap)
        if cap == 3:
            m2.update(assignment_rank(rng_sc, cap))
        report["random_control"].setdefault("M2", {})[str(cap)] = m2

    for name, sc in methods.items():
        entry = {"M1": m1_distribution(sc, labels, train_counts, args.k)}
        entry["M2"] = {}
        for c in caps:
            m2 = m2_capacity_sim(sc, arrival, train_counts, c)
            if c == 3:
                m2.update(assignment_rank(sc, c))
            entry["M2"][str(c)] = m2
        report["methods"][name] = entry

    out = ROOT / "results" / "operational" / f"{args.dataset}_s{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[写出] {out}")
    for name, e in report["methods"].items():
        s = e["M1"]["share_by_band"]
        print(f"  {name:>10}  low={s['low']:.3f} mid={s['mid']:.3f} high={s['high']:.3f} "
              f"gini={e['M1']['gini_recommended']:.3f}")


if __name__ == "__main__":
    main()