"""审稿意见补充分析（不重训，只用已落盘的逐查询分数与文本质心）。

回答三类质疑：
- R2#2 / 编辑：统计显著性。逐查询配对检验（Wilcoxon 符号秩 + 配对 t），
  以及 9 格（三数据集 × 三种子）均值配对检验，含 Holm 校正。
- C15 / R2#6：硬负采样。候选池 = 金标签 ∪ 与查询文本最相似的 M 个“非金标签”开发者，
  看方法能否在相似专家里把金标签顶上去。
- 附：文本质心排序参照。

输出 tables/rq1_significance.csv、tables/rq2_hardneg.csv，并打印摘要。
"""
from __future__ import annotations

import os

import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from scipy import stats

# 根目录允许用 HXL_ROOT 覆盖：A800 上的路径不同（/root/autodl-tmp/Hy-LIN），
# 写死本机路径会让 RQ2/RQ3 的消融与超参完全无法在远端执行。
ROOT = Path(os.environ.get("HXL_ROOT", str(Path(__file__).resolve().parents[2])))
import sys

sys.path.insert(0, str(ROOT / "code"))
RES = ROOT / "results"
CACHE = ROOT / "code" / "cache"
TAB = ROOT / "tables"
TAB.mkdir(parents=True, exist_ok=True)

DATASETS = ("gc", "mc", "mf")
SEEDS = (42, 43, 44)
METHODS = ["tfidf_svm", "deeptriage", "triagerx", "lightgcn", "cbtmf", "sclbt", "hylin"]
# 可选：HXL_METHODS 只保留指定方法（预检/缺格调试用；正式出表不要设）
_env_methods = os.environ.get("HXL_METHODS")
if _env_methods:
    _keep = {m.strip() for m in _env_methods.split(",") if m.strip()}
    METHODS = [m for m in METHODS if m in _keep]
LABEL = {
    "tfidf_svm": "TF-IDF+SVM", "deeptriage": "DeepTriage", "triagerx": "TriagerX",
    "lightgcn": "LightGCN", "cbtmf": "CBT-MF", "sclbt": "SCL-BT", "hylin": "Hy-LIN",
}
HARD_MS = (5, 20)


def load_graph(dataset: str, seed: int):
    """取 kb20 锁点图，**走 prepare() 的签名校验**（理由同 chapter_figures.load_graph：
    code/cache 里还有 version-2 的随机划分旧缓存，直接 torch.load 会把旧 test_idx/质心混进来）。"""
    from hy_lin.data import prepare

    path = CACHE / f"graph_{dataset}_minilm_s{seed}_kb20_kd15_centroid.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = prepare(
        data_path=ROOT / "data" / "processed" / f"{dataset}.json",
        cache_path=path, seed=seed, k_bug=20, k_dev=15, device=device,
        encoder_key="minilm", dev_graph="centroid",
    )
    sig = bundle.get("signature") or {}
    if sig.get("version") != 3 or sig.get("split") != "chronological":
        raise RuntimeError(f"图缓存签名异常（{path.name}）：{sig}；拒绝在非时序划分的图上做统计")
    return bundle


def scores_of(method: str, dataset: str, seed: int):
    d = RES / "baselines" / dataset / f"seed{seed}"
    # 基线统一存 <method>_test_scores.npy；Hy-LIN 由 run_hylin.to_baselines 落成
    # hylin_test_scores.npy（§4.3 的口径）。两者文件名一致，直接按 method 前缀取。
    scores = np.load(d / f"{method}_test_scores.npy")
    labels = np.load(d / f"{method}_test_labels.npy")
    return scores, labels


def reciprocal_rank(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    g = scores[np.arange(len(labels)), labels]
    u = torch.rand(len(labels), generator=torch.Generator().manual_seed(12345)).numpy()
    rank = (scores > g[:, None]).sum(axis=1) + 1 + np.floor(u * (scores == g[:, None]).sum(axis=1))
    return 1.0 / rank.astype(np.float64)


def negative_order(values: np.ndarray, labels: np.ndarray, max_negatives: int) -> np.ndarray:
    """Exclude gold first, then choose negatives; equal values use stable candidate-ID order."""
    assert 0 < max_negatives < values.shape[1]
    work = np.array(values, dtype=np.float64, copy=True)
    work[np.arange(len(labels)), labels] = -np.inf
    selected = np.argsort(-work, axis=1, kind='stable')[:, :max_negatives].copy()
    assert not np.any(selected == labels[:, None])
    return selected


def exact_pool(negatives: np.ndarray, labels: np.ndarray, n_dev: int) -> np.ndarray:
    cand = np.zeros((len(labels), n_dev), dtype=bool)
    np.put_along_axis(cand, negatives, True, axis=1)
    cand[np.arange(len(labels)), labels] = True
    assert np.all(cand.sum(axis=1) == negatives.shape[1] + 1)
    return cand


def dev_centroids(bundle: dict) -> np.ndarray:
    emb = bundle["emb"].numpy().astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-8)
    train_idx = bundle["train_idx"].numpy()
    owner = bundle["owners"].numpy()[train_idx]
    n_dev = int(bundle["n_dev"])
    summed = np.zeros((n_dev, emb.shape[1]), dtype=np.float32)
    np.add.at(summed, owner, emb[train_idx])
    counts = np.bincount(owner, minlength=n_dev).clip(min=1)[:, None]
    cent = summed / counts
    cent /= np.linalg.norm(cent, axis=1, keepdims=True).clip(min=1e-8)
    return cent


def main() -> None:
    sig_rows = []
    per_query_rr: dict[tuple, np.ndarray] = {}   # (dataset, seed, method) -> rr
    cell_mrr: dict[tuple, float] = {}            # (dataset, seed, method) -> mrr
    hard_rows = []
    hard_collab_rows = []
    pool_audit = []
    text_ranker_rows = []

    for dataset in DATASETS:
        for seed in SEEDS:
            bundle = load_graph(dataset, seed)
            # 缺格（deeptriage 未跑完 gc/mc）不打断统计：只统计已落盘的方法，
            # 并把缺格名单打出来，写进表尾更醒目之前先让日志留痕。
            dd = RES / "baselines" / dataset / f"seed{seed}"
            avail = [m for m in METHODS if (dd / f"{m}_test_scores.npy").exists()
                     and (dd / f"{m}_test_labels.npy").exists()]
            miss = [m for m in METHODS if m not in avail]
            if miss:
                print(f"[skip] {dataset}/s{seed} 缺打分矩阵：{miss}")
            labels = None
            for method in avail:
                scores, m_labels = scores_of(method, dataset, seed)
                if labels is None:
                    labels = m_labels
                assert np.array_equal(labels, m_labels), f"label mismatch {method} {dataset} {seed}"
                rr = reciprocal_rank(scores, labels)
                per_query_rr[(dataset, seed, method)] = rr
                cell_mrr[(dataset, seed, method)] = float(rr.mean())

            # ---- hard-negative pools ----
            # 池 A（主，预注册 §2.3）：文本质心相似度 top-M
            # 池 B（补充，预注册 §2.3.1）：交互侧——查询的 k_bug 个训练近邻缺陷的历史负责人里
            #                             出现次数最多的 M 人（"接手过相似缺陷的人"，最容易混的合作者）
            cent = dev_centroids(bundle)
            test_idx = bundle["test_idx"].numpy()
            q = bundle["emb"].numpy()[test_idx].astype(np.float32)
            q /= np.linalg.norm(q, axis=1, keepdims=True).clip(min=1e-8)
            sims = q @ cent.T                                   # [n_test, n_dev]
            n_test, n_dev = sims.shape
            gold = labels
            gold_sim = sims[np.arange(n_test), gold]
            # 文本质心参照：直接按相似度排
            text_rr = reciprocal_rank(sims.astype(np.float64), gold)
            text_ranker_rows.append((dataset, seed, float(text_rr.mean())))

            # 交互侧候选频次矩阵：使用冻结文本近邻的训练负责人频次，不看被测模型分数（防自证）
            train_owner = bundle["owners"].numpy()[bundle["train_idx"].numpy()]
            nb_owner = train_owner[bundle["test_knn"].numpy()]     # [n_test, k_bug]
            co_counts = np.zeros((n_test, n_dev), dtype=np.int16)
            rows_idx = np.repeat(np.arange(n_test), nb_owner.shape[1])
            np.add.at(co_counts, (rows_idx, nb_owner.reshape(-1)), 1)
            text_order = negative_order(sims, gold, max(HARD_MS))
            owner_order = negative_order(co_counts, gold, max(HARD_MS))
            for M in HARD_MS:
                cand = exact_pool(text_order[:, :M], gold, n_dev)
                # 金标签在硬负池里的相对位次（越大越难）
                for method in avail:
                    scores, _ = scores_of(method, dataset, seed)
                    masked = np.where(cand, scores, -np.inf)
                    gv = scores[np.arange(n_test), gold]
                    rr = reciprocal_rank(masked, gold)
                    hard_rows.append({"dataset": dataset, "seed": seed, "method": method,
                                      "M": M, "HR1": float((rr == 1).mean()),
                                      "MRR": float(rr.mean())})
                # 文本参照在硬负池里
                masked = np.where(cand, sims, -np.inf)
                rr = reciprocal_rank(masked, gold)
                text_ranker_rows.append((dataset, seed, M, float((rr == 1).mean()), float(rr.mean())))

                # ---- 池 B：交互侧硬负（预注册 §2.3.1）----
                # 候选 = 金标签 ∪ 查询 k_bug 个训练近邻缺陷的历史负责人里出现最多的 M 人。
                # 只用训练集历史与图缓存，不用任何模型打分——池的构造与所测方法无关。
                cand_c = exact_pool(owner_order[:, :M], gold, n_dev)
                positive = np.take_along_axis(co_counts, owner_order[:, :M], axis=1) > 0
                pool_audit.append({'dataset': dataset, 'seed': seed, 'negative_count': M,
                                   'candidates_including_gold': M + 1,
                                   'minimum_text_pool_candidates': int(cand.sum(1).min()),
                                   'maximum_text_pool_candidates': int(cand.sum(1).max()),
                                   'minimum_owner_pool_candidates': int(cand_c.sum(1).min()),
                                   'maximum_owner_pool_candidates': int(cand_c.sum(1).max()),
                                   'mean_positive_count_owner_negatives': float(positive.sum(1).mean()),
                                   'mean_zero_count_padding': float((~positive).sum(1).mean()),
                                   'fraction_queries_requiring_zero_count_padding': float((~positive).any(1).mean()),
                                   'query_conditioning': 'both pools use frozen MiniLM query text; owner pool aggregates historical owners of text-neighbor reports',
                                   'tie_rule': 'candidate-ID for pool construction; fixed CPU RNG12345 for ranking ties'})
                for method in avail:
                    scores, _ = scores_of(method, dataset, seed)
                    masked = np.where(cand_c, scores, -np.inf)
                    gv = scores[np.arange(n_test), gold]
                    rr = reciprocal_rank(masked, gold)
                    hard_collab_rows.append({"dataset": dataset, "seed": seed, "method": method,
                                             "M": M, "HR1": float((rr == 1).mean()),
                                             "MRR": float(rr.mean()),
                                             "pool": int(round(float(cand_c.sum(axis=1).mean())))})

    with (TAB / "round2_hardnegative_pool_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pool_audit[0]));w.writeheader();w.writerows(pool_audit)

    # ---------- significance: per-query, per-dataset, Hy-LIN vs each baseline ----------
    for dataset in DATASETS:
        for method in METHODS:
            if method == "hylin":
                continue
            if any((dataset, s, method) not in per_query_rr for s in SEEDS):
                print(f"[skip] 显著性 {dataset} vs {method}：有种子缺打分矩阵")
                continue
            a = np.mean([per_query_rr[(dataset, s, "hylin")] for s in SEEDS], axis=0)
            b = np.mean([per_query_rr[(dataset, s, method)] for s in SEEDS], axis=0)
            diff = a - b
            wil = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            tt = stats.ttest_rel(a, b)
            sig_rows.append({
                "dataset": dataset, "compare": f"Hy-LIN vs {LABEL[method]}", "method": method,
                "n_query": int(diff.size), "dMRR": round(float(diff.mean()), 4),
                "wilcoxon_p": float(wil.pvalue), "ttest_p": float(tt.pvalue),
                "wins": round(float((diff > 0).mean()), 4),
            })
    # Holm within each dataset
    for dataset in DATASETS:
        sub = [r for r in sig_rows if r["dataset"] == dataset]
        for key in ("wilcoxon_p", "ttest_p"):
            order = sorted(range(len(sub)), key=lambda i: sub[i][key])
            m = len(sub)
            running = 0.0
            for rank, idx in enumerate(order):
                adj = min(1.0, sub[idx][key] * (m - rank))
                running = max(running, adj)
                sub[idx][key.replace("_p", "_holm")] = round(running, 6)

    # ---------- significance across 9 cells (cell mean MRR) ----------
    cell_rows = []
    for dataset in DATASETS:
        for method in METHODS:
            if method == "hylin":
                continue
            if any((dataset, s, method) not in cell_mrr for s in SEEDS):
                print(f"[skip] 9 格配对 {dataset} vs {method}：有种子缺格")
                continue
            a = np.array([cell_mrr[(dataset, s, "hylin")] for s in SEEDS])
            b = np.array([cell_mrr[(dataset, s, method)] for s in SEEDS])
            tt = stats.ttest_rel(a, b)
            cell_rows.append({"dataset": dataset, "compare": f"Hy-LIN vs {LABEL[method]}",
                              "dMRR": round(float((a - b).mean()), 4), "ttest_p": float(tt.pvalue)})

    # ---------- write ----------
    with (TAB / "rq1_significance.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sig_rows[0].keys()))
        w.writeheader()
        w.writerows(sig_rows)
    with (TAB / "rq1_significance_cells.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cell_rows[0].keys()))
        w.writeheader()
        w.writerows(cell_rows)

    agg = {}
    for dataset in DATASETS:
        for method in METHODS:
            for M in HARD_MS:
                sub = [r for r in hard_rows if r["dataset"] == dataset and r["method"] == method and r["M"] == M]
                if not sub:
                    continue  # 缺格：不写 NaN，直接跳过该方法
                agg[(dataset, method, M)] = (statistics.mean([r["HR1"] for r in sub]),
                                             statistics.mean([r["MRR"] for r in sub]))
    hard_out = []
    for dataset in DATASETS:
        for method in METHODS:
            if (dataset, method, HARD_MS[0]) not in agg:
                continue
            row = {"dataset": dataset, "method": method}
            for M in HARD_MS:
                hr, mrr = agg[(dataset, method, M)]
                row[f"HR1_M{M}"] = round(hr, 4)
                row[f"MRR_M{M}"] = round(mrr, 4)
            hard_out.append(row)
    with (TAB / "rq2_hardneg.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hard_out[0].keys()))
        w.writeheader()
        w.writerows(hard_out)

    # ---- 池 B（交互侧硬负）表 ----
    agg_c = {}
    for dataset in DATASETS:
        for method in METHODS:
            for M in HARD_MS:
                sub = [r for r in hard_collab_rows
                       if r["dataset"] == dataset and r["method"] == method and r["M"] == M]
                if not sub:
                    continue
                agg_c[(dataset, method, M)] = (statistics.mean([r["HR1"] for r in sub]),
                                               statistics.mean([r["MRR"] for r in sub]),
                                               sub[0]["pool"])
    collab_out = []
    for dataset in DATASETS:
        for method in METHODS:
            if (dataset, method, HARD_MS[0]) not in agg_c:
                continue
            row = {"dataset": dataset, "method": method}
            for M in HARD_MS:
                hr, mrr, size = agg_c[(dataset, method, M)]
                row[f"candidate_count_M{M}"] = size
                row[f"HR1_M{M}"] = round(hr, 4)
                row[f"MRR_M{M}"] = round(mrr, 4)
            collab_out.append(row)
    with (TAB / "rq2_hardneg_collab.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(collab_out[0].keys()))
        w.writeheader()
        w.writerows(collab_out)

    # text ranker agg (M None = full pool)
    tr_full = {}
    tr_pool = {}
    for r in text_ranker_rows:
        if len(r) == 3:
            tr_full.setdefault(r[0], []).append(r[2])
        else:
            tr_pool.setdefault((r[0], r[2]), []).append((r[3], r[4]))
    print("=== significance (per-query, Holm) ===")
    for r in sig_rows:
        print(f"{r['dataset']} {r['compare']:<22} dMRR {r['dMRR']:+.4f}  "
              f"wilcox_p {r['wilcoxon_p']:.2e} (holm {r['wilcoxon_holm']:.2e})  wins {r['wins']:.3f}")
    print("=== 9-cell paired t ===")
    for r in cell_rows:
        print(f"{r['dataset']} {r['compare']:<22} dMRR {r['dMRR']:+.4f}  p {r['ttest_p']:.3e}")
    print("=== hard negatives ===")
    for r in hard_out:
        print(f"{r['dataset']} {LABEL[r['method']]:<12} HR1@M5 {r['HR1_M5']:.3f} MRR@M5 {r['MRR_M5']:.3f} "
              f"HR1@M20 {r['HR1_M20']:.3f} MRR@M20 {r['MRR_M20']:.3f}")
    print("=== text-centroid ranker (full pool MRR) ===")
    for d in DATASETS:
        print(f"{d} {statistics.mean(tr_full[d]):.4f}", "  pools:",
              {M: (round(statistics.mean([x[0] for x in tr_pool[(d, M)]]), 3),
                   round(statistics.mean([x[1] for x in tr_pool[(d, M)]]), 3)) for M in HARD_MS})


if __name__ == "__main__":
    main()
