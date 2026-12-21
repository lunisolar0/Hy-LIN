"""把已经落盘的结果画成实验结果章节的图表。

不重新训练。稀疏度分档只依赖划分与金标签的训练频数，不看模型分数。
能力簇使用锁定图缓存里的开发者质心 top-15，三种子、全方法共用，不按预测结果调阈值。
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
import torch

# 根目录允许用 HXL_ROOT 覆盖：A800 上的路径不同（/root/autodl-tmp/Hy-LIN），
# 写死本机路径会让 RQ2/RQ3 的消融与超参完全无法在远端执行。
ROOT = Path(os.environ.get("HXL_ROOT", str(Path(__file__).resolve().parents[2])))
import os
import sys

sys.path.insert(0, str(ROOT / "code"))
from hy_lin.metrics import ranking_metrics  # noqa: E402
from hy_lin.model import HyLIN  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import apply as apply_figstyle  # noqa: E402  统一 Times New Roman 与字号
from figstyle import tidy_log_axis  # noqa: E402  对数轴去掉会缺字形的次刻度标签

RES = ROOT / "results"
CACHE = ROOT / "code" / "cache"
FIG = ROOT / "docs" / "figures"
TAB = ROOT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

DATASETS = ("gc", "mc", "mf")
SEEDS = (42, 43, 44)
METHODS = ["tfidf_svm", "deeptriage", "triagerx", "lightgcn", "cbtmf", "sclbt", "hylin"]
# 可选：HXL_METHODS 只保留指定方法（调试/预检用，正式出图不要设）。
_env_methods = os.environ.get("HXL_METHODS")
if _env_methods:
    _keep = {m.strip() for m in _env_methods.split(",") if m.strip()}
    METHODS = [m for m in METHODS if m in _keep]
CHART_METHODS = ["tfidf_svm", "triagerx", "lightgcn", "sclbt", "hylin"]
LABEL = {
    "tfidf_svm": "TF-IDF+SVM",
    "deeptriage": "DeepTriage",
    "triagerx": "TriagerX",
    "lightgcn": "LightGCN",
    "cbtmf": "CBT-MF",
    "sclbt": "SCL-BT",
    "hylin": "Hy-LIN",
}
FAMILY = {
    "tfidf_svm": "Text-Based",
    "deeptriage": "Text-Based",
    "triagerx": "Text-Based",
    "lightgcn": "Interaction-Based",
    "cbtmf": "Interaction-Based",
    "sclbt": "Interaction-Based",
    "hylin": "Interaction-Based",
}
COLOR = {
    "tfidf_svm": "#C47B2B",
    "deeptriage": "#4C78A8",
    "triagerx": "#8C4A6E",
    "lightgcn": "#8A8A8A",
    "cbtmf": "#2A9D8F",
    "sclbt": "#5B7F4A",
    "hylin": "#1B4F72",
}
DS_COLOR = {"gc": "#1B4F72", "mc": "#C47B2B", "mf": "#2A9D8F"}
DS_NAME = {"gc": "GC", "mc": "MC", "mf": "MF"}
INK = "#1E3A4C"


def mean_sd(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return float("nan"), float("nan")
    if len(xs) == 1:
        return xs[0], 0.0
    return statistics.mean(xs), statistics.pstdev(xs)


def fmt(mu: float, sd: float) -> str:
    if mu != mu:
        return "—"
    return f"{mu:.4f}±{sd:.4f}"


def load_catalog() -> list[dict]:
    rows = json.loads((RES / "catalog.json").read_text())
    seen: dict[tuple, dict] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        key = (row["phase"], row["variant"], row["dataset"], row["seed"])
        seen[key] = row
    return list(seen.values())


def catalog_table(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        grouped[(row["phase"], row["variant"])].append(float(row["mrr_all"]))
    out = []
    for (phase, variant), vals in sorted(grouped.items()):
        mu, sd = mean_sd(vals)
        out.append({"phase": phase, "variant": variant, "n": len(vals), "MRR": round(mu, 4), "SD": round(sd, 4)})
    path = TAB / "rq2_search.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["phase", "variant", "n", "MRR", "SD"])
        w.writeheader()
        w.writerows(out)
    return out


def choose_edges(dev_counts: np.ndarray) -> tuple[int, int, int]:
    """按开发者人数的 8:4:2:1 反指数切训练频数。切点只看人数，不看模型分数。

    频数上有大量并列（尤其是只修过 1 条的人），切点取种子 42 的经验分位，
    并列导致无法严格递减时把后一档的阈值上移 1。
    """
    c = np.sort(dev_counts.astype(np.int64))
    n = int(c.size)
    idx = [min(n, max(1, int(round(n * q)))) for q in (8 / 15, 12 / 15, 14 / 15)]
    edges = [int(c[i - 1]) for i in idx]
    for i in range(1, 3):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1
    return edges[0], edges[1], edges[2]


def bin_names(edges: tuple[int, int, int]) -> list[str]:
    a, b, c = edges
    return [f"<={a}", f"{a + 1}-{b}", f"{b + 1}-{c}", f">={c + 1}"]


def assign_bin(counts: np.ndarray, edges: tuple[int, int, int]) -> np.ndarray:
    a, b, c = edges
    out = np.empty(counts.shape[0], dtype=np.int64)
    out[counts <= a] = 0
    out[(counts > a) & (counts <= b)] = 1
    out[(counts > b) & (counts <= c)] = 2
    out[counts > c] = 3
    return out


def load_graph(dataset: str, seed: int, k_bug: int = 20, k_dev: int = 15, dev_graph: str = "centroid"):
    """取图缓存，并**强制走 prepare() 的签名校验**。

    为什么不能直接 torch.load：code/cache 里还躺着 99 个 version-2 的旧缓存
    （随机划分时代，gc test=12245 / mc 12927 / mf 2702，候选开发者 2564 人）。
    直接加载会把旧划分的 test_knn / dev_knn 混进"时序划分"的统计里，
    表现为候选覆盖率、分带图、能力簇全部建立在错误的图上——而且不会报错。
    prepare() 发现签名不符会自动重建（文本嵌入有缓存，重建只是重算 knn）。
    """
    from hy_lin.data import prepare

    path = CACHE / f"graph_{dataset}_minilm_s{seed}_kb{k_bug}_kd{k_dev}_{dev_graph}.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = prepare(
        data_path=ROOT / "data" / "processed" / f"{dataset}.json",
        cache_path=path,
        seed=seed,
        k_bug=k_bug,
        k_dev=k_dev,
        device=device,
        encoder_key="minilm",
        dev_graph=dev_graph,
    )
    sig = bundle.get("signature") or {}
    if sig.get("version") != 3 or sig.get("split") != "chronological":
        raise RuntimeError(f"图缓存签名异常（{path.name}）：{sig}；拒绝在非时序划分的图上出统计")
    return bundle


def ensure_hylin_scores(bundle: dict, dataset: str, seed: int) -> None:
    """锁定权重只做一次测试前向，补上基线脚本没落盘的分数。"""
    d = RES / "baselines" / dataset / f"seed{seed}"
    score_path = d / "hylin_test_scores.npy"
    label_path = d / "hylin_test_labels.npy"
    if score_path.exists() and label_path.exists():
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(RES / "hylin_runs" / f"{dataset}_s{seed}" / "best.pt", map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    n_dev = int(bundle["n_dev"])
    model = HyLIN(n_dev=n_dev, text_dim=384, hidden=384, n_exp=2, n_imp=2, dropout=0.1, fusion="zscore")
    model.gate_mode = "freq"
    model.valve_type = "bug"
    model.imp_query = "prop"
    model.load_state_dict(state)
    model.to(device).eval()
    train_idx = bundle["train_idx"]
    test_idx = bundle["test_idx"]
    tensors = {
        "emb": bundle["emb"][train_idx].to(device),
        "owner": bundle["owners"][train_idx].to(device),
        "knn": bundle["train_knn"].to(device),
    }
    query = {
        "emb": bundle["emb"][test_idx].to(device),
        "knn": bundle["test_knn"].to(device),
    }
    counts = bundle["train_counts"].float().to(device)
    log_freq = torch.log1p(counts)
    prior = torch.log(counts / counts.sum())
    seen = counts > 0
    with torch.no_grad():
        logits, _gate = model.encode_queries(
            tensors["emb"], tensors["owner"], tensors["knn"],
            query["emb"], query["knn"],
            bundle["dev_knn"].to(device), bundle["dev_w"].to(device), log_freq,
        )
        logits = torch.where(seen.view(1, -1), logits, torch.full_like(logits, float("-inf")))
    labels = bundle["owners"][test_idx].numpy()
    np.save(score_path, logits.float().cpu().numpy())
    np.save(label_path, labels.astype(np.int64))
    del model, logits, tensors, query
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"exported hylin scores {dataset} s{seed}", flush=True)


def scores_of(method: str, dataset: str, seed: int, bundle: dict | None = None):
    if method == "hylin":
        if bundle is None:
            raise RuntimeError("hylin scores need the graph bundle")
        ensure_hylin_scores(bundle, dataset, seed)
    d = RES / "baselines" / dataset / f"seed{seed}"
    scores = np.load(d / f"{method}_test_scores.npy")
    labels = np.load(d / f"{method}_test_labels.npy")
    return scores, labels


def mrr_of(scores: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) == 0:
        return float("nan")
    m = ranking_metrics(torch.from_numpy(scores[mask]), torch.from_numpy(labels[mask]))
    return float(m["MRR"])


def topk(scores: np.ndarray, k: int = 10) -> np.ndarray:
    # argpartition then sort within the k
    idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    part = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-part, axis=1)
    return np.take_along_axis(idx, order, axis=1)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and obj != obj:
        return None
    return obj


def _cov_ellipse(points: np.ndarray, n_std: float = 1.8):
    from matplotlib.patches import Ellipse
    mu = points.mean(axis=0)
    cov = np.cov(points, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(np.maximum(vals, 1e-8))
    return Ellipse(xy=mu, width=width, height=height, angle=theta, fill=False, ec="#B04A4A", ls="--", lw=1.1, zorder=2)


def _short_owner(email: str) -> str:
    local, _, domain = email.partition("@")
    host = domain.split(".")[0]
    text = f"{local}@{host}"
    return text if len(text) <= 22 else text[:21] + "…"


def _bbox_overlap_area(a, b) -> float:
    x0, x1 = max(a.x0, b.x0), min(a.x1, b.x1)
    y0, y1 = max(a.y0, b.y0), min(a.y1, b.y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def _place_labels_radially(fig, ax, anns, radii_pt=(13.0, 20.0, 27.0, 35.0, 44.0, 54.0), steps: int = 32,
                           passes: int = 3) -> None:
    """散点标签的贪心避让：由近及远换半径、绕圆试探方向，取与已放置标签重叠最小的位置。

    与"逐次上推"不同，这里只在固定半径的圆周上选方向，标签不会越推越远；
    近半径放不下时才放大半径。多轮（passes）重复同样的贪心，让后放的标签
    也能被先放的标签"看见"，从而收敛到互不重叠的位置。
    """
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    scale = 72.0 / fig.dpi  # 像素 -> 点（annotation 的 offset 单位是点）
    ax_bb = ax.get_window_extent(renderer)
    ax_bb = Bbox.from_bounds(ax_bb.x0 * scale, ax_bb.y0 * scale, ax_bb.width * scale, ax_bb.height * scale)
    sizes = []
    anchors = []
    from matplotlib.text import Text

    for ann in anns:
        # 只量文字：Annotation.get_window_extent 会把引线并进来，尺寸会失控
        bb = Text.get_window_extent(ann, renderer) if hasattr(ann, "arrow_patch") else ann.get_window_extent(renderer)
        sizes.append((bb.width * scale, bb.height * scale))
        px, py = ax.transData.transform(ann.xy)
        anchors.append((px * scale, py * scale))
    placed: list[Bbox] = [None] * len(anns)  # type: ignore[list-item]
    for _ in range(passes):
        for idx, ann in enumerate(anns):
            w, h = sizes[idx]
            px, py = anchors[idx]
            others = [pb for j, pb in enumerate(placed) if j != idx and pb is not None]
            best = None
            solved = False
            for radius in radii_pt:
                for k in range(steps):
                    ang = 2.0 * np.pi * k / steps + np.pi / 8.0
                    ox, oy = radius * np.cos(ang), radius * np.sin(ang)
                    box = Bbox.from_bounds(px + ox - w / 2, py + oy - h / 2, w, h)
                    outside = box.x0 < ax_bb.x0 or box.x1 > ax_bb.x1 or box.y0 < ax_bb.y0 or box.y1 > ax_bb.y1
                    overlap = sum(_bbox_overlap_area(box, pb) for pb in others)
                    # 字典序优先级：不越界 > 不压别的标签 > 半径小（重叠面积按 100 倍折算）
                    score = (1e9 if outside else 0.0) + overlap * 100.0 + radius
                    if best is None or score < best[0]:
                        best = (score, (ox, oy), box)
                    if not outside and overlap == 0.0:
                        solved = True
                        break
                if solved:
                    break
            ann.xyann = best[1]
            ann.set_ha("center")
            ann.set_va("center")
            # 引线只在标签被推开较远时才画，贴点的标签不加线（免得看着乱）
            if ann.arrow_patch is not None:
                ann.arrow_patch.set_visible(bool(best[1][0] ** 2 + best[1][1] ** 2 > 18.0 ** 2))
            placed[idx] = best[2]


def draw_reclist_panels() -> list[dict]:
    """MF 种子 42 上四条查询。灰点是全体开发者，蓝点是 top-10，红星是该缺陷。"""
    from matplotlib.lines import Line2D
    bundle = load_graph("mf", 42)
    scores, gold = scores_of("hylin", "mf", 42, bundle)
    counts = bundle["train_counts"].numpy()
    gold_n = counts[gold].astype(np.int64)
    rank = (scores > scores[np.arange(len(gold)), gold][:, None]).sum(axis=1) + 1
    picked = topk(scores, 10)
    dev_knn = bundle["dev_knn"].numpy()
    neigh = dev_knn[gold]
    n_nei = (picked[:, :, None] == neigh[:, None, :]).any(axis=2).sum(axis=1)
    slots = [
        ("T", (gold_n < 5) & (rank >= 6) & (rank <= 10)),
        ("H", (gold_n >= 20) & (rank == 2)),
        ("H", (gold_n >= 20) & (rank == 4)),
        ("T", (gold_n < 5) & (rank == 1)),
    ]
    owners_s, _ = __import__("hy_lin.data", fromlist=["load_records"]).load_records(
        ROOT / "data" / "processed" / "mf.json"
    )
    dev_names = sorted(set(owners_s))
    train_idx = bundle["train_idx"].numpy()
    train_owner = bundle["owners"].numpy()[train_idx]
    train_emb = bundle["emb"][train_idx].numpy()
    summed = np.zeros((int(bundle["n_dev"]), train_emb.shape[1]), dtype=np.float32)
    np.add.at(summed, train_owner, train_emb)
    cent = summed / np.maximum(counts[:, None], 1)
    cent = cent / np.linalg.norm(cent, axis=1, keepdims=True).clip(min=1e-8)
    test_emb = bundle["emb"][bundle["test_idx"].numpy()].numpy()

    try:
        from sklearn.manifold import TSNE
        embed = lambda mat: TSNE(
            n_components=2, perplexity=30, init="pca", random_state=42, learning_rate=200
        ).fit_transform(mat)
    except Exception:
        embed = lambda mat: _pca2(mat)

    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.55))
    records = []
    panels = []
    panel_anns: list[tuple] = []
    used_golds = set()
    for band, mask in slots:
        score = np.where(mask, n_nei.astype(np.float64), -1.0)
        for seen in used_golds:
            score[gold == seen] = -1
        if int(score.max()) < 0:
            continue
        q = int(np.flatnonzero(score == score.max())[0])
        panels.append((band, q))
        used_golds.add(int(gold[q]))
    for ax, (band, q) in zip(axes, panels):
        mat = np.vstack([cent, test_emb[q:q + 1]])
        xy = embed(mat)
        dev_xy, bug_xy = xy[:-1], xy[-1]
        top = picked[q]
        keep = np.isin(top, neigh[q]) | (top == gold[q])
        cluster = np.vstack([dev_xy[top[keep]], bug_xy[None, :]]) if keep.any() else np.vstack([dev_xy[top], bug_xy[None, :]])
        others = np.ones(dev_xy.shape[0], dtype=bool)
        others[top] = False
        ax.scatter(dev_xy[others, 0], dev_xy[others, 1], s=8, c="#D0D0D0", linewidths=0, zorder=1)
        ax.scatter(dev_xy[top, 0], dev_xy[top, 1], s=28, c="#1B4F72", zorder=3)
        ax.scatter([bug_xy[0]], [bug_xy[1]], s=70, c="#B04A4A", marker="*", zorder=4)
        if cluster.shape[0] >= 3:
            ax.add_patch(_cov_ellipse(cluster))
        labeled = set()
        anns = []
        for i, dev in enumerate(top):
            if int(dev) == int(gold[q]):
                text, color = "GOLD", "#2E7D4F"
            elif not keep[i]:
                continue
            else:
                text, color = f"#{i + 1}", "#1B4F72"
            if text in labeled:
                continue
            labeled.add(text)
            anns.append(ax.annotate(
                text, dev_xy[dev], textcoords="offset points", xytext=(3, 3),
                fontsize=8.5, color=color, zorder=5,
                # 密集 t-SNE 点位靠得太近，标签必然要往外放；用极细的引线连回原点，
                # 才不至于"标签离开点就看不出是谁"。
                arrowprops={"arrowstyle": "-", "lw": 0.5, "color": color, "shrinkA": 0, "shrinkB": 1.5},
            ))
        panel_anns.append((ax, anns))
        tag = "T" if gold_n[q] < 5 else "H"
        ax.set_title(f"bug#{q}  {_short_owner(dev_names[int(gold[q])])}\n({tag}, rank #{int(rank[q])})", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_aspect("equal", adjustable="datalim")
        records.append({"query": q, "gold": int(gold[q]), "gold_n": int(gold_n[q]), "rank": int(rank[q]), "band": tag, "neighbors_in_top10": int(n_nei[q])})
    axes[0].legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#D0D0D0", markersize=5, label="other devs"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1B4F72", markersize=6, label="top-10"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#B04A4A", markersize=9, label="bug"),
    ], frameon=True, fontsize=9.5, loc="upper right")
    fig.tight_layout()
    # 必须在 tight_layout 之后放标签：布局一变，axes 尺寸/数据坐标映射就变，
    # 之前算好的 offset 会把标签挤到一起（这就是"越避让越重叠"的根因）。
    for ax, anns in panel_anns:
        if anns:
            _place_labels_radially(fig, ax, anns)
    fig.savefig(FIG / "rq4_circle.png", bbox_inches="tight")
    plt.close(fig)
    return records


def _nudge_annotations(fig, anns) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for _ in range(24):
        fig.canvas.draw()
        boxes = [ann.get_window_extent(renderer).expanded(1.06, 1.4) for ann in anns]
        moved = False
        for i in range(len(anns)):
            for j in range(i):
                if not boxes[i].overlaps(boxes[j]):
                    continue
                upper = i if anns[i].xy[1] >= anns[j].xy[1] else j
                dx, dy = anns[upper].xyann
                anns[upper].xyann = (dx, dy + 8)
                moved = True
                break
            if moved:
                break
        if not moved:
            break


def plot_sensitivity() -> bool:
    """一次只动一个旋钮。点上标三种子均值，标签互相让开。"""
    apply_figstyle()
    root = RES / "sensitivity_grid"
    specs = [
        ("k_bug", [5, 10, 15, 20, 30, 40], r"$k_{\mathrm{bug}}$", False),
        ("k_dev", [5, 8, 10, 15, 20, 30], r"$k_{\mathrm{dev}}$", False),
        ("lr", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], "Learning rate", True),
        ("dropout", [0.0, 0.1, 0.2, 0.3, 0.5], "Dropout", False),
    ]
    lr_tick = {
        1e-4: r"$10^{-4}$",
        3e-4: r"$3\times 10^{-4}$",
        1e-3: r"$10^{-3}$",
        3e-3: r"$3\times 10^{-3}$",
        1e-2: r"$10^{-2}$",
    }
    if not root.exists():
        return False
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.7), sharey=True)
    anns = []
    rows_out = []
    any_drawn = False
    for ax, (axis, values, xlabel, logx) in zip(axes, specs):
        present = []
        for dataset, marker in zip(DATASETS, ("o", "s", "^")):
            xs, ys, ye = [], [], []
            for value in values:
                token = f"{value:.0e}" if axis == "lr" else f"{value:g}"
                vals = []
                for seed in SEEDS:
                    path = root / f"{axis}_{token}_{dataset}_s{seed}.json"
                    if path.exists():
                        vals.append(float(json.loads(path.read_text())["mrr"]))
                if len(vals) != 3:
                    continue
                mu, sd = mean_sd(vals)
                xs.append(value)
                ys.append(mu)
                ye.append(sd)
                present.append(value)
                rows_out.append({"axis": axis, "value": value, "dataset": dataset, "n": 3,
                                 "MRR": round(mu, 4), "SD": round(sd, 4)})
            if not xs:
                continue
            any_drawn = True
            ax.errorbar(xs, ys, yerr=ye, marker=marker, color=DS_COLOR[dataset],
                        label=DS_NAME[dataset], capsize=2, linewidth=1.3, markersize=5.0, zorder=3)
            # 数值标签走**固定车道 + 竖排**：gc 与 mc 放在各自曲线之上，mf 放在曲线之下。
            # 三条曲线的纵向次序在所有面板里恒为 gc > mc > mf，而 mc 与 mf 只差
            # 0.01~0.02；竖排把标签的横向占位压到 ~10pt，同一曲线相邻点不再叠字。
            # 早先用"全局避让"把标签逐次上推，mf 的标签会被推出画布（"飞起来"），已弃用。
            start = {"gc": (0, 8), "mc": (0, 8), "mf": (0, -10)}[dataset]
            va = "top" if dataset == "mf" else "bottom"
            xs_sorted = sorted(xs)
            for x, y in zip(xs, ys):
                if x == xs_sorted[0]:
                    ha = "left"
                elif x == xs_sorted[-1]:
                    ha = "right"
                else:
                    ha = "center"
                anns.append(ax.annotate(
                    f"{y:.3f}", (x, y), textcoords="offset points", xytext=start,
                    fontsize=8.5, color=DS_COLOR[dataset], ha=ha, va=va, rotation=90, zorder=4,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2, "alpha": 0.92},
                ))
        ax.set_xlabel(xlabel)
        ax.set_title(xlabel)
        ticks = sorted(set(present))
        if ticks:
            if logx:
                ax.set_xscale("log")
                tidy_log_axis(ax, "x")
            ax.set_xticks(ticks)
            if logx:
                ax.set_xticklabels([lr_tick[v] for v in ticks])
    if not any_drawn:
        plt.close(fig)
        return False
    axes[0].set_ylabel("MRR")
    ymin, ymax = axes[0].get_ylim()
    # 底部要留够竖排标签的空间（mf 的最低点 + 下方 10pt 标签），顶部留 gc 的标签
    axes[0].set_ylim(ymin - 0.040, ymax + 0.050)
    handles = [plt.Line2D([0], [0], color=DS_COLOR[d], marker={"gc": "o", "mc": "s", "mf": "^"}[d], label=DS_NAME[d]) for d in DATASETS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    fig.savefig(FIG / "rq3_sensitivity.png", bbox_inches="tight")
    plt.close(fig)
    with (TAB / "rq3_sensitivity.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["axis", "value", "dataset", "n", "MRR", "SD"])
        writer.writeheader()
        writer.writerows(rows_out)
    return True


def plot_layer_heatmap() -> bool:
    """显式层 × 隐式层。三数据集各一格，颜色是该数据集内的 MRR。

    层数范围从 run_layer_grid.LAYERS 读（唯一真相源）：
    2026-10-20 由 5×5 收窄为 4×4（Le、Li 各 1–4 层），
    这里写死 [1,2,3,4,5] 会画出一张永远填不满、还多出 5 层行的图。
    """
    root = RES / "layer_grid"
    try:
        sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
        from run_layer_grid import LAYERS as LAYER_GRID
        layers = list(LAYER_GRID)
    except Exception:
        layers = [1, 2, 3, 4]
    n = len(layers)
    if not root.exists():
        return False
    grids = {}
    for dataset in DATASETS:
        grid = np.full((n, n), np.nan)
        for i, exp in enumerate(layers):
            for j, imp in enumerate(layers):
                vals = []
                for seed in SEEDS:
                    path = root / f"{dataset}_e{exp}_i{imp}_s{seed}.json"
                    if not path.exists():
                        continue
                    vals.append(float(json.loads(path.read_text())["mrr"]))
                if len(vals) == 3:
                    grid[i, j] = statistics.mean(vals)
        if np.isnan(grid).any():
            return False
        grids[dataset] = grid
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5))
    from matplotlib.patches import Rectangle
    for ax, dataset in zip(axes, DATASETS):
        grid = grids[dataset]
        im = ax.imshow(grid, origin="lower", cmap="Blues", aspect="equal")
        ax.set_xticks(range(n), layers)
        ax.set_yticks(range(n), layers)
        ax.set_xlabel(r"$L_{\mathrm{imp}}$")
        if dataset == "gc":
            ax.set_ylabel(r"$L_{\mathrm{exp}}$")
        ax.set_title(DS_NAME[dataset])
        for i in range(n):
            for j in range(n):
                val = grid[i, j]
                color = "white" if val >= np.nanmean(grid) else INK
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9.5, color=color)
        # 锁定点 (Le, Li) = (2, 2) 画框，标出选点位置
        if 2 in layers:
            ax.add_patch(Rectangle((layers.index(2) - 0.5, layers.index(2) - 0.5), 1, 1,
                                   fill=False, edgecolor="#222222", linewidth=1.2))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG / "rq3_layers.png", bbox_inches="tight")
    plt.close(fig)
    return True


def _pca2(mat: np.ndarray) -> np.ndarray:
    x = mat - mat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:2].T


def main() -> None:
    # tables_after_remote 与 tables_when_ready 可能同时到点；两张图同时写同一批
    # PNG 会出现半张/覆盖。这里用阻塞 flock 串行化，后到的一方等前一方画完再重画。
    import fcntl
    lock_path = ROOT / "results" / "chapter_figures.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = lock_path.open("w")
    fcntl.flock(lock_file, fcntl.LOCK_EX)
    # 字体/字号统一走 figstyle（Times New Roman + 真上下标 + 不小于 10pt）
    apply_figstyle()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75)
    # 旧随机划分的 results/catalog.json 已随协议迁移下线（见 run_layer_grid.py 的说明），
    # 新协议下的探究检索记录在 results/duty/catalog.jsonl 与 decisions.jsonl。
    # 这里允许"没有 catalog"：缺了只跳过 rq2_search 表，不影响其他图（否则整条出图链死掉）。
    try:
        catalog = load_catalog()
    except FileNotFoundError:
        catalog = []
        print("[catalog] 无 results/catalog.json（旧随机划分归档产物），跳过 rq2_search 表")
    search_rows = catalog_table(catalog) if catalog else []
    summary: dict = {"search_n": len(catalog)}

    # ---------- cost from each result json (one cell, not the append-only csv) ----------
    # 代价表必须用**干净会话**测出来的 wall_s，而不是主表里的旧值。
    # 为什么：主表的代价是在共享卡上、多任务并行时采到的（实测同方法同数据集
    # 三种子最多差 2.3 倍），审稿人看到这种波动会直接质疑整张代价表。
    # 独立代价会话（scripts/baselines/cost_session.py）在安静窗口里串行重测，
    # 结果落在 results/cost_session/<method>_<ds>_s42/cost.json。
    # 协议（M5 第 6 条）：干净值**覆盖**原 cell 的代价，
    # 这样该格的"指标"与"代价"同源自洽，而不是旧指标配新代价。
    COST_SESSION = RES / "cost_session"
    COST_CLEAN = RES / "cost_clean"

    def clean_cost(method: str, dataset: str, seed: int) -> tuple[dict, str] | None:
        """取代价会话的干净代价（仅 seed 42 那一格）。

        优先级：M5 cost_clean（2026-10-21 串行独占复核）> cost_session
        （2026-10-20 单机串行基线）。两者都是单机、独占、非并发口径；
        deeptriage 的 M5 复核被有意跳过，因此回退到 cost_session。
        """
        if method == "triagerx":
            return None  # Extended validation-selected baseline has no matched quiet-window timing yet.
        options = (
            (COST_CLEAN / f"{method}_{dataset}_s42.json", "cost_clean"),
            (COST_SESSION / f"{method}_{dataset}_s42" / "cost.json", "cost_session"),
        )
        for path, tag in options:
            if not path.exists():
                continue
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            cost = obj.get("cost") or {}
            if cost.get("wall_s"):
                return cost, tag
        return None

    cost_rows = []
    for dataset in DATASETS:
        for method in METHODS:
            for seed in SEEDS:
                path = RES / "baselines" / dataset / f"seed{seed}" / f"{method}.json"
                if not path.exists():
                    # 缺格（如 deeptriage 尚未跑完 gc/mc）不应打断整条出图链：
                    # 记一行提示跳过，代价表缺该格，其余照画；等格齐了重跑即可补齐。
                    print(f"[cost] 缺 {dataset}/s{seed}/{method}.json -> 跳过该格代价")
                    continue
                obj = json.loads(path.read_text())
                cost = obj.get("cost") or {}
                src = "baseline"
                if seed == 42:
                    clean = clean_cost(method, dataset, seed)
                    if clean:
                        clean_payload, src = clean
                        if not clean_payload.get("device_tag"):
                            # M5 的 cost_clean 只写了 device_name（本机 4090），补 R 标记
                            clean_payload = {**clean_payload, "device_tag": "R"}
                        cost = {**cost, **clean_payload}
                cost_rows.append({
                    "method": method,
                    "dataset": dataset,
                    "seed": seed,
                    "wall_s": cost.get("wall_s", -1),
                    "params": cost.get("params", -1),
                    "gpu_peak_mib": cost.get("gpu_peak_mib", -1),
                    "rss_peak_gb": cost.get("rss_peak_gb", -1),
                    "MRR": obj["test"]["MRR"],
                    "cost_source": src,
                    "device_tag": cost.get("device_tag", ""),
                })
    cost_agg = []
    for dataset in DATASETS:
        for method in METHODS:
            sub = [r for r in cost_rows if r["dataset"] == dataset and r["method"] == method]
            clean = [r for r in sub if r.get("cost_source") in ("cost_session", "cost_clean")]
            def agg(key, rows):
                vals = [float(r[key]) for r in rows if r[key] is not None and float(r[key]) >= 0]
                return mean_sd(vals)
            # 代价只取安静窗口的干净会话（同一台机器、同一口径）；指标仍取三种子。
            # 把 seed43/44 的旧值混进来会把 A800/4090/5090 的耗时平均成一个无法解释的数，
            # 正是审稿人会抓的"跨机代价"漏洞。
            wall, wall_sd = agg("wall_s", clean)
            gpu, gpu_sd = agg("gpu_peak_mib", clean)
            rss, rss_sd = agg("rss_peak_gb", clean)
            params = [int(r["params"]) for r in clean if int(r["params"]) >= 0]
            mrr, mrr_sd = mean_sd([r["MRR"] for r in sub])
            clean_n = len(clean)
            cost_agg.append({
                "dataset": dataset, "method": method,
                "wall_s": round(wall, 1), "wall_sd": round(wall_sd, 1),
                "gpu_mib": round(gpu, 1), "gpu_sd": round(gpu_sd, 1),
                "rss_gb": round(rss, 2), "rss_sd": round(rss_sd, 2),
                "params": int(statistics.mean(params)) if params else -1,
                "MRR": round(mrr, 4), "MRR_sd": round(mrr_sd, 4),
                "n": len(sub),
                # 代价来自哪个设备/几次干净测量；0 表示干净会话缺失，必须先补
                "device_tag": clean[0]["device_tag"] if clean else "",
                "cost_source": clean[0]["cost_source"] if clean else "baseline",
                "n_clean_cost": clean_n,
            })
    with (TAB / "rq4_cost.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cost_agg[0].keys()))
        w.writeheader()
        w.writerows(cost_agg)

    # ---------- per-dataset metrics that need the split ----------
    sparsity = []  # method, dataset, bin, mrr list later aggregated
    bin_mass = []
    beyond_seed = []
    circle = None
    candidate_rows = []

    for dataset in DATASETS:
        bundles = {}
        for seed in SEEDS:
            bundle = load_graph(dataset, seed)
            owners = bundle["owners"].numpy()
            test_idx = bundle["test_idx"].numpy()
            gold = owners[test_idx]
            # 与基线落盘对齐
            _, labels = scores_of("hylin", dataset, seed, bundle)
            if not np.array_equal(gold, labels):
                raise SystemExit(f"split mismatch {dataset} seed {seed}")
            counts = bundle["train_counts"].numpy()
            gold_n = counts[gold].astype(np.int64)
            bundles[seed] = (bundle, gold, gold_n, counts)
        # 切点只在种子 42 的开发者人数上确定，再原样用到 43 / 44。
        edges = choose_edges(bundles[42][3])
        names = bin_names(edges)
        summary.setdefault("edges", {})[dataset] = {"edges": edges, "names": names}

        for seed in SEEDS:
            bundle, gold, gold_n, counts = bundles[seed]
            bins = assign_bin(gold_n, edges)
            dev_bins = assign_bin(counts.astype(np.int64), edges)
            for b, name in enumerate(names):
                bin_mass.append({
                    "dataset": dataset, "seed": seed, "bin": name,
                    "n_query": int((bins == b).sum()),
                    "n_dev": int((dev_bins == b).sum()),
                })
            dev_knn = bundle["dev_knn"].numpy()
            # kb5 candidate coverage, same seed
            bundle5 = load_graph(dataset, seed, k_bug=5)
            owners = bundle["owners"].numpy()
            test_idx = bundle["test_idx"].numpy()
            train_idx = bundle["train_idx"].numpy()
            train_owner = owners[train_idx]
            for k_bug, knn in ((20, bundle["test_knn"].numpy()), (5, bundle5["test_knn"].numpy())):
                cand_owner = train_owner[knn]
                hit = (cand_owner == gold[:, None]).any(axis=1)
                candidate_rows.append({
                    "dataset": dataset, "seed": seed, "k_bug": k_bug,
                    "hit": float(hit.mean()), "n": int(hit.size),
                })

            score_cache = {}
            for method in METHODS:
                try:
                    scores, labels = scores_of(method, dataset, seed, bundle)
                except FileNotFoundError:
                    # 缺格（deeptriage 未跑完 gc/mc）不打断出图：跳过该方法，其余照画。
                    print(f"[scores] 缺 {method} {dataset}/s{seed} 打分矩阵 -> 跳过")
                    continue
                if not np.array_equal(labels, gold):
                    raise SystemExit(f"label mismatch {method} {dataset} {seed}")
                score_cache[method] = scores
                if method in CHART_METHODS:
                    for b, name in enumerate(names):
                        sparsity.append({
                            "dataset": dataset, "seed": seed, "method": method, "bin": name,
                            "MRR": mrr_of(scores, labels, bins == b),
                            "n": int((bins == b).sum()),
                        })
                picked = topk(scores, 10)
                picked_n = counts[picked]
                protocol = np.where(picked_n < 5, 0, np.where(picked_n < 20, 1, 2))
                shares = [(protocol == i).mean() for i in range(3)]
                top1_n = counts[picked[:, 0]]
                neigh = dev_knn[gold]
                in_gold = (picked == gold[:, None]).any(axis=1)
                in_nei = (picked[:, :, None] == neigh[:, None, :]).any(axis=2).any(axis=1)
                missed = ~in_gold
                # 软指标增幅：金标签不在 top-10，但能力邻居在。等于 Soft@10 − HR@10。
                lift = float((in_nei & missed).mean())
                # 高频不累：金标签已是高频时，其余 top-10 里比金标签更闲的槽位比例。
                head_q = gold_n >= 20
                not_gold = picked != gold[:, None]
                head_slots = head_q[:, None] & not_gold
                if int(head_slots.sum()) == 0:
                    offload = float("nan")
                else:
                    offload = float((picked_n < gold_n[:, None])[head_slots].mean())
                # 低频有活：训练条数 <5 的人里，至少进入过一次 top-10 的比例。
                low_devs = np.flatnonzero(counts < 5)
                tail_alive = float(np.isin(low_devs, np.unique(picked)).mean()) if low_devs.size else float("nan")
                low_q = gold_n < 5
                low_hr = float(in_gold[low_q].mean()) if low_q.any() else float("nan")
                beyond_seed.append({
                    "dataset": dataset, "seed": seed, "method": method,
                    "hr10": float(in_gold.mean()),
                    "neighbor10": float(in_nei.mean()),
                    "neighbor_given_miss": float(in_nei[missed].mean()) if missed.any() else float("nan"),
                    "soft_lift": lift,
                    "offload_head": offload,
                    "tail_alive": tail_alive,
                    "low_hr10": low_hr,
                    "share_low": float(shares[0]),
                    "share_mid": float(shares[1]),
                    "share_high": float(shares[2]),
                    "median_top1": float(np.median(top1_n)),
                    "coverage": float(len(np.unique(picked)) / counts.shape[0]),
                    "picked_n": counts[np.argsort(-scores, axis=1)[:, 0]],
                })
                if dataset == "mf" and seed == 42 and method == "hylin" and circle is None:
                    # 金标签不在首位、但 top-10 里能力邻居最多的一条低频查询
                    rank = (scores > scores[np.arange(len(gold)), gold][:, None]).sum(axis=1) + 1
                    n_nei = (picked[:, :, None] == neigh[:, None, :]).any(axis=2).sum(axis=1)
                    eligible = (rank > 1) & (rank <= 10) & (gold_n < 5) & (n_nei >= 2)
                    if eligible.any():
                        score_q = n_nei + 0.01 * (10 - rank)
                        q = int(np.argmax(np.where(eligible, score_q, -1)))
                        circle = {
                            "dataset": dataset, "seed": seed, "query": q,
                            "gold": int(gold[q]), "gold_n": int(gold_n[q]), "rank": int(rank[q]),
                            "top": picked[q].tolist(),
                            "top_n": picked_n[q].tolist(),
                            "is_neighbor": np.isin(picked[q], neigh[q]).tolist(),
                            "is_gold": (picked[q] == gold[q]).tolist(),
                        }
        # free large bundles
        del bundles

    # aggregate sparsity
    spar_agg = []
    keys = {(r["dataset"], r["method"], r["bin"]) for r in sparsity}
    for dataset, method, bname in sorted(keys):
        sub = [r for r in sparsity if r["dataset"] == dataset and r["method"] == method and r["bin"] == bname]
        mu, sd = mean_sd([r["MRR"] for r in sub])
        n_mu, n_sd = mean_sd([r["n"] for r in sub])
        spar_agg.append({
            "dataset": dataset, "method": method, "bin": bname,
            "MRR": round(mu, 4), "SD": round(sd, 4),
            "n": round(n_mu, 1), "n_sd": round(n_sd, 1),
        })
    with (TAB / "rq1_sparsity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(spar_agg[0].keys()))
        w.writeheader()
        w.writerows(spar_agg)

    mass_agg = []
    for dataset in DATASETS:
        names = summary["edges"][dataset]["names"]
        for bname in names:
            qsub = [r["n_query"] for r in bin_mass if r["dataset"] == dataset and r["bin"] == bname]
            dsub = [r["n_dev"] for r in bin_mass if r["dataset"] == dataset and r["bin"] == bname]
            q_mu, q_sd = mean_sd(qsub)
            d_mu, d_sd = mean_sd(dsub)
            mass_agg.append({
                "dataset": dataset, "bin": bname,
                "n_query": round(q_mu, 1), "n_query_sd": round(q_sd, 1),
                "n_dev": round(d_mu, 1), "n_dev_sd": round(d_sd, 1),
            })
    summary["bin_mass"] = mass_agg

    cand_agg = []
    for dataset in DATASETS:
        for k_bug in (5, 20):
            sub = [r["hit"] for r in candidate_rows if r["dataset"] == dataset and r["k_bug"] == k_bug]
            mu, sd = mean_sd(sub)
            cand_agg.append({"dataset": dataset, "k_bug": k_bug, "hit": round(mu, 4), "sd": round(sd, 4)})
    with (TAB / "rq2_candidate_hit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cand_agg[0].keys()))
        w.writeheader()
        w.writerows(cand_agg)

    beyond_agg = []
    violin = {dataset: {} for dataset in DATASETS}
    for dataset in DATASETS:
        for method in METHODS:
            sub = [r for r in beyond_seed if r["dataset"] == dataset and r["method"] == method]
            if not sub:
                # 缺格（如 deeptriage 未跑完）：跳过，避免 np.concatenate([]) 整条链崩掉
                print(f"[beyond] 缺 {method} {dataset} -> 跳过")
                continue
            row = {"dataset": dataset, "method": method, "n": len(sub)}
            for key in ("hr10", "neighbor10", "neighbor_given_miss", "soft_lift", "offload_head", "tail_alive", "low_hr10", "share_low", "share_mid", "share_high", "median_top1", "coverage"):
                mu, sd = mean_sd([r[key] for r in sub])
                row[key] = round(mu, 4)
                row[key + "_sd"] = round(sd, 4)
            beyond_agg.append(row)
            violin[dataset][method] = np.concatenate([r["picked_n"] for r in sub])
    # drop bulky arrays from beyond_seed before json
    with (TAB / "rq4_beyond.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(beyond_agg[0].keys()))
        w.writeheader()
        w.writerows(beyond_agg)

    # ---------- gate curve from locked checkpoints ----------
    xs = np.arange(1, 81)
    logf = np.log1p(xs)
    gate_curves = []
    gate_params = []
    for dataset in DATASETS:
        for seed in SEEDS:
            ckpt = torch.load(RES / "hylin_runs" / f"{dataset}_s{seed}" / "best.pt", map_location="cpu", weights_only=False)
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            w = float(state["freq_w"])
            b = float(state["freq_b"])
            gate_params.append({"dataset": dataset, "seed": seed, "freq_w": round(w, 4), "freq_b": round(b, 4)})
            gate_curves.append(1 / (1 + np.exp(-(w * logf + b))))
    gate_mat = np.vstack(gate_curves)

    # ---------- one learned-valve snapshot, MF seed 42, tail query ----------
    valve_case = None
    if circle is not None:
        bundle = load_graph("mf", 42)
        ckpt = torch.load(RES / "hylin_runs" / "mf_s42" / "best.pt", map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model = HyLIN(n_dev=int(bundle["n_dev"]), text_dim=384, hidden=384, n_exp=2, n_imp=2, dropout=0.1, fusion="zscore")
        model.gate_mode = "freq"
        model.valve_type = "bug"
        model.load_state_dict(state)
        model.eval()
        q = circle["query"]
        with torch.no_grad():
            h_train = model.project_bugs(bundle["emb"][bundle["train_idx"]])
            h_q = model.project_bugs(bundle["emb"][bundle["test_idx"][q:q + 1]])
            knn = bundle["test_knn"][q:q + 1]
            weights = model.valve_weights(h_q, h_train, knn).numpy()[0]
        owners = bundle["owners"].numpy()
        train_owner = owners[bundle["train_idx"].numpy()]
        cand_dev = train_owner[bundle["test_knn"][q].numpy()]
        counts = bundle["train_counts"].numpy()
        gold = circle["gold"]
        neigh = set(bundle["dev_knn"][gold].tolist())
        valve_case = {
            "query": q,
            "gold_n": circle["gold_n"],
            "weights": [round(float(x), 4) for x in weights],
            "cand_n": [int(counts[d]) for d in cand_dev],
            "role": [
                "gold" if int(d) == gold else ("neighbor" if int(d) in neigh else "other")
                for d in cand_dev
            ],
        }
        uniform = float(1 / len(weights))
        valve_case["max"] = round(float(weights.max()), 4)
        valve_case["uniform"] = round(uniform, 4)
        valve_case["mass_gold"] = round(float(weights[np.array(valve_case["role"]) == "gold"].sum()), 4)
        valve_case["mass_neighbor"] = round(float(weights[np.array(valve_case["role"]) == "neighbor"].sum()), 4)
        valve_case["mass_other"] = round(float(weights[np.array(valve_case["role"]) == "other"].sum()), 4)

    # ===================== plots =====================
    # RQ1 sparsity
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))
    legend_handles = None
    for ax, dataset in zip(axes, DATASETS):
        names = summary["edges"][dataset]["names"]
        x = np.arange(len(names))
        ns = [next(r["n_dev"] for r in mass_agg if r["dataset"] == dataset and r["bin"] == b) for b in names]
        bar = ax.bar(x, ns, width=0.62, color="#E6E6E6", edgecolor="#B0B0B0", linewidth=0.4, zorder=1, label="Developers")
        ax2 = ax.twinx()
        lines = []
        for method in CHART_METHODS:
            ys, yerr = [], []
            for bname in names:
                hit = [r for r in spar_agg if r["dataset"] == dataset and r["method"] == method and r["bin"] == bname][0]
                ys.append(hit["MRR"])
                yerr.append(hit["SD"])
            lines.append(ax2.errorbar(
                x, ys, yerr=yerr, marker="o", markersize=4.5, color=COLOR[method],
                label=LABEL[method], capsize=2, linewidth=1.4, zorder=3,
            ))
        ax2.set_ylim(0, 0.7)
        ax2.spines["top"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_title(DS_NAME[dataset])
        ax.set_xlabel("Gold developer training count")
        if dataset == "gc":
            ax.set_ylabel("Developers")
        if dataset == "mf":
            ax2.set_ylabel("MRR")
        if legend_handles is None:
            legend_handles = [bar] + lines
    fig.legend(legend_handles, ["Developers"] + [LABEL[m] for m in CHART_METHODS],
               loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(FIG / "rq1_sparsity.png", bbox_inches="tight")
    plt.close(fig)

    # RQ2 candidate hit
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    x = np.arange(len(DATASETS))
    for i, k_bug in enumerate((5, 20)):
        ys = [next(r["hit"] for r in cand_agg if r["dataset"] == d and r["k_bug"] == k_bug) for d in DATASETS]
        yerr = [next(r["sd"] for r in cand_agg if r["dataset"] == d and r["k_bug"] == k_bug) for d in DATASETS]
        ax.bar(x + (i - 0.5) * 0.36, ys, 0.36, yerr=yerr, capsize=2,
               color=["#C5D0D8", "#1B4F72"][i], label=rf"$k_{{\mathrm{{bug}}}} = {k_bug}$")
    ax.set_xticks(x)
    ax.set_xticklabels([DS_NAME[d] for d in DATASETS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of test queries")
    ax.set_title("Gold owner appears in the text-neighbor candidate pool")
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "rq2_candidate_hit.png", bbox_inches="tight")
    plt.close(fig)

    # RQ2 gate
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for curve in gate_mat:
        ax.plot(xs, curve, color="#8FB4D0", alpha=0.55, linewidth=1)
    ax.plot(xs, gate_mat.mean(axis=0), color="#1B4F72", linewidth=2, label="Mean of 9 locked runs")
    ax.axhline(0.5, color="#888888", linewidth=0.8, linestyle="--", label="Equal mix")
    ax.set_xlabel("Developer training count")
    ax.set_ylabel("Explicit-path gate")
    ax.set_ylim(0, 1)
    ax.set_title("Frequency gate at the locked checkpoint")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "rq2_gate.png", bbox_inches="tight")
    plt.close(fig)

    # RQ2 valve snapshot
    if valve_case is not None:
        fig, ax = plt.subplots(figsize=(6.4, 3.3))
        role_color = {"gold": "#1B4F72", "neighbor": "#2A9D8F", "other": "#E0E0E0"}
        xs_v = np.arange(1, len(valve_case["weights"]) + 1)
        ax.bar(xs_v, valve_case["weights"], color=[role_color[r] for r in valve_case["role"]])
        ax.axhline(valve_case["uniform"], color="#888888", linestyle="--", linewidth=0.8, label="Uniform")
        ax.set_xlabel("Text-neighbor candidate (MF, seed 42, one tail query)")
        ax.set_ylabel("Learned valve weight")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_title("Bug-valve weights on one low-frequency query")
        from matplotlib.patches import Patch
        ax.legend(handles=[
            Patch(facecolor=role_color["gold"], label="Owned by gold"),
            Patch(facecolor=role_color["neighbor"], label="Owned by centroid neighbor"),
            Patch(facecolor=role_color["other"], label="Other owner"),
            plt.Line2D([0], [0], color="#888888", linestyle="--", label="Uniform 1/20"),
        ], frameon=False, fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / "rq2_valve_case.png", bbox_inches="tight")
        plt.close(fig)

    plot_sensitivity()
    plot_layer_heatmap()

    # explicit depth at locked interaction (bug__exp*)
    depth_rows = []
    for variant, depth in (("bug__exp1", 1), ("bug__exp2", 2), ("bug__exp3", 3)):
        for dataset in DATASETS:
            sub = [r for r in catalog if r["phase"] == "interact_valve_prop" and r["variant"] == variant and r["dataset"] == dataset]
            if not sub:
                continue
            mu, sd = mean_sd([float(r["mrr_all"]) for r in sub])
            depth_rows.append({"variant": variant, "exp_layers": depth, "dataset": dataset, "n": len(sub),
                               "MRR": round(mu, 4), "SD": round(sd, 4)})
    summary["exp_depth"] = depth_rows

    # RQ4 cost scatter
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.9), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        for method in METHODS:
            row = next(r for r in cost_agg if r["dataset"] == dataset and r["method"] == method)
            # 缺 deeptriage 等格时 wall/gpu 是 NaN；scatter 的 size=NaN 会让
            # matplotlib 在 savefig 时抛 "need at least one array to concatenate"。
            if not (np.isfinite(row["wall_s"]) and np.isfinite(row["gpu_mib"])):
                continue
            ax.scatter(row["wall_s"], row["gpu_mib"], s=55 + 430 * row["MRR"], color=COLOR[method],
                       edgecolor="white", linewidth=0.7, zorder=3 if method == "hylin" else 2)
        ax.set_xscale("log")
        tidy_log_axis(ax, "x")
        ax.set_title(DS_NAME[dataset])
        ax.set_xlabel("Train wall time (s, log)")
        if dataset == "gc":
            ax.set_ylabel("Peak GPU memory (MiB)")
    # 方法名不再逐点标注（7 个方法挤在一起必然互相遮挡），改由顶部图例统一说明；
    # 点的大小编码 MRR，另加一个尺寸图例给出量级参照。
    method_handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=9,
               markerfacecolor=COLOR[m], markeredgecolor="white", label=LABEL[m])
        for m in METHODS if m != "triagerx"
    ]
    fig.legend(handles=method_handles, loc="upper left", ncol=4, frameon=False,
               bbox_to_anchor=(0.02, 1.055), fontsize=10)
    mrr_vals = [float(r["MRR"]) for r in cost_agg if np.isfinite(r["MRR"])]
    if mrr_vals:
        picks = sorted({round(float(np.percentile(mrr_vals, p)), 2) for p in (15, 50, 90)})
        size_handles = [
            Line2D([0], [0], marker="o", linestyle="", color="#8A8A8A",
                   markersize=float(np.sqrt(55 + 430 * v)), label=f"{v:.2f}")
            for v in picks
        ]
        fig.legend(handles=size_handles, loc="upper right", ncol=3, frameon=False,
                   title="MRR (bubble area)", title_fontsize=9.5,
                   bbox_to_anchor=(0.99, 1.075), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "rq4_cost.png", bbox_inches="tight")
    plt.close(fig)


    # violin, one panel per dataset
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        # 只画有数据的列：缺格（deeptriage 未跑完）时不要把空数组塞进 violinplot
        present = [m for m in METHODS if m in violin[dataset] and violin[dataset][m].size]
        data = [np.log1p(violin[dataset][m]) for m in present]
        parts = ax.violinplot(data, showmedians=True, showextrema=False)
        for body, method in zip(parts["bodies"], present):
            body.set_facecolor(COLOR[method])
            body.set_edgecolor("#333333")
            body.set_alpha(0.85)
            body.set_linewidth(0.4)
        parts["cmedians"].set_color("#222222")
        ax.set_xticks(np.arange(1, len(present) + 1))
        ax.set_xticklabels([LABEL[m] for m in present], rotation=40, ha="right", fontsize=10)
        ax.set_title(DS_NAME[dataset])
        if dataset == "gc":
            ax.set_ylabel("log(1 + training count)")
    fig.tight_layout()
    fig.savefig(FIG / "rq4_violin.png", bbox_inches="tight")
    plt.close(fig)

    # 四条推荐名单：开发者质心与该缺陷做同一次 t-SNE。红圈只圈金标签及其质心邻居里进入 top-10 的人。
    summary["reclist"] = draw_reclist_panels()

    # json summary without huge arrays
    summary["cost"] = cost_agg
    summary["sparsity"] = spar_agg
    summary["candidate"] = cand_agg
    summary["beyond"] = beyond_agg
    summary["gate_params"] = gate_params
    summary["gate_at_1"] = round(float(gate_mat[:, 0].mean()), 4)
    summary["gate_at_20"] = round(float(gate_mat[:, 19].mean()), 4)
    summary["circle"] = {k: circle[k] for k in circle} if circle else None
    summary["valve_case"] = valve_case
    summary["search"] = search_rows
    (TAB / "chapter_summary.json").write_text(
        json.dumps(_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote figures to", FIG)
    print("edges", json.dumps(summary["edges"]))
    print("candidate", cand_agg)
    print("circle", summary["circle"])
    print("valve", {k: valve_case[k] for k in ("max", "uniform", "mass_gold", "mass_neighbor", "mass_other")} if valve_case else None)


if __name__ == "__main__":
    main()
