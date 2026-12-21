"""把文本初始化和 bug 阀接到 LightGCN 上。

text：开发者向量用训练缺陷 MiniLM 质心（PCA 到 128 维），查询用同一套投影后的本文，不再用全体训练向量的均值。
valve：在 text 的基础上，查询和训练缺陷都加上可学习的 bug 阀，只聚合文本 top-20 的训练缺陷。
图传播仍是 K=3 的无参 LightGCN，损失仍是 BPR。种子 42/43/44。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 根目录允许用 HXL_ROOT 覆盖：A800 上的路径不同（/root/autodl-tmp/Hy-LIN），
# 写死本机路径会让 RQ2/RQ3 的消融与超参完全无法在远端执行。
ROOT = Path(os.environ.get("HXL_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
sys.path.insert(0, str(ROOT / "code"))
from common import collect_cost, load_split  # noqa: E402
from hy_lin.metrics import ranking_metrics  # noqa: E402

CACHE = ROOT / "code" / "cache"
OUT = ROOT / "results" / "duty" / "transfer"


class LGCN(nn.Module):
    def __init__(self, n_bug: int, n_dev: int, dim: int = 128, layers: int = 3):
        super().__init__()
        self.E = nn.Embedding(n_bug + n_dev, dim)
        self.layers = layers
        self.n_bug = n_bug
        nn.init.normal_(self.E.weight, std=0.01)

    def prop(self, adj: torch.Tensor) -> torch.Tensor:
        state = self.E.weight
        outs = [state]
        for _ in range(self.layers):
            state = torch.sparse.mm(adj, state)
            outs.append(state)
        return torch.stack(outs).mean(0)


class BugValve(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim * 3, dim), nn.GELU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def aggregate(self, dst: torch.Tensor, src: torch.Tensor, knn: torch.Tensor) -> torch.Tensor:
        out = dst.new_empty(dst.shape)
        step = 2048
        for start in range(0, dst.size(0), step):
            end = min(start + step, dst.size(0))
            neigh = src[knn[start:end]]
            base = dst[start:end].unsqueeze(1).expand_as(neigh)
            raw = self.net(torch.cat([base, neigh, base * neigh], dim=-1)).squeeze(-1)
            weight = torch.sigmoid(raw)
            weight = weight / weight.sum(-1, keepdim=True).clamp(min=1e-6)
            out[start:end] = (weight.unsqueeze(-1) * neigh).sum(1)
        return out


def project_text(bundle: dict, dim: int = 128):
    emb = bundle["emb"].float()
    train_idx = bundle["train_idx"]
    owners = bundle["owners"]
    train_emb = emb[train_idx]
    mu = train_emb.mean(0, keepdim=True)
    centered = train_emb - mu
    _u, _s, basis = torch.pca_lowrank(centered, q=dim)
    basis = basis[:, :dim].contiguous()
    bug = centered @ basis
    n_dev = int(bundle["n_dev"])
    own = owners[train_idx].long()
    dev = bug.new_zeros(n_dev, dim)
    dev.index_add_(0, own, bug)
    counts = torch.bincount(own, minlength=n_dev).clamp(min=1).float().unsqueeze(1)
    dev = dev / counts

    def rows(idx: torch.Tensor) -> torch.Tensor:
        return (emb[idx] - mu) @ basis

    return bug, dev, rows


def main() -> None:
    dataset, seed_s, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    if mode not in {"text", "valve"}:
        raise SystemExit("mode must be text or valve")
    t0 = time.time()
    torch.manual_seed(seed_s)
    np.random.seed(seed_s)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        fraction = float(__import__("os").environ.get("HYLIN_MEM_FRACTION", "0.45"))
        torch.cuda.set_per_process_memory_fraction(fraction, 0)

    owners, _texts, _names, tr, va, te = load_split(dataset, seed_s)
    bundle = torch.load(
        CACHE / f"graph_{dataset}_minilm_s{seed_s}_kb20_kd15_centroid.pt",
        map_location="cpu", weights_only=False,
    )
    train_idx = bundle["train_idx"]
    if train_idx.numel() != len(tr) or not torch.equal(train_idx, torch.from_numpy(tr).long()):
        raise SystemExit("graph cache split does not match load_split")
    bug_init, dev_init, project_rows = project_text(bundle)
    n_bug, n_dev = bug_init.size(0), int(bundle["n_dev"])
    dim = bug_init.size(1)

    bmap = {int(b): i for i, b in enumerate(tr)}
    rows = torch.tensor([bmap[int(b)] for b in tr])
    cols = torch.tensor(owners[tr]) + n_bug
    n_all = n_bug + n_dev
    edge = torch.stack([torch.cat([rows, cols]), torch.cat([cols, rows])])
    deg = torch.bincount(edge[0], minlength=n_all).float().clamp(min=1)
    weight = 1.0 / torch.sqrt(deg[edge[0]] * deg[edge[1]])
    adj = torch.sparse_coo_tensor(edge, weight, (n_all, n_all)).coalesce().to(device)

    model = LGCN(n_bug, n_dev, dim=dim, layers=3).to(device)
    with torch.no_grad():
        model.E.weight[:n_bug].copy_(bug_init)
        model.E.weight[n_bug:].copy_(dev_init)
    valve = BugValve(dim).to(device) if mode == "valve" else None
    params = list(model.parameters()) + (list(valve.parameters()) if valve is not None else [])
    opt = torch.optim.Adam(params, lr=1e-2)
    y = torch.tensor(owners[tr], device=device)
    train_knn = bundle["train_knn"].to(device)

    for _epoch in range(epochs):
        model.train()
        if valve is not None:
            valve.train()
        state = model.prop(adj)
        bug_h, dev_h = state[:n_bug], state[n_bug:]
        used = bug_h + valve.aggregate(bug_h, bug_h, train_knn) if valve is not None else bug_h
        neg = torch.randint(0, n_dev, (n_bug,), device=device)
        pos = (used * dev_h[y]).sum(-1)
        neg_s = (used * dev_h[neg]).sum(-1)
        loss = -F.logsigmoid(pos - neg_s).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    if valve is not None:
        valve.eval()
    with torch.no_grad():
        state = model.prop(adj)
        bug_h, dev_h = state[:n_bug], state[n_bug:]
        dev_n = F.normalize(dev_h, dim=-1)

        def score_split(idx: torch.Tensor, knn: torch.Tensor) -> np.ndarray:
            query = project_rows(idx).to(device)
            if valve is not None:
                query = query + valve.aggregate(query, bug_h, knn.to(device))
            query = F.normalize(query, dim=-1)
            return (query @ dev_n.T).cpu().numpy()

        test_scores = score_split(bundle["test_idx"], bundle["test_knn"])
        val_scores = score_split(bundle["val_idx"], bundle["val_knn"])
    test_labels = owners[te]
    val_labels = owners[va]
    test_m = ranking_metrics(torch.from_numpy(test_scores), torch.from_numpy(test_labels))
    val_m = ranking_metrics(torch.from_numpy(val_scores), torch.from_numpy(val_labels))
    cost = collect_cost(t0, model)
    if valve is not None:
        cost["params"] = int(cost["params"]) + sum(p.numel() for p in valve.parameters())
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"{mode}_{dataset}_s{seed_s}"
    np.save(stem.with_name(stem.name + "_test_scores.npy"), test_scores.astype(np.float32))
    np.save(stem.with_name(stem.name + "_test_labels.npy"), test_labels.astype(np.int64))
    record = {
        "mode": mode,
        "dataset": dataset,
        "seed": seed_s,
        "epochs": epochs,
        "dim": dim,
        "layers": 3,
        "k_bug": 20,
        "query": "pca(minilm) + valve aggregate" if mode == "valve" else "pca(minilm)",
        "developer_init": "mean of pca(minilm) over training bugs",
        "test": test_m,
        "val": val_m,
        "cost": cost,
    }
    stem.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"OK transfer {mode} {dataset} s{seed_s} MRR={test_m['MRR']:.4f}", flush=True)


if __name__ == "__main__":
    main()
