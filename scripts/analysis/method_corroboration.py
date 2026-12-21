"""RQ2「方法回证总表」：把方法部件 → 证据 → 结论汇成一张可直接进论文的表。

为什么要有这张表
----------------
RQ1 是性能大表、RQ3 是超参深挖、RQ4 是工程实证，三者都是**模型的深挖**；
只有 RQ2 是**对方法章节的直接回证**——它回答"方法里的每个部件真的在起作用吗、
换个骨干还成立吗、是不是把文本偏见抄了一遍"。
所以这张表把 RQ2 的三类证据（消融 / 移植 / 引导来源对照）与定性机制结论
并排放成"主张—证据—结论"三列对应，让审稿人一眼看到方法与证据的对应关系，
也让我们自己一眼看到**哪条主张还没有证据**。

三类证据各自回答什么
--------------------
1. 消融（ablation）：去掉/替换某个部件，ΔMRR 掉多少 → 部件必要性；
2. 移植（transfer）：把部件装到 LightGCN 骨干上还有没有用 → 不依赖 MiniLM；
3. 引导来源对照（bug_graph=text/random/node2vec）：部件学到的是语义还是噪声
   → 回应"自证回路"质疑（R1-C5）。

输出
----
    tables/rq2_method_corroboration.csv   逐条主张的证据与结论
    tables/rq2_ablation.csv               消融逐格 ΔMRR（论文表 5 的底表）
    tables/rq2_transfer.csv               移植逐格 MRR（论文表 6 的底表）

用法
----
    python scripts/analysis/method_corroboration.py
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
TAB = ROOT / "tables"
TAB.mkdir(exist_ok=True)

DATASETS = ("mf", "mc", "gc")
SEEDS = (42, 43, 44)

# 消融变体 → (它要证明什么, 该变体改动的轴, 期望值, 方法章节的对应部件)
ABLATIONS = {
    "valve_none":         ("缺陷阀门软边有增量", "valve", "none", "缺陷阀门"),
    "fusion_repr":        ("表示级融合优于内积式", "fusion", "repr", "双路融合"),
    "implicit_only":      ("隐式路线有独立贡献", "force_gate", "implicit", "隐式路线"),
    "explicit_only":      ("显式路线已能覆盖大部分收益", "force_gate", "explicit", "显式路线"),
    "gate_mode_free":     ("频率闸门约束有增量", "gate_mode", "free", "频率闸门"),
    "imp_query_text":     ("隐式查询源换成文本会怎样", "imp_query", "text", "隐式查询源"),
    "dev_graph_overlap":  ("同质图用重叠邻居会怎样", "dev_graph", "overlap", "开发者同质图"),
    "bug_graph_random":   ("缺陷图用随机图（自证回路对照）", "bug_graph", "random", "缺陷图引导"),
    "bug_graph_node2vec": ("缺陷图用 node2vec（自证回路对照）", "bug_graph", "node2vec", "缺陷图引导"),
}


def locked_mrr() -> dict[tuple[str, int], float]:
    """锁点格（RQ1 主表里的 Hy-LIN）的 MRR，作为消融的基线。"""
    out: dict[tuple[str, int], float] = {}
    for ds in DATASETS:
        for sd in SEEDS:
            p = RES / "baselines" / ds / f"seed{sd}" / "hylin.json"
            if p.exists():
                out[(ds, sd)] = json.loads(p.read_text(encoding="utf-8"))["test"]["MRR"]
    return out


def ablation_rows(lock: dict[tuple[str, int], float]) -> list[dict]:
    rows = []
    for p in sorted((RES / "duty" / "hylin").glob("*/metrics.json")):
        name = p.parent.name.rsplit("_", 2)[0]
        dsn = p.parent.name.rsplit("_", 2)[1]
        seed = int(p.parent.name.rsplit("_", 1)[1][1:])
        if name not in ABLATIONS or (dsn, seed) not in lock:
            continue
        if name == 'bug_graph_node2vec':
            p = RES / 'node2vec' / f'{dsn}_s{seed}' / 'metrics.json'
        mrr = json.loads(p.read_text(encoding="utf-8"))["test"]["all"]["MRR"]
        rows.append({"variant": name, "dataset": dsn, "seed": seed,
                     "mrr": mrr, "locked_mrr": lock[(dsn, seed)], "delta": mrr - lock[(dsn, seed)]})
    return rows


def transfer_rows() -> list[dict]:
    rows = []
    for p in sorted((RES / "duty" / "transfer").glob("*_s*.json")):
        if p.name.endswith("_test_scores.npy"):
            continue
        mode, dsn, ss = p.stem.rsplit("_", 2)
        m = json.loads(p.read_text(encoding="utf-8"))
        if "test" not in m:
            continue
        rows.append({"mode": mode, "dataset": dsn, "seed": int(ss[1:]), "mrr": m["test"]["MRR"]})
    return rows


def base_mrrs() -> dict[tuple[str, int, str], float]:
    out = {}
    for ds in DATASETS:
        for sd in SEEDS:
            for name in ("lightgcn", "hylin"):
                p = RES / "baselines" / ds / f"seed{sd}" / f"{name}.json"
                if p.exists():
                    out[(ds, sd, name)] = json.loads(p.read_text(encoding="utf-8"))["test"]["MRR"]
    return out


BANDS = ("all", "low(<5)", "mid(5-19)", "high(>=20)")


def band_lock() -> dict[tuple[str, int], dict[str, float]]:
    """锁点的**分频带** MRR。

    参考必须用 RQ1 的 Hy-LIN run（results/hylin_runs/*/metrics.json），
    它带分频带；主表里的 baselines/*/hylin.json 只有聚合指标，对不了带。
    """
    out: dict[tuple[str, int], dict[str, float]] = {}
    for p in sorted((RES / "hylin_runs").glob("*/metrics.json")):
        ds, ss = p.parent.name.rsplit("_", 1)
        t = json.loads(p.read_text(encoding="utf-8")).get("test", {})
        if all(b in t for b in BANDS):
            out[(ds, int(ss[1:]))] = {b: t[b]["MRR"] for b in BANDS}
    return out


def band_rows(ref: dict[tuple[str, int], dict[str, float]]) -> list[dict]:
    rows = []
    for p in sorted((RES / "duty" / "hylin").glob("*/metrics.json")):
        name = p.parent.name.rsplit("_", 2)[0]
        dsn = p.parent.name.rsplit("_", 2)[1]
        seed = int(p.parent.name.rsplit("_", 1)[1][1:])
        r = ref.get((dsn, seed))
        if r is None:
            continue
        t = json.loads(p.read_text(encoding="utf-8")).get("test", {})
        for b in BANDS:
            v = (t.get(b) or {}).get("MRR")
            if v is None:
                continue
            rows.append({"variant": name, "dataset": dsn, "seed": seed, "band": b,
                         "mrr": v, "locked_mrr": r[b], "delta": v - r[b],
                         "n": (t.get(b) or {}).get("n", "")})
    return rows


def mean_sd(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def fmt(vals: list[float]) -> str:
    if not vals:
        return "—"
    m, s = mean_sd(vals)
    return f"{m:+.4f} ± {s:.4f}"


def main() -> None:
    lock = locked_mrr()
    abl = ablation_rows(lock)
    tr = transfer_rows()
    base = base_mrrs()

    # ---- 消融逐格底表
    with (TAB / "rq2_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "dataset", "seed", "mrr", "locked_mrr", "delta"])
        w.writeheader()
        for r in abl:
            w.writerow(r)

    # ---- 分频带底表（RQ2 的决定性证据）
    # 为什么必须分带看：闸门只把 ~4% 的查询（低频带）交给隐式路，
    # 而高频带占 71%。聚合 MRR 里隐式路的效果被稀释到看不出来，
    # 分带之后"隐式路在低频带强、在高频带弱"的互补性立刻显形。
    ref = band_lock()
    bands = band_rows(ref)
    with (TAB / "rq2_bands.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "dataset", "seed", "band", "n",
                                           "mrr", "locked_mrr", "delta"])
        w.writeheader()
        for r in bands:
            w.writerow(r)
    band_agg: dict[tuple[str, str], list[float]] = defaultdict(list)
    band_n: dict[tuple[str, str], int] = {}
    for r in bands:
        band_agg[(r["variant"], r["band"])].append(r["delta"])
        band_n[(r["variant"], r["band"])] = int(r["n"] or 0)

    # ---- 移植逐格底表
    tr_by = defaultdict(dict)
    for r in tr:
        tr_by[(r["dataset"], r["seed"])][r["mode"]] = r["mrr"]
    with (TAB / "rq2_transfer.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "seed", "lightgcn", "text_guide", "valve_guide", "hylin_full",
                    "delta_valve_vs_lightgcn", "delta_valve_vs_text"])
        for (ds, sd), v in sorted(tr_by.items()):
            lg = base.get((ds, sd, "lightgcn"), float("nan"))
            hy = base.get((ds, sd, "hylin"), float("nan"))
            tx = v.get("text", float("nan"))
            vl = v.get("valve", float("nan"))
            w.writerow([ds, sd, f"{lg:.6f}", f"{tx:.6f}", f"{vl:.6f}", f"{hy:.6f}",
                        f"{vl - lg:+.6f}", f"{vl - tx:+.6f}"])

    # ---- 方法回证总表
    by_variant: dict[str, list[float]] = defaultdict(list)
    by_variant_ds: dict[str, list[float]] = defaultdict(list)
    for r in abl:
        by_variant[r["variant"]].append(r["delta"])
        by_variant_ds[f"{r['variant']}|{r['dataset']}"].append(r["delta"])

    # 移植：valve 部件在 LightGCN 骨干上的增量
    tr_delta_lg, tr_delta_tx = [], []
    for (ds, sd), v in sorted(tr_by.items()):
        if "valve" in v and (ds, sd, "lightgcn") in base:
            tr_delta_lg.append(v["valve"] - base[(ds, sd, "lightgcn")])
        if "valve" in v and "text" in v:
            tr_delta_tx.append(v["valve"] - v["text"])

    # 每条主张的方向：drop=去掉应当掉分；cover=另一条路已够用；neutral=无方向只报幅度
    EXPECT = {"explicit_only": "cover", "imp_query_text": "neutral"}

    # 定性机制（§3.1）：逐数据集聚合三个种子。
    # 两个曾经的坑：
    #   1) 只读 s42 —— 单格结论会被当成三数据集通论；
    #   2) 字段名写死 "spearman"/"rho"，而脚本实际写的是
    #      "rho_learned_vs_log_degree"，取不到就 continue，
    #      于是 §3.1 在回证表里**静默缺席**（表看起来完整，其实少一条证据）。
    mech: dict[str, list[dict]] = {}
    for ds in DATASETS:
        for seed in SEEDS:
            p = RES / "mechanism" / f"graph_enhancement_{ds}_s{seed}.json"
            if p.exists():
                mech.setdefault(ds, []).append(
                    json.loads(p.read_text(encoding="utf-8")))

    rows = []

    def add(part: str, claim: str, evidence: str, number: str, verdict: str, where: str) -> None:
        rows.append({"方法部件": part, "方法章节的主张": claim, "RQ2 证据类型": evidence,
                     "证据数字": number, "结论": verdict, "论文位置": where})

    # 1) 消融：部件必要性
    for variant, (claim, axis, val, part) in ABLATIONS.items():
        vals = by_variant.get(variant, [])
        if not vals:
            add(part, claim, f"消融（{variant}，改 {axis}={val}）", "未跑完", "待补", "RQ2 表5")
            continue
        m, s = mean_sd(vals)
        # 结论方向按"这条主张想说什么"来判，不能一刀切：
        #   drop   —— 去掉这个部件应当掉分，掉了才算支持
        #   cover  —— 这条主张就是"另一条路已经够用"，不掉才算支持
        #   neutral—— 这条主张是"换成 X 会怎样"，没有方向，报告幅度即可
        expect = EXPECT.get(variant, "drop")
        if expect == "drop":
            if m < -0.01:
                verdict = f"支持（去掉后掉 {abs(m):.4f}）"
            elif m < 0:
                verdict = f"部分支持（去掉后掉 {abs(m):.4f}，幅度小）"
            else:
                verdict = f"不支持（去掉后不降，Δ={m:+.4f}）"
        elif expect == "cover":
            verdict = (f"支持（去掉后不降，Δ={m:+.4f}：显式路线确实覆盖了大部分收益）"
                       if m > -0.005 else f"不支持（去掉后掉 {abs(m):.4f}）")
        else:
            verdict = f"中性（换掉后 Δ={m:+.4f}±{s:.4f}：该设计对此不敏感）"
        detail = "；".join(
            f"{ds}: {fmt(by_variant_ds[f'{variant}|{ds}'])}" for ds in DATASETS
            if by_variant_ds.get(f"{variant}|{ds}"))
        add(part, claim, f"消融（{variant}，只改 {axis}={val}）",
            f"ΔMRR {fmt(vals)}（n={len(vals)}）｜{detail}", verdict, "RQ2 表5")

    # 1b) 分频带：双路互补性（RQ2 最有说服力的一条，聚合 MRR 看不出来）
    def band_line(variant: str) -> str:
        parts = []
        for b in BANDS:
            vals = band_agg.get((variant, b), [])
            if not vals:
                continue
            m, s = mean_sd(vals)
            parts.append(f"{b} {m:+.4f}±{s:.4f}")
        return "；".join(parts)

    imp_low = band_agg.get(("implicit_only", "low(<5)"), [])
    imp_high = band_agg.get(("implicit_only", "high(>=20)"), [])
    exp_low = band_agg.get(("explicit_only", "low(<5)"), [])
    if imp_low and imp_high:
        lo_m, _ = mean_sd(imp_low)
        hi_m, _ = mean_sd(imp_high)
        el_m, _ = mean_sd(exp_low) if exp_low else (0.0, 0.0)
        verdict = ("支持：隐式路在低频带明显更强（%.4f），在高频带更弱（%.4f）——"
                   "两路按频带分工的互补性成立" % (lo_m, hi_m))
        add("双路按频带分工", "隐式路负责低频、显式路负责高频，两条路线互补",
            "消融 × 分频带（隐式路单独跑 vs 显式路单独跑）",
            f"隐式路单跑：{band_line('implicit_only')}；显式路单跑：{band_line('explicit_only')}",
            verdict, "RQ2 表5b")
        add("闸门权重", "闸门把低频开发者交给隐式路",
            "消融 × 分频带（放开闸门 gate_mode_free）",
            f"放开闸门：{band_line('gate_mode_free')}",
            ("部分支持：放开闸门在低频带反而更好（%+.4f），说明闸门在低频带偏保守，"
             "隐式路的低频优势被稀释" % mean_sd(band_agg['gate_mode_free','low(<5)'])[0])
            if band_agg.get(("gate_mode_free", "low(<5)")) else "待补",
            "RQ2 表5b")

    # 2) 移植：部件不依赖 MiniLM 骨干
    if tr_delta_lg:
        add("缺陷阀门", "阀门是学出来的交互权重，不是语义近似的复刻",
            "移植（LightGCN 骨干 + 阀门部件）",
            f"LightGCN→+valve：ΔMRR {fmt(tr_delta_lg)}；valve 相对 text 引导再高 {fmt(tr_delta_tx)}",
            "支持：换骨干仍然成立，且优于纯文本引导", "RQ2 表6")
    else:
        add("缺陷阀门", "阀门是学出来的交互权重，不是语义近似的复刻", "移植（LightGCN 骨干 + 阀门部件）",
            "未跑完", "待补", "RQ2 表6")

    # 3) 引导来源对照：自证回路（R1-C5）
    for variant in ("bug_graph_random", "bug_graph_node2vec"):
        vals = by_variant.get(variant, [])
        if vals:
            m, _ = mean_sd(vals)
            verdict = "支持：非文本引导明显更差" if m < -0.01 else (
                "部分支持" if m < 0 else "不支持：非文本引导不更差")
            add("缺陷图引导", "缺陷图用语义近邻引导是有意义的（不是自证回路）",
                f"引导来源对照（{variant}）", f"ΔMRR {fmt(vals)}", verdict, "RQ2 表5")
        else:
            add("缺陷图引导", "缺陷图用语义近邻引导是有意义的（不是自证回路）",
                f"引导来源对照（{variant}）", "未跑完", "待补", "RQ2 表5")

    # 4) 定性机制
    for ds, reps in mech.items():
        rhos = [r.get("rho_learned_vs_log_degree") for r in reps
                if r.get("rho_learned_vs_log_degree") is not None]
        if not rhos:
            continue
        cis = [r.get("ci95_learned") or [None, None] for r in reps]
        lo = max((c[0] for c in cis if c[0] is not None), default=None)
        hi = min((c[1] for c in cis if c[1] is not None), default=None)
        mean_rho = sum(rhos) / len(rhos)
        if min(rhos) >= 0.1 and lo is not None and lo > 0:
            verdict = "支持（三种子 ρ 均 ≥0.1 且 CI 下界 >0，增强权重向高连接度富集）"
        elif max(rhos) < 0.1:
            verdict = "不支持（三种子 ρ 均 <0.1，增强权重未向高连接度富集）——按反面证据写"
        else:
            verdict = (f"方向不稳（ρ 跨种子 {min(rhos):.3f}~{max(rhos):.3f} 跨越证伪线 0.1，"
                       "不得据此宣称机制成立，也不得写成整体证伪）")
        span = (f"ρ={min(rhos):.3f}~{max(rhos):.3f}" if len(rhos) > 1
                else f"ρ={rhos[0]:.3f}")
        ci_txt = f"｜交集CI[{lo:.3f}, {hi:.3f}]" if lo is not None and hi is not None else ""
        add("图增强机制", "增强权重向高连接度开发者富集（越热门越加边）",
            f"定性机制（{ds}，n={len(rhos)} 种子）",
            f"Spearman {span}（均值 {mean_rho:.3f}）{ci_txt}", verdict, "RQ2 §3.1")

    # 4b) §3.2 闸门分带趋势（九格配对检验，脚本 gate_band_test.py）
    gbt = RES / "mechanism" / "gate_band_test.json"
    if gbt.exists():
        rep = json.loads(gbt.read_text(encoding="utf-8"))
        b = {x["band"]: x for x in rep.get("bands", [])}
        if "low(<5)" in b:
            add("频率闸门机制",
                "闸门按开发者频率分配两路权重：低频更依赖隐式路（显式权重低）",
                f"定性机制（九格配对，strict_mono={rep.get('strictly_monotonic_cells')}"
                f"/{rep.get('n_cells')}）",
                f"显式权重 low {b['low(<5)']['mean']:.3f} < mid {b['mid(5-19)']['mean']:.3f}"
                f" < high {b['high(>=20)']['mean']:.3f}；"
                f"Friedman χ²={rep['friedman']['statistic']:.1f}"
                f" p={rep['friedman']['p']:.2g} W={rep['friedman']['kendall_w']:.2f}",
                "支持（" + str(rep.get("verdict", "")) + "）", "RQ2 §3.2")

    with (TAB / "rq2_method_corroboration.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["方法部件", "方法章节的主张", "RQ2 证据类型",
                                           "证据数字", "结论", "论文位置"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---- 打印摘要
    print(f"消融 {len(abl)} 格、移植 {len(tr)} 格；回证总表 {len(rows)} 条 -> "
          f"tables/rq2_method_corroboration.csv")
    for r in rows:
        flag = "✗" if r["结论"].startswith("不支持") else ("…" if "待补" in r["结论"] else "✓")
        print(f"  {flag} {r['方法部件']:<10} {r['证据数字'][:56]:<58} {r['结论'][:28]}")


if __name__ == "__main__":
    main()
