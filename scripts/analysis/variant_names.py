"""消融 / 移植变体的**唯一命名来源**。

为什么单独建一个模块：变体名同时出现在五个地方——英文稿的变体设计表与消融图、
中文稿的"消融与移植变体设计"表与结果表、以及两封回复信。任何一处改了名而另一处
没改，就会出现"论文里叫 A、中文稿里叫 B"的硬伤。本模块把这些名字钉在一处，
其余脚本一律 import 这里。

命名原则（学术写作惯例）：
1. 主干名用**机制名**，不用代码开关名（`--valve none` 属于复现细节，不是名字）；
2. 消融用 ``w/o X``（去掉某部件），对照用 ``X (control)``（替换某部件的来源）；
3. 移植实验用 ``Backbone + Mechanism`` 结构；
4. 名字里不出现 "bug"/"dev" 这种代码层缩写，正文里统一用 report / developer；
5. 中英文各一套名字，但一一对应，保证两种语言的同一张表指向同一个变体。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    """一个变体的全部身份信息。

    key 与 tables/rq2_ablation.csv 的 variant 列一一对应，不要改。
    """

    key: str
    en: str          # 英文正文名
    short: str       # 插图轴标签用的短名
    cn: str          # 中文正文名
    switch: str      # 代码开关（复现用）
    change: str      # 改动了什么（中文）
    tests: str       # 检验什么（中文）
    tests_en: str    # 检验什么（英文）


_RAW: tuple[Variant, ...] = (
    Variant(
        key="valve_none",
        en="w/o learned valve",
        short="w/o valve",
        cn="去掉可学习阀门",
        switch="--valve none",
        change="候选边不再加权（阀门关闭，候选消息置零）",
        tests="可学习候选边是否必要",
        tests_en="whether the reweighting of candidate edges is necessary at all",
    ),
    Variant(
        key="bug_graph_random",
        en="Random candidate edges (control)",
        short="Random edges",
        cn="随机候选边（对照）",
        switch="--bug-graph random",
        change="候选图随机连边，边数不变",
        tests="起作用的是“边的内容”还是“边的数量”",
        tests_en="whether it is the semantics of the added edges that matters, not their number",
    ),
    Variant(
        key="bug_graph_node2vec",
        en="node2vec candidate edges (control)",
        short="node2vec edges",
        cn="node2vec 候选边（对照）",
        switch="--bug-graph node2vec",
        change="候选图改用 node2vec 结构向量",
        tests="引导来源是否可以互相替换",
        tests_en="whether the guidance source is interchangeable",
    ),
    Variant(
        key="fusion_repr",
        en="Representation-level fusion",
        short="Repr.-level fusion",
        cn="表示级融合",
        switch="--fusion repr",
        change="分数级 z-score 融合改为表示级加权",
        tests="两路应该在什么层级上融合",
        tests_en="at which level the two paths should be combined",
    ),
    Variant(
        key="implicit_only",
        en="Implicit path only",
        short="Implicit only",
        cn="仅隐式路",
        switch="--force-gate implicit",
        change="去掉显式路",
        tests="隐式路单独能承担多少增益",
        tests_en="how much of the gain the implicit path carries on its own",
    ),
    Variant(
        key="gate_mode_free",
        en="w/o frequency prior",
        short="Free gate",
        cn="去掉频率先验",
        switch="--gate-mode free",
        change="频率门改为自由门控",
        tests="频率先验相对自由门是否有独立贡献",
        tests_en="whether the frequency prior contributes beyond a learned gate",
    ),
    Variant(
        key="dev_graph_overlap",
        en="Overlap-based developer graph",
        short="Overlap dev-graph",
        cn="交互重叠开发者图",
        switch="--dev-graph overlap",
        change="开发者同质图由质心相似改为交互重叠",
        tests="开发者邻域该怎么构造",
        tests_en="how the developer neighbourhood is constructed",
    ),
    Variant(
        key="explicit_only",
        en="Explicit path only",
        short="Explicit only",
        cn="仅显式路",
        switch="--force-gate explicit",
        change="去掉隐式路",
        tests="显式路单独能承担多少增益",
        tests_en="how much of the gain the explicit path carries on its own",
    ),
    Variant(
        key="imp_query_text",
        en="Text-initialised implicit query",
        short="Text-init implicit",
        cn="文本初始化的隐式查询",
        switch="--imp-query text",
        change="隐式打分改用报告原文而非传播表示",
        tests="隐式路径应当对哪种表示打分",
        tests_en="which representation the implicit path scores against",
    ),
)

#: key -> Variant
ABLATION: dict[str, Variant] = {v.key: v for v in _RAW}

#: 表格与插图里的展示顺序：先机制、再对照、最后单路（与论文叙述顺序一致）
ABLATION_ORDER: tuple[str, ...] = (
    "valve_none",
    "bug_graph_random",
    "bug_graph_node2vec",
    "fusion_repr",
    "implicit_only",
    "gate_mode_free",
    "dev_graph_overlap",
    "explicit_only",
    "imp_query_text",
)

#: 完整模型（表格首行用）
FULL_MODEL = ("full", "Hy-LIN (locked configuration)", "Hy-LIN", "锁定配置下的完整模型")

#: 引导来源对照：key -> (英文名, 短名, 中文名)
GUIDANCE: dict[str, tuple[str, str, str]] = {
    "text": ("Text centroids (locked)", "Text (locked)", "文本质心（锁定）"),
    "random": ("Random edges (control)", "Random", "随机候选边（对照）"),
    "node2vec": ("node2vec embeddings (control)", "node2vec", "node2vec 结构向量（对照）"),
}

#: 移植实验：key -> (英文名, 短名, 中文名, 代码开关, 改动了什么, 检验什么)
TRANSFER: dict[str, tuple[str, str, str, str, str, str]] = {
    "lightgcn": (
        "LightGCN (baseline)", "LightGCN", "LightGCN（基线）",
        "--backbone lightgcn", "换成交互基线骨干", "移植实验的参照点",
    ),
    "lightgcn_text": (
        "LightGCN + text prior", "+ text prior", "LightGCN + 文本先验",
        "--backbone lightgcn --bug-graph text", "只加冻结文本先验",
        "检验“加文本引导”本身是否保证涨",
    ),
    "lightgcn_valve": (
        "LightGCN + learned valve", "+ valve", "LightGCN + 可学习阀门",
        "--backbone lightgcn --valve bug", "再加可学习阀门",
        "检验阀门机制是否可移植",
    ),
    "hylin": (
        "Hy-LIN (full model)", "Hy-LIN", "完整 Hy-LIN",
        "锁定配置", "换回完整模型", "量化双路与频率门控的独立贡献",
    ),
}

#: 移植实验的展示顺序
TRANSFER_ORDER: tuple[str, ...] = ("lightgcn", "lightgcn_text", "lightgcn_valve", "hylin")


def ablation_label(key: str) -> str:
    """变体的英文正文名。未知 key 原样返回，避免静默吞掉。"""
    return ABLATION[key].en if key in ABLATION else key


def ablation_short(key: str) -> str:
    """变体的插图短标签。"""
    return ABLATION[key].short if key in ABLATION else key


def ablation_label_cn(key: str) -> str:
    """变体的中文正文名。"""
    return ABLATION[key].cn if key in ABLATION else key


def ablation_switch(key: str) -> str:
    """变体对应的代码开关。"""
    return ABLATION[key].switch if key in ABLATION else ""


def ablation_semantics(key: str) -> str:
    """变体的改动语义（中文）。"""
    return ABLATION[key].change if key in ABLATION else key


def ablation_tests(key: str) -> str:
    """变体检验什么（中文）。"""
    return ABLATION[key].tests if key in ABLATION else key


def ablation_tests_en(key: str) -> str:
    """变体检验什么（英文）。"""
    return ABLATION[key].tests_en if key in ABLATION else key


def guidance_label(mode: str) -> str:
    return GUIDANCE[mode][0] if mode in GUIDANCE else mode


def guidance_short(mode: str) -> str:
    return GUIDANCE[mode][1] if mode in GUIDANCE else mode


def guidance_label_cn(mode: str) -> str:
    return GUIDANCE[mode][2] if mode in GUIDANCE else mode


def transfer_label(key: str) -> str:
    return TRANSFER[key][0] if key in TRANSFER else key


def transfer_short(key: str) -> str:
    return TRANSFER[key][1] if key in TRANSFER else key


def transfer_label_cn(key: str) -> str:
    return TRANSFER[key][2] if key in TRANSFER else key


def variant_design_table_cn() -> str:
    """中文稿的"消融与移植变体设计"表体（Markdown）。

    表号与标题由调用方决定；这里只出表体，保证变体名、代码开关与语义
    全部来自同一份注册表，不会出现"表里叫 A、正文里叫 B"。
    """
    lines = [
        "| 变体 | 代码开关 | 改动语义 | 检验目标 |",
        "|---|---|---|---|",
    ]
    for key in ABLATION_ORDER:
        lines.append(
            f"| **{ablation_label_cn(key)}** | `{ablation_switch(key)}` "
            f"| {ablation_semantics(key)} | {ablation_tests(key)} |"
        )
    for key in TRANSFER_ORDER:
        en, _short, cn, switch, change, tests = TRANSFER[key]
        lines.append(f"| **{cn}** | `{switch}` | {change} | {tests} |")
    return "\n".join(lines)


if __name__ == "__main__":
    # 自检：CSV 里出现的变体都必须在这里登记，否则拼写错误会漏到论文里
    import csv
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    seen = set()
    with (root / "tables" / "rq2_ablation.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            seen.add(row["variant"])
    missing = sorted(seen - set(ABLATION))
    extra = sorted(set(ABLATION) - seen)
    if missing:
        raise SystemExit(f"rq2_ablation.csv 里出现但未登记的变体：{missing}")
    if extra:
        raise SystemExit(f"注册表里有但 CSV 里没有的变体：{extra}")
    if len(ABLATION_ORDER) != len(ABLATION):
        raise SystemExit("ABLATION_ORDER 与注册表长度不一致")
    print(f"变体命名注册表自检通过：{len(seen)} 个消融变体 + {len(TRANSFER)} 个移植变体全部登记")
    for k in ABLATION_ORDER:
        print(f"  {k:22s} -> {ablation_label(k):36s} | {ablation_label_cn(k)}")
