"""全局绘图样式：Times New Roman + 真上下标 + 最小字号约束。

为什么要有这一份
----------------
1. 之前只有 chapter_figures.py 单独设了 Times New Roman，而 chapter_figures_extra.py
   与 rq4_tail_figure.py 只设了 dpi，实际走 matplotlib 默认字体（DejaVu Sans），
   同一篇稿子里出现了两种字体；
2. 之前字号散落在 6~10pt，印刷后偏小；
3. 之前轴标签/图内文字出现过 k_bug 这类下划线写法，那不是上下标，
   必须写成 $k_{\\mathrm{bug}}$ 这种数学式才会真正渲染成下标。

统一约定
--------
- 字体族：Times New Roman（可通过 HYLIN_TNR_DIR 指定）；
  数学式用 mathtext + STIX（与 Times 同源），下标一律 $x_{\\mathrm{name}}$；
- 正文基准 12pt；刻度/图例 ≥10pt；图内数值标注 ≥8.5pt；
- 负号用 ASCII '-'（axes.unicode_minus=False），避免字体缺字渲染成方框；
- 画布与打印分辨率：figure.dpi=200 / savefig.dpi=300。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
from matplotlib import font_manager

FONT_DIR = Path.home() / ".fonts" / "Times New Roman"
FONT_FAMILY = "Times New Roman"

#: 图内数值标注的最小字号（正文、刻度、图例另有下限）
MIN_VALUE_FONT = 9.0
#: 刻度与图例的最小字号
MIN_TICK_FONT = 10.0


def register_fonts() -> None:
    """把系统里的 Times New Roman 注册进 matplotlib（否则找不到会回退默认字体）。"""
    if not FONT_DIR.exists():
        return
    for path in FONT_DIR.glob("*.ttf"):
        try:
            font_manager.fontManager.addfont(str(path))
        except Exception:  # 坏字体文件不应中断出图
            pass


def tidy_log_axis(ax, axis: str = "y") -> None:
    """对数轴去掉次刻度标签。

    为什么：matplotlib 的对数次刻度默认写成 ``$\\mathdefault{4\\times10^{4}}$``，
    其中 ``\\mathdefault`` 会切回普通文本字体，而该字体族里没有乘号字形，
    结果**乘号被替换成假字符**（渲染时告警 "does not have a glyph for '\\times'"），
    图上会出现方框或空缺。柱状图本来也不需要次刻度标签，直接关掉最干净。
    """
    from matplotlib.ticker import NullFormatter

    if axis in ("y", "both"):
        ax.yaxis.set_minor_formatter(NullFormatter())
    if axis in ("x", "both"):
        ax.xaxis.set_minor_formatter(NullFormatter())


def apply() -> None:
    register_fonts()
    matplotlib.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.serif": [FONT_FAMILY, "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 12,
            "axes.labelsize": 12,
            "axes.titlesize": 12.5,
            "xtick.labelsize": MIN_TICK_FONT,
            "ytick.labelsize": MIN_TICK_FONT,
            "legend.fontsize": 10.5,
            "figure.titlesize": 13,
            "axes.unicode_minus": False,
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#4A4A4A",
            "axes.labelcolor": "#222222",
            "text.color": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
        }
    )


# Publication export override: the shared Times New Roman/600 dpi policy.
def apply() -> None:
    from publication_figure_style import apply as publication_apply
    publication_apply()
