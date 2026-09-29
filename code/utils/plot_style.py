# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""
科研绘图统一配置 —— 数学建模竞赛专用

用途
----
一次性解决三个翻车点：中文乱码、配色难看、出图尺寸不合论文要求。

用法
----
    from utils.plot_style import setup, PALETTE, save

    setup()                       # 应用全局样式（只需调用一次）
    fig, ax = plt.subplots()
    ax.plot(x, y, color=PALETTE[0], label="方案一")
    save(fig, "3_2", "误差随迭代收敛")   # → results/figures/fig_3_2_误差随迭代收敛.pdf

自检
----
    python plot_style.py          # 渲染样张，确认中文与配色正常
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

# ---------------------------------------------------------------- 路径

#: 项目根目录（本文件位于 code/utils/，上溯三层）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 配色
#
# 本配色经 colorblind-safe 检查器实测（OKLab ΔE，模拟 protan/deutan/tritan）：
#
#   折线图 / 柱状图（只比较相邻系列）→ 8 色全部通过
#   散点图 / 任意系列两两比较      → 仅前 3 色通过，第 4 色起失败
#                                     （黄 #eda100 ↔ 橙 #eb6834 常规视觉 ΔE 13.7 < 15 底线）
#
# 因此：**散点图、气泡图、多分类着色图最多用前 3 色**，更多类别请改用
# 标记形状（marker）区分，或拆成小倍数图（subplot 网格）。
#
# 另：青 / 黄 / 洋红三色对白底对比度 < 3:1。论文里图会缩小到半栏宽，
# 这三色**必须**配数据标签、直接标注或表格，不能只靠颜色传达信息。

PALETTE = [
    "#2a78d6",  # 1 蓝
    "#eb6834",  # 2 橙
    "#1baf7a",  # 3 青
    "#eda100",  # 4 黄
    "#e87ba4",  # 5 洋红
    "#008300",  # 6 绿
    "#4a3aa7",  # 7 紫
    "#e34948",  # 8 红
]

#: 散点图等「任意两两比较」场景下的安全上限
SCATTER_SAFE_N = 3

#: 顺序色阶（蓝，浅 → 深）：表达连续量级，如热力图、地形图、密度图
#: 用于**离散有序**类别（如分档）时，最浅不要浅于第 3 档，否则在白纸上看不见
SEQUENTIAL_BLUE = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]

#: 发散色阶（蓝 ↔ 红，中点为中性灰）：表达相对基准的偏离，如残差、增减率
#: 中点必须是灰，不能用某个彩色 —— 否则「零」看起来也像有方向
DIVERGING = ["#2a78d6", "#86b6ef", "#f0efec", "#e88a89", "#e34948"]

#: 墨色（文字与坐标轴永远用这些，不要用系列色写文字）
INK = {
    "primary":   "#0b0b0b",   # 正文、标题
    "secondary": "#52514e",   # 副标题、注释
    "muted":     "#898781",   # 坐标轴刻度标签
    "grid":      "#e1e0d9",   # 网格线（细）
    "axis":      "#c3c2b7",   # 轴线、基线
}

#: 线型与标记：黑白打印或色觉障碍时的第二重编码通道
#: 配合 PALETTE 使用 —— 颜色区分 + 形状区分，双保险
LINESTYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


# ---------------------------------------------------------------- 中文字体
#
# 按优先级排列，matplotlib 会自动选第一个存在的。
# 已实测本机 matplotlib 可识别：Noto Sans CJK JP / Noto Serif CJK JP /
# AR PL UMing CN / AR PL UKai CN。
# Noto Sans CJK JP 虽名为 JP，字体文件内含简体字形，图表使用没有问题。

CJK_FONTS = [
    "Noto Sans CJK SC",   # 若后续在 conda 环境里补装，优先用简体
    "Noto Sans CJK JP",   # 本机现成可用，黑体，最适合图表
    "Noto Serif CJK SC",
    "Noto Serif CJK JP",
    "AR PL UMing CN",     # 宋体
    "AR PL UKai CN",      # 楷体
    "WenQuanYi Micro Hei",
    "SimHei",
]


def setup(base_fontsize: float = 10.5, style: str = "paper") -> None:
    """应用全局绘图样式。

    Parameters
    ----------
    base_fontsize : float
        基准字号。半栏图约 9–10，通栏图约 10.5–12。
    style : str
        ``"paper"`` —— 论文用（白底、细网格、无上/右边框）
        ``"screen"`` —— 屏幕查看（网格更明显，字号略大）
    """
    mpl.rcParams.update({
        # --- 字体 ---
        "font.sans-serif": CJK_FONTS,
        "font.family": "sans-serif",
        "axes.unicode_minus": False,       # 负号不用 Unicode 减号，否则显示成方块

        # --- 尺寸与分辨率 ---
        "figure.figsize": (6.4, 4.0),
        "figure.dpi": 120,
        "savefig.dpi": 300,                # 论文印刷要求
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.transparent": False,

        # --- 字号 ---
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize + 1,
        "axes.labelsize": base_fontsize,
        "xtick.labelsize": base_fontsize - 1,
        "ytick.labelsize": base_fontsize - 1,
        "legend.fontsize": base_fontsize - 1,

        # --- 线条：细而清晰，论文缩小后仍可辨 ---
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "lines.solid_capstyle": "round",

        # --- 坐标轴：弱化边框，让数据成为主角 ---
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK["axis"],
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK["primary"],
        "axes.titleweight": "medium",
        "axes.prop_cycle": mpl.cycler(color=PALETTE),

        # --- 刻度 ---
        "xtick.color": INK["muted"],
        "ytick.color": INK["muted"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,

        # --- 网格：细、浅、只在数值轴 ---
        "axes.grid": True,
        "grid.color": INK["grid"],
        "grid.linewidth": 0.6,
        "grid.alpha": 1.0,
        "axes.axisbelow": True,

        # --- 图例 ---
        # 必须有不透明白底：否则曲线会从图例文字中间穿过去，论文里看着像印刷错误
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "none",
        "legend.framealpha": 0.88,
        "legend.handlelength": 1.6,
    })

    if style == "screen":
        mpl.rcParams.update({
            "figure.dpi": 140,
            "font.size": base_fontsize + 1.5,
            "grid.linewidth": 0.8,
        })


def save(fig, number: str, name: str, formats: tuple[str, ...] = ("pdf", "png")):
    """按命名规范保存图片到 ``results/figures/``。

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    number : str
        论文正文中的图号，如 ``"3_2"`` 对应「图 3-2」。直接决定文件名，
        务必与正文一致，论文手才能对号入座。
    name : str
        图片内容简述，如 ``"误差随迭代收敛"``。
    formats : tuple[str, ...]
        默认同时输出 PDF（矢量，正文用）与 PNG（预览用）。

    Returns
    -------
    list[Path]
        实际写出的文件路径。
    """
    written = []
    for ext in formats:
        path = FIGURE_DIR / f"fig_{number}_{name}.{ext}"
        fig.savefig(path, format=ext)
        written.append(path)
        print(f"  已保存  {path.relative_to(PROJECT_ROOT)}")
    return written


# ---------------------------------------------------------------- 自检

def _selftest() -> None:
    """渲染样张，肉眼确认中文与配色正常。"""
    import numpy as np
    import matplotlib.pyplot as plt

    setup()
    x = np.linspace(0, 10, 200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # 左：折线，演示 8 色 + 线型双编码
    ax = axes[0]
    for i in range(4):
        ax.plot(x, np.sin(x - i * 0.8) * np.exp(-x / 12),
                color=PALETTE[i], linestyle=LINESTYLES[i],
                marker=MARKERS[i], markevery=22,
                label=f"方案 {chr(65 + i)}")
    ax.set_title("折线图 · 颜色 + 线型双重编码")
    ax.set_xlabel("迭代次数")
    ax.set_ylabel("目标函数值")
    ax.legend(loc="upper right")

    # 右：散点，演示安全上限 3 色
    ax = axes[1]
    rng = np.random.default_rng(42)
    for i in range(SCATTER_SAFE_N):
        ax.scatter(rng.normal(i, 1, 80), rng.normal(i * 0.8, 1, 80),
                   color=PALETTE[i], marker=MARKERS[i],
                   s=28, alpha=0.85, edgecolors="white", linewidths=0.5,
                   label=f"类别 {i + 1}")
    ax.set_title(f"散点图 · 安全用色上限 {SCATTER_SAFE_N} 色")
    ax.set_xlabel("特征一")
    ax.set_ylabel("特征二")
    ax.legend(loc="upper left")

    fig.tight_layout()
    save(fig, "0_0", "绘图样式自检样张")

    print("\n自检要点（请肉眼确认）：")
    print("  1. 图中中文正常显示，没有出现方块或乱码")
    print("  2. 左图四条线可用颜色区分，也可用线型/标记区分")
    print("  3. 负号「-」正常显示（不是方块）")
    # 用 findfont 真正解析一次。
    # 直接打印 rcParams['font.sans-serif'][0] 是骗人的 —— 那一项可能
    # 根本不存在，matplotlib 会静默回退到别的字体，而打印出来的名字不变。
    from matplotlib import font_manager as fm

    resolved = fm.findfont(fm.FontProperties(family=CJK_FONTS))
    print(f"\n实际使用字体: {Path(resolved).name}")
    print(f"候选列表首项: {CJK_FONTS[0]}  （未必等于实际使用的那个）")


if __name__ == "__main__":
    _selftest()
