# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""全文技术路线图（论文第二章）。

三列 × 四行：左「研究思路」、中「研究内容」、右「研究方法」，四行对应四个问题。
配色为指定的四色（红陶 / 青绿 / 紫灰 / 米褐），每个问题一色。

用法::

    conda run --no-capture-output -n mcm python code/q0_roadmap.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from utils.plot_style import INK, save, setup  # noqa: E402


def _lighten(color: str, factor: float = 0.80):
    """朝白色混合，用作条目底色（与图 2-9、图 4-7 的"浅色 = 次级"规则一致）。"""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(color)
    return (r + (1 - r) * factor, g + (1 - g) * factor, b + (1 - b) * factor)


# 四个问题的解题主线（每问一行）
ROWS = [
    {
        "思路": "单点能力分析",
        "标签": "单点往返运输",
        "块": [
            ("安全载荷模型",
             ["节点坐标与 DEM", "航段地形净空", "爬升·巡航·下降", "航程—载荷关系", "最大安全载荷"]),
            ("不可拆货箱组批",
             ["货箱一箱一次", "载质量约束", "装载体积约束", "返航安全余量", "服务区边界约束"]),
            ("多目标组批优化",
             ["往返架次数", "总运输能耗", "累计作业时间", "返航余量灵敏度"]),
        ],
        "方法": ["DEM 净空计算", "载荷—能耗建模", "整数规划组批"],
    },
    {
        "思路": "多点调度优化",
        "标签": "多点多架次调度",
        "块": [
            ("异构运输对象",
             ["调度中心与 15 服务区", "80 个不可拆货箱", "3 类机型 / 8 架实体机",
              "共享电池周转", "航段时空网络"]),
            ("货箱组批与路线",
             ["货箱分箱组批", "服务区访问顺序", "运输机型选择", "实体机与电池匹配", "逐箱送达时刻"]),
            ("时空调度约束",
             ["载质量与体积", "返航安全余量", "共享电池 SOC", "医疗物资时限", "首批截止时间"]),
        ],
        "方法": ["时空网络建模", "ALNS + 列表调度解码", "四指标权衡"],
    },
    {
        "思路": "通信运输协同",
        "标签": "通信保障协同",
        "块": [
            ("通信物理层",
             ["链路预算与门限", "直连 / 接入 / 回传", "地形视线判定", "盲区航段识别", "候选中继站"]),
            ("链路时空状态",
             ["中继悬停位置与海拔", "通信服务时段", "连续通信判定", "SOC 与充电周转", "能源组件分配"]),
            ("联合调度决策",
             ["中继准入 · 运输滞后", "运输与中继单趟交错", "架次有序周转", "零中断校验"]),
        ],
        "方法": ["链路预算判定", "贪心最大覆盖选址", "联合多目标优化"],
    },
    {
        "思路": "分区资源配置",
        "标签": "任务分区方案",
        "块": [
            ("分区数据继承",
             ["问题三冻结调度", "固定货箱组批", "固定访问顺序", "固定任务时刻", "固定通信保障关系"]),
            ("任务分区",
             ["服务区唯一归属", "每组至少一服务区", "同架次服务区同组", "原子执行单元", "资源不跨组调配"]),
            ("资源配置比较",
             ["运输无人机数量", "共享电池数量", "中继机与能源组件", "配置规模 · 冗余", "组间工作量均衡"]),
        ],
        "方法": ["任务耦合缩并", "区间图着色核算", "全枚举 + 字典序多目标"],
    },
]


# 四个问题的配色（外框、标题条、方法条用主色，条目底色由 _lighten 生成浅色版）：
# 问题一 红陶 / 问题二 青绿 / 问题三 紫灰 / 问题四 米褐
ROW_COLORS = ["#DB432C", "#438870", "#838AAF", "#C4B797"]


def main() -> None:
    setup()
    fig, ax = plt.subplots(figsize=(15.0, 11.2))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 11.2)
    ax.axis("off")

    left_x, left_w = 0.30, 1.48
    mid_x, mid_w = 1.98, 9.20
    right_x, right_w = 11.45, 3.30
    head_y, head_h = 10.62, 0.42

    for x, w, title in ((left_x, left_w, "研究思路"), (mid_x, mid_w, "研究内容"),
                        (right_x, right_w, "研究方法")):
        ax.add_patch(Rectangle((x, head_y), w, head_h, facecolor=INK["secondary"],
                               edgecolor="none"))
        ax.text(x + w / 2, head_y + head_h / 2, title, ha="center", va="center",
                fontsize=9.5, color="white")

    top, row_h, gap = 10.28, 2.42, 0.16
    for index, row in enumerate(ROWS):
        color = ROW_COLORS[index]
        pale = _lighten(color)
        y_top = top - index * (row_h + gap)
        y_bot = y_top - row_h

        # ---- 左列：研究思路（横排文字）----
        ax.add_patch(Rectangle((left_x, y_bot + 0.32), left_w, row_h - 0.64,
                               facecolor=pale, edgecolor=color, linewidth=1.8))
        ax.text(left_x + left_w / 2, y_bot + row_h / 2, row["思路"], ha="center",
                va="center", fontsize=8.8, color=INK["primary"])

        # ---- 中列：研究内容 ----
        ax.add_patch(Rectangle((mid_x, y_bot), mid_w, row_h, facecolor="none",
                               edgecolor=color, linewidth=1.5, linestyle=(0, (6, 4))))

        # 栏目标签改为顶部的横条（原先竖排旋转 90° 不好读）
        tag_h = 0.34
        tag_top = y_bot + row_h - 0.13
        ax.add_patch(Rectangle((mid_x + 0.14, tag_top - tag_h), mid_w - 0.28, tag_h,
                               facecolor=pale, edgecolor=color, linewidth=1.1))
        ax.text(mid_x + mid_w / 2, tag_top - tag_h / 2, row["标签"], ha="center",
                va="center", fontsize=8.5, color=INK["primary"])

        # 三个内容块
        blocks = row["块"]
        bx0, bx1 = mid_x + 0.16, mid_x + mid_w - 0.16
        bgap = 0.15
        bw = (bx1 - bx0 - bgap * (len(blocks) - 1)) / len(blocks)
        title_h = 0.32
        for bidx, (btitle, items) in enumerate(blocks):
            bx = bx0 + bidx * (bw + bgap)
            by_top = tag_top - tag_h - 0.10
            ax.add_patch(Rectangle((bx, by_top - title_h), bw, title_h,
                                   facecolor=color, edgecolor="none"))
            ax.text(bx + bw / 2, by_top - title_h / 2, btitle, ha="center",
                    va="center", fontsize=8.2, color="white")

            area_top = by_top - title_h - 0.09
            columns = 2
            rows_n = (len(items) + columns - 1) // columns
            cell_w = (bw - 0.12) / columns
            cell_h = min(0.27, (area_top - y_bot - 0.14) / max(rows_n, 1))
            for iidx, item in enumerate(items):
                col, rowidx = iidx % columns, iidx // columns
                cx = bx + 0.06 + col * cell_w
                cy = area_top - (rowidx + 1) * cell_h
                ax.add_patch(Rectangle((cx, cy), cell_w - 0.05, cell_h - 0.045,
                                       facecolor=pale, edgecolor="none"))
                ax.text(cx + (cell_w - 0.05) / 2, cy + (cell_h - 0.045) / 2, item,
                        ha="center", va="center", fontsize=7.2, color=INK["primary"])

        # ---- 右列：研究方法 ----
        ax.add_patch(Rectangle((right_x, y_bot + 0.32), right_w, row_h - 0.64,
                               facecolor="none", edgecolor=color, linewidth=1.5))
        # 三条方法条必须整体落在右列外框**之内**。外框上下各内缩 0.32，可用高度
        # row_h-0.64=1.78；取条高 0.38、中心距 0.62，则三条总占高 1.62，
        # 首条中心放在 row_h-0.54 处，上下各余 0.13，不再是压线。
        for midx, method in enumerate(row["方法"]):
            my = y_bot + row_h - 0.54 - midx * 0.62
            ax.add_patch(Rectangle((right_x + 0.14, my - 0.19), right_w - 0.28, 0.38,
                                   facecolor=pale, edgecolor="none"))
            ax.text(right_x + right_w / 2, my, method, ha="center", va="center",
                    fontsize=7.8, color=INK["primary"])

        if index < len(ROWS) - 1:
            # 行间只用一个实心三角表示承接关系，不画箭杆
            cx = mid_x + mid_w / 2
            cy = y_bot - gap / 2
            ax.add_patch(Polygon([[cx - 0.105, cy + 0.055], [cx + 0.105, cy + 0.055],
                                  [cx, cy - 0.055]], closed=True,
                                 facecolor=INK["muted"], edgecolor="none"))

    save(fig, "0_1", "全文技术路线图", formats=("png",))
    plt.close(fig)


if __name__ == "__main__":
    main()
