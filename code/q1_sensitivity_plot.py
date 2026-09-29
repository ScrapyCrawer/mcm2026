# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""问题一返航安全余量敏感性图。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from utils.plot_style import PALETTE, save, setup

TABLE_PATH = PROJECT_ROOT / "results" / "tables" / "q1_sensitivity_summary.csv"


def main() -> None:
    data = pd.read_csv(TABLE_PATH)
    data["余量百分比"] = data["返航安全余量"] * 100
    feasible = data[data["是否可行"]].copy()
    infeasible = data[~data["是否可行"]].copy()

    setup(base_fontsize=10.5, style="paper")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    metrics = [
        ("总架次", "总架次", "架次"),
        ("总能耗_kWh", "总能耗", "kWh"),
        ("累计时间_s", "累计作业时间", "s"),
    ]

    for axis, (column, title, ylabel) in zip(axes, metrics):
        axis.plot(
            feasible["余量百分比"],
            feasible[column],
            color=PALETTE[0],
            marker="o",
            linewidth=1.8,
            markersize=5,
            label="可行方案",
        )
        if not infeasible.empty:
            x = infeasible["余量百分比"]
            axis.scatter(
                x,
                [axis.get_ylim()[0]] * len(infeasible),
                color=PALETTE[1],
                marker="x",
                s=50,
                linewidths=2,
                label="不可行",
                zorder=4,
            )
            for value in x:
                axis.annotate(
                    "不可行",
                    (value, axis.get_ylim()[0]),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    color=PALETTE[1],
                    fontsize=9,
                )
        axis.set_title(title)
        axis.set_xlabel("返航安全余量（%）")
        axis.set_ylabel(ylabel)
        axis.set_xticks(data["余量百分比"])
        axis.grid(axis="x", visible=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, "1_2", "返航安全余量敏感性分析")
    plt.close(fig)


if __name__ == "__main__":
    main()
