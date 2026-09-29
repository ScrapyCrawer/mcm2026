# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""问题一结果图：各服务区最大安全载荷。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from utils.plot_style import LINESTYLES, MARKERS, PALETTE, save, setup

TABLE_PATH = PROJECT_ROOT / "results" / "tables" / "q1_max_safe_payload.xlsx"


def main() -> None:
    data = pd.read_excel(TABLE_PATH)
    data["服务区"] = pd.Categorical(
        data["服务区"],
        categories=sorted(data["服务区"].unique()),
        ordered=True,
    )
    data = data.sort_values(["服务区", "机型"])
    pivot = data.pivot(index="服务区", columns="机型", values="最大安全载荷_kg")

    setup(base_fontsize=10.5, style="paper")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for index, uav_type in enumerate(("A", "B", "C")):
        if uav_type not in pivot.columns:
            continue
        ax.plot(
            pivot.index.astype(str),
            pivot[uav_type],
            color=PALETTE[index],
            linestyle=LINESTYLES[index],
            marker=MARKERS[index],
            markersize=5,
            linewidth=1.8,
            label=f"机型 {uav_type}",
        )

    ax.set_xlabel("服务区")
    ax.set_ylabel("最大安全载荷（kg）")
    ax.set_title("各服务区不同机型的最大安全载荷")
    ax.set_ylim(bottom=0)
    ax.legend(
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.08),
        frameon=False,
    )
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "1_1", "各服务区最大安全载荷")
    plt.close(fig)


if __name__ == "__main__":
    main()
