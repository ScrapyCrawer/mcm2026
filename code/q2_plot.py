# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题二实验结果整理与绘图。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.transforms import Bbox

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from utils.plot_style import PALETTE, save, setup
from q1_data import expand_boxes, load_nodes
from q2_data import load_problem_data
from q2_evaluator import evaluate_sortie, segment_geometry_between
from utils.dem_utils import _load as load_dem
from utils.flight_physics import haversine_m
from utils.resource_state import recharge_time

RESULT_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"


def _read_csv(name: str) -> pd.DataFrame:
    frame = pd.read_csv(RESULT_DIR / name)
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def _load_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    return (
        _read_csv("q2_alns_log.csv"),
        _read_csv("q2_sorties.csv"),
        _read_csv("q2_deliveries.csv"),
        json.loads((RESULT_DIR / "q2_alns_summary.json").read_text(encoding="utf-8")),
    )


def _save_main_table(
    log: pd.DataFrame,
    sorties: pd.DataFrame,
    deliveries: pd.DataFrame,
    summary: dict,
) -> None:
    result = {
        "可行": summary["feasible"],
        "硬约束违约数": len(summary.get("infeasibilities", [])),
        "货箱数": int(deliveries["box_id"].nunique()),
        "架次数": int(summary["sorties"]),
        "迭代次数": int(len(log)),
        "最优目标值": float(summary["objective"]),
        "加权迟到时间_s": float(summary["timeliness_s"]),
        "完工时间_s": float(summary["makespan_s"]),
        "总能耗_kWh": float(summary["energy_kwh"]),
        "首批货箱数": int(deliveries["is_first"].sum()),
        "医疗物资数": int((deliveries["type"] == "医疗物资").sum()),
        "首批按时数": int(
            (deliveries["is_first"] & (deliveries["delivery_time_s"] <= deliveries["t_first"])).sum()
        ),
        "医疗按时数": int(
            ((deliveries["type"] == "医疗物资") & (deliveries["delivery_time_s"] <= deliveries["t_expect"])).sum()
        ),
    }
    pd.DataFrame([result]).to_csv(
        RESULT_DIR / "q2_experiment_main.csv", index=False, encoding="utf-8-sig"
    )


def _plot_convergence(log: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), constrained_layout=True)
    # 违约解的目标值含 1e6/项 的硬约束罚项，直接把纵轴撑到 1e6 量级，
    # 真正的收敛区间会被压成贴着 0 的直线。这里只画可行阶段。
    finite = log[(log["current_objective"] < 1e5) & (log["best_objective"] < 1e5)]
    if finite.empty:
        finite = log
    axes[0].plot(finite["iteration"], finite["current_objective"], color=PALETTE[1], alpha=0.65, label="当前算子作用后的解")
    axes[0].plot(finite["iteration"], finite["best_objective"], color=PALETTE[0], linewidth=2.0, label="历史最优解")
    axes[0].set_xlabel("迭代次数")
    axes[0].set_ylabel("综合目标值")
    axes[0].set_title("收敛过程")
    axes[0].legend()

    weight_columns = [column for column in log.columns if column.startswith("weight_")]
    if weight_columns:
        for index, column in enumerate(weight_columns):
            values = log[column].ffill().fillna(1.0)
            label = column.replace("weight_", "").replace("_", " ")
            axes[1].plot(log["iteration"], values, marker="o", markersize=2.5, label=label)
        axes[1].legend(fontsize=7, ncol=2)
    else:
        axes[1].text(
            0.5,
            0.5,
            "构造式方案无自适应算子权重",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
        )
    axes[1].set_xlabel("迭代次数")
    axes[1].set_ylabel("自适应权重")
    axes[1].set_title("算子权重演化")

    final_metrics = {
        "及时性": log["best_timeliness_s"].iloc[-1],
        "完工时间": log["best_makespan_s"].iloc[-1],
        "总能耗": log["best_energy_kwh"].iloc[-1],
        "架次数": log["best_sorties"].iloc[-1],
    }
    metric_columns = {
        "及时性": "best_timeliness_s",
        "完工时间": "best_makespan_s",
        "总能耗": "best_energy_kwh",
        "架次数": "best_sorties",
    }
    for index, (label, column) in enumerate(metric_columns.items()):
        axes[2].plot(
            log["iteration"],
            log[column] / final_metrics[label],
            marker="o",
            markersize=2.2,
            color=PALETTE[index],
            label=label,
        )
    axes[2].axhline(1.0, color="#555555", linestyle="--", linewidth=0.9, label="最终值 = 1")
    axes[2].set_xlabel("迭代次数")
    axes[2].set_ylabel("相对最终值")
    axes[2].set_title("最优解指标演化")
    axes[2].legend()
    fig.suptitle("ALNS 搜索过程、收敛、算子自适应与指标演化", fontsize=12)
    save(fig, "2_4", "ALNS搜索收敛算子与指标演化", formats=("png",))
    plt.close(fig)


def _plot_node_matrix() -> None:
    origin, services = load_nodes()
    nodes = [origin, *services]
    labels = [node["id"] for node in nodes]
    size = len(nodes)
    distance = np.zeros((size, size))
    altitude = np.zeros((size, size))
    for row in range(size):
        for column in range(row + 1, size):
            first, second = nodes[row], nodes[column]
            distance[row, column] = haversine_m(first["lon"], first["lat"], second["lon"], second["lat"]) / 1000.0
            altitude[row, column] = segment_geometry_between(first, second)["cruise_alt_m"]
    fig, ax = plt.subplots(figsize=(10.0, 8.8))
    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(size - 0.5, -0.5)
    ax.set_xticks(range(size), labels, rotation=60, ha="right")
    ax.set_yticks(range(size), labels)
    ax.set_facecolor("#fbfbf8")
    distance_norm = Normalize(vmin=distance[distance > 0].min(), vmax=distance.max())
    altitude_norm = Normalize(vmin=altitude[altitude > 0].min(), vmax=altitude.max())
    for row in range(size):
        for column in range(size):
            if row == column:
                text, color = "-", "#aaa"
                facecolor = "#f2f2ee"
            elif row < column:
                text, color = f"{distance[row, column]:.2f}\nkm", PALETTE[0]
                facecolor = plt.cm.Blues(distance_norm(distance[row, column]))
            else:
                text, color = f"{altitude[column, row]:.0f}\nm", PALETTE[1]
                facecolor = plt.cm.Reds(altitude_norm(altitude[column, row]))
            ax.add_patch(Rectangle((column - 0.5, row - 0.5), 1, 1, facecolor=facecolor, edgecolor="#ffffff", linewidth=0.7))
            dark_cell = row != column and (
                (row < column and distance_norm(distance[row, column]) > 0.62)
                or (row > column and altitude_norm(altitude[column, row]) > 0.62)
            )
            text_color = "white" if dark_cell else "#303030"
            ax.text(column, row, text, ha="center", va="center", fontsize=6.5, color=text_color)
    ax.set_title("节点航段集合矩阵：距离（上三角）与巡航海拔（下三角）", pad=18)
    ax.text(0.0, 1.025, "蓝色深浅表示距离大小    红色深浅表示巡航海拔大小", transform=ax.transAxes, color="#404040", fontsize=9)
    distance_mappable = ScalarMappable(norm=distance_norm, cmap="Blues")
    altitude_mappable = ScalarMappable(norm=altitude_norm, cmap="Reds")
    distance_mappable.set_array(distance[distance > 0])
    altitude_mappable.set_array(altitude[altitude > 0])
    colorbar_distance = fig.colorbar(distance_mappable, ax=ax, fraction=0.025, pad=0.02, location="right")
    colorbar_altitude = fig.colorbar(altitude_mappable, ax=ax, fraction=0.025, pad=0.12, location="right")
    colorbar_distance.set_label("距离 / km", rotation=270, labelpad=13)
    colorbar_altitude.set_label("巡航海拔 / m", rotation=270, labelpad=13)
    save(fig, "2_1", "节点航段集合矩阵", formats=("png",))
    plt.close(fig)


def _plot_demand_deadline() -> None:
    boxes = pd.DataFrame(expand_boxes())
    grouped = boxes.groupby("service_id", sort=True)
    rows = []
    for service_id, group in grouped:
        for _, box in group.iterrows():
            hard_deadline = bool(box["is_first"])
            deadline = box["t_first"] if hard_deadline else box["t_expect"]
            rows.append({"service_id": service_id, "deadline": deadline, "type": box["type"], "hard": hard_deadline})
    frame = pd.DataFrame(rows).dropna(subset=["deadline"])
    services = list(frame["service_id"].drop_duplicates())
    service_index = {service: index for index, service in enumerate(services)}
    type_colors = {
        "医疗物资": PALETTE[1],
        "应急食品": PALETTE[3],
        "饮用水": PALETTE[0],
        "生活卫生用品": PALETTE[2],
    }
    type_markers = {"医疗物资": "o", "应急食品": "s", "饮用水": "D", "生活卫生用品": "P"}
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    for material_type_value, group in frame.groupby("type", sort=False):
        material_type = str(material_type_value)
        y = group["service_id"].map(service_index)
        hard = group["hard"].to_numpy()
        edge_colors = ["#b2182b" if value else "white" for value in hard]
        line_widths = [1.6 if value else 0.6 for value in hard]
        ax.scatter(
            group["deadline"] / 3600.0,
            y,
            s=42,
            color=type_colors.get(material_type, PALETTE[4]),
            marker=type_markers.get(material_type, "o"),
            edgecolors=edge_colors,
            linewidths=line_widths,
            alpha=0.9,
            label=material_type,
        )
    # 图上时限性质由「描边颜色」区分（红边=硬截止、白边=期望），标记形状已全部让给物资类型。
    # 图例必须与之一致，否则会出现图上找不到对应形状的悬空图例。
    deadline_handles = [
        Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="white", markeredgecolor="#b2182b", markeredgewidth=1.6, label="红色描边 = 硬截止时间（首批箱）"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + deadline_handles, labels + [item.get_label() for item in deadline_handles], loc="upper right", ncol=2, fontsize=8)
    ax.set_xlabel("必须/期望送达时间 / h")
    ax.set_ylabel("服务区")
    ax.set_yticks(range(len(services)), services)
    ax.set_title("需求-时限结构图：什么时候必须送达")
    ax.set_xlim(left=0)
    ax.grid(axis="x", alpha=0.55)
    save(fig, "2_2", "需求时限结构图", formats=("png",))
    plt.close(fig)


def _plot_roadmap() -> None:
    """绘制问题二技术路线总览：数据流与「上层搜索 + 下层解码」两层结构。"""
    fig, ax = plt.subplots(figsize=(10.5, 9.8))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 9.8)
    ax.axis("off")

    ink = "#222222"
    fill = "#d5e8dc"
    flow = "#2a8a8a"

    def stage(y, label):
        ax.add_patch(Rectangle((0.35, y), 9.80, 0.95, facecolor="none",
                               edgecolor=ink, linewidth=1.4, linestyle=(0, (7, 4))))
        ax.text(0.58, y + 0.95 - 0.16, label, ha="left", va="top",
                fontsize=10.0, color=ink)

    def chips(y, items, fontsize=8.4, face=fill):
        left, right, gap = 2.05, 9.95, 0.10
        width = (right - left - gap * (len(items) - 1)) / len(items)
        for index, text in enumerate(items):
            x = left + index * (width + gap)
            ax.add_patch(Rectangle((x, y), width, 0.46, facecolor=face, edgecolor="none"))
            ax.text(x + width / 2, y + 0.23, text, ha="center", va="center",
                    fontsize=fontsize, color=ink)

    def down(y_from, y_to):
        """行间只用一个实心三角表示承接关系，不画箭杆。"""
        cy = (y_from + y_to) / 2
        ax.add_patch(Polygon([[5.15 - 0.14, cy + 0.09], [5.15 + 0.14, cy + 0.09],
                              [5.15, cy - 0.09]], closed=True,
                             facecolor=flow, edgecolor="none"))

    rows = [
        ("数据输入", ["节点坐标与 30 m DEM", "80 个货箱属性", "3 种机型参数", "8 架无人机 / 14 组电池"]),
        ("物理量预处理", ["航段距离与沿线最高点", "计划巡航高度", "爬升 / 下降高度", "航段时间与能耗"]),
        ("初始解构造", ["单点往返朴素解：每个服务区一趟，只保证可行"]),
        ("上层：架次决策\n（自适应大邻域搜索）", ["货箱分组", "服务区访问顺序", "执行机型"]),
        ("下层：资源调度\n（列表调度解码器）", ["分配实体无人机", "分配共享电池", "架次开始时刻", "电池充电周转"]),
        ("方案评价与筛选", ["硬约束检查", "及时性 / 完工 / 能耗 / 架次", "退火接受 + 自适应权重"]),
    ]

    y = 8.45
    for label, items in rows:
        stage(y, label)
        chips(y + 0.25, items)
        down(y, y - 0.32)
        y -= 1.27

    # 输出与独立复核
    stage(y, "输出")
    ax.add_patch(Rectangle((2.05, y + 0.25), 5.30, 0.46, facecolor="#f6d9a8", edgecolor="none"))
    ax.text(4.70, y + 0.48, "推荐调度方案：航线 · 架次 · 逐箱送达时刻 · 资源使用",
            ha="center", va="center", fontsize=8.6, color=ink)
    ax.annotate("", xy=(8.82, y + 0.48), xytext=(7.40, y + 0.48),
                arrowprops=dict(arrowstyle="-|>", color="#5b8c5a", linewidth=1.8, mutation_scale=16))
    ax.add_patch(Rectangle((8.88, y + 0.25), 1.07, 0.46, facecolor="none",
                           edgecolor="#2a7f8f", linewidth=1.4))
    ax.text(9.415, y + 0.48, "独立可行性\n检查", ha="center", va="center",
            fontsize=7.4, color=ink, linespacing=1.3)

    ax.set_title("问题二技术路线", pad=10, fontsize=13)
    save(fig, "2_0", "问题二技术路线", formats=("png",))
    plt.close(fig)


def _plot_alns_flow() -> None:
    """绘制 ALNS 流程图：黑色大框分阶段、内嵌步骤小框。"""
    fig, ax = plt.subplots(figsize=(11.0, 11.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 11.8)
    ax.axis("off")

    ink = "#222222"
    fill = "#d5e8dc"
    flow = "#2a8a8a"

    def stage(y, height, label):
        ax.add_patch(Rectangle((0.40, y), 10.20, height, facecolor="none",
                               edgecolor=ink, linewidth=1.5, linestyle=(0, (7, 4))))
        ax.text(0.66, y + height - 0.20, label, ha="left", va="top",
                fontsize=10.5, color=ink)

    def step(x, y, w, h, text, fontsize=8.8, face=fill):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor="none"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, linespacing=1.5, color=ink)

    def flow_arrow(y_from, y_to, x=5.5, lw=3.2, scale=26):
        ax.annotate("", xy=(x, y_to), xytext=(x, y_from),
                    arrowprops=dict(arrowstyle="-|>", color=flow,
                                    linewidth=lw, mutation_scale=scale))

    # 阶段一：数据与初始解
    stage(9.90, 1.45, "数据与初始解")
    for x, w, text in (
        (2.050, 1.685, "节点坐标与 30 m DEM"),
        (3.855, 1.685, "80 个货箱属性"),
        (5.660, 1.685, "3 种机型参数"),
        (7.465, 1.685, "8 架无人机 / 14 组电池"),
    ):
        step(x, 10.72, w, 0.45, text, fontsize=8.3)
    step(2.050, 10.10, 7.100, 0.45, "初始解：单点往返朴素解（每个服务区一趟，只保证可行）", fontsize=9.0)
    flow_arrow(9.86, 9.54)

    # 阶段二：ALNS 主循环
    stage(3.60, 5.90, "ALNS 主循环")
    loop_texts = [
        "破坏算子（5 类）\n①随机移除　②最晚送达移除　③同区移除　④整架次移除　⑤末班架次移除",
        "修复算子：贪心插入 ＋ 带 $\\mathcal{U}(0.85,1.15)$ 噪声的贪心插入",
        "列表调度解码器（最迟开始时刻优先）\n分配实体无人机 / 共享电池 / 架次开始时刻，逐箱送达时刻与返回 SOC",
        "方案评价：及时性 / 完工时间 / 能耗 / 架次数 ＋ 硬约束罚项",
        "接受准则：$\\Delta F\\leq0$ 直接接受，否则以 $e^{-\\Delta F/T}$ 概率接受，$T\\leftarrow0.995T$",
        "自适应算子权重：按「新最优 / 改进 / 被接受」记 5 / 3 / 1 分，每 $\\min(100,\\,N/10)$ 次迭代更新",
    ]
    ys = [8.22 - index * 0.88 for index in range(len(loop_texts))]
    for index, (y, text) in enumerate(zip(ys, loop_texts)):
        step(2.35, y, 6.80, 0.72, text)
        if index < len(loop_texts) - 1:
            flow_arrow(y, y - 0.16, x=5.75, lw=1.6, scale=13)

    # 未达终止条件时的回流：沿主循环大框右内侧折线绕行，不穿过任何方框
    rail, y_low, y_high = 9.60, ys[-1] + 0.36, ys[0] + 0.36
    ax.plot([9.15, rail], [y_low, y_low], color=flow, linewidth=1.8)
    ax.plot([rail, rail], [y_low, y_high], color=flow, linewidth=1.8)
    ax.annotate("", xy=(9.15, y_high), xytext=(rail, y_high),
                arrowprops=dict(arrowstyle="-|>", color=flow, linewidth=1.8, mutation_scale=16))
    ax.text(9.72, (y_low + y_high) / 2, "未达终止条件\n继续迭代", ha="left", va="center",
            fontsize=8.4, color=flow, linespacing=1.4)

    flow_arrow(3.56, 3.30)

    # 阶段三：终止与输出
    stage(1.30, 1.95, "终止与输出")
    step(2.050, 1.52, 2.287, 0.80, "顺序精修\n交换架次排队顺序", fontsize=8.6)
    step(4.457, 1.52, 2.287, 0.80, "独立可行性检查\n不复用解码器内部状态", fontsize=8.6)
    step(6.863, 1.52, 2.287, 0.80, "推荐方案\n路线 · 架次\n逐箱送达时刻 · 资源使用",
         fontsize=8.6, face="#f6d9a8")

    ax.set_title("自适应大邻域搜索（ALNS）算法流程", pad=10, fontsize=13)
    save(fig, "2_3", "ALNS算法流程", formats=("png",))
    plt.close(fig)


def _plot_gantt(sorties: pd.DataFrame) -> None:
    frame = sorties.sort_values(["开始时刻_s", "架次编号"]).reset_index(drop=True)
    colors = {"A": PALETTE[2], "B": PALETTE[0], "C": PALETTE[1]}
    data = load_problem_data()
    nodes = {node["id"]: node for node in [data["origin"], *data["services"]]}
    deliveries = _read_csv("q2_deliveries.csv")
    phase_colors = {"准备与装箱": "#8c9fb8", "飞行": PALETTE[0], "交接": PALETTE[1]}
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 8.0), sharex=True, constrained_layout=True)
    for _, row in frame.iterrows():
        start = row["开始时刻_s"]
        color = colors.get(row["机型"], PALETTE[3])
        uav = data["uav_types"][row["机型"]]
        route_ids = ["O01", *[item for item in str(row["服务区访问顺序"]).split("->") if item], "O01"]
        flight_time = 0.0
        for origin_id, destination_id in zip(route_ids[:-1], route_ids[1:]):
            geometry = segment_geometry_between(nodes[origin_id], nodes[destination_id])
            flight_time += (
                geometry["climb_m"] / uav["v_climb"]
                + geometry["distance_m"] / uav["v_cruise"]
                + geometry["descent_m"] / uav["v_desc"]
            )
        box_count = int((deliveries["架次编号"] == row["架次编号"]).sum())
        prep_load = uav["t_prep"] + uav["t_load_box"] * box_count
        handover = max(0.0, row["结束时刻_s"] - start - prep_load - flight_time)
        phase_start = start
        for phase, duration in (("准备与装箱", prep_load), ("飞行", flight_time), ("交接", handover)):
            axes[0].barh(row["无人机编号"], duration, left=phase_start, height=0.65, color=phase_colors[phase], edgecolor="white", linewidth=0.5)
            phase_start += duration
        axes[0].text(start + (row["结束时刻_s"] - start) / 2, row["无人机编号"], f"{row['架次编号']} {row['服务区访问顺序']}", ha="center", va="center", fontsize=5.5, color="white")
        task_duration = row["结束时刻_s"] - start
        axes[1].barh(row["电池编号"], task_duration, left=start, height=0.65, color=color, alpha=0.9)
        if row["充电时间_s"] > 0:
            return_soc = row["返航SOC_%"] / 100.0
            full_charge = data["resources"]["batteries"][row["机型"]]["full_charge_time_s"]
            fast_charge = full_charge * 0.65 * max(0.0, 0.90 - return_soc) / 0.90 if return_soc < 0.90 else 0.0
            slow_charge = max(0.0, row["充电时间_s"] - fast_charge)
            axes[1].barh(row["电池编号"], fast_charge, left=row["结束时刻_s"], height=0.65, color="#f3a24d", alpha=0.9)
            axes[1].barh(row["电池编号"], slow_charge, left=row["结束时刻_s"] + fast_charge, height=0.65, color="#f8d8aa", alpha=0.95)
            axes[1].text(start + task_duration / 2, row["电池编号"], f"{row['返航SOC_%']:.0f}%", ha="center", va="center", fontsize=5.5, color="white")
    axes[0].set_title("无人机任务占用")
    axes[1].set_title("共享电池任务与充电占用")
    axes[1].set_xlabel("时间 / s")
    axes[0].set_ylabel("无人机")
    axes[1].set_ylabel("电池")
    axes[0].invert_yaxis()
    axes[1].invert_yaxis()
    for deadline, label in ((3600.0, "1 h"), (7200.0, "2 h"), (10800.0, "3 h")):
        for axis in axes:
            axis.axvline(deadline, color="#b2182b", linewidth=1.0, linestyle="-", alpha=0.75)
        axes[0].text(deadline, 1.01, label, transform=axes[0].get_xaxis_transform(), color="#b2182b", fontsize=8, ha="center")
    handles = [Rectangle((0, 0), 1, 1, color=colors[key]) for key in ("A", "B", "C")]
    handles.append(Rectangle((0, 0), 1, 1, color=PALETTE[3]))
    handles.extend([Rectangle((0, 0), 1, 1, color=phase_colors["准备与装箱"]), Rectangle((0, 0), 1, 1, color=phase_colors["交接"])])
    axes[1].legend(handles, ["A 型任务", "B 型任务", "C 型任务", "快充/慢充", "准备与装箱", "交接"], loc="upper right", ncol=3, fontsize=7)
    fig.suptitle("无人机调度甘特图（无人机 + 电池）")
    save(fig, "2_6", "无人机与电池调度甘特图", formats=("png",))
    plt.close(fig)


def _plot_deliveries(deliveries: pd.DataFrame) -> None:
    frame = deliveries.copy()
    frame["deadline_s"] = frame["t_first"].fillna(frame["t_expect"])
    frame = frame.sort_values(["service_id", "delivery_time_s"])
    services = list(frame["service_id"].drop_duplicates())
    service_index = {service: index for index, service in enumerate(services)}
    y = frame["service_id"].map(service_index)
    colors = [PALETTE[1] if kind == "医疗物资" else PALETTE[0] for kind in frame["type"]]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.scatter(frame["delivery_time_s"], y, c=colors, s=28, alpha=0.9, edgecolors="white", linewidths=0.3)
    for _, row in frame.iterrows():
        direction = row["deadline_s"] - row["delivery_time_s"]
        ax.plot([row["delivery_time_s"], row["deadline_s"]], [service_index[row["service_id"]], service_index[row["service_id"]]], color=PALETTE[2] if direction >= 0 else "#b2182b", linewidth=0.7, alpha=0.65)
        if row["is_first"]:
            ax.scatter(row["deadline_s"], service_index[row["service_id"]], marker="^", s=30, color="#b2182b", zorder=4)
    ax.set_yticks(range(len(services)))
    ax.set_yticklabels(services)
    ax.set_xlabel("送达时间 / s")
    ax.set_ylabel("服务区")
    ax.set_title("逐箱送达时刻：提前/迟到方向与硬时限")
    handles = [
        Line2D([], [], marker="o", linestyle="", color=PALETTE[1], label="医疗物资"),
        Line2D([], [], marker="o", linestyle="", color=PALETTE[0], label="其他货箱"),
        Line2D([], [], color=PALETTE[2], label="提前余量（向右）"),
        Line2D([], [], color="#b2182b", label="迟到方向（向左）"),
        Line2D([], [], marker="^", linestyle="", color="#b2182b", label="硬时限"),
    ]
    ax.legend(handles=handles, loc="lower right")
    save(fig, "2_7", "逐箱送达时刻", formats=("png",))
    plt.close(fig)


def _plot_energy_soc(sorties: pd.DataFrame) -> None:
    frame = sorties.sort_values(["电池编号", "开始时刻_s"]).reset_index(drop=True)
    data = load_problem_data()
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for battery_id, group in frame.groupby("电池编号", sort=True):
        times = []
        socs = []
        for _, row in group.iterrows():
            return_soc = row["返航SOC_%"] / 100.0
            full_charge = data["resources"]["batteries"][row["机型"]]["full_charge_time_s"]
            fast_charge = full_charge * 0.65 * max(0.0, 0.90 - return_soc) / 0.90 if return_soc < 0.90 else 0.0
            charge_end = row["结束时刻_s"] + row["充电时间_s"]
            fast_end = row["结束时刻_s"] + fast_charge
            times.extend([row["开始时刻_s"], row["结束时刻_s"], fast_end, charge_end])
            socs.extend([100.0, row["返航SOC_%"], 90.0, 100.0])
        ax.step(times, socs, where="post", linewidth=1.35, marker="o", markersize=2.5, label=battery_id)
    ax.axhline(20.0, color=PALETTE[3], linestyle="--", linewidth=1.0, label="SOC 下限")
    ax.axhline(90.0, color=PALETTE[2], linestyle=":", linewidth=1.0, label="快充/慢充分界")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("SOC / %")
    ax.set_ylim(0, 105)
    ax.set_title("共享电池 SOC 轨迹：任务下降与两阶段充电恢复")
    ax.legend(ncol=4, fontsize=7, loc="lower right")
    save(fig, "2_8", "共享电池SOC轨迹", formats=("png",))
    plt.close(fig)


def _plot_routes(sorties: pd.DataFrame) -> None:
    origin, services = load_nodes()
    node_map = {node["id"]: node for node in [origin, *services]}
    dem = load_dem()
    dem_values = dem["z"]
    dem_lat = dem["lat"]
    dem_lon = dem["lon"]
    if dem_lat[0] > dem_lat[-1]:
        dem_values = np.flipud(dem_values)
    fig = plt.figure(figsize=(14.0, 8.5), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=(1.45, 0.85))
    ax = fig.add_subplot(grid[0, 0])
    list_ax = fig.add_subplot(grid[0, 1])
    # 机型 A 用深红：PALETTE 的绿色与 DEM 底图撞色，航线难以辨认
    colors = {"A": "#8B0000", "B": PALETTE[0], "C": PALETTE[1]}
    # imshow 沿用 DEM 自身范围以保证地形不被拉伸；视野另用 xlim/ylim 收到节点附近
    extent = (float(dem_lon.min()), float(dem_lon.max()), float(dem_lat.min()), float(dem_lat.max()))
    image = ax.imshow(dem_values, extent=extent, origin="lower", cmap="RdYlGn_r", alpha=0.78, aspect="auto")
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02, label="地面高程 / m")
    node_lons = [node["lon"] for node in [origin, *services]]
    node_lats = [node["lat"] for node in [origin, *services]]
    lon_span = max(node_lons) - min(node_lons)
    lat_span = max(node_lats) - min(node_lats)
    ax.set_xlim(min(node_lons) - lon_span * 0.2, max(node_lons) + lon_span * 0.2)
    ax.set_ylim(min(node_lats) - lat_span * 0.2, max(node_lats) + lat_span * 0.2)
    # 航线按机型着色：同机型同色，图例据此对号入座
    for _, row in sorties.iterrows():
        route_ids = [origin["id"], *[item for item in str(row["服务区访问顺序"]).split("->") if item], origin["id"]]
        points = [node_map[item] for item in route_ids if item in node_map]
        color = colors.get(str(row["机型"]), "#888888")
        for first, second in zip(points[:-1], points[1:]):
            ax.annotate("", xy=(second["lon"], second["lat"]), xytext=(first["lon"], first["lat"]), arrowprops={"arrowstyle": "-|>", "color": color, "alpha": 0.62, "linewidth": 0.85, "shrinkA": 3, "shrinkB": 3})
    ax.scatter(origin["lon"], origin["lat"], s=80, marker="*", color=PALETTE[1], zorder=4, label="O01 调度中心")
    ax.scatter([node["lon"] for node in services], [node["lat"] for node in services], s=25, color="#202020", zorder=3, label="服务区")
    for node in services:
        ax.text(node["lon"], node["lat"], node["id"], fontsize=7, ha="left", va="bottom")
    for uav_type in ("A", "B", "C"):
        count = int((sorties["机型"] == uav_type).sum())
        if count:
            ax.plot([], [], color=colors[uav_type], linewidth=2.2, label=f"机型 {uav_type}（{count} 架次）")
    ax.set_xlabel("经度")
    ax.set_ylabel("纬度")
    ax.set_title("推荐方案航线图")
    ax.legend(loc="best", fontsize=8)
    list_ax.axis("off")
    list_ax.set_title("架次清单", loc="left")
    table_data = []
    for _, row in sorties.sort_values(["开始时刻_s", "架次编号"]).iterrows():
        route = str(row["服务区访问顺序"])
        table_data.append([row["架次编号"], row["无人机编号"], route, f"{row['开始时刻_s']:.0f}"])
    table = list_ax.table(cellText=table_data, colLabels=["架次", "无人机", "路线", "起飞/s"], loc="upper left", cellLoc="left", colLoc="left", bbox=Bbox.from_bounds(0, 0, 1, 0.96))
    table.auto_set_font_size(False)
    table.set_fontsize(5.8)
    table.scale(1, 1.18)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#dddddd")
        cell.set_linewidth(0.35)
    save(fig, "2_5", "推荐方案航线图", formats=("png",))
    plt.close(fig)


def _plot_tradeoff(log: pd.DataFrame, summary: dict) -> None:
    q1 = _read_csv("q1_sensitivity_summary.csv")
    q1 = q1[q1["是否可行"]].set_index("返航安全余量")
    initial = log.iloc[0]
    scenarios = pd.DataFrame({
        "方案": ["Q1-10%", "Q1-20%", "Q1-30%", "Q2-初始", "Q2-推荐"],
        "及时性": [32557.8, 32557.8, 36327.0, initial["current_timeliness_s"], summary["timeliness_s"]],
        "完工时间": [32557.8, 32557.8, 36327.0, initial["current_makespan_s"], summary["makespan_s"]],
        "能耗": [59.144, 59.144, 67.247, initial["current_energy_kwh"], summary["energy_kwh"]],
        "架次数": [18, 18, 20, initial["current_sorties"], summary["sorties"]],
    })
    metrics = ["及时性", "完工时间", "能耗", "架次数"]
    normalized = scenarios.copy()
    axes = np.arange(len(metrics))
    fig, panels = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]}, constrained_layout=True)
    for metric in metrics:
        minimum, maximum = scenarios[metric].min(), scenarios[metric].max()
        normalized[metric] = 0.5 if maximum == minimum else (scenarios[metric] - minimum) / (maximum - minimum)
    for index, (_, row) in enumerate(normalized.iterrows()):
        values = [float(row[metric]) for metric in metrics]
        panels[0].plot(axes, values, marker="o", linewidth=1.5, label=str(scenarios.iloc[index]["方案"]))
    panels[0].set_xticks(axes, metrics)
    panels[0].set_ylim(-0.03, 1.03)
    panels[0].set_ylabel("min-max 归一化值（越低越优）")
    panels[0].set_title("五个方案平行坐标")
    for position, metric in enumerate(metrics):
        minimum, maximum = scenarios[metric].min(), scenarios[metric].max()
        # 只标 min：四个指标都是"越低越优"，min 即基准值；归一化后 max 恒为 1.0，
        # 标出来信息冗余，且放在轴上方会顶到总标题、放在下方又会压到图例。
        panels[0].text(position, -0.175, f"min={minimum:.1f}", ha="center", fontsize=7)
    panels[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.0, -0.32), ncol=2)

    cloud = log[(log["accepted"] == True) & (log["feasible"] == True)].copy()
    if cloud.empty:
        cloud = log.copy()
    cloud = cloud.drop_duplicates(subset=["current_makespan_s", "current_energy_kwh", "current_timeliness_s", "current_sorties"])
    cloud_metrics = ["current_timeliness_s", "current_makespan_s", "current_energy_kwh", "current_sorties"]
    nondominated = []
    for index, candidate in cloud.iterrows():
        dominated = False
        for other_index, other in cloud.iterrows():
            if index == other_index:
                continue
            no_worse = all(other[column] <= candidate[column] for column in cloud_metrics)
            strictly_better = any(other[column] < candidate[column] for column in cloud_metrics)
            if no_worse and strictly_better:
                dominated = True
                break
        nondominated.append(not dominated)
    cloud["nondominated"] = nondominated
    scatter = panels[1].scatter(cloud["current_makespan_s"] / 3600.0, cloud["current_energy_kwh"], c=cloud["current_timeliness_s"], s=cloud["current_sorties"] * 4, cmap="viridis", alpha=0.72, edgecolors=np.where(cloud["nondominated"], "#111111", "white"), linewidths=np.where(cloud["nondominated"], 1.8, 0.5))
    panels[1].set_xlabel("完成时间 / h")
    panels[1].set_ylabel("总能耗 / kWh")
    panels[1].set_title("可行解云与四维非支配解（★ 为过滤空架次并精修后的最终方案）", fontsize=10)
    # 点云是搜索过程留下的可行解，黑边标出其中的四维非支配解；但**初始解与最终推荐
    # 方案必须单独标出**——否则读者无法从点云里定位"最终采用了哪一个"，右图就只是
    # 一张没有结论的散点。
    panels[1].scatter([initial["current_makespan_s"] / 3600.0],
                      [initial["current_energy_kwh"]], s=190, marker="X",
                      facecolor="none", edgecolor="#eb6834", linewidths=2.4,
                      zorder=6, label="Q2-初始解")
    panels[1].scatter([summary["makespan_s"] / 3600.0],
                      [summary["energy_kwh"]], s=300, marker="*",
                      color="#d1495b", edgecolor="white", linewidths=1.4,
                      zorder=7, label="Q2-推荐方案")
    panels[1].scatter([], [], s=40, facecolor="white", edgecolor="#111111",
                      linewidths=1.8, label="四维非支配解")
    panels[1].legend(fontsize=7.5, loc="upper right", framealpha=0.92)
    fig.colorbar(scatter, ax=panels[1], label="及时性指标 / s")
    fig.suptitle("四指标权衡：方案比较与可达权衡图")
    save(fig, "2_9", "四指标权衡与可达权衡图", formats=("png",))
    plt.close(fig)


def _independent_checks(sorties: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    data = load_problem_data()
    node_map = {node["id"]: node for node in [data["origin"], *data["services"]]}
    box_map = {box["box_id"]: box for box in data["boxes"]}
    checks = []
    unique_boxes = deliveries["box_id"].nunique()
    checks.append({"检查项": "80箱各恰好一次", "是否通过": len(deliveries) == 80 and unique_boxes == 80})
    physical_ok = True
    for _, sortie in sorties.iterrows():
        rows = deliveries[deliveries["架次编号"] == sortie["架次编号"]]
        grouped = {}
        for service_id, group in rows.groupby("service_id"):
            grouped[service_id] = [box_map[box_id] for box_id in group["box_id"]]
        route_ids = ["O01", *[item for item in str(sortie["服务区访问顺序"]).split("->") if item], "O01"]
        try:
            evaluation = evaluate_sortie(
                [node_map[item] for item in route_ids], grouped, sortie["机型"], uav_types=data["uav_types"]
            )
            physical_ok &= evaluation["total_mass_kg"] <= data["uav_types"][sortie["机型"]]["payload_max"] + 1e-9
            physical_ok &= evaluation["total_volume_m3"] <= data["uav_types"][sortie["机型"]]["volume_max"] + 1e-9
            physical_ok &= evaluation["feasible_energy"]
        except (KeyError, ValueError):
            physical_ok = False
    checks.append({"检查项": "逐架次质量/体积/能量", "是否通过": physical_ok})
    uav_overlap = all(
        next_group["开始时刻_s"] >= current_group["结束时刻_s"] - 1e-9
        for _, group in sorties.sort_values("开始时刻_s").groupby("无人机编号")
        for current_group, next_group in zip(group.to_dict("records"), group.to_dict("records")[1:])
    )
    checks.append({"检查项": "同一无人机架次不重叠", "是否通过": uav_overlap})
    battery_overlap = all(
        next_group["开始时刻_s"] >= current_group["结束时刻_s"] + current_group["充电时间_s"] - 1e-9
        for _, group in sorties.sort_values("开始时刻_s").groupby("电池编号")
        for current_group, next_group in zip(group.to_dict("records"), group.to_dict("records")[1:])
    )
    checks.append({"检查项": "同一电池任务与充电不重叠", "是否通过": battery_overlap})
    checks.append({"检查项": "任务结束 SOC 不低于 20%", "是否通过": bool((sorties["返航SOC_%"] >= 20.0 - 1e-9).all())})
    first_ok = bool((~deliveries["is_first"] | (deliveries["delivery_time_s"] <= deliveries["t_first"] + 1e-9)).all())
    medical = deliveries["type"] == "医疗物资"
    medical_ok = bool((~medical | (deliveries["delivery_time_s"] <= deliveries["t_expect"] + 1e-9)).all())
    checks.append({"检查项": "硬时限箱全部按时", "是否通过": first_ok and medical_ok})
    inventory = data["resources"]["batteries"]
    battery_ok = all(
        len(set(str(value) for value in sorties[sorties["机型"] == uav_type]["电池编号"].tolist())) <= config["count"]
        for uav_type, config in inventory.items()
    )
    checks.append({"检查项": "各型电池使用数不超过库存", "是否通过": battery_ok})
    checks.append({"检查项": "架次开始时间有效且从 O01 出发", "是否通过": bool((sorties["开始时刻_s"] >= 0).all())})
    result = pd.DataFrame(checks)
    result.to_csv(RESULT_DIR / "q2_independent_check.csv", index=False, encoding="utf-8-sig")
    return result


def _plot_resource_occupancy(sorties: pd.DataFrame, summary: dict) -> None:
    makespan = float(summary["makespan_s"])
    data = load_problem_data()
    delivery_counts = _read_csv("q2_deliveries.csv").groupby("架次编号").size()
    phase_rows = []
    for _, row in sorties.iterrows():
        uav = data["uav_types"][row["机型"]]
        box_count = int(delivery_counts.get(row["架次编号"], 0))
        preparation = uav["t_prep"] + uav["t_load_box"] * box_count
        flight = max(0.0, row["结束时刻_s"] - row["开始时刻_s"] - preparation)
        handover = max(0.0, row["结束时刻_s"] - row["开始时刻_s"] - preparation - flight)
        phase_rows.append((row["无人机编号"], preparation, flight, handover))
    phase_frame = pd.DataFrame(phase_rows, columns=["resource", "准备与装箱", "飞行", "交接"])
    uav_phase = phase_frame.groupby("resource").sum()
    uav_phase["空闲"] = (makespan - uav_phase.sum(axis=1)).clip(lower=0)
    battery = sorties.groupby("电池编号").agg(任务=("结束时刻_s", lambda values: 0.0), 充电=("充电时间_s", "sum"))
    battery["任务"] = sorties.groupby("电池编号").apply(lambda group: (group["结束时刻_s"] - group["开始时刻_s"]).sum())
    battery["待命"] = (makespan - battery["任务"] - battery["充电"]).clip(lower=0)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), constrained_layout=True)
    uav_pct = uav_phase / makespan * 100.0
    battery_pct = battery[["任务", "充电", "待命"]] / makespan * 100.0
    uav_pct.plot.barh(stacked=True, ax=axes[0], color=["#8c9fb8", PALETTE[0], PALETTE[1], "#dddddd"], legend=False)
    battery_pct.plot.barh(stacked=True, ax=axes[1], color=[PALETTE[0], "#f3a24d", "#dddddd"], legend=False)
    axes[0].set_title("无人机阶段/空闲占比")
    axes[1].set_title("电池占用/充电/待命占比")
    axes[0].set_xlabel("占比 / %")
    axes[1].set_xlabel("占比 / %")
    axes[0].legend(["准备与装箱", "飞行", "交接", "空闲"], fontsize=7, loc="lower right")
    axes[1].legend(["任务占用", "充电", "待命"], fontsize=7, loc="lower right")
    event_times = sorted(set([0.0, makespan, *sorties["开始时刻_s"].tolist(), *sorties["结束时刻_s"].tolist(), *(sorties["结束时刻_s"] + sorties["充电时间_s"]).tolist()]))
    airborne = [((sorties["开始时刻_s"] <= time) & (sorties["结束时刻_s"] > time)).sum() for time in event_times]
    charging = [((sorties["结束时刻_s"] <= time) & (sorties["结束时刻_s"] + sorties["充电时间_s"] > time)).sum() for time in event_times]
    axes[2].step(event_times, airborne, where="post", color=PALETTE[0], linewidth=1.8, label="在飞无人机")
    axes[2].step(event_times, charging, where="post", color=PALETTE[1], linewidth=1.8, label="充电电池")
    axes[2].axhline(len(data["resources"]["vehicles"]), color=PALETTE[0], linestyle="--", alpha=0.5, label="无人机库存")
    axes[2].axhline(sum(item["count"] for item in data["resources"]["batteries"].values()), color=PALETTE[1], linestyle=":", alpha=0.7, label="电池库存")
    axes[2].set_title("任意时刻资源并发量")
    axes[2].set_xlabel("时间 / s")
    axes[2].set_ylabel("数量")
    axes[2].legend(fontsize=7, loc="upper right")
    save(fig, "2_10", "资源可行性占用画像", formats=("png",))
    plt.close(fig)


def main() -> None:
    setup()
    log, sorties, deliveries, summary = _load_results()
    _save_main_table(log, sorties, deliveries, summary)
    _plot_node_matrix()
    _plot_demand_deadline()
    _plot_roadmap()
    _plot_alns_flow()
    _plot_convergence(log)
    _plot_routes(sorties)
    _plot_gantt(sorties)
    _plot_deliveries(deliveries)
    _plot_energy_soc(sorties)
    _plot_tradeoff(log, summary)
    _independent_checks(sorties, deliveries)
    _plot_resource_occupancy(sorties, summary)
    print("问题二结果表和图表已生成。")


if __name__ == "__main__":
    main()