# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题三实验结果整理与绘图。

本脚本只负责出图：输入全部来自 ``results/tables/`` 下由问题三求解脚本生成的
结果表（``q3_sites.csv`` 等），不重算任何调度，也不写回任何数据文件。

要画的 11 张图
-------------
3_1 链路预算与覆盖半径      3_6 通信状态时间线
3_2 通信阴影与直连盲区      3_7 四指标权衡
3_3 中继选址依据            3_8 逐箱送达时刻
3_4 联合航线图              3_9 中继能源组件 SOC 轨迹
3_5 联合甘特图              3_10 资源可行性占用画像

另有一张「3_8 可行性与通信连续性检验」（``_plot_feasibility``）：它与「逐箱送达
时刻」共用图号 3_8，两图文件名不同（按名称区分），正文引用时需注意不要混号。

用法
----
    conda run --no-capture-output -n mcm python code/q3_plot.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from utils.helpers import TABLES, bootstrap
from utils.plot_style import INK, PALETTE, save, setup
from utils.dem_utils import _load as load_dem
from utils.dem_utils import elev_at
from utils.flight_physics import haversine_m, segment_time
from q1_data import load_nodes
from q3_data import load_q3_data
from q3_comms import (
    DIRECT,
    RELAY,
    gateway_visible,
    link_budget,
    max_range_km,
)

RESULT_DIR = TABLES
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"

# 通信状态配色（问题三全篇统一）
STATUS_COLORS = {DIRECT: PALETTE[0], RELAY: PALETTE[2], "中断": PALETTE[7]}

# 运输机型配色：与问题二图 2-5 的「A 深红 / B 蓝 / C 橙」对应关系保持一致，
# 只把 q2 自定的深红换成调色板里的红，其余照抄。
UAV_COLORS = {"A": PALETTE[7], "B": PALETTE[0], "C": PALETTE[1]}

# 中继无人机相关元素的统一色（与三类运输机型、三类通信状态都不撞色）
RELAY_COLOR = PALETTE[6]

# 图 3-10 的四类资源占用状态配色：同一含义在四类资源间保持同色
# （蓝 = 执行任务，橙 = 充电/换电，青 = 地面作业，浅灰 = 空闲/待命）
RESOURCE_COLORS = {
    "飞行": PALETTE[0], "任务占用": PALETTE[0],
    "充电": PALETTE[1], "换电": PALETTE[1], "换电周转": PALETTE[1],
    "地面作业": PALETTE[2],
    "空闲": INK["grid"], "待命": INK["grid"],
}

# 图 3-9 的组件轨迹配色循环：避开对白底对比度不足的黄（PALETTE[3]）与洋红（PALETTE[4]）
COMPONENT_COLORS = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[6], PALETTE[7],
                    PALETTE[5]]

_TRUE_TOKENS = {"true", "1", "1.0", "是", "y", "yes", "选中"}


# ---------------------------------------------------------------- 读数据


def _relative(path: Path) -> str:
    """报错信息里的路径尽量用相对路径；不在项目内则原样返回。"""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _read_csv(name: str, hint: str = "请先运行问题三求解脚本生成该表。") -> pd.DataFrame:
    """读取 ``results/tables/`` 下的结果表；缺文件时给出可操作的报错。"""
    path = RESULT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"缺少输入文件 {_relative(path)}；{hint}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def _read_json(name: str, hint: str = "请先运行问题三求解脚本生成该缓存。") -> dict:
    path = RESULT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"缺少输入文件 {_relative(path)}；{hint}")
    return json.loads(path.read_text(encoding="utf-8"))


def _as_bool(series: pd.Series) -> pd.Series:
    """把 csv 里可能写成 True/1/是 的布尔列统一成 bool。"""
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(_TRUE_TOKENS)


def _first(record, names: tuple[str, ...], default=np.nan):
    """按候选列名顺序取第一个存在的值；用于列名可能微调的摘要表。"""
    for name in names:
        if name in record.index and not pd.isna(record[name]):
            return record[name]
    return default


def _number(record, names: tuple[str, ...], default: float = 0.0) -> float:
    return float(_first(record, names, default))


def _legend(ax, handles=None, labels=None, **kwargs) -> None:
    """只在确有图例项时画图例，避免空数据触发 matplotlib 警告。"""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    ax.legend(handles, labels, **kwargs)


def _note_empty(ax, text: str = "无数据") -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=10,
            color=INK["muted"], transform=ax.transAxes)


def _station_ids(value) -> list[str]:
    """拆解「保障站编号」列。

    结果表里这一列可能是 ``R005|R031`` 这样的候选站列表（一个航段有多座站能保障），
    也可能只有一座站，空值写作空串。
    """
    text = str(value).strip()
    if text in ("", "nan", "None"):
        return []
    return [item.strip() for item in text.split("|") if item.strip()]


def _first_covering(station_ids: list[str], start: float, end: float,
                    windows: dict[str, list[tuple[float, float]]]) -> str:
    """在候选站里挑出窗口真正盖住 [start, end] 的那一座；没有就退回第一座。"""
    for site in station_ids:
        for window_start, window_end in windows.get(site, []):
            if start >= window_start - 1e-6 and end <= window_end + 1e-6:
                return site
    return station_ids[0] if station_ids else ""


def _merge_intervals(records: list[tuple]) -> list[tuple]:
    """把 (起, 止, 状态, 站) 四元组里首尾相接且状态/站相同的区间并成一条。"""
    merged: list[tuple] = []
    for record in sorted(records, key=lambda item: (item[0], item[1])):
        if merged:
            last = merged[-1]
            if (abs(last[1] - record[0]) <= 1e-6
                    and last[2] == record[2] and last[3] == record[3]):
                merged[-1] = (last[0], record[1], last[2], last[3])
                continue
        merged.append(tuple(record))
    return merged


def _dem_image(ax, alpha: float = 0.78):
    """在 ax 上铺 DEM 底图（低绿高红），返回 imshow 对象供 colorbar 使用。"""
    dem = load_dem()
    values, lat, lon = dem["z"], dem["lat"], dem["lon"]
    if lat[0] > lat[-1]:
        values = np.flipud(values)
    extent = (float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max()))
    return ax.imshow(values, extent=extent, origin="lower", cmap="RdYlGn_r",
                     alpha=alpha, aspect="auto")


def _focus(ax, points: list[tuple[float, float]], margin: float = 0.12) -> None:
    """把视野收拢到给定经纬点附近（DEM 仍按自身范围铺满，不拉伸）。"""
    if not points:
        return
    lons = [point[0] for point in points]
    lats = [point[1] for point in points]
    lon_span = max(max(lons) - min(lons), 1e-6)
    lat_span = max(max(lats) - min(lats), 1e-6)
    ax.set_xlim(min(lons) - lon_span * margin, max(lons) + lon_span * margin)
    ax.set_ylim(min(lats) - lat_span * margin, max(lats) + lat_span * margin)


# ---------------------------------------------------------------- 图 3-1


def _plot_link_budget() -> None:
    """三类链路的双向预算 L_max 与由预算反解的等效覆盖半径。"""
    link = load_q3_data()["link"]
    budget = link_budget(link)
    entries = [
        ("运输机↔G01\n（直连）", "transport_gateway"),
        ("运输机↔中继\n（接入）", "transport_relay"),
        ("中继↔G01\n（回传）", "relay_gateway"),
    ]
    labels = [name for name, _ in entries]
    lmax = [budget[key] for _, key in entries]
    free = [max_range_km(budget[key], link["f_mhz"]) for _, key in entries]
    blocked = [
        max_range_km(budget[key], link["f_mhz"], True, link["l_obs"])
        for _, key in entries
    ]

    origin, services = load_nodes()
    nodes = [origin, *services]
    span = max(
        haversine_m(a["lon"], a["lat"], b["lon"], b["lat"])
        for index, a in enumerate(nodes)
        for b in nodes[index + 1:]
    ) / 1000.0

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)

    positions = np.arange(len(labels))
    bars = axes[0].bar(positions, lmax, width=0.58, color=PALETTE[:3])
    axes[0].bar_label(bars, fmt="%.0f dB", padding=4, fontsize=9)
    axes[0].set_xticks(positions, labels)
    axes[0].set_ylabel("双向链路门限 $L_{max}$ / dB")
    axes[0].set_ylim(0, max(lmax) * 1.16)
    axes[0].set_title("接收门限 $P_{{th}}$ = {:.0f} dBm 下的最大允许传播损耗".format(
        budget["threshold_dbm"]))
    axes[0].set_xlabel("柱高 $L_{max}=P_t+G_t+G_r-L_{sys}-P_{th}$，双向取小", fontsize=8)

    rows = np.arange(len(labels))
    axes[1].barh(rows + 0.19, free, height=0.34, color=PALETTE[0],
                 label="视距畅通（无遮挡）")
    axes[1].barh(rows - 0.19, blocked, height=0.34, color=PALETTE[1],
                 label="地形遮挡（附加 {:.0f} dB）".format(link["l_obs"]))
    axes[1].bar_label(axes[1].containers[0], fmt="%.1f km", padding=4, fontsize=9)
    axes[1].bar_label(axes[1].containers[1], fmt="%.1f km", padding=4, fontsize=9)
    axes[1].set_yticks(rows, labels)
    axes[1].set_xlabel("等效覆盖半径 / km")
    axes[1].set_xlim(0, max(max(free), span) * 1.20)
    axes[1].invert_yaxis()
    axes[1].axvline(span, color=INK["secondary"], linestyle="--", linewidth=1.0)
    axes[1].set_title("覆盖半径：虚线为研究区最大节点间距 {:.1f} km".format(span))
    _legend(axes[1], loc="lower right", fontsize=8)

    fig.suptitle("三类通信链路的链路预算与等效覆盖半径", fontsize=12)
    save(fig, "3_1", "链路预算与覆盖半径", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-2


def _direct_coverage(origin, services, link, budget, agl_m, step_m=150.0):
    """在 150 m 网格上算「运输机离地 ``agl_m`` 时能否直连 G01」，返回 (经度轴, 纬度轴, 覆盖阵)。

    这是材料所说的"通信阴影图"的做法：**网格化算直连覆盖，得到面而不是线**。每个格点用
    自己的地面高程加 ``agl_m`` 作为运输机海拔，与网关端点按附录 3 的链路预算判定。

    注意覆盖与航段是两回事：航段的巡航海拔取"该航段最高地形 + 50 m"，是逐航段变化的；
    这里的覆盖面是**固定离地高度下**的全域视角，用来回答"这片山沟上空通信到底通不通"。
    """
    from q3_comms import gateway_position, path_loss_many
    from utils.dem_utils import elev_at

    nodes = [origin, *services]
    margin = 0.035                      # 约 3.5 km 的展示外扩
    lat0 = min(node["lat"] for node in nodes) - margin
    lat1 = max(node["lat"] for node in nodes) + margin
    lon0 = min(node["lon"] for node in nodes) - margin
    lon1 = max(node["lon"] for node in nodes) + margin
    dlat = step_m / 110900.0
    dlon = step_m / (111320.0 * float(np.cos(np.radians(origin["lat"]))))
    lons = np.arange(lon0, lon1 + dlon, dlon)
    lats = np.arange(lat0, lat1 + dlat, dlat)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    ground = np.empty_like(lon_grid)
    for row in range(lon_grid.shape[0]):
        for col in range(lon_grid.shape[1]):
            ground[row, col] = elev_at(lon_grid[row, col], lat_grid[row, col])
    points = np.column_stack([lon_grid.ravel(), lat_grid.ravel(),
                              (ground + agl_m).ravel()])
    loss, _ = path_loss_many(gateway_position(origin, link), points, link)
    covered = (loss <= budget["transport_gateway"] + 1e-9).reshape(lon_grid.shape)
    return lons, lats, covered


def _plot_shadow(leg_cover: pd.DataFrame, sorties: pd.DataFrame,
                 sites: pd.DataFrame) -> None:
    """通信阴影分析：**直连覆盖面** + 航段 + 节点 + 中继站。

    材料要求"在 150 m 网格上计算离地 30 m 与离地 300 m 的直连覆盖，得到通信阴影图"，
    所以本图是**两个面的对照**：左为离地 30 m、右为离地 300 m。面铺出"哪里通、哪里断"，
    其上再叠方案航段（实线直连 / 虚线有盲区）与选中站，线与面的关系一目了然。

    ``q3_leg_cover.csv`` 覆盖全部候选航段而非只有方案用到的，故航段分两层画：背景层铺满
    整个航段集合（暴露盲区走廊），前景层把方案真正飞过的描粗。
    """
    from q3_comms import link_budget
    from q3_data import load_q3_data

    origin, services = load_nodes()
    node_map = {node["id"]: node for node in [origin, *services]}
    q3 = load_q3_data()
    link = q3["link"]
    budget = link_budget(link)

    frame = leg_cover.copy()
    frame["_a"] = frame["起节点"].astype(str).str.strip()
    frame["_b"] = frame["讫节点"].astype(str).str.strip()
    frame["_key"] = [tuple(sorted((a, b))) for a, b in zip(frame["_a"], frame["_b"])]

    legs: dict[tuple[str, str], dict] = {}
    for key, group in frame.groupby("_key", sort=True):
        if key[0] not in node_map or key[1] not in node_map:
            continue
        modes = set(group["通信方式"].astype(str).str.strip())
        stations = [str(item).strip() for item in group["保障站编号"].astype(str)
                    if str(item).strip() not in ("", "nan", "None")]
        legs[key] = {
            "a": node_map[key[0]], "b": node_map[key[1]],
            "direct": modes == {DIRECT},
            "station": stations[0] if stations else "",
        }

    flown: set[tuple[str, str]] = set()
    for _, row in sorties.iterrows():
        route = ["O01"]
        route += [item for item in str(row["服务区访问顺序"]).split("->") if item]
        route.append("O01")
        flown |= {tuple(sorted((a, b))) for a, b in zip(route[:-1], route[1:])}

    selected = sites[_as_bool(sites["是否选中"])]
    agl_levels = (30.0, 300.0)
    coverage = {agl: _direct_coverage(origin, services, link, budget, agl)
                for agl in agl_levels}

    fig, axes = plt.subplots(1, len(agl_levels), figsize=(16.4, 7.2),
                             constrained_layout=True, sharex=True, sharey=True)
    view = [(node["lon"], node["lat"]) for node in [origin, *services]]
    view += [(float(row["经度"]), float(row["纬度"])) for _, row in sites.iterrows()]

    for ax, agl in zip(np.atleast_1d(axes), agl_levels):
        lons, lats, covered = coverage[agl]
        image = _dem_image(ax, alpha=0.55)
        # 面：先铺"可直连覆盖"（浅青），再铺"直连盲区"（红），后者更醒目
        # 可直连用蓝、盲区用红：DEM 底图本身是绿—褐，青绿面会和它撞色看不出边界
        ax.contourf(lons, lats, covered.astype(float), levels=[-0.5, 0.5, 1.5],
                    colors=[PALETTE[7], PALETTE[0]], alpha=0.32, zorder=2)
        shadow = np.ma.masked_where(~covered, covered)
        ax.contourf(lons, lats, shadow.astype(float), levels=[0.5, 1.5],
                    colors=[PALETTE[7]], alpha=0.22, zorder=2)

        for key, leg in legs.items():
            if key in flown:
                continue
            ax.plot([leg["a"]["lon"], leg["b"]["lon"]],
                    [leg["a"]["lat"], leg["b"]["lat"]],
                    color=STATUS_COLORS[DIRECT] if leg["direct"] else STATUS_COLORS["中断"],
                    linewidth=0.8, linestyle="-" if leg["direct"] else "--",
                    alpha=0.30, zorder=3)
        for key, leg in legs.items():
            if key not in flown:
                continue
            ax.plot([leg["a"]["lon"], leg["b"]["lon"]],
                    [leg["a"]["lat"], leg["b"]["lat"]],
                    color=STATUS_COLORS[DIRECT] if leg["direct"] else STATUS_COLORS["中断"],
                    linewidth=2.0, linestyle="-" if leg["direct"] else "--",
                    alpha=0.95, zorder=5)

        if len(selected):
            ax.scatter(selected["经度"].astype(float), selected["纬度"].astype(float),
                       marker="^", s=95, color=PALETTE[7], edgecolors=INK["primary"],
                       linewidths=1.0, zorder=7, label="选中中继站")
        ax.scatter([origin["lon"]], [origin["lat"]], marker="*", s=230,
                   color=PALETTE[0], edgecolors=INK["primary"], linewidths=1.0,
                   zorder=8, label="调度中心 O01")
        for node in [origin, *services]:
            ax.text(node["lon"], node["lat"], node["id"], fontsize=6.2, ha="left",
                    va="bottom", color=INK["primary"], zorder=8)
        _focus(ax, view, margin=0.02)
        ax.set_title(f"运输机离地 {agl:.0f} m 时的直连覆盖"
                     f"（{100.0 * covered.mean():.0f}% 面积可直连）", fontsize=10)
        ax.set_xlabel("经度")

    np.atleast_1d(axes)[0].set_ylabel("纬度")
    fig.colorbar(image, ax=list(np.atleast_1d(axes)), fraction=0.022, pad=0.015,
                 label="地面高程 / m")
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=PALETTE[0], alpha=0.32,
                  label="可直连覆盖（面）"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE[7], alpha=0.45,
                  label="直连盲区（面）"),
        Line2D([], [], color=STATUS_COLORS[DIRECT], linewidth=2.0,
               label="方案航段·全程直连"),
        Line2D([], [], color=STATUS_COLORS["中断"], linewidth=2.0, linestyle="--",
               label="方案航段·有直连盲区"),
        Line2D([], [], color=STATUS_COLORS[DIRECT], linewidth=0.8, alpha=0.30,
               label="其余候选航段"),
    ]
    _legend(np.atleast_1d(axes)[0], handles,
            [item.get_label() for item in handles], loc="lower left", fontsize=7.5,
            ncol=2)

    fig.suptitle("通信阴影分析：直连覆盖面的空间分布、盲区走廊与中继站位置"
                 "（网格 150 m，按附录 3 双向链路判定）", fontsize=11)
    save(fig, "3_2", "通信阴影与直连盲区", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-3


def _plot_site_selection(sites: pd.DataFrame, comm: dict) -> None:
    """左：贪心选址的边际收益与累计覆盖；右：各选中站承担的航段数。

    ``comm["gains"]`` 记录的是**加权代表点覆盖量**（不是航段条数），与右图的航段数
    口径不同，所以左图的纵轴标注为加权覆盖增量与累计百分比。
    """
    # 选中站与贪心增益都直接从通信几何缓存里取：stations 是选中站本身，
    # gains 是每轮的加权覆盖增量（对应第 1 座、第 2 座…）。
    station_list = comm.get("stations", [])
    site_ids = [site["site_id"] for site in station_list]
    gains = comm.get("gains", [])
    leg_total = max(len(comm.get("leg_blind", {})), 1)   # 右图用：可保障航段条数
    rounds = np.arange(1, len(site_ids) + 1)
    # 增益是**加权代表点覆盖量**，分母要用同一单位的总权重，不能拿航段条数去除
    total_weight = max(float(comm.get("gains_total", 0.0)), 1.0)
    cumulative = (np.cumsum(gains) / total_weight * 100.0 if gains
                  else np.zeros(0))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.0, 1.0]})

    if gains:
        bars = axes[0].bar(rounds, gains, width=0.55, color=PALETTE[0])
        axes[0].bar_label(bars, fmt="%d", padding=3, fontsize=9)
        axes[0].set_xticks(rounds, site_ids, fontsize=8)
        axes[0].set_xlabel("贪心轮次（第 1 座起，自左向右依次入选）")
        axes[0].set_ylabel("新增加权覆盖量")
        axes[0].set_ylim(0, max(gains) * 1.25)
        twin = axes[0].twinx()
        twin.plot(rounds, cumulative, color=PALETTE[1], marker="o", linewidth=1.6,
                  markersize=5, label="累计覆盖率")
        twin.set_ylabel("累计覆盖率 / %")
        twin.grid(False)
        twin.set_ylim(0, min(105.0, max(cumulative.max() * 1.25, 10.0)))
        handles = [Rectangle((0, 0), 1, 1, color=PALETTE[0]),
                   Line2D([], [], color=PALETTE[1], marker="o", linewidth=1.6)]
        _legend(axes[0], handles, ["本轮新增覆盖航段", "累计覆盖率"],
                loc="center right", fontsize=8)
        axes[0].set_title("贪心最大覆盖选址的边际收益")
    else:
        _note_empty(axes[0], "通信几何缓存中没有可保障航段")
        axes[0].set_title("贪心最大覆盖选址的边际收益")

    selected = sites[_as_bool(sites["是否选中"])].copy()
    if len(selected):
        selected = selected.sort_values("承担区间数")
        labels = [
            "{}\n（悬停 {:.0f} m）".format(row["站点编号"], row["悬停海拔_m"])
            for _, row in selected.iterrows()
        ]
        counts = selected["承担区间数"].astype(float)
        bars = axes[1].barh(np.arange(len(selected)), counts, height=0.55,
                            color=PALETTE[2])
        axes[1].bar_label(bars, fmt="%.0f 条", padding=4, fontsize=9)
        axes[1].set_yticks(np.arange(len(selected)), labels)
        axes[1].set_xlim(0, max(counts.max() * 1.22, 1.0))
        axes[1].set_xlabel("承担航段数 / 条")
        axes[1].set_title("各选中中继站的实际保障负荷")
    else:
        _note_empty(axes[1], "没有选中任何中继站")
        axes[1].set_title("各选中中继站的实际保障负荷")

    fig.suptitle("中继选址依据：边际收益与站点负荷", fontsize=12)
    save(fig, "3_4", "中继选址依据", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-4


def _plot_joint_routes(sorties: pd.DataFrame, sites: pd.DataFrame) -> None:
    """联合航线图：运输航线（按机型配色）+ 选中中继站的往返航线。"""
    origin, services = load_nodes()
    node_map = {node["id"]: node for node in [origin, *services]}
    selected = sites[_as_bool(sites["是否选中"])]

    fig, ax = plt.subplots(figsize=(12.6, 7.8), constrained_layout=True)
    image = _dem_image(ax)
    fig.colorbar(image, ax=ax, fraction=0.032, pad=0.02, label="地面高程 / m")

    view = [(node["lon"], node["lat"]) for node in [origin, *services]]
    view += [(float(row["经度"]), float(row["纬度"])) for _, row in selected.iterrows()]
    _focus(ax, view, margin=0.14)

    for _, row in sorties.iterrows():
        route_ids = [origin["id"]]
        route_ids += [item for item in str(row["服务区访问顺序"]).split("->") if item]
        route_ids.append(origin["id"])
        points = [node_map[item] for item in route_ids if item in node_map]
        color = UAV_COLORS.get(str(row["机型"]).strip(), INK["muted"])
        for first, second in zip(points[:-1], points[1:]):
            ax.annotate("", xy=(second["lon"], second["lat"]),
                        xytext=(first["lon"], first["lat"]),
                        arrowprops={"arrowstyle": "-|>", "color": color,
                                    "alpha": 0.62, "linewidth": 0.85,
                                    "shrinkA": 3, "shrinkB": 3})

    for _, row in selected.iterrows():
        lon, lat = float(row["经度"]), float(row["纬度"])
        # 去程与返程共线，返程用弧形绕开，两条线才都看得见
        ax.annotate("", xy=(lon, lat), xytext=(origin["lon"], origin["lat"]),
                    arrowprops={"arrowstyle": "-|>", "color": RELAY_COLOR,
                                "linestyle": (0, (6, 3)), "linewidth": 1.5,
                                "alpha": 0.9})
        ax.annotate("", xy=(origin["lon"], origin["lat"]), xytext=(lon, lat),
                    arrowprops={"arrowstyle": "-|>", "color": RELAY_COLOR,
                                "linestyle": (0, (1, 2)), "linewidth": 1.5,
                                "alpha": 0.9, "connectionstyle": "arc3,rad=0.18"})
        ax.scatter(lon, lat, s=90, marker="D", color=RELAY_COLOR,
                   edgecolors="white", linewidths=0.8, zorder=7)
        ax.annotate("{}\n悬停 {:.0f} m".format(row["站点编号"], row["悬停海拔_m"]),
                    (lon, lat), textcoords="offset points", xytext=(7, 5),
                    fontsize=7.5, color=INK["primary"], zorder=8,
                    bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none",
                          "pad": 1.0})

    ax.scatter(origin["lon"], origin["lat"], s=120, marker="*", color=PALETTE[1],
               edgecolors="white", linewidths=0.6, zorder=9,
               label="O01 调度中心 / 网关 G01")
    ax.scatter([node["lon"] for node in services], [node["lat"] for node in services],
               s=22, color=INK["primary"], zorder=5, label="服务区")
    for node in services:
        ax.text(node["lon"], node["lat"], node["id"], fontsize=6.5, ha="left",
                va="bottom", color=INK["primary"], zorder=6)

    handles = []
    for uav_type in ("A", "B", "C"):
        count = int((sorties["机型"].astype(str).str.strip() == uav_type).sum())
        if count:
            handles.append(Line2D([], [], color=UAV_COLORS[uav_type], linewidth=2.2,
                                  label="运输机型 {}（{} 架次）".format(uav_type, count)))
    handles += [
        Line2D([], [], color=RELAY_COLOR, linewidth=1.8, linestyle=(0, (6, 3)),
               label="中继去程航线"),
        Line2D([], [], color=RELAY_COLOR, linewidth=1.8, linestyle=(0, (1, 2)),
               label="中继返程航线"),
        Line2D([], [], color=RELAY_COLOR, marker="D", linestyle="", markersize=8,
               label="选中中继站"),
    ]
    _legend(ax, handles, [item.get_label() for item in handles],
            loc="lower left", fontsize=8, ncol=2)

    ax.set_xlabel("经度")
    ax.set_ylabel("纬度")
    ax.set_title("联合调度航线图：运输航线与中继站往返航线")
    save(fig, "3_5", "联合航线图", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-5


def _plot_joint_gantt(sorties: pd.DataFrame, relay_sessions: pd.DataFrame) -> None:
    """联合甘特图：运输无人机 / 中继机 / 能源组件三段共用同一条时间轴。"""
    relay_data = load_q3_data()["relay"]
    relay_type = relay_data["type"]["id"]
    batteries = relay_data["batteries"]
    battery_config = batteries.get(relay_type)
    if battery_config is None:
        battery_config = list(batteries.values())[0] if batteries else {}
    full_charge = float(battery_config.get("full_charge_time_s", 0.0))

    fig, axes = plt.subplots(
        3, 1, figsize=(12.6, 9.6), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": [1.5, 0.7, 1.0]},
    )

    # --- 运输无人机（问题二图 2-6 的上半部） ---
    transport = sorties.sort_values(["开始时刻_s", "架次编号"]).reset_index(drop=True)
    for _, row in transport.iterrows():
        color = UAV_COLORS.get(str(row["机型"]).strip(), INK["muted"])
        start = float(row["开始时刻_s"])
        duration = float(row["结束时刻_s"]) - start
        axes[0].barh(row["无人机编号"], duration, left=start, height=0.62,
                     color=color, edgecolor="white", linewidth=0.5)
        axes[0].text(start + duration / 2.0, row["无人机编号"], str(row["架次编号"]),
                     ha="center", va="center", fontsize=5.4, color="white")
    axes[0].set_ylabel("运输无人机")
    axes[0].set_title("运输无人机架次占用（按机型着色）")
    handles = [Rectangle((0, 0), 1, 1, color=UAV_COLORS[key])
               for key in ("A", "B", "C")]
    _legend(axes[0], handles, ["A 型架次", "B 型架次", "C 型架次"],
            loc="upper right", ncol=3, fontsize=7.5)

    # --- 中继机：转场 → 建链（含待命）→ 在站服务 → 返回 ---
    relay_phases = [
        ("转场", INK["secondary"]),
        ("建链与待命", PALETTE[3]),
        ("在站服务", PALETTE[2]),
        ("返回", INK["secondary"]),
    ]
    for _, row in relay_sessions.iterrows():
        uav = row["中继机编号"]
        depart = float(row["出发时刻_s"])
        arrive = float(row["到位时刻_s"])
        service_start = float(row["服务开始_s"])
        service_end = float(row["服务结束_s"])
        back = float(row["返回时刻_s"])
        axes[1].barh(uav, max(arrive - depart, 0.0), left=depart, height=0.55,
                     color=relay_phases[0][1], edgecolor="white", linewidth=0.5)
        axes[1].barh(uav, max(service_start - arrive, 0.0), left=arrive, height=0.55,
                     color=relay_phases[1][1], edgecolor="white", linewidth=0.5)
        axes[1].barh(uav, max(service_end - service_start, 0.0), left=service_start,
                     height=0.55, color=relay_phases[2][1], edgecolor="white",
                     linewidth=0.5)
        axes[1].barh(uav, max(back - service_end, 0.0), left=service_end, height=0.55,
                     color=relay_phases[3][1], edgecolor="white", linewidth=0.5)
        axes[1].text((service_start + service_end) / 2.0, uav,
                     str(row["站点编号"]), ha="center", va="center", fontsize=5.6,
                     color="white")
    axes[1].set_ylabel("中继机")
    axes[1].set_title("中继机架次：转场 → 建链 → 在站服务 → 返回（标注悬停站）")
    handles = [Rectangle((0, 0), 1, 1, color=color) for _, color in relay_phases]
    _legend(axes[1], handles, [name for name, _ in relay_phases],
            loc="upper right", ncol=4, fontsize=7.5)

    # --- 能源组件：任务 + 快充 + 慢充 ---
    for _, row in relay_sessions.sort_values(["能源组件编号", "出发时刻_s"]).iterrows():
        component = row["能源组件编号"]
        depart = float(row["出发时刻_s"])
        back = float(row["返回时刻_s"])
        axes[2].barh(component, max(back - depart, 0.0), left=depart, height=0.58,
                     color=PALETTE[0], alpha=0.9)
        return_soc = float(row["返航SOC_%"]) / 100.0
        charge_total = float(row["充电时间_s"])
        if charge_total > 0:
            fast = (full_charge * 0.65 * max(0.0, 0.90 - return_soc) / 0.90
                    if return_soc < 0.90 else 0.0)
            fast = min(fast, charge_total)
            slow = max(0.0, charge_total - fast)
            axes[2].barh(component, fast, left=back, height=0.58,
                         color=PALETTE[1], alpha=0.9)
            axes[2].barh(component, slow, left=back + fast, height=0.58,
                         color=PALETTE[3], alpha=0.95)
        axes[2].text(depart + max(back - depart, 0.0) / 2.0, component,
                     "{:.0f}%".format(row["返航SOC_%"]), ha="center", va="center",
                     fontsize=5.4, color="white")
    axes[2].set_ylabel("能源组件")
    axes[2].set_xlabel("时间 / s")
    axes[2].set_title("中继能源组件：任务占用与两阶段充电")
    handles = [Rectangle((0, 0), 1, 1, color=PALETTE[0]),
               Rectangle((0, 0), 1, 1, color=PALETTE[1]),
               Rectangle((0, 0), 1, 1, color=PALETTE[3])]
    _legend(axes[2], handles, ["任务占用", "快充（→90%）", "慢充（90%→100%）"],
            loc="upper right", ncol=3, fontsize=7.5)

    for axis in axes:
        axis.invert_yaxis()
        # 顶部多留一行空白，图例才不压在数据条上
        axis.set_ylim(top=-0.95)
        axis.tick_params(axis="y", labelsize=8)
        for deadline, label in ((3600.0, "1 h"), (7200.0, "2 h"), (10800.0, "3 h")):
            axis.axvline(deadline, color=PALETTE[7], linewidth=1.0, alpha=0.7)
        axes[0].text(3600.0, 1.01, "1 h", transform=axes[0].get_xaxis_transform(),
                     ha="center", color=PALETTE[7], fontsize=8)
        axes[0].text(7200.0, 1.01, "2 h", transform=axes[0].get_xaxis_transform(),
                     ha="center", color=PALETTE[7], fontsize=8)
        axes[0].text(10800.0, 1.01, "3 h", transform=axes[0].get_xaxis_transform(),
                     ha="center", color=PALETTE[7], fontsize=8)

    fig.suptitle("联合调度甘特图：运输无人机 · 中继机 · 能源组件", fontsize=12)
    save(fig, "3_6", "联合调度甘特图", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-6


def _plot_comm_timeline(timeline: pd.DataFrame) -> None:
    """通信状态时间线：每个运输架次一行，色带表示直连 / 中继保障。"""
    frame = timeline.copy()
    frame["_sortie"] = frame["架次编号"].astype(str).str.strip()
    frame["_status"] = frame["保障方式"].astype(str).str.strip()
    # 保障站可能是「候选站列表」，条带上只标第一座，避免文字溢出
    frame["_station"] = [_station_ids(value)[0] if _station_ids(value) else ""
                         for value in frame["保障站编号"]]

    order = (frame.groupby("_sortie", sort=True)["区间起_s"].min()
             .sort_values(kind="stable").index.tolist())

    outage_total = 0.0
    bands: dict[str, list[tuple]] = {}
    for sortie, group in frame.groupby("_sortie", sort=True):
        records = []
        for _, row in group.iterrows():
            start = float(row["区间起_s"])
            end = float(row["区间止_s"])
            status = row["_status"]
            station = row["_station"] if status == RELAY else ""
            if status not in STATUS_COLORS:
                outage_total += max(end - start, 0.0)
            records.append((start, end, status, station))
        bands[sortie] = _merge_intervals(records)

    fig, ax = plt.subplots(figsize=(12.6, 7.4), constrained_layout=True)
    begin = float(frame["区间起_s"].min()) if len(frame) else 0.0
    span = max(float(frame["区间止_s"].max()) - begin, 1.0) if len(frame) else 1.0
    for index, sortie in enumerate(order):
        for start, end, status, station in bands[sortie]:
            color = STATUS_COLORS.get(status, STATUS_COLORS["中断"])
            ax.barh(index, max(end - start, 0.0), left=start, height=0.62,
                    color=color, edgecolor="white", linewidth=0.4,
                    hatch="" if status in STATUS_COLORS else "//",
                    alpha=0.95 if status != "中断" else 1.0, zorder=3)
            if station and (end - start) > 0.05 * span:
                ax.text((start + end) / 2.0, index, station, ha="center",
                        va="center", fontsize=5.4, color="white", zorder=4)

    ax.set_yticks(range(len(order)), order, fontsize=6.5)
    ax.set_ylim(max(len(order) - 0.5, 0.5), -0.5)
    ax.set_xlim(begin - 0.02 * span, begin + span * 1.04)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("运输架次")
    handles = [Rectangle((0, 0), 1, 1, color=STATUS_COLORS[DIRECT]),
               Rectangle((0, 0), 1, 1, color=STATUS_COLORS[RELAY]),
               Rectangle((0, 0), 1, 1, color=STATUS_COLORS["中断"], hatch="//")]
    labels = ["直连 G01", "中继保障（标注保障站）", "通信中断"]
    _legend(ax, handles, labels, loc="lower right", ncol=3, fontsize=8)
    ax.set_title(
        "通信状态时间线：{} 个运输架次全程零中断（中断合计 {:.0f} s）".format(
            len(order), outage_total)
    )
    save(fig, "3_7", "通信状态时间线", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-7


def _log_columns(log: pd.DataFrame) -> dict[str, str]:
    """定位迭代日志里的四个指标列。

    问题三日志由 q3_alns.py 写出，列名与原问题二日志（current_* 英文列）并不一致，
    两套命名都认，取到哪套用哪套。
    """
    names = {
        "iteration": ("iteration", "迭代"),
        # 问题三日志用的是「当前_*」「最优_*」前缀列，必须写全名——先前只写了
        # 「完工时间_s」，而日志里的列叫「当前_完工时间_s」，精确匹配不上，
        # 于是四指标列全部定位失败（返回空串），可行解云根本画不出来。
        "makespan": ("当前_完工时间_s", "current_makespan_s", "完工时间_s",
                     "最优_完工时间_s", "best_makespan_s"),
        "energy": ("当前_总能耗_kWh", "current_energy_kwh", "总能耗_kWh",
                   "最优_总能耗_kWh", "best_energy_kwh"),
        "timeliness": ("当前_及时性_s", "current_timeliness_s", "加权迟到时间_s",
                       "最优_及时性_s", "best_timeliness_s"),
        "outage": ("当前_中断时长_s", "中断时长_s"),
        "sorties": ("当前_架次数", "current_sorties", "架次数",
                    "最优_架次数", "best_sorties"),
        "relay_sorties": ("当前_中继架次", "中继架次"),
        "accepted": ("是否接受", "accepted"),
        "feasible": ("可行", "feasible"),
        # 每一轮真正评估过的**候选解**：可行解云要的是"搜索到达过哪些解"，而不是
        # "当前解走过哪里"——后者被拒绝的迭代不更新，云会塌成几个点。
        "cand_makespan": ("候选_完工时间_s",),
        "cand_energy": ("候选_总能耗_kWh",),
        "cand_timeliness": ("候选_及时性_s",),
        "cand_sorties": ("候选_架次数",),
        "cand_relay_sorties": ("候选_中继架次",),
        "cand_feasible": ("候选_可行",),
    }
    return {key: next((name for name in options if name in log.columns), "")
            for key, options in names.items()}


def _joint_point(experiment: pd.DataFrame, log: pd.DataFrame) -> dict:
    """问题三联合方案的四项指标：优先取主结果表，缺失时回落到迭代日志末行。"""
    if len(experiment):
        row = experiment.iloc[0]
        sorties = _first(row, ("两类架次数", "总架次数", "架次数"))
        if pd.isna(sorties):
            sorties = (_number(row, ("运输架次", "架次数"))
                       + _number(row, ("中继架次",)))
        return {
            "makespan": _number(row, ("联合完成时间_s", "联合完工时间_s", "完工时间_s")),
            "energy": _number(row, ("总能耗_kWh", "联合总能耗_kWh")),
            "timeliness": _number(row, ("加权迟到时间_s", "及时性_s")),
            "sorties": float(sorties),
        }
    if not len(log):
        raise ValueError("主结果表为空且迭代日志为空，无法定位问题三方案。")
    columns = _log_columns(log)
    last = log.iloc[-1]
    sorties = _number(last, (columns["sorties"],)) if columns["sorties"] else 0.0
    if columns["relay_sorties"]:
        sorties += _number(last, (columns["relay_sorties"],))
    return {
        "makespan": _number(last, (columns["makespan"],)),
        "energy": _number(last, (columns["energy"],)),
        "timeliness": _number(last, (columns["timeliness"],)),
        "sorties": sorties,
    }


def _plot_tradeoff_scenarios(compare: pd.DataFrame, log: pd.DataFrame) -> None:
    """左：多方案平行坐标；右：可行解云 + 各方案落点。

    对应「图 3-7 四指标权衡」。**不同权重下的综合目标值不可横向比较**（尺度是建模选择），
    所以平行坐标的每一根轴都按该轴自身的 min-max 归一化，并在轴旁标注实际值——比的是
    指标本身，不是综合分。
    """
    axes_spec = [
        ("加权迟到_s", "加权迟到 / s", True),
        ("联合完成时间_s", "联合完成时间 / h", False),
        ("总能耗_kWh", "总能耗 / kWh", False),
        ("两类架次数", "两类架次数", False),
    ]
    frame = compare.copy()
    frame["两类架次数"] = (frame["运输架次"].astype(float)
                      + frame["中继架次"].astype(float))
    if "联合完成时间_s" in frame:
        frame["_makespan_h"] = frame["联合完成时间_s"].astype(float) / 3600.0
    axes_spec[1] = ("_makespan_h", "联合完成时间 / h", False)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    # ---- 左：平行坐标 ----
    ax = axes[0]
    positions = np.arange(len(axes_spec))
    normalized = {}
    for index, (column, _, _) in enumerate(axes_spec):
        values = frame[column].astype(float)
        low, high = float(values.min()), float(values.max())
        span = high - low if high > low else 1.0
        normalized[column] = (values - low) / span
    for row_index, (_, row) in enumerate(frame.iterrows()):
        series = [normalized[column].iloc[row_index] for column, _, _ in axes_spec]
        is_base = "问题二基准" in str(row["方案"])
        ax.plot(positions, series,
                color=PALETTE[0] if is_base else PALETTE[row_index % 6 + 1],
                linewidth=2.4 if is_base else 1.8,
                linestyle="--" if is_base else "-",
                marker="o", markersize=5,
                label=str(row["方案"]), zorder=4 if is_base else 3)
    for index, (column, label, _) in enumerate(axes_spec):
        values = frame[column].astype(float)
        ax.scatter([index], [0.0], alpha=0.0)
        ax.annotate(f"{values.max():.0f}", (index, 1.0), ha="center", va="bottom",
                    fontsize=8, color=INK["secondary"])
        ax.annotate(f"{values.min():.0f}", (index, 0.0), ha="center", va="top",
                    fontsize=8, color=INK["secondary"])
    ax.set_xticks(positions, [label for _, label, _ in axes_spec], fontsize=9)
    ax.set_yticks([])
    ax.set_ylim(-0.09, 1.09)
    ax.set_title("各方案四指标平行坐标（每根轴各自归一化，标注实际值）", fontsize=10)
    ax.grid(axis="x", color=INK["grid"], linewidth=0.8)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    _legend(ax, loc="upper center", ncol=2, fontsize=7.5, framealpha=0.92)

    # ---- 右：可行解云 + 四维非支配解 + 方案落点 ----
    # 只画六个方案点是不够的：题目要的是"各指标之间的权衡关系"，而权衡关系体现在
    # **搜索可达的解集合**上——方案点只是集合里的几个特例。故先铺解云（取自迭代日志
    # 中被接受且可行的解），颜色=加权迟到、面积 ∝ 两类架次数，再把各方案点叠上去。
    ax = axes[1]
    handles: list = []
    labels: list[str] = []
    columns = _log_columns(log) if log is not None and len(log) else {}
    # 优先用候选解列（每轮都被记下），退回当前解列（只在接受时更新，点会很少）
    prefix = "cand_" if columns.get("cand_makespan") else ""
    cloud = None
    if columns.get(prefix + "makespan") and columns.get(prefix + "energy"):
        cloud = log.copy()
        if prefix and columns.get("cand_feasible"):
            cloud = cloud[cloud[columns["cand_feasible"]] == True]  # noqa: E712
        unique = [columns[key] for key in (prefix + "makespan", prefix + "energy",
                                           prefix + "timeliness",
                                           prefix + "sorties") if columns.get(key)]
        if unique:
            cloud = cloud.drop_duplicates(subset=unique)

    def field(key: str) -> str:
        """取解云用的列名：候选解优先，没有则用当前解。"""
        return columns.get(prefix + key) or columns.get(key, "")

    if cloud is not None and len(cloud):
        metrics = [field(key) for key in ("timeliness", "makespan", "energy",
                                          "sorties") if field(key)]
        values = cloud[metrics].astype(float).to_numpy()
        # 四项指标都是"越小越优"，故非支配 = 不存在另一解四项都不差且至少一项更小
        dominated = np.zeros(len(values), dtype=bool)
        for index in range(len(values)):
            dominated[index] = bool(np.any(
                np.all(values <= values[index], axis=1)
                & np.any(values < values[index], axis=1)))
        sizes = cloud[field("sorties")].astype(float)
        if field("relay_sorties"):
            sizes = sizes + cloud[field("relay_sorties")].astype(float)
        scatter = ax.scatter(
            cloud[field("makespan")].astype(float) / 3600.0,
            cloud[field("energy")].astype(float),
            c=(cloud[field("timeliness")].astype(float)
               if field("timeliness") else None),
            s=8.0 + 2.2 * sizes, cmap="viridis", alpha=0.45,
            edgecolors=np.where(dominated, "white", "#111111"),
            linewidths=np.where(dominated, 0.35, 1.3), zorder=3)
        fig.colorbar(scatter, ax=ax, fraction=0.035, pad=0.02,
                     label="加权迟到 / s")
        handles.append(Line2D([], [], marker="o", linestyle="", markersize=7,
                              markerfacecolor=PALETTE[2], markeredgecolor="white",
                              label="搜索到的可行解云（色=加权迟到，面积∝架次）"))
        handles.append(Line2D([], [], marker="o", linestyle="", markersize=7,
                              markerfacecolor=PALETTE[2], markeredgecolor="#111111",
                              markeredgewidth=1.6, label="四维非支配解"))

    for _, row in frame.iterrows():
        is_base = "问题二基准" in str(row["方案"])
        ax.scatter(float(row["_makespan_h"]), float(row["总能耗_kWh"]),
                   s=48.0 + 16.0 * float(row["两类架次数"]),
                   color=PALETTE[0] if is_base else PALETTE[7],
                   marker="s" if is_base else "D", alpha=0.92,
                   edgecolors=INK["primary"], linewidths=1.0, zorder=5)
        ax.annotate(str(row["方案"]),
                    (float(row["_makespan_h"]), float(row["总能耗_kWh"])),
                    textcoords="offset points", xytext=(9, 7), fontsize=8,
                    color=INK["primary"], zorder=6,
                    bbox={"facecolor": "white", "alpha": 0.8,
                          "edgecolor": "none", "pad": 1.2})
    handles.append(Line2D([], [], marker="D", linestyle="", markersize=8,
                          color=PALETTE[7], markeredgecolor=INK["primary"],
                          label="各权重方案落点"))
    handles.append(Line2D([], [], marker="s", linestyle="", markersize=8,
                          color=PALETTE[0], markeredgecolor=INK["primary"],
                          label="问题二基准（无中继）"))
    ax.set_xlabel("联合完成时间 / h")
    ax.set_ylabel("总能耗 / kWh")
    ax.set_title("可行解云、四维非支配解与各方案落点（点面积 ∝ 两类架次数）",
                 fontsize=10)
    _legend(ax, handles, [item.get_label() for item in handles],
            loc="best", fontsize=7.6, framealpha=0.92)
    save(fig, "3_12", "四指标权衡", formats=("png",))
    plt.close(fig)


def _plot_leg_profile(leg_cover: pd.DataFrame, sorties: pd.DataFrame) -> None:
    """图 3-3：一条典型航段的链路剖面。

    取「方案实际飞过、且中继区间占比最高」的 O01 出发航段。上图画地形剖面、计划巡航
    海拔、网关端点与投送点，并画出直连视线；下图画沿线各点的直连损耗与直连/接入门限。
    **一条航段上"哪一段直连、从哪一点起必须交给中继"一眼可见**，这是"中继不是可选
    而是必需品"的直接证据。
    """
    from q1_data import load_nodes
    from q2_evaluator import segment_geometry_between
    from q3_comms import gateway_position, link_budget
    from q3_data import load_q3_data
    from utils.dem_utils import elev_at
    origin_node, services = load_nodes()
    node_by_id = {n["id"]: n for n in [origin_node, *services]}
    q3 = load_q3_data()
    link = q3["link"]
    budget = link_budget(link)
    gateway = gateway_position(origin_node, link)

    flown = set()
    for order in sorties["服务区访问顺序"]:
        path = ["O01", *[s for s in str(order).split("->") if s], "O01"]
        flown |= {f"{a}->{b}" for a, b in zip(path[:-1], path[1:])}
    cover = leg_cover.copy()
    cover["_key"] = cover["起节点"].astype(str) + "->" + cover["讫节点"].astype(str)
    cover["_ratio"] = (cover["中继区间数"].astype(float)
                       / cover["区间数"].clip(lower=1).astype(float))
    candidates = cover[(cover["_key"].isin(flown))
                       & (cover["起节点"].astype(str) == "O01")
                       & (cover["中继区间数"].astype(float) > 0)]
    if candidates.empty:
        candidates = cover[cover["_key"].isin(flown)]
    if candidates.empty:
        candidates = cover
    kwargs = {"ascending": False, "key": lambda s: s.astype(float)}
    row = candidates.sort_values("_ratio", **kwargs).iloc[0]
    key = str(row["_key"])
    start_id, end_id = key.split("->")
    node_a, node_b = node_by_id[start_id], node_by_id[end_id]

    geometry = segment_geometry_between(node_a, node_b)
    distance = geometry["distance_m"]
    cruise = geometry["cruise_alt_m"]
    n = max(40, int(distance / 30.0) + 1)
    t = np.linspace(0.0, 1.0, n)
    lons = node_a["lon"] + (node_b["lon"] - node_a["lon"]) * t
    lats = node_a["lat"] + (node_b["lat"] - node_a["lat"]) * t
    ground = np.array([elev_at(lo, la) for lo, la in zip(lons, lats)])
    along = t * distance / 1000.0

    from q3_comms import path_loss_db

    direct_loss = np.array([path_loss_db((lo, la, cruise), gateway, link)[0]
                            for lo, la in zip(lons, lats)])

    fig, axes = plt.subplots(2, 1, figsize=(11.6, 7.4), sharex=True,
                             constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.2, 1.0]})

    axes[0].fill_between(along, 0.0, ground, color=PALETTE[2], alpha=0.28,
                         label="地面高程（30 m DEM）")
    axes[0].plot(along, ground, color=PALETTE[2], linewidth=1.2)
    axes[0].axhline(cruise, color=PALETTE[0], linewidth=1.8,
                    label=f"计划巡航海拔 {cruise:.0f} m（沿线最高地形 + 50 m）")
    axes[0].scatter([0.0], [origin_node["alt"] + link["gateway_agl"]], marker="*",
                    s=190, color=PALETTE[7], edgecolors=INK["primary"],
                    linewidths=0.9, zorder=6,
                    label=f"网关 {start_id} 天线（离地 {link['gateway_agl']:.0f} m）")
    axes[0].scatter([along[-1]], [node_b["alt"] + 30.0], marker="v", s=95,
                    color=PALETTE[1], edgecolors=INK["primary"], linewidths=0.9,
                    zorder=6, label=f"投送点 {end_id}（地面 + 30 m）")
    axes[0].plot([0.0, along[-1]],
                 [origin_node["alt"] + link["gateway_agl"], node_b["alt"] + 30.0],
                 color=INK["secondary"], linewidth=1.0, linestyle=(0, (5, 3)),
                 label="网关与投送点之间的直连视线")
    axes[0].set_ylabel("海拔 / m")
    # 两个步长不是一回事，标题里要分清：航迹采样 30 m（决定采样点个数），
    # 而每条视线的沿线采样是附录 3 规定的 15 m
    axes[0].set_title(f"图 3-3 航段 {key} 的通信链路剖面（{distance / 1000.0:.2f} km，"
                      f"{n} 个航迹采样点 @ 30 m，视线沿线采样 @ 15 m）", fontsize=10.5)
    _legend(axes[0], loc="upper left", fontsize=7.5, framealpha=0.92)

    axes[1].plot(along, direct_loss, color=PALETTE[0], linewidth=1.7,
                 label="运输机 → 网关直连损耗")
    axes[1].axhline(budget["transport_gateway"], color=PALETTE[0], linestyle="--",
                    linewidth=1.3,
                    label=f"直连门限 {budget['transport_gateway']:.0f} dB")
    axes[1].axhline(budget["transport_relay"], color=PALETTE[7], linestyle="--",
                    linewidth=1.3,
                    label=f"中继接入门限 {budget['transport_relay']:.0f} dB")
    broke = direct_loss > budget["transport_gateway"]
    if broke.any():
        axes[1].axvspan(along[broke][0], along[broke][-1], color=PALETTE[7],
                        alpha=0.12)
        axes[1].annotate("直连失效段：必须由中继接管",
                         ((along[broke][0] + along[broke][-1]) / 2.0,
                          float(np.nanmax(direct_loss)) * 0.99),
                         ha="center", va="top", fontsize=8.5, color=INK["primary"],
                         bbox={"facecolor": "white", "alpha": 0.85,
                               "edgecolor": "none", "pad": 1.5})
    axes[1].set_xlabel("沿线水平距离 / km")
    axes[1].set_ylabel("传播损耗 / dB")
    _legend(axes[1], loc="lower right", fontsize=7.5, framealpha=0.92)
    save(fig, "3_3", "航段链路剖面", formats=("png",))
    plt.close(fig)


def _plot_convergence(log: pd.DataFrame) -> None:
    """图 3-11：ALNS 搜索收敛、破坏算子权重自适应与各指标演化（照问题二图 2-4 改写）。

    左图区分"当前解"与"历史最优解"，并标注历史最优出现的位置；中图画各破坏算子的权重
    自适应演化；右图画各指标相对其最终值的演化，用于说明收敛来自哪一维的改善。
    """
    if log.empty or "迭代" not in log:
        return
    iteration = log["迭代"].astype(float)

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), constrained_layout=True)

    axes[0].plot(iteration, log["当前目标"].astype(float), color=PALETTE[0],
                 linewidth=1.2, alpha=0.75, label="当前解目标值")
    axes[0].plot(iteration, log["历史最优"].astype(float), color=PALETTE[7],
                 linewidth=2.2, label="历史最优目标值")
    best_index = int(log["历史最优"].astype(float).idxmin())
    axes[0].scatter([iteration.iloc[best_index]],
                    [float(log["历史最优"].iloc[best_index])], marker="*", s=170,
                    color=PALETTE[7], edgecolors=INK["primary"], linewidths=0.9,
                    zorder=6, label="历史最优")
    axes[0].annotate(f"{float(log['历史最优'].iloc[best_index]):.4f}\n"
                     f"（第 {int(iteration.iloc[best_index])} 次）",
                     (float(iteration.iloc[best_index]),
                      float(log["历史最优"].iloc[best_index])),
                     textcoords="offset points", xytext=(10, -6), fontsize=8,
                     color=INK["primary"],
                     bbox={"facecolor": "white", "alpha": 0.85,
                           "edgecolor": "none", "pad": 1.4})
    axes[0].set_xlabel("迭代次数")
    axes[0].set_ylabel("综合目标值")
    axes[0].set_title("收敛过程", fontsize=10)
    _legend(axes[0], loc="upper right", fontsize=7.5, framealpha=0.92)

    weight_columns = [column for column in log.columns
                      if str(column).startswith("权重_")]
    if weight_columns:
        for index, column in enumerate(weight_columns):
            axes[1].plot(iteration, log[column].astype(float),
                         color=PALETTE[index % len(PALETTE)], linewidth=1.5,
                         label=str(column).replace("权重_", ""))
        axes[1].set_yscale("log")
        axes[1].set_xlabel("迭代次数")
        axes[1].set_ylabel("算子权重（对数轴）")
        axes[1].set_title("破坏算子权重自适应演化", fontsize=10)
        _legend(axes[1], loc="upper right", fontsize=7.5, ncol=2, framealpha=0.92)

    indicator_specs = [
        ("最优_及时性_s", "加权迟到 / s", PALETTE[1]),
        ("最优_完工时间_s", "联合完成时间 / s", PALETTE[0]),
        ("最优_总能耗_kWh", "总能耗 / kWh", PALETTE[2]),
        ("最优_架次数", "运输架次数", PALETTE[3]),
    ]
    present = [(column, label, color) for column, label, color in indicator_specs
               if column in log.columns]
    for column, label, color in present:
        values = log[column].astype(float)
        final = float(values.iloc[-1])
        scale = final if abs(final) > 1e-9 else 1.0
        axes[2].plot(iteration, values / scale, color=color, linewidth=1.5,
                     label=label)
    axes[2].axhline(1.0, color=INK["grid"], linewidth=1.0, linestyle=":")
    axes[2].set_xlabel("迭代次数")
    axes[2].set_ylabel("相对最终值的比例")
    axes[2].set_title("各指标相对最终值的演化", fontsize=10)
    if present:
        labels = [label for _, label, _ in present]
        handles = [plt.Line2D([], [], color=color, linewidth=1.5) for _, _, color in present]
        axes[2].legend(handles, labels, loc="upper right", fontsize=7.5,
                       framealpha=0.92)

    save(fig, "3_11", "ALNS搜索收敛与算子演化", formats=("png",))
    plt.close(fig)


def _plot_tradeoff(log: pd.DataFrame, experiment: pd.DataFrame) -> None:
    """四指标权衡：联合完成时间 vs 总能耗，点面积=架次总数，颜色=及时性。

    若已由 ``q3_run.py --weights-sweep`` 产出 ``q3_scenario_compare.csv``，则改画
    多方案对比版（平行坐标 + 方案落点）；没有该表时退回单方案版。
    """
    try:
        compare = _read_csv("q3_scenario_compare.csv")
    except FileNotFoundError:
        compare = None
    if compare is not None and len(compare) > 1:
        _plot_tradeoff_scenarios(compare, log)
        return

    baseline = _read_csv("q2_experiment_main.csv",
                         hint="请先运行 code/q2_plot.py 生成问题二主结果表。")
    q2_row = baseline.iloc[0]
    q2_point = {
        "makespan": _number(q2_row, ("完工时间_s", "联合完成时间_s")),
        "energy": _number(q2_row, ("总能耗_kWh",)),
        "timeliness": _number(q2_row, ("加权迟到时间_s",)),
        "sorties": _number(q2_row, ("架次数", "两类架次数")),
    }
    q3_point = _joint_point(experiment, log)

    columns = _log_columns(log)
    cloud = log.copy()
    if columns["accepted"]:
        accepted = cloud[cloud[columns["accepted"]] == True]  # noqa: E712
        cloud = accepted if len(accepted) else cloud
    if columns["feasible"]:
        feasible = cloud[cloud[columns["feasible"]] == True]  # noqa: E712
        cloud = feasible if len(feasible) else cloud
    keep = [columns[key] for key in ("makespan", "energy", "sorties") if columns[key]]
    if columns["timeliness"]:
        keep.append(columns["timeliness"])
    if keep:
        cloud = cloud.drop_duplicates(subset=keep)

    # 颜色优先用及时性；问题三日志若没记及时性，退而用通信中断时长
    color_column = columns["timeliness"] or columns["outage"]
    color_label = ("及时性指标 / s" if columns["timeliness"]
                   else "通信中断时长 / s")
    sizes = cloud[columns["sorties"]].astype(float) if columns["sorties"] else None
    if columns["relay_sorties"] and columns["sorties"] != columns["relay_sorties"]:
        sizes = sizes + cloud[columns["relay_sorties"]].astype(float)

    fig, ax = plt.subplots(figsize=(11.0, 6.6), constrained_layout=True)
    scatter = ax.scatter(cloud[columns["makespan"]] / 3600.0,
                         cloud[columns["energy"]],
                         c=cloud[color_column] if color_column else None,
                         s=sizes * 16.0 if sizes is not None else 60.0,
                         cmap="viridis", alpha=0.55, edgecolors="white",
                         linewidths=0.4, label="搜索到的可行解云")
    fig.colorbar(scatter, ax=ax, fraction=0.035, pad=0.02, label=color_label)

    markers = [("问题二基准（无通信约束）", q2_point, PALETTE[0], "o"),
               ("问题三联合方案", q3_point, PALETTE[7], "D")]
    for label, point, color, marker in markers:
        ax.scatter(point["makespan"] / 3600.0, point["energy"], s=170,
                   marker=marker, color=color, edgecolors=INK["primary"],
                   linewidths=1.2, zorder=6, label=label)

    for label, point, _, _ in markers:
        right = point["makespan"] >= q2_point["makespan"]
        ax.annotate(
            "{}：{:.2f} h / {:.2f} kWh\n架次 {:.0f}，及时性 {:.0f} s".format(
                label.split("（")[0], point["makespan"] / 3600.0, point["energy"],
                point["sorties"], point["timeliness"]),
            (point["makespan"] / 3600.0, point["energy"]),
            textcoords="offset points",
            xytext=(12 if right else -12, 12),
            ha="left" if right else "right", va="bottom", fontsize=8,
            color=INK["primary"], zorder=7,
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 1.4},
        )

    if abs(q3_point["makespan"] - q2_point["makespan"]) > 1.0:
        ax.annotate(
            "", xy=(q3_point["makespan"] / 3600.0, q3_point["energy"]),
            xytext=(q2_point["makespan"] / 3600.0, q2_point["energy"]),
            arrowprops={"arrowstyle": "-|>", "color": INK["secondary"],
                        "linestyle": (0, (4, 3)), "linewidth": 1.2,
                        "connectionstyle": "arc3,rad=-0.25"},
            zorder=5,
        )

    ax.set_xlabel("联合完成时间 / h")
    ax.set_ylabel("总能耗 / kWh")
    ax.set_title("四指标权衡：通信保障的代价（点面积 ∝ 两类架次总数）")
    _legend(ax, loc="upper left", fontsize=8, framealpha=0.92)
    save(fig, "3_12", "四指标权衡", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-8


def _site_demand(sites: pd.DataFrame, relay_sessions: pd.DataFrame,
                 timeline: pd.DataFrame) -> dict[str, dict[str, list]]:
    """各选中站的通信需求区间、在中继在站窗口内的投影与未覆盖区间。"""
    selected = sites[_as_bool(sites["是否选中"])]
    site_ids = [str(value).strip() for value in selected["站点编号"]]

    windows: dict[str, list[tuple[float, float]]] = {site: [] for site in site_ids}
    for _, row in relay_sessions.iterrows():
        site = str(row["站点编号"]).strip()
        windows.setdefault(site, []).append(
            (float(row["服务开始_s"]), float(row["服务结束_s"]))
        )

    demands: dict[str, list[tuple[float, float, str]]] = {}
    relay_rows = timeline[timeline["保障方式"].astype(str).str.strip() == RELAY]
    for _, row in relay_rows.iterrows():
        start = float(row["区间起_s"])
        end = float(row["区间止_s"])
        site = _first_covering(_station_ids(row["保障站编号"]), start, end, windows)
        demands.setdefault(site, []).append(
            (start, end, str(row["架次编号"]).strip())
        )

    result = {}
    for site in sorted(set(list(demands) + list(windows))):
        site_demands = demands.get(site, [])
        site_windows = sorted(windows.get(site, []))
        uncovered = []
        for start, end, _ in site_demands:
            covered = any(start >= window_start - 1e-6 and end <= window_end + 1e-6
                          for window_start, window_end in site_windows)
            if not covered:
                uncovered.append((start, end, site))
        result[site] = {"demands": site_demands, "windows": site_windows,
                        "uncovered": uncovered}
    return result


def _continuity_checks(sites: pd.DataFrame, sorties: pd.DataFrame,
                       relay_sessions: pd.DataFrame, timeline: pd.DataFrame,
                       comm: dict) -> list[dict]:
    """独立复核：通信连续性、中继几何与两类资源的时间可行性。"""
    relay_config = load_q3_data()["relay"]["type"]
    energy_available = (float(relay_config["energy"])
                        * (1.0 - float(relay_config["soc_min"])))
    turn_time = float(relay_config["t_turn"])
    hover_max = float(relay_config["hover_agl_max"])
    origin, _ = load_nodes()
    link = load_q3_data()["link"]
    budget = link_budget(link)

    selected = sites[_as_bool(sites["是否选中"])]
    status = timeline["保障方式"].astype(str).str.strip()
    duration = (timeline["区间止_s"] - timeline["区间起_s"]).clip(lower=0.0)
    outage = float(duration[~status.isin(list(STATUS_COLORS))].sum())

    gaps = []
    for _, group in timeline.assign(_s=timeline["架次编号"].astype(str).str.strip()).groupby("_s"):
        ordered = group.sort_values("区间起_s")
        starts = ordered["区间起_s"].to_numpy(dtype=float)
        ends = ordered["区间止_s"].to_numpy(dtype=float)
        if len(ordered) > 1:
            gaps.extend(np.maximum(starts[1:] - ends[:-1], 0.0).tolist())
    worst_gap = float(max(gaps)) if gaps else 0.0

    def no_overlap(frame, key):
        for _, group in frame.sort_values(key).groupby(key):
            ordered = group.sort_values("开始时刻_s")
            starts = ordered["开始时刻_s"].to_numpy(dtype=float)
            ends = ordered["结束时刻_s"].to_numpy(dtype=float)
            if len(ordered) > 1 and np.any(starts[1:] - ends[:-1] < -1e-6):
                return False
        return True

    def charge_no_overlap(frame):
        for _, group in frame.sort_values("开始时刻_s").groupby("电池编号"):
            ordered = group.sort_values("开始时刻_s")
            rows = ordered.to_dict("records")
            for current, following in zip(rows, rows[1:]):
                free_at = current["结束时刻_s"] + current["充电时间_s"]
                if following["开始时刻_s"] + 1e-6 < free_at:
                    return False
        return True

    def component_no_overlap(frame):
        for _, group in frame.sort_values("出发时刻_s").groupby("能源组件编号"):
            ordered = group.sort_values("出发时刻_s")
            rows = ordered.to_dict("records")
            for current, following in zip(rows, rows[1:]):
                free_at = current["返回时刻_s"] + current["充电时间_s"]
                if following["出发时刻_s"] + 1e-6 < free_at:
                    return False
        return True

    def relay_turnaround(frame):
        for _, group in frame.sort_values("出发时刻_s").groupby("中继机编号"):
            ordered = group.sort_values("出发时刻_s")
            rows = ordered.to_dict("records")
            for current, following in zip(rows, rows[1:]):
                if following["出发时刻_s"] + 1e-6 < current["返回时刻_s"] + turn_time:
                    return False
        return True

    relay_soc_ok = bool(
        (relay_sessions["返航SOC_%"].astype(float)
         >= 100.0 * float(relay_config["soc_min"]) - 1e-6).all()
    ) if len(relay_sessions) else True
    relay_energy_ok = bool(
        (relay_sessions["总能耗_kWh"].astype(float) <= energy_available + 1e-9).all()
    ) if len(relay_sessions) else True

    demand_map = _site_demand(sites, relay_sessions, timeline)
    uncovered_all = [item for info in demand_map.values() for item in info["uncovered"]]

    geometry_ok = True
    gateway_ok = True
    for _, row in selected.iterrows():
        hover_agl = float(row["悬停离地_m"])
        ground = elev_at(float(row["经度"]), float(row["纬度"]))
        if not np.isfinite(ground) or hover_agl > hover_max + 1e-9:
            geometry_ok = False
        point = (float(row["经度"]), float(row["纬度"]), float(row["悬停海拔_m"]))
        if not gateway_visible(point, origin, link, budget):
            gateway_ok = False

    relay_order_ok = True
    for _, row in relay_sessions.iterrows():
        chain = [float(row["出发时刻_s"]), float(row["到位时刻_s"]),
                 float(row["建链时刻_s"]), float(row["服务开始_s"]),
                 float(row["服务结束_s"]), float(row["返回时刻_s"])]
        if any(later < earlier - 1e-6 for earlier, later in zip(chain, chain[1:])):
            relay_order_ok = False

    feasible_legs = (set(comm.get("direct_legs", []))
                    | set(comm.get("leg_blind", {})))
    leg_ok = True
    missing_legs = []
    if feasible_legs:
        # 航段必须从**运输路线**取，不能按时间线相邻行反推：一条航段现在会被划成
        # 「直连—中继—直连」多条区间行，逐行反推会推出 A->A 这类根本不存在的航段。
        for _, row in sorties.iterrows():
            route = ["O01"]
            route += [item for item in str(row["服务区访问顺序"]).split("->") if item]
            route.append("O01")
            for first, second in zip(route[:-1], route[1:]):
                key = "{}->{}".format(first, second)
                if key not in feasible_legs:
                    leg_ok = False
                    missing_legs.append(key)

    relay_rows = timeline[status == RELAY]
    relay_station_ok = (all(_station_ids(value) for value in relay_rows["保障站编号"])
                        if len(relay_rows) else True)

    def mark(value):
        return bool(value)

    checks = [
        {"检查项": "运输架次全程无通信中断", "是否通过": mark(outage <= 1e-6),
         "说明": "中断合计 {:.0f} s".format(outage)},
        {"检查项": "通信时间线无缝覆盖", "是否通过": mark(worst_gap <= 1.0),
         "说明": "最大空档 {:.0f} s".format(worst_gap)},
        {"检查项": "航段保障方式均有效", "是否通过": mark(
            bool(status.isin([DIRECT, RELAY]).all()) and relay_station_ok),
         "说明": "直连 / 中继两类，中继段均标注站点"},
        {"检查项": "航段属于通信可行集合", "是否通过": mark(leg_ok),
         "说明": "不可行航段 {} 条".format(len(missing_legs))},
        {"检查项": "同一运输无人机架次不重叠", "是否通过": mark(
            no_overlap(sorties, "无人机编号")), "说明": "{} 架无人机".format(
            sorties["无人机编号"].nunique())},
        {"检查项": "同一电池任务与充电不重叠", "是否通过": mark(
            charge_no_overlap(sorties)), "说明": "{} 组共享电池".format(
            sorties["电池编号"].nunique())},
        {"检查项": "中继站悬停在 DEM 内且离地 ≤ {:.0f} m".format(hover_max),
         "是否通过": mark(geometry_ok),
         "说明": "{} 座选中站".format(len(selected))},
        {"检查项": "选中站回传 G01 链路可用", "是否通过": mark(gateway_ok),
         "说明": "按 15 m 视线复核"},
        {"检查项": "中继架次能耗不超组件预算", "是否通过": mark(relay_energy_ok),
         "说明": "单架次上限 {:.2f} kWh".format(energy_available)},
        {"检查项": "中继返航 SOC 不低于下限", "是否通过": mark(relay_soc_ok),
         "说明": "下限 {:.0f}%".format(100.0 * float(relay_config["soc_min"]))},
        {"检查项": "能源组件任务与充电不重叠", "是否通过": mark(
            component_no_overlap(relay_sessions)), "说明": "{} 组组件周转".format(
            relay_sessions["能源组件编号"].nunique())},
        {"检查项": "同一中继机相邻架次满足周转", "是否通过": mark(
            relay_turnaround(relay_sessions)),
         "说明": "周转时间 {:.0f} s".format(turn_time)},
        {"检查项": "中继架次时序单调", "是否通过": mark(relay_order_ok),
         "说明": "出发≤到位≤建链≤服务≤返回"},
        {"检查项": "在站服务窗口覆盖全部通信需求", "是否通过": mark(
            not uncovered_all), "说明": "未覆盖需求 {} 段".format(len(uncovered_all))},
    ]
    return checks


def _plot_feasibility(sites: pd.DataFrame, sorties: pd.DataFrame,
                      relay_sessions: pd.DataFrame, timeline: pd.DataFrame,
                      comm: dict) -> None:
    """左：各站通信需求与中继在站窗口的覆盖关系；右：独立复核一览。"""
    demand_map = _site_demand(sites, relay_sessions, timeline)
    checks = _continuity_checks(sites, sorties, relay_sessions, timeline, comm)

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 7.2), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    stations = sorted(site for site, info in demand_map.items()
                      if info["demands"] or info["windows"])
    if stations:
        for index, site in enumerate(stations):
            for start, end in demand_map[site]["windows"]:
                axes[0].barh(index, max(end - start, 0.0), left=start, height=0.72,
                             color=PALETTE[2], alpha=0.40, edgecolor=PALETTE[2],
                             linewidth=0.8, zorder=2)
            for start, end, _ in demand_map[site]["demands"]:
                axes[0].barh(index, max(end - start, 0.0), left=start, height=0.26,
                             color=PALETTE[0], zorder=4)
            for start, end, _ in demand_map[site]["uncovered"]:
                axes[0].barh(index, max(end - start, 0.0), left=start, height=0.26,
                             color=PALETTE[7], zorder=5)
        axes[0].set_yticks(range(len(stations)), stations)
        axes[0].set_ylim(len(stations) - 0.5, -0.5)
        axes[0].set_xlabel("时间 / s")
        axes[0].set_ylabel("选中中继站")
        handles = [Rectangle((0, 0), 1, 1, color=PALETTE[2], alpha=0.40),
                   Rectangle((0, 0), 1, 1, color=PALETTE[0]),
                   Rectangle((0, 0), 1, 1, color=PALETTE[7])]
        _legend(axes[0], handles,
                ["中继在站服务窗口", "通信保障需求区间", "需求落在窗口之外"],
                loc="lower right", fontsize=8, ncol=2)
    else:
        _note_empty(axes[0], "没有中继保障需求")
    axes[0].set_title("各站通信需求与在站服务窗口的覆盖关系")

    axes[1].set_xticks([])
    axes[1].set_yticks(range(len(checks)),
                       [item["检查项"] for item in reversed(checks)], fontsize=8.5)
    axes[1].set_ylim(-0.7, len(checks) - 0.3)
    axes[1].set_xlim(0, 1)
    axes[1].grid(False)
    axes[1].tick_params(length=0)
    for spine in axes[1].spines.values():
        spine.set_visible(False)
    for index, item in enumerate(reversed(checks)):
        passed = bool(item["是否通过"])
        color = PALETTE[2] if passed else PALETTE[7]
        axes[1].add_patch(Rectangle((0.02, index - 0.33), 0.96, 0.66, color=color,
                                    alpha=0.88))
        axes[1].text(0.5, index, "{}　{}".format("通过" if passed else "不通过",
                                                 item["说明"]),
                     ha="center", va="center", fontsize=8.5, color="white")
    axes[1].set_title("独立复核：{} / {} 项检查通过".format(
        sum(1 for item in checks if item["是否通过"]), len(checks)))

    fig.suptitle("可行性与通信连续性检验", fontsize=12)
    save(fig, "3_13", "可行性与通信连续性检验", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-8 逐箱送达


def _plot_deliveries(sorties: pd.DataFrame, deliveries: pd.DataFrame) -> None:
    """逐箱送达时刻：80 个货箱逐行排列，横轴送达时刻，连线指向各自时限。

    问题二图 2-7 的第三问版。纵轴由「服务区」改成**逐箱**（按送达时刻升序），
    于是既能一眼看出整体节奏，也能逐箱核对：连线向右表示提前余量，向左表示迟到；
    ``t_first`` 非空的箱子在硬时限处加三角标记；医疗物资换用菱形标记。

    结果表里没有「箱—架次」对应关系，``sorties`` 只用来在顶部铺一条架次飞行时段带，
    便于判断某个送达时刻落在哪段架次窗口内。
    """
    frame = deliveries.copy()
    frame["_deadline"] = frame["t_first"].fillna(frame["t_expect"]).astype(float)
    if frame["_deadline"].isna().any():
        raise ValueError("q3_deliveries.csv 中 t_first 与 t_expect 同时为空，无法定位时限。")
    frame = frame.sort_values(["delivery_time_s", "box_id"]).reset_index(drop=True)
    frame["_y"] = np.arange(len(frame), dtype=float)
    frame["_medical"] = frame["type"].astype(str).str.strip() == "医疗物资"
    frame["_hard"] = frame["t_first"].notna()
    frame["_late"] = frame["delivery_time_s"].astype(float) > frame["_deadline"] + 1e-9

    right = max(float(frame["_deadline"].max()),
                float(frame["delivery_time_s"].max()))

    fig, ax = plt.subplots(figsize=(11.0, 10.2), constrained_layout=True)

    # 顶部架次时段带：全部架次叠在一条带上，颜色更深处即并发更密
    for _, row in sorties.iterrows():
        ax.barh(-2.0, max(float(row["结束时刻_s"]) - float(row["开始时刻_s"]), 0.0),
                left=float(row["开始时刻_s"]), height=1.2, color=INK["secondary"],
                alpha=0.16, zorder=2)
    ax.text(0.0, -3.4, "运输架次飞行时段（{} 架次，重叠处更深）".format(len(sorties)),
            fontsize=7.5, color=INK["secondary"], va="center")

    for _, row in frame.iterrows():
        ax.plot([row["delivery_time_s"], row["_deadline"]], [row["_y"], row["_y"]],
                color=PALETTE[7] if row["_late"] else PALETTE[2],
                linewidth=0.7, alpha=0.62, zorder=3)

    for mask, marker, size, color in (
        (~frame["_medical"], "o", 26.0, PALETTE[0]),
        (frame["_medical"], "D", 28.0, PALETTE[1]),
    ):
        ax.scatter(frame.loc[mask, "delivery_time_s"], frame.loc[mask, "_y"],
                   marker=marker, s=size, color=color, edgecolors="white",
                   linewidths=0.35, zorder=5)
    hard = frame[frame["_hard"]]
    ax.scatter(hard["_deadline"], hard["_y"], marker="^", s=34.0, color=PALETTE[7],
               edgecolors="white", linewidths=0.3, zorder=6)
    # 迟到箱直接标箱号：一屏之内就能定位到具体哪几箱，不用回查表格
    for _, row in frame[frame["_late"]].iterrows():
        ax.annotate(str(row["box_id"]), (row["delivery_time_s"], row["_y"]),
                    textcoords="offset points", xytext=(7, 0), fontsize=6.5,
                    color=PALETTE[7], va="center", zorder=7,
                    bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none",
                          "pad": 0.6})

    ax.set_yticks(frame["_y"], frame["box_id"], fontsize=4.8)
    ax.set_ylim(len(frame) - 0.5, -4.3)
    ax.set_xlim(0.0, right * 1.06)
    ax.grid(axis="y", linewidth=0.3, alpha=0.6)
    ax.set_xlabel("送达时刻 / s")
    ax.set_ylabel("货箱（按送达时刻升序）")
    ax.set_title("逐箱送达时刻：共 {} 箱，{} 箱迟到（{} 箱超过硬时限）".format(
        len(frame), int(frame["_late"].sum()),
        int((frame["_late"] & frame["_hard"]).sum())))

    handles = [
        Line2D([], [], marker="o", linestyle="", color=PALETTE[0], label="其他货箱"),
        Line2D([], [], marker="D", linestyle="", color=PALETTE[1], label="医疗物资"),
        Line2D([], [], color=PALETTE[2], linewidth=1.4, label="提前余量（连线向右）"),
        Line2D([], [], color=PALETTE[7], linewidth=1.4, label="迟到方向（连线向左）"),
        Line2D([], [], marker="^", linestyle="", color=PALETTE[7],
               label="硬时限 $t_{first}$"),
        Rectangle((0, 0), 1, 1, color=INK["secondary"], alpha=0.16, label="运输架次时段"),
    ]
    _legend(ax, handles, [item.get_label() for item in handles],
            loc="upper right", ncol=2, fontsize=8)
    save(fig, "3_8", "逐箱送达时刻", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-9


def _plot_relay_soc(sessions: pd.DataFrame, sites: pd.DataFrame) -> None:
    """中继能源组件 SOC 轨迹：任务段近似线性下降，充电段两阶段回升。

    对应问题二图 2-8，但对象换成**中继能源组件**。结果表只记录架次结束时的 SOC，
    所以任务段按「出发满电 100% → 返航 SOC」线性近似；返回后的充电按附录的两阶段
    模型画：SOC < 90% 为快充、≥ 90% 为慢充，总时长取该行的 ``充电时间_s``。
    同一组件多次架次连成一条轨迹，中途待命段保持满电。

    ``sites`` 只用于在标题里标注选中站数量与被保障的站点数，不参与画线。
    """
    relay_data = load_q3_data()["relay"]
    relay_config = relay_data["type"]
    relay_type = str(relay_config["id"])
    battery_config = relay_data["batteries"].get(relay_type)
    if battery_config is None:
        battery_config = next(iter(relay_data["batteries"].values()), {})
    full_charge = float(battery_config.get("full_charge_time_s", 0.0))
    soc_min = 100.0 * float(relay_config["soc_min"])
    selected = sites[_as_bool(sites["是否选中"])]

    frame = sessions.copy()
    frame["_component"] = frame["能源组件编号"].astype(str).str.strip()
    frame = frame.sort_values(["_component", "出发时刻_s"]).reset_index(drop=True)
    components = sorted(frame["_component"].unique())
    x_right = max(float((frame["返回时刻_s"] + frame["充电时间_s"]).max()), 1.0)
    fig, ax = plt.subplots(figsize=(11.0, 5.8), constrained_layout=True)

    session_index = 0
    for index, (component, group) in enumerate(frame.groupby("_component", sort=True)):
        times: list[float] = []
        socs: list[float] = []
        for _, row in group.iterrows():
            depart = float(row["出发时刻_s"])
            back = float(row["返回时刻_s"])
            return_soc = float(row["返航SOC_%"]) / 100.0
            total = max(float(row["充电时间_s"]), 0.0)
            fast = (min(full_charge * 0.65 * (0.90 - return_soc) / 0.90, total)
                    if return_soc < 0.90 else 0.0)
            times += [depart, back]
            socs += [100.0, return_soc * 100.0]
            if return_soc < 0.90:
                times.append(back + fast)
                socs.append(90.0)
            times.append(back + total)
            socs.append(100.0)
        ax.plot(times, socs, color=COMPONENT_COLORS[index % len(COMPONENT_COLORS)],
                linewidth=1.4, marker="o", markersize=2.6, markerfacecolor="white",
                label=component, zorder=4)
        # 在站服务段中点直接标出保障站，避免再靠颜色辨认架次；
        # 相邻架次的标注上下错开，两块牌子才不会挤在一起
        for _, row in group.iterrows():
            start = float(row["服务开始_s"])
            end = float(row["服务结束_s"])
            depart = float(row["出发时刻_s"])
            span = max(float(row["返回时刻_s"]) - depart, 1e-9)
            soc_mid = 100.0 - (100.0 - float(row["返航SOC_%"])) * (
                (start + end) / 2.0 - depart) / span
            ax.annotate(str(row["站点编号"]), ((start + end) / 2.0, soc_mid),
                        textcoords="offset points",
                        xytext=(6, 6) if session_index % 2 == 0 else (6, -14),
                        fontsize=6.5, color=INK["primary"], zorder=6,
                        bbox={"facecolor": "white", "alpha": 0.72,
                              "edgecolor": "none", "pad": 0.8})
            session_index += 1

    ax.axhline(soc_min, color=PALETTE[7], linestyle="--", linewidth=1.0, zorder=3)
    ax.axhline(90.0, color=INK["secondary"], linestyle=":", linewidth=1.0, zorder=3)

    ax.set_xlabel("时间 / s")
    ax.set_ylabel("能源组件 SOC / %")
    ax.set_xlim(0.0, x_right * 1.04)
    ax.set_ylim(0.0, 105.0)
    ax.set_title(
        "中继能源组件 SOC 轨迹：{} 次架次 / {} 组组件，保障 {} 座选中站"
        "（任务段按能耗线性近似）".format(
            len(frame), len(components), len(selected)))
    # 两条门槛线并入图例：线旁的空白处都已被轨迹占用，直接标字会压住曲线
    handles = [
        Line2D([], [], color=COMPONENT_COLORS[index % len(COMPONENT_COLORS)],
               marker="o", markerfacecolor="white", markersize=4.0, linewidth=1.4,
               label=component)
        for index, component in enumerate(components)
    ]
    handles += [
        Line2D([], [], color=PALETTE[7], linestyle="--", linewidth=1.2,
               label="返航下限 {:.0f}%".format(soc_min)),
        Line2D([], [], color=INK["secondary"], linestyle=":", linewidth=1.2,
               label="快充 / 慢充分界 90%"),
    ]
    _legend(ax, handles, [item.get_label() for item in handles],
            loc="lower right", ncol=3, fontsize=8)
    save(fig, "3_9", "中继能源组件SOC轨迹", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-10


def _resource_horizon(sorties: pd.DataFrame,
                      relay_sessions: pd.DataFrame) -> float:
    """各类资源的最晚释放时刻（含充电/换电），用作占比统计的共同视界。"""
    ends = [float((sorties["结束时刻_s"] + sorties["充电时间_s"]).max()),
            float((sorties["结束时刻_s"] + sorties["换电时间_s"]).max())]
    if len(relay_sessions):
        ends.append(float((relay_sessions["返回时刻_s"]
                           + relay_sessions["充电时间_s"]).max()))
    return max(ends)


def _stacked_share(axis, frame: pd.DataFrame, horizon: float, title: str,
                   xlabel: str, ylabel: str) -> None:
    """把「占用 / 充电 / 空闲」时长堆叠成占比横条，并配一张小图例。"""
    percent = frame.div(horizon).mul(100.0)
    percent.plot.barh(stacked=True, ax=axis, legend=False,
                      color=[RESOURCE_COLORS[column] for column in percent.columns])
    axis.set_xlim(0.0, 100.0)
    axis.set_xlabel(xlabel)
    # pandas 会把索引名当纵轴标签（resource / 电池编号），统一改成中文资源名
    axis.set_ylabel(ylabel)
    axis.set_title(title, fontsize=10)
    axis.invert_yaxis()
    axis.tick_params(axis="y", labelsize=7.5)
    handles = [Rectangle((0, 0), 1, 1, color=RESOURCE_COLORS[column])
               for column in percent.columns]
    _legend(axis, handles, list(percent.columns), loc="lower right", ncol=2,
            fontsize=6.8)


def _plot_resource_occupancy(sorties: pd.DataFrame, relay_sessions: pd.DataFrame,
                             sites: pd.DataFrame) -> None:
    """四类资源的占用—充电—空闲画像：运输无人机 / 共享电池 / 中继机 / 能源组件。

    对应问题二图 2-10，问题三的资源扩成四类。横轴视界取**所有资源的最晚释放时刻**
    （含充电），比联合完工时间略长，这样各资源的空闲占比都非负、可横向比较。

    运输无人机的飞行段按航段几何重算（航路固定，与调度无关）；准备、装箱、交接三段
    合并为「地面作业」——结果表未记录逐架次的装箱数，无法再细分。底部一格画任意时刻
    的在飞/充电并发量与库存上限对照（运输类走左轴、中继类走右轴）。

    ``sites`` 只用于标题里的选中站数量标注。
    """
    from q2_data import load_problem_data  # noqa: PLC0415  （读资源清单，较重，按需导入）
    from q2_evaluator import segment_geometry_between  # noqa: PLC0415

    data = load_problem_data()
    nodes = {node["id"]: node for node in [data["origin"], *data["services"]]}
    transport_count = len(data["resources"]["vehicles"])
    battery_count = sum(int(item["count"])
                        for item in data["resources"]["batteries"].values())

    relay_data = load_q3_data()["relay"]
    relay_config = relay_data["type"]
    relay_type = str(relay_config["id"])
    component_count = int(relay_data["batteries"].get(
        relay_type, next(iter(relay_data["batteries"].values()), {})).get("count", 0))
    relay_count = len(relay_data["vehicles"])
    turn_time = float(relay_config["t_turn"])
    selected = sites[_as_bool(sites["是否选中"])]

    transport = sorties.copy()
    transport["_task"] = transport["结束时刻_s"] - transport["开始时刻_s"]
    transport["_release"] = transport["结束时刻_s"] + transport["充电时间_s"]
    if len(relay_sessions):
        relay = relay_sessions.copy()
        relay["_task"] = relay["返回时刻_s"] - relay["出发时刻_s"]
        relay["_release"] = relay["返回时刻_s"] + relay["充电时间_s"]
    else:
        relay = relay_sessions.copy()
    horizon = max(_resource_horizon(sorties, relay_sessions), 1.0)

    # --- 运输无人机：飞行 / 地面作业 / 换电 / 空闲 ---
    uav_rows = []
    for _, row in transport.iterrows():
        uav = data["uav_types"][str(row["机型"]).strip()]
        route = ["O01"]
        route += [item for item in str(row["服务区访问顺序"]).split("->") if item]
        route.append("O01")
        flight = 0.0
        for first, second in zip(route[:-1], route[1:]):
            geometry = segment_geometry_between(nodes[first], nodes[second])
            flight += segment_time(uav, geometry["distance_m"], geometry["climb_m"],
                                   geometry["descent_m"])
        flight = min(flight, float(row["_task"]))
        uav_rows.append({"resource": str(row["无人机编号"]).strip(),
                         "地面作业": float(row["_task"]) - flight, "飞行": flight,
                         "换电": float(row["换电时间_s"])})
    uav_frame = pd.DataFrame(uav_rows).groupby("resource", sort=True).sum()
    uav_frame["空闲"] = (horizon - uav_frame.sum(axis=1)).clip(lower=0.0)

    # --- 运输共享电池：任务占用 / 充电 / 待命 ---
    battery_frame = transport.groupby("电池编号", sort=True).agg(
        任务占用=("_task", "sum"), 充电=("充电时间_s", "sum"))
    battery_frame["待命"] = (horizon - battery_frame.sum(axis=1)).clip(lower=0.0)

    # --- 中继机：任务占用 / 换电周转 / 空闲 ---
    relay_rows = []
    for uav, group in relay.groupby(relay["中继机编号"].astype(str).str.strip(),
                                    sort=True):
        relay_rows.append({"resource": uav, "任务占用": float(group["_task"].sum()),
                           "换电周转": turn_time * max(len(group) - 1, 0)})
    relay_frame = (pd.DataFrame(relay_rows).set_index("resource")
                   if relay_rows else pd.DataFrame(columns=["任务占用", "换电周转"]))
    relay_frame["空闲"] = (horizon - relay_frame.sum(axis=1)).clip(lower=0.0)

    # --- 中继能源组件：任务占用 / 充电 / 待命 ---
    component_rows = []
    for component, group in relay.groupby(
            relay["能源组件编号"].astype(str).str.strip(), sort=True):
        component_rows.append({"resource": component,
                               "任务占用": float(group["_task"].sum()),
                               "充电": float(group["充电时间_s"].sum())})
    component_frame = (pd.DataFrame(component_rows).set_index("resource")
                       if component_rows
                       else pd.DataFrame(columns=["任务占用", "充电"]))
    component_frame["待命"] = (horizon - component_frame.sum(axis=1)).clip(lower=0.0)

    fig = plt.figure(figsize=(15.4, 9.4), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.05])
    panels = [
        (grid[0, 0], uav_frame, "运输无人机", "运输无人机占用占比（{} 架）".format(
            transport_count)),
        (grid[0, 1], battery_frame, "共享电池", "运输共享电池占比（库存 {} 组）".format(
            battery_count)),
        (grid[0, 2], relay_frame, "中继机", "中继机占用占比（{} 架）".format(
            relay_count)),
        (grid[0, 3], component_frame, "能源组件", "中继能源组件占比（库存 {} 组）".format(
            component_count)),
    ]
    for position, (spec, frame, ylabel, title) in enumerate(panels):
        axis = fig.add_subplot(spec)
        if not len(frame):
            _note_empty(axis, "结果表中没有该类资源")
            axis.set_title(title, fontsize=10)
            continue
        _stacked_share(axis, frame, horizon, title,
                       "占比 / %" if position else "占比 / %（视界 {:.0f} s）".format(horizon),
                       ylabel)

    # --- 并发占用与库存上限 ---
    axis = fig.add_subplot(grid[1, :])
    moments = {0.0, horizon}
    moments |= {float(value) for value in transport["开始时刻_s"]}
    moments |= {float(value) for value in transport["结束时刻_s"]}
    moments |= {float(value) for value in transport["_release"]}
    if len(relay):
        moments |= {float(value) for value in relay["出发时刻_s"]}
        moments |= {float(value) for value in relay["返回时刻_s"]}
        moments |= {float(value) for value in relay["_release"]}
    moments = sorted(moments)

    def count(frame, start_column: str, end_column: str) -> list[int]:
        if not len(frame):
            return [0] * len(moments)
        starts = frame[start_column].to_numpy(dtype=float)
        ends = frame[end_column].to_numpy(dtype=float)
        return [int(((starts <= moment) & (ends > moment)).sum())
                for moment in moments]

    transport_flight = count(transport, "开始时刻_s", "结束时刻_s")
    transport_charge = count(transport, "结束时刻_s", "_release")
    relay_flight = count(relay, "出发时刻_s", "返回时刻_s")
    relay_charge = count(relay, "返回时刻_s", "_release")

    # 中继类并发量小、库存也小，单独走右轴：曲线与它自己的上限线同一刻度，
    # 才能一眼看出「贴着上限跑」还是「留有余量」
    twin = axis.twinx()
    for target, values, color, label in (
        (axis, transport_flight, PALETTE[0], "在飞运输无人机"),
        (axis, transport_charge, PALETTE[1], "充电中运输电池"),
        (twin, relay_flight, RELAY_COLOR, "在飞中继机"),
        (twin, relay_charge, PALETTE[2], "充电中能源组件"),
    ):
        target.step(moments, values, where="post", color=color, linewidth=1.8,
                    label=label, zorder=4)
    for target, limit, color, label, style in (
        (axis, transport_count, PALETTE[0], "运输无人机库存 {}".format(transport_count), (0, (5, 2))),
        (axis, battery_count, PALETTE[1], "运输电池库存 {}".format(battery_count), (0, (1, 2))),
        (twin, relay_count, RELAY_COLOR, "中继机库存 {}".format(relay_count), (0, (5, 2))),
        (twin, component_count, PALETTE[2], "能源组件库存 {}".format(component_count), (0, (1, 2))),
    ):
        target.axhline(limit, color=color, linestyle=style, linewidth=1.1, alpha=0.85,
                       label=label, zorder=3)

    axis.set_ylim(0.0, max(transport_count, battery_count) * 1.42)
    twin.set_ylim(0.0, max(relay_count, component_count) * 1.42)
    twin.grid(False)
    axis.set_xlim(0.0, horizon * 1.01)
    axis.set_xlabel("时间 / s")
    axis.set_ylabel("运输类并发量 / 架（组）")
    twin.set_ylabel("中继类并发量 / 架（组）")
    axis.set_title(
        "任意时刻并发占用与库存上限对照（视界 {:.0f} s = 全部资源最晚释放时刻，"
        "0 值段即库存有余量；左轴运输类，右轴中继类）".format(horizon), fontsize=10)
    handles, labels = axis.get_legend_handles_labels()
    twin_handles, twin_labels = twin.get_legend_handles_labels()
    _legend(axis, handles + twin_handles, labels + twin_labels,
            loc="upper center", ncol=4, fontsize=7.5, framealpha=0.95)

    fig.suptitle(
        "资源可行性占用画像：四类资源的占用—充电—空闲与并发上限对照"
        "（中继侧选中 {} 座站）".format(len(selected)), fontsize=12)
    save(fig, "3_10", "资源可行性占用画像", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 调度


def _plot_roadmap() -> None:
    """图 3-0：问题三技术路线总览（仿问题二图 2-0 的框图风格）。

    与问题二最大的结构差别是**多出一个通信物理层**：链路预算与视线判定是一次性预计算，
    与时间无关（附录 2 把巡航海拔定为「该航段最高地形 + 50 m」，轨迹是静态直线），
    所以「哪座站能覆盖哪条航段」可以事先算成矩阵，时间维只剩「哪架运输机何时走哪条
    航段」。三层由此定形：链路层（几何，一次）→ 空间层（选址，一次）→ 时间层（每次
    解码都跑，是搜索的评价核心）。
    """
    fig, ax = plt.subplots(figsize=(11.2, 10.4))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 10.4)
    ax.axis("off")

    ink = "#222222"
    fill = "#d5e8dc"
    flow = "#2a8a8a"

    def stage(y, label):
        ax.add_patch(Rectangle((0.35, y), 10.50, 1.00, facecolor="none",
                               edgecolor=ink, linewidth=1.4, linestyle=(0, (7, 4))))
        ax.text(0.58, y + 1.00 - 0.14, label, ha="left", va="top",
                fontsize=8.6, color=ink, linespacing=1.4)

    def chips(y, items, fontsize=7.6, face=fill):
        # 左栏留给阶段标签：标签是两行中文，必须整段落在 2.75 之前，否则会压到小框上
        left, right, gap = 2.75, 10.70, 0.10
        width = (right - left - gap * (len(items) - 1)) / len(items)
        for index, text in enumerate(items):
            x = left + index * (width + gap)
            ax.add_patch(Rectangle((x, y), width, 0.50, facecolor=face, edgecolor="none"))
            ax.text(x + width / 2, y + 0.25, text, ha="center", va="center",
                    fontsize=fontsize, color=ink, linespacing=1.3)

    def down(y_from, y_to):
        """行间只用一个实心三角表示承接关系，不画箭杆。"""
        cy = (y_from + y_to) / 2
        ax.add_patch(Polygon([[4.90 - 0.14, cy + 0.09], [4.90 + 0.14, cy + 0.09],
                              [4.90, cy - 0.09]], closed=True,
                             facecolor=flow, edgecolor="none"))

    rows = [
        ("数据输入", ["运输机与货箱数据", "中继机参数（附录 2）",
                      "链路参数（附录 3）", "30 m 数字高程模型"]),
        ("链路层\n通信物理量（一次预计算）",
         ["链路预算与三类门限", "直连 / 接入 / 回传半径",
          "15 m 步长视线判定", "逐航段盲区与候选站"]),
        ("空间层\n中继站选址（贪心覆盖）",
         ["候选悬停网格（离地 300 m）", "回传链路可用性筛除",
          "盲区航段与投送点接入覆盖", "按边际收益定站数"]),
        ("时间层\n联合解码（单趟交错）",
         ["运输：排序＋机与电池分配", "中继：覆盖 / 前伸 / 延长",
          "排不上则本架次整体后移", "架次周转与组件充电"]),
        ("方案评价\n与筛选",
         ["硬约束检查", "零中断校验（100 /h、5 /5 min）",
          "六指标联合目标", "退火接受＋自适应权重"]),
    ]

    y = 9.05
    for label, items in rows:
        stage(y, label)
        chips(y + 0.26, items)
        down(y, y - 0.30)
        y -= 1.32

    stage(y, "输出")
    ax.add_patch(Rectangle((2.75, y + 0.26), 5.45, 0.50,
                           facecolor="#f6d9a8", edgecolor="none"))
    ax.text(5.47, y + 0.51, "推荐联合调度方案：运输架次 · 中继架次 · 逐箱送达 · 通信时间线",
            ha="center", va="center", fontsize=7.8, color=ink)
    ax.annotate("", xy=(9.20, y + 0.51), xytext=(8.25, y + 0.51),
                arrowprops=dict(arrowstyle="-|>", color="#5b8c5a",
                                linewidth=1.8, mutation_scale=16))
    ax.add_patch(Rectangle((9.25, y + 0.20), 1.40, 0.62, facecolor="none",
                           edgecolor="#2a7f8f", linewidth=1.4))
    ax.text(9.95, y + 0.51, "独立可行性\n与通信连续性\n复核（11 项）", ha="center",
            va="center", fontsize=7.0, color=ink, linespacing=1.35)

    ax.set_title("问题三技术路线：通信约束下的运输与中继联合调度", pad=10, fontsize=13)
    save(fig, "3_0", "问题三技术路线", formats=("png",))
    plt.close(fig)


def main() -> None:
    logger = bootstrap("q3_plot")
    setup()

    sites = _read_csv("q3_sites.csv")
    leg_cover = _read_csv("q3_leg_cover.csv")
    sorties = _read_csv("q3_sorties.csv")
    deliveries = _read_csv("q3_deliveries.csv")
    relay_sessions = _read_csv("q3_relay_sessions.csv")
    timeline = _read_csv("q3_comm_timeline.csv")
    log = _read_csv("q3_alns_log.csv")
    experiment = _read_csv("q3_experiment_main.csv")
    comm = _read_json("q3_comm_tables.json")

    logger.info("开始生成问题三图表")

    _plot_roadmap()
    _plot_link_budget()
    _plot_shadow(leg_cover, sorties, sites)
    _plot_leg_profile(leg_cover, sorties)
    _plot_site_selection(sites, comm)
    _plot_joint_routes(sorties, sites)
    _plot_joint_gantt(sorties, relay_sessions)
    _plot_comm_timeline(timeline)
    _plot_deliveries(sorties, deliveries)
    _plot_relay_soc(relay_sessions, sites)
    _plot_resource_occupancy(sorties, relay_sessions, sites)
    _plot_convergence(log)
    _plot_tradeoff(log, experiment)
    _plot_feasibility(sites, sorties, relay_sessions, timeline, comm)

    logger.info("问题三结果图表已生成。")


if __name__ == "__main__":
    main()
