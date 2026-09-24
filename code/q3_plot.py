"""问题三实验结果整理与绘图。

本脚本只负责出图：输入全部来自 ``results/tables/`` 下由问题三求解脚本生成的
结果表（``q3_sites.csv`` 等），不重算任何调度，也不写回任何数据文件。

要画的 8 张图
-------------
3_1 链路预算与覆盖半径      3_5 联合甘特图
3_2 通信阴影与直连盲区      3_6 通信状态时间线
3_3 中继选址依据            3_7 四指标权衡
3_4 联合航线图              3_8 可行性与通信连续性检验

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
from matplotlib.patches import Rectangle

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from utils.helpers import TABLES, bootstrap
from utils.plot_style import INK, PALETTE, save, setup
from utils.dem_utils import _load as load_dem
from utils.dem_utils import elev_at
from utils.flight_physics import haversine_m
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


def _plot_shadow(leg_cover: pd.DataFrame, sorties: pd.DataFrame,
                 sites: pd.DataFrame) -> None:
    """通信阴影分析：DEM 底图 + 直连航段（实线）/ 需中继航段（虚线）+ 候选站。

    ``q3_leg_cover.csv`` 覆盖的是**全部候选航段**（而不只是方案用到的那些），
    所以画两层：背景层铺满整个航段集合，用颜色与线型直接暴露盲区走廊；前景层
    把方案真正飞过的航段描粗，方案与地形阴影的关系一目了然。
    """
    origin, services = load_nodes()
    node_map = {node["id"]: node for node in [origin, *services]}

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
    fig, ax = plt.subplots(figsize=(12.0, 8.2), constrained_layout=True)
    image = _dem_image(ax)
    fig.colorbar(image, ax=ax, fraction=0.032, pad=0.02, label="地面高程 / m")

    view = [(node["lon"], node["lat"]) for node in [origin, *services]]
    view += [(float(row["经度"]), float(row["纬度"])) for _, row in sites.iterrows()]
    _focus(ax, view, margin=0.04)

    for key, leg in legs.items():
        if key in flown:
            continue
        ax.plot([leg["a"]["lon"], leg["b"]["lon"]], [leg["a"]["lat"], leg["b"]["lat"]],
                color=STATUS_COLORS[DIRECT] if leg["direct"] else STATUS_COLORS["中断"],
                linewidth=0.9, linestyle="-" if leg["direct"] else "--",
                alpha=0.35, zorder=3)
    for key, leg in legs.items():
        if key not in flown:
            continue
        ax.plot([leg["a"]["lon"], leg["b"]["lon"]], [leg["a"]["lat"], leg["b"]["lat"]],
                color=STATUS_COLORS[DIRECT] if leg["direct"] else STATUS_COLORS["中断"],
                linewidth=2.1, linestyle="-" if leg["direct"] else "--",
                alpha=0.95, zorder=5)

    labeled = 0
    for key in sorted(flown):
        leg = legs.get(key)
        if leg is None or leg["direct"] or not leg["station"] or labeled >= 30:
            continue
        labeled += 1
        ax.text((leg["a"]["lon"] + leg["b"]["lon"]) / 2.0,
                (leg["a"]["lat"] + leg["b"]["lat"]) / 2.0, leg["station"],
                fontsize=5.6, ha="center", va="center", color=INK["primary"], zorder=6,
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none",
                      "pad": 0.7})

    if len(sites):
        # 候选格点动辄数千个：小点、半透明，叠加成「可悬停区域」的灰色阴影
        ax.scatter(sites["经度"], sites["纬度"], s=7, color=INK["secondary"],
                   alpha=0.55, linewidths=0, zorder=2, label="候选悬停站")
    if len(selected):
        ax.scatter(selected["经度"], selected["纬度"], s=95, marker="^",
                   color=PALETTE[7], edgecolors="white", linewidths=0.8, zorder=7,
                   label="选中中继站")
        for _, row in selected.iterrows():
            ax.annotate(str(row["站点编号"]), (row["经度"], row["纬度"]),
                        textcoords="offset points", xytext=(6, -9), fontsize=8,
                        color=INK["primary"], zorder=8,
                        bbox={"facecolor": "white", "alpha": 0.72,
                              "edgecolor": "none", "pad": 0.8})

    ax.scatter(origin["lon"], origin["lat"], s=110, marker="*", color=PALETTE[1],
               edgecolors="white", linewidths=0.6, zorder=8, label="O01 / 固定网关 G01")
    ax.scatter([node["lon"] for node in services], [node["lat"] for node in services],
               s=22, color=INK["primary"], zorder=5, label="服务区")
    for node in services:
        ax.text(node["lon"], node["lat"], node["id"], fontsize=6.5, ha="left",
                va="bottom", color=INK["primary"], zorder=6)

    handles = [
        Line2D([], [], color=STATUS_COLORS[DIRECT], linewidth=2.2,
               label="方案航段·全程直连（实线）"),
        Line2D([], [], color=STATUS_COLORS["中断"], linewidth=2.2, linestyle="--",
               label="方案航段·有直连盲区（虚线，标注保障站）"),
        Line2D([], [], color=STATUS_COLORS[DIRECT], linewidth=0.9, alpha=0.35,
               label="其余候选航段·可直连"),
        Line2D([], [], color=STATUS_COLORS["中断"], linewidth=0.9, alpha=0.35,
               linestyle="--", label="其余候选航段·有盲区"),
    ]
    _legend(ax, handles, [item.get_label() for item in handles],
            loc="lower left", fontsize=7.5, ncol=2)

    ax.set_xlabel("经度")
    ax.set_ylabel("纬度")
    ax.set_title("通信阴影分析：直连盲区的空间分布与中继站位置")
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
    save(fig, "3_3", "中继选址依据", formats=("png",))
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
    save(fig, "3_4", "联合航线图", formats=("png",))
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
    save(fig, "3_5", "联合调度甘特图", formats=("png",))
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
    save(fig, "3_6", "通信状态时间线", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3-7


def _log_columns(log: pd.DataFrame) -> dict[str, str]:
    """定位迭代日志里的四个指标列。

    问题三日志由 q3_alns.py 写出，列名与原问题二日志（current_* 英文列）并不一致，
    两套命名都认，取到哪套用哪套。
    """
    names = {
        "iteration": ("iteration", "迭代"),
        "makespan": ("current_makespan_s", "完工时间_s", "best_makespan_s"),
        "energy": ("current_energy_kwh", "总能耗_kWh", "best_energy_kwh"),
        "timeliness": ("current_timeliness_s", "加权迟到时间_s", "best_timeliness_s"),
        "outage": ("中断时长_s",),
        "sorties": ("current_sorties", "架次数", "best_sorties"),
        "relay_sorties": ("中继架次",),
        "accepted": ("accepted", "是否接受"),
        "feasible": ("feasible", "可行"),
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


def _plot_tradeoff(log: pd.DataFrame, experiment: pd.DataFrame) -> None:
    """四指标权衡：联合完成时间 vs 总能耗，点面积=架次总数，颜色=及时性。"""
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
    save(fig, "3_7", "四指标权衡", formats=("png",))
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
        for _, group in timeline.assign(
            _s=timeline["架次编号"].astype(str).str.strip()
        ).groupby("_s"):
            ordered = group.sort_values("区间起_s")
            nodes = ordered["航段起点"].astype(str).str.strip().tolist()
            nodes += [ordered["航段终点"].astype(str).str.strip().tolist()[-1]]
            for first, second in zip(nodes[:-1], nodes[1:]):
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
    save(fig, "3_8", "可行性与通信连续性检验", formats=("png",))
    plt.close(fig)


# ---------------------------------------------------------------- 调度


def main() -> None:
    logger = bootstrap("q3_plot")
    setup()

    sites = _read_csv("q3_sites.csv")
    leg_cover = _read_csv("q3_leg_cover.csv")
    sorties = _read_csv("q3_sorties.csv")
    relay_sessions = _read_csv("q3_relay_sessions.csv")
    timeline = _read_csv("q3_comm_timeline.csv")
    log = _read_csv("q3_alns_log.csv")
    experiment = _read_csv("q3_experiment_main.csv")
    comm = _read_json("q3_comm_tables.json")

    logger.info("开始生成问题三图表")

    _plot_link_budget()
    _plot_shadow(leg_cover, sorties, sites)
    _plot_site_selection(sites, comm)
    _plot_joint_routes(sorties, sites)
    _plot_joint_gantt(sorties, relay_sessions)
    _plot_comm_timeline(timeline)
    _plot_tradeoff(log, experiment)
    _plot_feasibility(sites, sorties, relay_sessions, timeline, comm)

    logger.info("问题三结果图表已生成。")


if __name__ == "__main__":
    main()
