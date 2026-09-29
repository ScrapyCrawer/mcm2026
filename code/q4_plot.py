# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题四实验结果整理与绘图。

只读 ``results/tables/q4_*.csv`` 与问题三的冻结结果，不重算任何分区或调度。

要画的 4 张图
-------------
4_1 原子执行单元与架次耦合网络
4_2 分区枚举全景（配置规模—均衡—缺口—冗余）
4_3 两种分区方式的比较与缺口归因
4_4 推荐分区地图（K=2 / K=3）

用法
----
    conda run --no-capture-output -n mcm python code/q4_plot.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from utils.helpers import TABLES, bootstrap
from utils.plot_style import INK, PALETTE, setup  # noqa: E402
from utils.plot_style import save as _save  # noqa: E402


def save(fig, number: str, name: str, formats: tuple[str, ...] = ("png",)):
    """问题四只出 PNG（用户口径），不生成 PDF。"""
    return _save(fig, number, name, formats=formats)


from q4_run import BALANCE_CAP, pick_endpoints  # noqa: E402

RESOURCE_LABEL = ["运输无人机A", "运输无人机B", "运输无人机C",
                  "共享电池A", "共享电池B", "共享电池C",
                  "中继无人机", "中继能源组件"]
SHORT = ["运输机A", "运输机B", "运输机C", "电池A", "电池B", "电池C", "中继机", "能源组件"]


# ---------------------------------------------------------------- 地图辅助


def _dem_image(ax, alpha: float = 0.72):
    """铺 DEM 底图（低绿高红）。DEM 不可用时静默跳过，不让出图失败。"""
    from utils.dem_utils import _load as load_dem
    dem = load_dem()
    values, lat, lon = dem["z"], dem["lat"], dem["lon"]
    if lat[0] > lat[-1]:
        values = np.flipud(values)
    extent = (float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max()))
    return ax.imshow(values, extent=extent, origin="lower", cmap="RdYlGn_r",
                     alpha=alpha, aspect="auto")


def _focus(ax, points, margin: float = 0.10) -> None:
    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    span_lon = max(lons) - min(lons) or 1e-3
    span_lat = max(lats) - min(lats) or 1e-3
    ax.set_xlim(min(lons) - span_lon * margin, max(lons) + span_lon * margin)
    ax.set_ylim(min(lats) - span_lat * margin, max(lats) + span_lat * margin)


def _hull(ax, points, color, alpha: float = 0.16) -> None:
    """给一个单元画凸包；点太少或共线时退化为圆形标记。"""
    if len(points) >= 3:
        try:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(np.array(points))
            patch = Polygon(np.array(points)[hull.vertices], closed=True,
                            facecolor=color, edgecolor=color, alpha=alpha, lw=1.6)
            ax.add_patch(patch)
            return
        except Exception:
            pass
    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    ax.scatter(lons, lats, s=320, facecolor=color, edgecolor=color,
               alpha=alpha, zorder=2)
    for lon, lat in points:
        ax.add_patch(plt.Circle((lon, lat), 0.0016, facecolor=color,
                                edgecolor=color, alpha=alpha, zorder=2))


# ---------------------------------------------------------------- 数据


def load_tables() -> dict[str, object]:
    tables: dict[str, object] = {}
    tables["units"] = pd.read_csv(TABLES / "q4_atomic_units.csv", encoding="utf-8-sig")
    tables["main"] = pd.read_csv(TABLES / "q4_experiment_main.csv", encoding="utf-8-sig")
    for k in (2, 3):
        tables[f"part{k}"] = pd.read_csv(TABLES / f"q4_partition_k{k}.csv",
                                         encoding="utf-8-sig")
    tables["sorties"] = pd.read_csv(TABLES / "q3_sorties.csv", encoding="utf-8-sig")
    for k in (2, 3):
        for tag in "AB":
            for kind, prefix in (("assign", "q4_assign"), ("relax", "q4_relax"),
                                 ("rec", "q4_recommended")):
                try:
                    tables[f"{kind}{k}{tag}"] = pd.read_csv(
                        TABLES / f"{prefix}_k{k}_{tag}.csv", encoding="utf-8-sig")
                except FileNotFoundError:
                    pass
    from q1_data import load_nodes
    origin, services = load_nodes()
    tables["origin"] = origin
    tables["services"] = {s["id"]: s for s in services}
    stations = pd.read_csv(TABLES / "q3_sites.csv", encoding="utf-8-sig")
    chosen = stations[stations["是否选中"].astype(str).str.strip().str.lower() == "true"]
    tables["stations"] = {
        str(row["站点编号"]): {"lon": float(row["经度"]), "lat": float(row["纬度"])}
        for _, row in chosen.iterrows()
    }
    return tables


def unit_of_site(units: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for _, row in units.iterrows():
        for site in str(row["服务区"]).split("、"):
            mapping[site.strip()] = str(row["原子单元"])
    return mapping


# ---------------------------------------------------------------- 图 4-1


def plot_units(tables, groups_of: dict[str, list[str]] | None = None,
               title: str = "问题三方案的架次耦合网络与原子执行单元",
               number: str = "4_1") -> None:
    """耦合网络：同一架次的服务区连边，同色凸包 = 不可拆单元。"""
    units = tables["units"]
    sorties = tables["sorties"]
    services = tables["services"]
    origin = tables["origin"]
    mapping = unit_of_site(units)

    if groups_of is None:
        groups_of = {str(r["原子单元"]): [r["服务区"]] for _, r in units.iterrows()}
        groups = [[site.strip() for site in str(r["服务区"]).split("、")]
                  for _, r in units.iterrows()]
        labels = [str(r["原子单元"]) for _, r in units.iterrows()]
    else:
        groups = groups_of["groups"]
        labels = groups_of["labels"]

    fig, ax = plt.subplots(figsize=(10.5, 7.4))
    _dem_image(ax)

    # 运输航线（浅色细线）：每个架次的完整路径 O01 → 服务区… → O01
    for _, row in sorties.iterrows():
        seq = [s.strip() for s in str(row["服务区访问顺序"]).split("->")
               if s.strip().startswith("S")]
        if not seq:
            continue
        path = [origin] + [services[s] for s in seq if s in services] + [origin]
        ax.plot([p["lon"] for p in path], [p["lat"] for p in path],
                color=INK["muted"], lw=0.9, alpha=0.6, zorder=2)

    # 同一架次的全部服务区两两连边（构成"不可拆"约束）
    weight: dict[tuple[str, str], int] = {}
    for _, row in sorties.iterrows():
        seq = [s.strip() for s in str(row["服务区访问顺序"]).split("->")
               if s.strip().startswith("S")]
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                key = tuple(sorted((seq[i], seq[j])))
                weight[key] = weight.get(key, 0) + 1
    for (a, b), times in weight.items():
        if a not in services or b not in services:
            continue
        ax.plot([services[a]["lon"], services[b]["lon"]],
                [services[a]["lat"], services[b]["lat"]],
                color=INK["primary"], lw=1.0 + 1.6 * times, alpha=0.55, zorder=3)

    # 只有真被架次耦合起来的单元才需要上色：单点单元本质相同，统一用灰，避免
    # 11 个单元去挤 8 色调色板造成的颜色重复（U01 与 U09 会撞色）。
    coupled = [i for i, g in enumerate(groups) if len(g) > 1]
    lone = [i for i, g in enumerate(groups) if len(g) == 1]
    palette_of = {i: PALETTE[rank % len(PALETTE)] for rank, i in enumerate(coupled)}

    def color_of(index: int) -> str:
        return palette_of.get(index, INK["muted"])

    points = []
    for index, group in enumerate(groups):
        coords = [(services[s]["lon"], services[s]["lat"])
                  for s in group if s in services]
        points.extend(coords)
        _hull(ax, coords, color_of(index))

    for index, group in enumerate(groups):
        color = color_of(index)
        for site in group:
            if site not in services:
                continue
            record = services[site]
            ax.scatter(record["lon"], record["lat"], s=95, color=color,
                       edgecolor="white", lw=1.3, zorder=6)
            ax.annotate(site, (record["lon"], record["lat"]),
                        xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=8.5, zorder=7)

    ax.scatter(origin["lon"], origin["lat"], s=260, marker="*",
               color="#d1495b",
               edgecolor="white", lw=1.2, zorder=8)
    ax.annotate("O01", (origin["lon"], origin["lat"]), xytext=(8, -12),
                textcoords="offset points", fontsize=9, zorder=8)

    handles = [Line2D([], [], marker="s", ls="", color=color_of(i),
                      label=f"{labels[i]}：{len(groups[i])} 区（{'、'.join(groups[i])}）")
               for i in coupled]
    if lone:
        handles.append(Line2D([], [], marker="s", ls="", color=INK["muted"],
                              label=f"无耦合服务区（{len(lone)} 个单元）"))
    handles.append(Line2D([], [], color=INK["primary"], lw=2.2, alpha=0.6,
                          label="同一架次串联（粗 = 共同架次多）"))
    handles.append(Line2D([], [], color=INK["muted"], lw=0.9, alpha=0.7,
                          label="运输航线（O01 → 服务区 → O01）"))
    ax.legend(handles=handles, loc="lower left", fontsize=8.5, framealpha=0.9)
    ax.set_xlabel("经度 (°E)")
    ax.set_ylabel("纬度 (°N)")
    ax.set_title(title, fontsize=12)
    _focus(ax, points)
    fig.tight_layout()
    save(fig, number, "架次耦合网络与原子单元")
    plt.close(fig)


# ---------------------------------------------------------------- 图 4-2


def plot_panorama(tables) -> None:
    """分区枚举全景：全部合法划分在「规模—均衡—缺口—冗余」四维上的分布。"""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), sharey=False)
    for ax, k in zip(axes, (2, 3)):
        frame = tables[f"part{k}"]
        sizes = frame["配置规模"].to_numpy(float)
        betas = frame["均衡偏差"].to_numpy(float)
        gaps = frame["加权缺口"].to_numpy(float)
        reds = frame["冗余"].to_numpy(float)

        scat = ax.scatter(sizes, betas, s=8 + reds * 4.0, c=gaps, cmap="RdYlBu_r",
                          alpha=0.55, edgecolor="none", zorder=3)
        fig.colorbar(scat, ax=ax, label="加权缺口", pad=0.02)

        # 帕累托前沿：规模与均衡同时不可再改进的点
        front = []
        for i in range(len(frame)):
            dominated = ((sizes <= sizes[i]) & (betas <= betas[i])
                         & ((sizes < sizes[i]) | (betas < betas[i]))).any()
            if not dominated:
                front.append(i)
        order = np.argsort(sizes[front])
        ax.plot(sizes[front][order], betas[front][order], color=INK["primary"],
                lw=1.4, ls="--", alpha=0.8, zorder=4, label="帕累托前沿")

        gap_bound, plan_a, plan_b = pick_endpoints(frame)
        marks = [(gap_bound.name, "缺口下界", "P", "#8a8a8a", 110),
                 (plan_a.name, "方案 A（推荐）", "*", "#d1495b", 200),
                 (plan_b.name, "方案 B", "D", "#2a78d6", 110)]
        for index, label, marker, color, size in marks:
            ax.scatter(sizes[index], betas[index], s=size, marker=marker,
                       color=color, edgecolor="white", lw=1.2, zorder=6,
                       label=label)
        ax.axhline(BALANCE_CAP, color="#c0392b", lw=1.1, ls=":", alpha=0.8,
                   label=f"均衡上限 β={BALANCE_CAP:.2f}")

        ax.set_xlabel("配置规模（8 类资源数量之和）")
        ax.set_ylabel("工作量均衡偏差 $\\beta$（0 = 完全均分）")
        ax.set_title(f"({'ab'[k - 2]}) K = {k}：共 {len(frame)} 种划分",
                     fontsize=11)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5, loc="best")
    fig.suptitle("分区枚举全景：规模、均衡、缺口与冗余",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "4_2", "分区枚举全景")
    plt.close(fig)


# ---------------------------------------------------------------- 图 4-3


def plot_compare(tables) -> None:
    """两种分区方式 × 两个端点方案，逐类资源与库存对比 + 缺口归因。"""
    main = tables["main"]
    order = ["联合执行", 2, 3]
    rows = []
    for k in order:
        subset = main[main["任务组数K"].astype(str) == str(k)]
        for _, row in subset.iterrows():
            rows.append(row)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8),
                             gridspec_kw={"width_ratios": [1.55, 1.0]})

    # (a) 逐类资源对比
    ax = axes[0]
    inventory = np.array([4, 2, 2, 6, 4, 4, 2, 6], float)
    names = [f"{r['任务组数K']}·{r['口径']}" for r in rows]
    x = np.arange(len(RESOURCE_LABEL))
    width = 0.8 / len(rows)
    for index, row in enumerate(rows):
        values = np.array([float(row[label]) for label in RESOURCE_LABEL])
        offset = (index - (len(rows) - 1) / 2) * width
        ax.bar(x + offset, values, width * 0.92,
               color=PALETTE[index % len(PALETTE)], edgecolor="white", lw=0.5,
               label=names[index])
    for position, cap in enumerate(inventory):
        ax.plot([position - 0.45, position + 0.45], [cap, cap],
                color=INK["primary"], lw=2.0, zorder=5)
    ax.plot([], [], color=INK["primary"], lw=2.0, label="现有库存")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("数量（架 / 组）")
    ax.set_title("(a) 8 类资源的配置规模与库存对比", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # (b) 四个维度归一化对比
    ax = axes[1]
    metrics = ["配置规模", "冗余", "加权缺口", "缺口件数"]
    display = ["配置规模", "冗余", "加权缺口", "缺口件数"]
    x = np.arange(len(metrics))
    width = 0.8 / len(rows)
    for index, row in enumerate(rows):
        values = np.array([float(row[m]) for m in metrics])
        offset = (index - (len(rows) - 1) / 2) * width
        label = names[index]
        ax.bar(x + offset, values, width * 0.92,
               color=PALETTE[index % len(PALETTE)], edgecolor="white", lw=0.5,
               label=label)
        for position, value in zip(x + offset, values):
            ax.text(position, value + 0.4, f"{value:g}", ha="center",
                    va="bottom", fontsize=6.6, rotation=90 if value > 9 else 0)
    ax.set_xticks(x)
    ax.set_xticklabels(display, fontsize=9)
    ax.set_ylabel("数值（各指标原始量纲）")
    ax.set_title("(b) 四维度比较：分区越均衡，资源代价越高",
                 fontsize=11)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("两种分区方式的比较与资源缺口归因",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "4_3", "分区比较与缺口归因")
    plt.close(fig)


# ---------------------------------------------------------------- 图 4-4


def _parse_groups(text: str, units: pd.DataFrame) -> tuple[list[list[str]], dict[str, int]]:
    """把划分字符串（``{U1,U2} | {U8}``）解析成服务区分组与"服务区→组号"映射。"""
    import re
    code_to_sites = {str(r["原子单元"]): str(r["服务区"]) for _, r in units.iterrows()}
    groups: list[list[str]] = []
    site_group: dict[str, int] = {}
    for index, segment in enumerate(str(text).split("|"), start=1):
        sites: list[str] = []
        for code in re.findall(r"U(\d+)", segment):
            sites.extend(s.strip() for s in code_to_sites[f"U{int(code):02d}"].split("、"))
        groups.append(sites)
        for site in sites:
            site_group[site] = index
    return groups, site_group


def plot_recommended(tables) -> None:
    """任务分区方案地图：上排 K=2、下排 K=3；左列方案 A、右列方案 B。

    每个子图叠四层信息：**组色凸包**（服务区归属）、**组内航线**（该组实际架次的
    O01→服务区…→O01 路径）、**中继站**、以及中继站的**共用关系**——被多个组同时
    占用的站用实心标记。共用站正是分区丧失共享的代价所在：集中执行时这些站可以
    错峰复用一架中继机，分区后每组都得各配一套。
    """
    services = tables["services"]
    origin = tables["origin"]
    stations = tables.get("stations", {})
    units = tables["units"]
    sorties = tables["sorties"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.4))
    for row, k in enumerate((2, 3)):
        frame = tables[f"part{k}"]
        _, plan_a, plan_b = pick_endpoints(frame)
        picks = [(f"方案 A（β≤{BALANCE_CAP:.2f} 下缺口最小）", plan_a),
                 ("方案 B（均衡优先）", plan_b)]
        assign = tables.get(f"assign{k}A")

        for col, (tag, record) in enumerate(picks):
            ax = axes[row][col]
            groups, site_group = _parse_groups(record["划分"], units)
            _dem_image(ax)

            # ① 组内航线：按该组实际架次的访问顺序连成路径
            for _, leg in sorties.iterrows():
                seq = [s.strip() for s in str(leg["服务区访问顺序"]).split("->")
                       if s.strip().startswith("S")]
                if not seq or seq[0] not in site_group:
                    continue
                color = PALETTE[(site_group[seq[0]] - 1) % len(PALETTE)]
                path = [origin] + [services[s] for s in seq if s in services] + [origin]
                ax.plot([p["lon"] for p in path], [p["lat"] for p in path],
                        color=color, lw=1.35, alpha=0.8, zorder=3)

            # ② 组色凸包与服务区
            points: list[tuple[float, float]] = []
            for index, sites in enumerate(groups, start=1):
                color = PALETTE[(index - 1) % len(PALETTE)]
                coords = [(services[s]["lon"], services[s]["lat"])
                          for s in sites if s in services]
                points.extend(coords)
                _hull(ax, coords, color)
                for site in sites:
                    if site not in services:
                        continue
                    ax.scatter(services[site]["lon"], services[site]["lat"], s=72,
                               color=color, edgecolor="white", lw=1.2, zorder=6)
                    ax.annotate(site, (services[site]["lon"], services[site]["lat"]),
                                xytext=(0, 8), textcoords="offset points",
                                ha="center", fontsize=7.6, zorder=7)

            # ③ 中继站及其共用关系
            used: dict[str, set[int]] = {}
            if assign is not None:
                for index in range(1, len(groups) + 1):
                    block = assign[assign["任务组"] == f"G{index}"]
                    for site in block["站点"].dropna().unique():
                        used.setdefault(str(site), set()).add(index)
            shared = {s for s, owners in used.items() if len(owners) > 1}
            for site in used:
                if site not in stations:
                    continue
                position = stations[site]
                ax.scatter(position["lon"], position["lat"], s=150, marker="^",
                           color="#d1495b" if site in shared else "white",
                           edgecolor="#d1495b", lw=1.6, zorder=8)
                ax.annotate(site, (position["lon"], position["lat"]),
                            xytext=(0, -14), textcoords="offset points",
                            ha="center", fontsize=7.4, color="#c0392b", zorder=9)

            ax.scatter(origin["lon"], origin["lat"], s=220, marker="*",
                       color="#d1495b", edgecolor="white", lw=1.2, zorder=9)
            ax.annotate("O01", (origin["lon"], origin["lat"]), xytext=(7, -12),
                        textcoords="offset points", fontsize=8, zorder=9)

            handles = [Line2D([], [], marker="s", ls="", color=PALETTE[i % len(PALETTE)],
                              label=f"G{i+1}（{len(groups[i])} 区）")
                       for i in range(len(groups))]
            if used:
                handles.append(Line2D([], [], marker="^", ls="", mfc="white",
                                      mec="#d1495b", mew=1.6, label="中继站（仅本组用）"))
                if shared:
                    handles.append(Line2D([], [], marker="^", ls="", color="#d1495b",
                                          label=f"中继站（{len(shared)} 座多组共用）"))
            handles.append(Line2D([], [], color=INK["muted"], lw=1.0, alpha=0.7,
                                  label="组内航线"))
            ax.legend(handles=handles, loc="lower left", fontsize=7.8, framealpha=0.92)
            ax.set_xlabel("经度 (°E)")
            ax.set_ylabel("纬度 (°N)")
            ax.set_title(f"({'abcd'[row * 2 + col]}) K = {k}　{tag}\n"
                         f"规模 {record['配置规模']:.0f}　加权缺口 {record['加权缺口']:.0f}"
                         f"　工作量份额 {record['工作量份额']}", fontsize=9.6)
            _focus(ax, points + [(s["lon"], s["lat"]) for s in stations.values()])

    fig.suptitle("任务分区方案地图：组色凸包、组内航线与中继站共用关系",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save(fig, "4_4", "任务分区方案地图")
    plt.close(fig)


# ---------------------------------------------------------------- 图 4-5


def plot_balance(tables) -> None:
    """资源天平图：4 个子图（上排 K=2、下排 K=3；左列方案 A、右列方案 B）。

    每类资源的横条按**任务组**堆叠，每段就是该组独立执行所需的数量；黑色竖线是现有
    库存，超出库存的部分用深色描边圈出——那就是该方案下的资源缺口。
    """
    inventory = np.array([4, 2, 2, 6, 4, 4, 2, 6], float)
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.8))
    for row, k in enumerate((2, 3)):
        for col, tag in enumerate("AB"):
            ax = axes[row][col]
            detail = tables.get(f"rec{k}{tag}")
            if detail is None:
                continue
            y = np.arange(len(RESOURCE_LABEL))[::-1].astype(float)
            height = 0.6
            left = np.zeros(len(RESOURCE_LABEL))
            for index, (_, grow) in enumerate(detail.iterrows()):
                values = np.array([float(grow[label]) for label in RESOURCE_LABEL])
                sites = len(str(grow["服务区"]).split("、"))
                ax.barh(y, values, height, left=left,
                        color=PALETTE[index % len(PALETTE)],
                        edgecolor="white", lw=0.7, zorder=3,
                        label=f"{grow['任务组']}（{sites} 区）")
                left += values
            for position, cap in enumerate(inventory):
                ax.plot([cap, cap],
                        [y[position] - height * 0.62, y[position] + height * 0.62],
                        color=INK["primary"], lw=2.6, zorder=6,
                        label="现有库存" if position == 0 else None)
                if left[position] > cap:
                    ax.barh(y[position], left[position] - cap, height, left=cap,
                            color="none", edgecolor="#c0392b", lw=2.4, zorder=7)
                    ax.text(left[position] + 0.12, y[position],
                            f"缺 {left[position] - cap:g}", va="center",
                            fontsize=7.6, color="#c0392b", zorder=8)
            scale = sum(float(grow[label]) for _, grow in detail.iterrows()
                        for label in RESOURCE_LABEL)
            ax.set_yticks(y)
            ax.set_yticklabels(SHORT, fontsize=8.6)
            ax.set_xlabel("数量（架 / 组）")
            ax.set_xlim(0, max(inventory.max(), scale / max(len(detail), 1)) * 1.35)
            ax.set_title(f"({'abcd'[row * 2 + col]}) K = {k}　"
                         f"{'方案 A（缺口最小）' if tag == 'A' else '方案 B（均衡优先）'}"
                         f"　规模 {scale:.0f}", fontsize=9.6)
            ax.legend(fontsize=7.4, loc="lower right", framealpha=0.92)
            ax.grid(axis="x", alpha=0.22)
            ax.set_axisbelow(True)
    fig.suptitle("资源天平图：各组独立执行的资源需求（堆叠）、现有库存（竖线）与缺口（深色描边）",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "4_5", "资源天平图")
    plt.close(fig)

# ---------------------------------------------------------------- 图 4-6


def intervals_of(frame, key: str):
    """从资源分配表里取出某一类资源的占用区间 (开始, 结束, 资源编号)。"""
    if key in ("plane_A", "plane_B", "plane_C"):
        type_id = key.split("_")[1]
        part = frame[frame["机型"] == type_id]
        return list(zip(part["占用开始_s"], part["占用结束_s"], part["无人机编号"]))
    if key in ("batt_A", "batt_B", "batt_C"):
        type_id = key.split("_")[1]
        part = frame[frame["机型"] == type_id]
        return list(zip(part["占用开始_s"], part["电池充满_s"], part["电池编号"]))
    part = frame[frame["机型"] == "R"]
    if key == "relay":
        return list(zip(part["占用开始_s"], part["占用结束_s"], part["无人机编号"]))
    return list(zip(part["占用开始_s"], part["电池充满_s"], part["电池编号"]))


def plot_peak(tables) -> None:
    """资源占用时序：曲线是**全局并发**，水平线是**配置数（各组峰值之和）**。

    两者之差本身就是结论：分区后资源不跨组，各组分头配置的数量之和，会高于"把所有
    任务放在一条时间轴上"看到的并发峰值——因为跨组的任务时段本来可以错峰共用，
    分区后必须各配一份。差值越大，说明该资源越依赖跨组错峰。
    """
    keys = ["plane_A", "plane_B", "plane_C", "batt_A", "batt_B", "batt_C", "relay", "comp"]
    main = tables["main"]
    fig, axes = plt.subplots(2, 4, figsize=(17.0, 7.6))
    for index, key in enumerate(keys):
        ax = axes[index // 4][index % 4]
        top = 4
        for k, color in ((2, PALETTE[0]), (3, PALETTE[1])):
            frame = tables.get(f"assign{k}A")
            if frame is None:
                continue
            spans = intervals_of(frame, key)
            if not spans:
                continue
            events = sorted([(round(a, 3), 1) for a, _, _ in spans]
                            + [(round(b, 3), -1) for _, b, _ in spans])
            times, counts, cur = [events[0][0]], [], 0
            for moment, delta in events:
                if moment > times[-1]:
                    counts.append(cur)
                    times.append(moment)
                cur += delta
            counts.append(cur)
            ax.step(times, counts, where="post", color=color, lw=1.4,
                    alpha=0.85, label=f"K={k} 并发曲线")
            block = main[main["任务组数K"].astype(str) == str(k)]
            configured = float(block.sort_values(["加权缺口", "冗余"]).iloc[0]
                               [RESOURCE_LABEL[index]])
            ax.axhline(configured, color=color, lw=1.2, ls="--", alpha=0.85,
                       label=f"K={k} 配置数 {configured:g}")
            ax.text(times[-1], configured, f" {configured:g}", color=color,
                    fontsize=8, va="bottom")
            top = max(top, configured, max(counts))
        ax.set_title(SHORT[index], fontsize=10)
        ax.set_xlabel("时间 (s)", fontsize=8.5)
        ax.set_ylabel("占用数", fontsize=8.5)
        ax.set_ylim(0, top * 1.25)
        ax.grid(alpha=0.22)
        ax.tick_params(labelsize=8)
        if index == 0:
            ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("资源占用时序：并发曲线（错峰潜力）与配置数（各组分头之和）",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "4_6", "资源占用时序与峰值")
    plt.close(fig)


# ---------------------------------------------------------------- 图 4-7


def _lane_key(resource_id: str):
    """泳道排序键：组号 → 机型 → 机体/能源 → 编号。

    机体编号形如 ``G1-A01``，能源编号形如 ``G1-AB01``（多一个 B/C 字母），
    因此用可选分组把两者区分开，保证同一机型的机体与其电池相邻排列。
    """
    match = re.match(r"G(\d+)-([ABCR])([BC]?)(\d+)", str(resource_id))
    if not match:
        return (99, 9, 9, 0)
    return (int(match.group(1)), "ABCR".index(match.group(2)),
            0 if not match.group(3) else 1, int(match.group(4)))


def _lighten(color: str, factor: float = 0.55):
    """把颜色朝白色混合，用于区分「机体」与「配套能源」（能源用浅色）。"""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(color)
    return (r + (1 - r) * factor, g + (1 - g) * factor, b + (1 - b) * factor)


def plot_gantt(tables) -> None:
    """分组独立执行甘特图：泳道 = 每组需配置的**四类设备**。

    机体（运输无人机、中继无人机）用实心色块；其配套的能源资源（共享电池、中继能源
    组件）用同机型的**浅色**块，且占用区间右端延长到**充满电为止**——充电期间不可复用，
    这正是电池需求不能等同于"同时飞行架数"的原因，也是缺口的一大来源。组间虚线分隔。

    泳道条数即该方案要配置的设备总数；空白即"已配置但无任务"的空置时段。
    """
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 11.0))
    for ax, k in zip(axes, (2, 3)):
        frame = tables.get(f"assign{k}A")
        if frame is None:
            continue

        lanes: dict[str, list[tuple[float, float, str, str, bool]]] = {}
        for _, row in frame.iterrows():
            lanes.setdefault(str(row["无人机编号"]), []).append(
                (float(row["占用开始_s"]), float(row["占用结束_s"]),
                 str(row["机型"]), str(row["架次编号"]), False))
            lanes.setdefault(str(row["电池编号"]), []).append(
                (float(row["占用开始_s"]), float(row["电池充满_s"]),
                 str(row["机型"]), str(row["架次编号"]), True))

        order = sorted(lanes, key=_lane_key)
        for lane, resource in enumerate(order):
            items = lanes[resource]
            energy = items[0][4]
            base = {"A": PALETTE[0], "B": PALETTE[1], "C": PALETTE[2],
                    "R": PALETTE[6]}[items[0][2]]
            color = _lighten(base) if energy else base
            for start, end, _, leg, _ in items:
                span = end - start
                ax.barh(lane, span, left=start, height=0.68, color=color,
                        edgecolor="white", lw=0.6, zorder=3)
                if span > 430:
                    ax.text(start + span / 2, lane, leg, ha="center", va="center",
                            fontsize=6.0,
                            color="#4a4a4a" if energy else "white", zorder=4)

        group_of = [_lane_key(r)[0] for r in order]
        for lane in range(1, len(order)):
            if group_of[lane] != group_of[lane - 1]:
                ax.axhline(lane - 0.5, color=INK["axis"], lw=1.3, ls="--", zorder=2)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([str(r) for r in order], fontsize=6.6)
        ax.invert_yaxis()
        ax.set_xlabel("时间 (s)")
        ax.set_title(f"({'ab'[k - 2]}) K = {k} 方案 A：{len(order)} 条设备泳道",
                     fontsize=10.5)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)

    handles = []
    for type_id, name in (("A", "A 型运输机"), ("B", "B 型运输机"),
                          ("C", "C 型运输机")):
        color = {"A": PALETTE[0], "B": PALETTE[1], "C": PALETTE[2]}[type_id]
        handles.append(Patch(facecolor=color, label=name))
        handles.append(Patch(facecolor=_lighten(color), label=f"{name[:-1]}共享电池"))
    handles.append(Patch(facecolor=PALETTE[6], label="中继无人机"))
    handles.append(Patch(facecolor=_lighten(PALETTE[6]), label="中继能源组件"))
    handles.append(Line2D([], [], color=INK["axis"], lw=1.3, ls="--",
                          label="任务组分隔"))
    axes[0].legend(handles=handles, fontsize=7.4, loc="lower right", ncol=2,
                   framealpha=0.92)
    fig.suptitle("分组独立执行甘特图：泳道 = 每组需配置的四类设备"
                 "（实心 = 机体，浅色 = 配套能源，区间右端含充电）",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "4_7", "分组独立执行甘特图")
    plt.close(fig)


def plot_attribution(tables) -> None:
    """两种分区方式的比较与缺口归因。

    (a) **四维度平行坐标**：联合执行与四个端点方案在配置规模、冗余、均衡偏差、缺口
        件数四个维度上的取值（各自归一化，四个维度都是"越小越好"）。折线越平说明该
        方案越"全能"，折线越陡说明它在某维度上付出了代价。
    (b) **方案 A 的缺口归因**：每类资源的"库存 → 联合需求 → 各组峰值之和"，柱体按组
        分段并标注各组峰值，超出库存的部分用深色描边圈出。
    """
    main = tables["main"]
    dimensions = ["配置规模", "冗余", "均衡偏差", "缺口件数"]
    baseline = main[main["任务组数K"].astype(str) == "联合执行"].iloc[0]
    picks = [("联合执行", baseline)]
    for k in (2, 3):
        block = main[main["任务组数K"].astype(str) == str(k)]
        _, plan_a, plan_b = pick_endpoints(block.reset_index(drop=True))
        picks.append((f"K={k} 方案A", plan_a))
        picks.append((f"K={k} 方案B", plan_b))

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.0),
                             gridspec_kw={"width_ratios": [1.0, 1.25]})

    ax = axes[0]
    values = np.array([[float(row[d]) for d in dimensions] for _, row in picks])
    span = values.max(axis=0) - values.min(axis=0)
    norm = (values - values.min(axis=0)) / np.where(span == 0, 1.0, span)
    xs = np.arange(len(dimensions))
    for index, (name, _) in enumerate(picks):
        ax.plot(xs, norm[index], marker="o", ms=5.5, lw=1.7,
                color=PALETTE[index % len(PALETTE)], label=name)
        for x, v in zip(xs, norm[index]):
            ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=6.6,
                        color=PALETTE[index % len(PALETTE)])
    for x in xs:
        ax.axvline(x, color=INK["grid"], lw=1.0, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(dimensions, fontsize=9)
    ax.set_ylabel("归一化值（0 = 最优，1 = 最差）")
    ax.set_ylim(-0.12, 1.24)
    ax.set_title("(a) 四维度平行坐标（越小越好）", fontsize=10.5)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.22)

    ax = axes[1]
    keys = ["运输无人机A", "运输无人机B", "运输无人机C",
            "共享电池A", "共享电池B", "共享电池C", "中继无人机"]
    inventory = np.array([4, 2, 2, 6, 4, 4, 2], float)
    detail = tables.get("rec2A")
    xs = np.arange(len(keys))
    bottom = np.zeros(len(keys))
    for index, (_, grow) in enumerate(detail.iterrows()):
        vals = np.array([float(grow[c]) for c in keys])
        ax.bar(xs, vals, bottom=bottom, width=0.62,
               color=PALETTE[index % len(PALETTE)], edgecolor="white", lw=0.7,
               label=f"{grow['任务组']}", zorder=3)
        for xi, (base, value) in enumerate(zip(bottom, vals)):
            if value > 0:
                ax.text(xi, base + value / 2, f"{value:g}", ha="center",
                        va="center", fontsize=7.2, color="white", zorder=4)
        bottom += vals
    for xi, cap in enumerate(inventory):
        ax.plot([xi - 0.36, xi + 0.36], [cap, cap], color=INK["primary"], lw=2.4,
                zorder=6, label="现有库存" if xi == 0 else None)
        if bottom[xi] > cap:
            ax.bar(xi, bottom[xi] - cap, bottom=cap, width=0.62, color="none",
                   edgecolor="#c0392b", lw=2.4, zorder=7)
            ax.text(xi, bottom[xi] + 0.16, f"缺 {bottom[xi] - cap:g}", ha="center",
                    fontsize=8, color="#c0392b", zorder=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([k.replace("运输无人机", "运输机").replace("共享电池", "电池")
                        for k in keys], rotation=22, ha="right", fontsize=8.6)
    ax.set_ylabel("数量（架 / 组）")
    ax.set_title("(b) 方案 A 的缺口归因：库存 → 联合需求 → 各组峰值之和",
                 fontsize=10.5)
    ax.legend(fontsize=7.6, ncol=2)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)

    fig.suptitle("两种分区方式的比较与缺口归因", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "4_8", "分区比较与缺口归因")
    plt.close(fig)

def plot_relax(tables) -> None:
    """附录 A 的附加分析：允许组内平移架次开始时刻时，缺口能消解多少（哑铃图）。

    空心点 = 固定时序下该组该类设备的配置数；实心点 = 允许平移后的最小配置；
    两点之间的连线就是"固定时序"强加的那部分冗余。
    """
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.0))
    for ax, k in zip(axes, (2, 3)):
        frames = [(tag, tables.get(f"relax{k}{tag}")) for tag in "AB"]
        frames = [(tag, frame) for tag, frame in frames if frame is not None]
        ticks: list[str] = []
        y = 0
        for tag, frame in frames:
            for _, row in frame.iterrows():
                for kind, marker, color in (("无人机", "o", PALETTE[0]),
                                            ("电池", "s", PALETTE[1])):
                    before = float(row[f"固定时序{kind}"])
                    after = float(row[f"平移后{kind}"])
                    ax.plot([before, after], [y, y], color=color, lw=1.9,
                            alpha=0.55, zorder=3)
                    ax.scatter([before], [y], s=68, marker=marker, color="white",
                               edgecolor=color, lw=1.8, zorder=4)
                    ax.scatter([after], [y], s=68, marker=marker, color=color,
                               edgecolor="white", lw=1.0, zorder=5)
                    if after < before:
                        ax.annotate(f"{before:g}→{after:g}", (after, y),
                                    xytext=(-5, 8), textcoords="offset points",
                                    fontsize=7.2, ha="right", color=color)
                ticks.append(f"{tag}·{row['任务组']}-{row['机型']}")
                y += 1
        ax.set_yticks(range(len(ticks)))
        ax.set_yticklabels(ticks, fontsize=7.4)
        ax.invert_yaxis()
        ax.set_xlabel("数量（架 / 组）")
        ax.set_title(f"({'ab'[k - 2]}) K = {k}"
                     f"　{'方案 A（缺口最小）' if k == 2 else '方案 A（缺口最小）'}",
                     fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=PALETTE[0],
                      mew=1.8, label="无人机：固定时序"),
               Line2D([], [], marker="o", ls="", color=PALETTE[0], label="无人机：平移后"),
               Line2D([], [], marker="s", ls="", mfc="white", mec=PALETTE[1],
                      mew=1.8, label="电池：固定时序"),
               Line2D([], [], marker="s", ls="", color=PALETTE[1], label="电池：平移后")]
    axes[0].legend(handles=handles, fontsize=7.8, loc="lower right")
    fig.suptitle("附加分析：组内平移架次开始时刻（完成时间最多推迟 30 min）后的最小配置",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "4_9", "时序松弛消解缺口")
    plt.close(fig)


def plot_roadmap() -> None:
    """图 4-0：问题四技术路线总览（仿问题二图 2-0、问题三图 3-0 的框图风格）。

    与前三问最大的结构差别是：**问题四不搜索路线与时刻**。输入是问题三冻结的联合调度
    方案，输出是"任务怎么分组、每组各配多少资源"。因此流程是一条**单向链**——
    耦合缩并（决定什么不可拆）→ 分区枚举（决定怎么分）→ 资源核算（决定各配多少）
    → 评价择优，中间没有任何迭代搜索（对比问题二的 ALNS 与问题三的联合解码）。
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

    def chips(y, items, fontsize=7.4, face=fill):
        left, right, gap = 2.75, 10.70, 0.10
        width = (right - left - gap * (len(items) - 1)) / len(items)
        for index, text in enumerate(items):
            x = left + index * (width + gap)
            ax.add_patch(Rectangle((x, y), width, 0.50, facecolor=face,
                                   edgecolor="none"))
            ax.text(x + width / 2, y + 0.25, text, ha="center", va="center",
                    fontsize=fontsize, color=ink, linespacing=1.3)

    def down(y_from, y_to):
        """行间只用一个实心三角表示承接关系，不画箭杆。"""
        cy = (y_from + y_to) / 2
        ax.add_patch(Polygon([[4.90 - 0.14, cy + 0.09], [4.90 + 0.14, cy + 0.09],
                              [4.90, cy - 0.09]], closed=True,
                             facecolor=flow, edgecolor="none"))

    rows = [
        ("数据输入\n（问题三冻结方案）",
         ["运输架次表（22 架次）", "通信保障时间线", "中继站与悬停参数",
          "四类资源库存"]),
        ("耦合缩并\n（并查集求闭包）",
         ["同一架次服务区必须同组", "传递闭包求连通分量", "15 个服务区 → 11 个单元",
          "校验：0 个架次跨单元"]),
        ("分区枚举\n（全枚举）",
         ["K=2：1023 种 / K=3：28501 种", "受限增长串消除组名对称", "全枚举 ⇒ 全局最优",
          "均衡约束 β ≤ 0.10"]),
        ("资源核算\n（区间图着色）",
         ["运输机：区间峰值即最少配置", "电池：区间延至充满时刻", "中继机：复用问题三状态机",
          "组件：按单架次续航分块"]),
        ("评价择优\n（四维字典序）",
         ["配置规模（8 类资源之和）", "冗余（相对联合执行）", "均衡偏差（工作量份额）",
          "加权缺口（对库存）"]),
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
    ax.text(5.47, y + 0.51, "推荐任务分区：K=2 方案 A（53% / 47%）· 逐组资源配置 · 缺口归因",
            ha="center", va="center", fontsize=7.6, color=ink)
    ax.annotate("", xy=(9.20, y + 0.51), xytext=(8.25, y + 0.51),
                arrowprops=dict(arrowstyle="-|>", color="#5b8c5a",
                                linewidth=1.8, mutation_scale=16))
    ax.add_patch(Rectangle((9.25, y + 0.20), 1.40, 0.62, facecolor="none",
                           edgecolor="#2a7f8f", linewidth=1.4))
    ax.text(9.95, y + 0.51, "独立复核\n（22 项）", ha="center",
            va="center", fontsize=7.0, color=ink, linespacing=1.35)

    ax.set_title("问题四技术路线：任务分区与独立执行的资源配置", pad=10, fontsize=13)
    save(fig, "4_0", "问题四技术路线")
    plt.close(fig)


def main() -> None:
    bootstrap(__file__)
    setup()
    tables = load_tables()
    print("=" * 64, flush=True)
    print("问题四出图", flush=True)
    print("=" * 64, flush=True)
    plot_roadmap()
    plot_units(tables)
    plot_panorama(tables)
    plot_recommended(tables)
    plot_balance(tables)
    plot_peak(tables)
    plot_gantt(tables)
    plot_attribution(tables)
    plot_relax(tables)
    print("\n完成。", flush=True)


if __name__ == "__main__":
    main()
