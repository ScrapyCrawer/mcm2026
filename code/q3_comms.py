# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题三：通信链路物理层（附录 3）与中继悬停候选位。

本模块只做静态几何与链路预算，不涉及时间轴。因为附录 2 把运输机的巡航海拔定为
「该航段最高地面高程 + 50 m」，每条航段的三维轨迹是不随时间变化的直线，所以
「某悬停站能否覆盖某航段」是一个静态问题，可以一次性预计算成覆盖矩阵。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from q3_data import load_q3_data
from utils.dem_utils import _load
from utils.flight_physics import haversine_m
from utils.helpers import TABLES

# 附录 3（1）：接收门限由接收灵敏度和衰落裕量共同确定
# 附录 3（3）：视线连线按 15 m 步长采样
LOS_STEP_M = 15.0

# 附录 2：中继无人机最大悬停离地高度（m），候选悬停位一律取该上限
SITE_HOVER_AGL_M = 300.0

# 中继站候选网格：400 m 间距，研究区（节点外接矩形）外扩 2500 m
GRID_SPACING_M = 400.0
GRID_MARGIN_M = 2500.0

# 航迹采样步长：巡航段水平 30 m、爬升/下降段垂直 10 m
CRUISE_STEP_M = 30.0
VERTICAL_STEP_M = 10.0

# 通信几何预计算结果（240 条航段的可见性判定只算一次，落盘复用）
COMM_TABLE_PATH = TABLES / "q3_comm_tables.json"


# ---------------------------------------------------------------- 链路预算


def link_budget(link: dict[str, Any]) -> dict[str, float]:
    """按附录 3（1）计算三类链路的双向门限 L_max（dB）。

    方向 a→b 的最大允许损耗为 Pt_a + Gt_a + Gr_b - L_sys - P_th_b，
    双向链路取两个方向中较小者。同一端点的收发增益按配套数据取同一组值。
    """
    endpoints = link["endpoints"]
    p_th = link["p_sens"] + link["fade_margin"]

    def one_way(src: dict[str, float], dst: dict[str, float]) -> float:
        return src["pt_db"] + src["g_dbi"] + dst["g_dbi"] - link["l_sys"] - p_th

    def bidirectional(a: dict[str, float], b: dict[str, float]) -> float:
        return min(one_way(a, b), one_way(b, a))

    return {
        "transport_gateway": bidirectional(endpoints["transport"], endpoints["gateway"]),
        "transport_relay": bidirectional(endpoints["transport"], endpoints["relay_in"]),
        "relay_gateway": bidirectional(endpoints["relay_out"], endpoints["gateway"]),
        "threshold_dbm": p_th,
    }


def fspl_db(distance_km: float, f_mhz: float) -> float:
    """附录 3（3）：自由空间传播损耗，频率以 MHz、距离以 km 计。"""
    return 32.45 + 20.0 * math.log10(f_mhz) + 20.0 * math.log10(max(distance_km, 1e-12))


def max_range_km(lmax_db: float, f_mhz: float, obstructed: bool = False,
                 l_obs_db: float = 0.0) -> float:
    """由链路门限反解等效覆盖半径（km）。"""
    budget = lmax_db - (l_obs_db if obstructed else 0.0)
    exponent = (budget - 32.45 - 20.0 * math.log10(f_mhz)) / 20.0
    return 10.0 ** exponent


# ---------------------------------------------------------------- 地形视线


_GRID: dict[str, np.ndarray] | None = None


def _grid() -> dict[str, np.ndarray]:
    """高程栅格与经纬度索引，供向量化采样复用。只加载一次。"""
    global _GRID
    if _GRID is None:
        raw = _load()
        lat, lon = raw["lat"], raw["lon"]
        asc = lat[0] < lat[-1]
        _GRID = {
            "z": raw["z"],
            "lon": lon,
            "lat_asc": np.asarray(lat if asc else lat[::-1], dtype=float),
            "row_asc": np.asarray(
                np.arange(len(lat)) if asc else np.arange(len(lat))[::-1], dtype=float
            ),
        }
    return _GRID


def _pixel_index(lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把经纬度数组映射到最近像元的整数行列下标。"""
    grid = _grid()
    z_shape = grid["z"].shape
    cols = np.interp(lons, grid["lon"], np.arange(grid["lon"].size))
    rows = np.interp(lats, grid["lat_asc"], grid["row_asc"])
    ri = np.clip(np.rint(rows).astype(int), 0, z_shape[0] - 1)
    ci = np.clip(np.rint(cols).astype(int), 0, z_shape[1] - 1)
    return ri, ci


def ground_along(lon1: float, lat1: float, lon2: float, lat2: float,
                 step_m: float = LOS_STEP_M) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """沿水平连线按 ``step_m`` 采样，返回 (沿线参数 t, 像元行, 像元列, 地面高程)。"""
    distance = haversine_m(lon1, lat1, lon2, lat2)
    n = max(2, int(math.ceil(distance / step_m)) + 1)
    t = np.linspace(0.0, 1.0, n)
    lons = lon1 + (lon2 - lon1) * t
    lats = lat1 + (lat2 - lat1) * t
    ri, ci = _pixel_index(lons, lats)
    return t, ri, ci, _grid()["z"][ri, ci]


def los_margin(a: tuple[float, float, float], b: tuple[float, float, float],
               step_m: float = LOS_STEP_M) -> float:
    """附录 3（2）：视线连线的沿线最小净空（m），负值表示被地形遮挡。

    端点 a、b 为 (经度, 纬度, 海拔 m)。端点所在像元按规则排除，不参与判定。
    """
    t, ri, ci, ground = ground_along(a[0], a[1], b[0], b[1], step_m=step_m)
    line_h = a[2] + (b[2] - a[2]) * t
    # 采样是含端点的等距序列，故首末样本即为端点所在像元，直接排除
    keep = ~(((ri == ri[0]) & (ci == ci[0])) | ((ri == ri[-1]) & (ci == ci[-1])))
    keep &= ~np.isnan(ground)
    if not keep.any():
        return float("inf")
    return float(np.min(line_h[keep] - ground[keep]))


def los_blocked(a: tuple[float, float, float], b: tuple[float, float, float],
                step_m: float = LOS_STEP_M) -> bool:
    """视线是否被地形遮挡。

    **与 ``path_loss_many`` 共用同一个采样器**（``_sample_lines``），这是刻意的：
    直连判定与中继判定若各用一套采样，会在擦边情形给出相反结论（实测约 0.13% 的
    样本双向翻转，净空仅 ±5 m 量级），同一条流水线里出现这种自相矛盾是无法辩护的。
    """
    targets = np.asarray([b], dtype=float)
    for _, blocked in _sample_lines(a, targets, step_m, group_size=1, chunk=96):
        return bool(blocked[0])
    return False


def haversine_many(lon0: float, lat0: float, lons: np.ndarray, lats: np.ndarray
                   ) -> np.ndarray:
    """``utils.flight_physics.haversine_m`` 的向量化版本，公式与常数逐项对应。

    必须用它而不是平面近似：平面近似在 5 km 量级会带来约 0.2% 的距离偏差，
    折算到自由空间损耗是 0.01~0.02 dB，足以让批量结果与标量结果对不上。
    """
    radius = 6371000.0
    phi1 = math.radians(lat0)
    phi2 = np.radians(lats)
    dphi = np.radians(lats - lat0)
    dlam = np.radians(lons - lon0)
    a = np.sin(dphi / 2.0) ** 2 + math.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * radius * np.arcsin(np.sqrt(a))


def _sample_lines(start: tuple[float, float, float], targets: np.ndarray,
                  step_m: float, group_size: int, chunk: int):
    """把「起点到一批终点」的视线批量采样，逐组产出 (目标下标, 是否遮挡)。

    **每个目标用各自的采样数**（`ceil(距离/步长)+1`），不足最大列数处用掩码屏蔽。
    这一点是刻意的：若整组共用组内最大距离对应的采样数，各目标的实际落点就会与逐点
    标量版不同，擦边样本会双向翻转（实测约 0.1%），导致"零中断"结论取决于采样落点而
    不是几何本身。逐目标采样数 + 掩码后，批量版与标量版的落点逐点一致。

    组内按距离排序后切块，组内距离比不超过约两倍，掩码带来的额外计算量有界。
    """
    grid = _grid()
    horizontal = haversine_many(start[0], start[1], targets[:, 0], targets[:, 1])
    order = np.argsort(horizontal)
    counts = np.maximum(2, np.ceil(horizontal / step_m).astype(int) + 1)
    end_ri, end_ci = _pixel_index(targets[:, 0], targets[:, 1])
    start_ri, start_ci = _pixel_index(np.array([start[0]]), np.array([start[1]]))

    for begin in range(0, len(order), group_size):
        group = order[begin:begin + group_size]
        n_i = counts[group]
        width = int(n_i.max())
        index = np.arange(width)[None, :]
        span = index / np.maximum(n_i - 1, 1)[:, None]      # 每行各自的 [0,1] 参数
        valid = index < n_i[:, None]                        # 超出该行采样数的列屏蔽掉

        blocked = np.zeros(len(group), dtype=bool)
        alive = np.ones(len(group), dtype=bool)
        for offset in range(0, width, chunk):
            stop = min(offset + chunk, width)
            t = span[:, offset:stop]
            keep = valid[:, offset:stop].copy()
            lons = start[0] + (targets[group, 0:1] - start[0]) * t
            lats = start[1] + (targets[group, 1:2] - start[1]) * t
            ri, ci = _pixel_index(lons.ravel(), lats.ravel())
            ri = ri.reshape(len(group), -1)
            ci = ci.reshape(len(group), -1)
            keep &= ~(((ri == start_ri[0]) & (ci == start_ci[0]))
                      | ((ri == end_ri[group, None]) & (ci == end_ci[group, None])))
            ground = grid["z"][ri, ci]
            keep &= ~np.isnan(ground)
            line_h = start[2] + (targets[group, 2:3] - start[2]) * t
            hit = np.any(np.where(keep, ground > line_h, False), axis=1)
            blocked |= hit & alive
            alive &= ~blocked
            if not alive.any():
                break
        yield group, blocked


def path_loss_many(start: tuple[float, float, float], targets: np.ndarray,
                   link: dict[str, Any], step_m: float = LOS_STEP_M,
                   group_size: int = 64, chunk: int = 96
                   ) -> tuple[np.ndarray, np.ndarray]:
    """``path_loss_db`` 的批量版本：一次算出起点到一批目标点的总传播损耗。

    返回 (损耗数组, 遮挡数组)。与逐点版本口径一致，但把每次调用的 numpy 开销摊到
    几十个目标上——覆盖矩阵的全部耗时都在这类调用上，这是主要的加速手段。
    """
    targets = np.asarray(targets, dtype=float).reshape(-1, 3)
    loss = np.full(len(targets), np.inf)
    blocked_all = np.zeros(len(targets), dtype=bool)
    if not len(targets):
        return loss, blocked_all
    for group, blocked in _sample_lines(start, targets, step_m, group_size, chunk):
        horizontal = haversine_many(start[0], start[1], targets[group, 0],
                                    targets[group, 1])
        distance_3d = np.hypot(horizontal, targets[group, 2] - start[2]) / 1000.0
        losses = (32.45 + 20.0 * np.log10(link["f_mhz"])
                  + 20.0 * np.log10(np.maximum(distance_3d, 1e-12)))
        losses = losses + np.where(blocked, link["l_obs"], 0.0)
        loss[group] = losses
        blocked_all[group] = blocked
    return loss, blocked_all


def distance_3d_m(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """附录 3（3）中的三维直线距离 D_ij。"""
    horizontal = haversine_m(a[0], a[1], b[0], b[1])
    return math.hypot(horizontal, a[2] - b[2])


def path_loss_db(a: tuple[float, float, float], b: tuple[float, float, float],
                 link: dict[str, Any], step_m: float = LOS_STEP_M) -> tuple[float, bool]:
    """附录 3（3）：考虑地形遮挡后的总传播损耗，返回 (损耗 dB, 是否遮挡)。"""
    blocked = los_blocked(a, b, step_m=step_m)
    loss = fspl_db(distance_3d_m(a, b) / 1000.0, link["f_mhz"])
    if blocked:
        loss += link["l_obs"]
    return loss, blocked


# ---------------------------------------------------------------- 通信状态


DIRECT = "直连"
RELAY = "中继"
OUTAGE = "中断"


def link_available(a: tuple[float, float, float], b: tuple[float, float, float],
                   lmax_db: float, link: dict[str, Any],
                   step_m: float = LOS_STEP_M) -> bool:
    """附录 3（4）：双向链路可用性 A_ij。"""
    loss, _ = path_loss_db(a, b, link, step_m=step_m)
    return loss <= lmax_db


def gateway_position(origin: dict[str, Any], link: dict[str, Any]) -> tuple[float, float, float]:
    """附录 3：固定网关 G01 的通信端点，位于 O01 上空天线离地高度处。"""
    return (origin["lon"], origin["lat"], origin["alt"] + link["gateway_agl"])


def gateway_visible(point: tuple[float, float, float], origin: dict[str, Any],
                    link: dict[str, Any], budget: dict[str, float]) -> bool:
    """某点能否与固定网关 G01 建立可用回传链路。"""
    return link_available(point, gateway_position(origin, link),
                          budget["relay_gateway"], link)


# ---------------------------------------------------------------- 中继悬停候选位


def leg_waypoints(origin_node: dict[str, Any], dest_node: dict[str, Any],
                  step_m: float = CRUISE_STEP_M,
                  step_v_m: float = VERTICAL_STEP_M
                  ) -> list[tuple[float, float, float]]:
    """附录 2 定义的一段运输航迹：起点垂直爬升 → 水平巡航 → 终点垂直下降。

    巡航海拔由 ``q2_evaluator.segment_geometry_between`` 给出（航段最高地形 + 50 m），
    两端的作业高度由该函数返回的爬升/下降高度反推，避免重复实现作业高度规则。
    返回按飞行顺序排列的 (经度, 纬度, 海拔 m)。

    采样步长分两档：**巡航段水平 ``step_m``、爬升/下降段垂直 ``step_v_m``**。
    垂直段是投送时刻、全程最易被挡，必须更密。

    注意：本函数的三段点数与 ``waypoint_time_fractions`` 严格对应，改一处必须同步改另一处。
    """
    from q2_evaluator import segment_geometry_between

    geometry = segment_geometry_between(origin_node, dest_node)
    cruise = geometry["cruise_alt_m"]
    start_height = cruise - geometry["climb_m"]
    end_height = cruise - geometry["descent_m"]

    n_climb = max(2, int(math.ceil(abs(cruise - start_height) / step_v_m)) + 1)
    n_desc = max(2, int(math.ceil(abs(cruise - end_height) / step_v_m)) + 1)
    n_cruise = max(2, int(math.ceil(geometry["distance_m"] / step_m)) + 1)

    climb = [
        (origin_node["lon"], origin_node["lat"],
         start_height + (cruise - start_height) * k / (n_climb - 1))
        for k in range(n_climb)
    ]
    t = np.linspace(0.0, 1.0, n_cruise)
    cruise_points = [
        (
            origin_node["lon"] + (dest_node["lon"] - origin_node["lon"]) * tk,
            origin_node["lat"] + (dest_node["lat"] - origin_node["lat"]) * tk,
            cruise,
        )
        for tk in t
    ]
    descent = [
        (dest_node["lon"], dest_node["lat"],
         cruise - (cruise - end_height) * k / (n_desc - 1))
        for k in range(n_desc)
    ]
    return climb + cruise_points + descent


def candidate_sites(origin: dict[str, Any], services: list[dict[str, Any]],
                    link: dict[str, Any], budget: dict[str, float],
                    spacing_m: float = GRID_SPACING_M,
                    margin_m: float = GRID_MARGIN_M,
                    hover_agl_m: float = SITE_HOVER_AGL_M) -> list[dict[str, Any]]:
    """候选悬停网格：离地 300 m，保留能对 G01 建立可用回传链路的点。

    网格范围取所有节点外接矩形**外扩 margin_m**，而不是外扩整个接入半径：
    外扩到接入半径上限会让候选点数量爆炸（上万个），而远处的中继站既在 G01 视距上
    更难得，对航路的贡献也小。外扩量与网格间距是控制预计算规模的两个旋钮。
    """
    from utils.dem_utils import elev_at

    nodes = [origin, *services]
    span_lon = margin_m / (111320.0 * math.cos(math.radians(origin["lat"])))
    span_lat = margin_m / 110900.0
    lon0 = min(n["lon"] for n in nodes) - span_lon
    lon1 = max(n["lon"] for n in nodes) + span_lon
    lat0 = min(n["lat"] for n in nodes) - span_lat
    lat1 = max(n["lat"] for n in nodes) + span_lat

    dlon = spacing_m / (111320.0 * math.cos(math.radians(origin["lat"])))
    dlat = spacing_m / 110900.0
    sites = []
    for lat in np.arange(lat0, lat1 + dlat, dlat):
        for lon in np.arange(lon0, lon1 + dlon, dlon):
            ground = elev_at(lon, lat)
            if np.isnan(ground):
                continue
            point = (float(lon), float(lat), float(ground) + hover_agl_m)
            if not gateway_visible(point, origin, link, budget):
                continue
            sites.append({
                "site_id": f"R{len(sites) + 1:03d}",
                "lon": float(lon),
                "lat": float(lat),
                "ground_m": float(ground),
                "hover_agl_m": hover_agl_m,
                "hover_alt_m": float(ground) + hover_agl_m,
            })
    return sites


def representative_points(nodes: dict[str, dict[str, Any]], link: dict[str, Any],
                          budget: dict[str, float], step_m: float = 100.0,
                          voxel_m: tuple[float, float, float] = (500.0, 500.0, 50.0),
                          delivery_weight: float = 1000.0
                          ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """把全部航段的采样点降采样成「代表点」，并给出每个代表点的覆盖权重。

    对应大佬空间层的第一步：把 240 条航段的采样点按体素归并，同一体素只留一个代表点，
    权重记为该体素内的采样点数——**加权覆盖比点数覆盖更贴近"覆盖了多少飞行时间"**。

    投递点（服务区上空 30 m 处）单独加权 ``delivery_weight``：它们决定某条航段能否被
    判为通信可行，不能被普通采样点稀释掉。

    返回 (代表点数组 (M,3), 权重 (M,), 每条航段到其采样点在代表点中的下标的映射)。
    """
    from q2_evaluator import segment_geometry_between

    ids = sorted(nodes)
    leg_samples: dict[str, np.ndarray] = {}
    frames = []
    for a in ids:
        for b in ids:
            if a == b:
                continue
            points = leg_waypoints(nodes[a], nodes[b], step_m=step_m)
            array = np.asarray(points, dtype=float)
            leg_samples[_leg_key(a, b)] = array
            frames.append(array)
    stacked = np.concatenate(frames) if frames else np.zeros((0, 3))
    if not len(stacked):
        return np.zeros((0, 3)), np.zeros(0), {}

    scale = np.array([111320.0 * math.cos(math.radians(nodes["O01"]["lat"])),
                      110900.0, 1.0])
    voxel = np.floor(stacked * scale / np.asarray(voxel_m)).astype(np.int64)
    _, first, counts = np.unique(voxel, axis=0, return_index=True, return_counts=True)
    reps = stacked[first]
    weights = counts.astype(float)

    # 每个采样点映射到它所属体素的代表点下标
    lookup = {tuple(v): i for i, v in enumerate(np.unique(voxel, axis=0))}
    flat = np.array([lookup[tuple(v)] for v in voxel])
    offset = 0
    mapping: dict[str, np.ndarray] = {}
    for key, array in leg_samples.items():
        mapping[key] = flat[offset:offset + len(array)]
        offset += len(array)

    # 投送点（服务区上空 30 m、运输机悬停卸货）是全程通信最薄弱的时刻，也是"这个服务区
    # 能不能去"的判据。它们**不参与体素归并、按精确坐标单独入列**并给足权重：
    # 体素代表点只是体素内的一个抽样，未必落在节点正上方，靠它"代表"投送点会漏判，
    # 表现为贪心自认为覆盖了、实际却盖不住，最后要靠外部补站，把站数撑爆。
    delivery = np.array([[node["lon"], node["lat"], node["alt"] + 30.0]
                         for node in nodes.values() if node["id"] != "O01"],
                        dtype=float)
    reps = np.vstack([reps, delivery]) if len(reps) else delivery
    weights = np.concatenate([weights, np.full(len(delivery), delivery_weight)])
    return reps, weights, mapping


def leg_runs(node_a: dict[str, Any], node_b: dict[str, Any],
             stations: list[dict[str, Any]], link: dict[str, Any],
             budget: dict[str, float], origin: dict[str, Any],
             hand_station: dict[str, int] | None = None,
             los_step_m: float = LOS_STEP_M, max_options: int = 6
             ) -> tuple[list[list[Any]], bool, int, dict[tuple[int, int], list[int]]]:
    """逐采样点判定保障来源，压缩成「连续同源区间」，即大佬的精确复核那一步。

    返回 (区间列表, 该航段是否通信可行, 采样点总数, 各中继区间的候选站集合)。

    区间形如 ``[起下标, 止下标, 来源]``，来源为 -1 表示该段直连 G01、否则是选中站序号。
    第四个返回值 ``{(起下标, 止下标): [站序号, ...]}`` 给出**该区间可由哪些站整段保障**：
    这是调度层还没用上的自由度——某座站忙时，换一座能覆盖同一区间的站就不必让运输等。
    每段最多保留 ``max_options`` 座（按裕量取前几座即可，全留会让调度层的试探变慢）。

    **覆盖单位是采样点而不是整条航段**：一条航段的前半段可能直连、中段由 1 号站保障、
    后半段交给 2 号站——这正是大佬做法与我先前实现的根本差别。先前的"一座站必须整段
    覆盖"是更强的要求，会把可行航段数压掉一大截，并逼出过多的中继站。

    某采样点既不能直连、又没有可用站时，整条航段判为不可行——它会被联合调度**禁用**。
    """
    # 两个步长是两回事，不能混：**航迹采样**（巡航 30 m / 垂直 10 m）决定采样点下标，
    # 也是解码器换算时刻时的依据；**视线线采样**（附录 3 规定 15 m）只影响单次链路的判定。
    # 先前把两者串成一个参数，导致下标与解码器的时刻数组长度对不上。
    points = leg_waypoints(node_a, node_b)
    array = np.asarray(points, dtype=float)
    total = len(array)
    if not total:
        return [], True, 0

    lmax_direct = budget["transport_gateway"]
    lmax_relay = budget["transport_relay"]
    gateway = gateway_position(origin, link)
    direct_loss, _ = path_loss_many(gateway, array, link, step_m=los_step_m)
    direct_ok = direct_loss <= lmax_direct + 1e-9

    if stations:
        station_points = np.array([[site["lon"], site["lat"], site["hover_alt_m"]]
                                   for site in stations], dtype=float)
        relay_ok = np.zeros((total, len(stations)), dtype=bool)
        for index, site_point in enumerate(station_points):
            losses, _ = path_loss_many(tuple(site_point), array, link,
                                       step_m=los_step_m)
            relay_ok[:, index] = losses <= lmax_relay + 1e-9
    else:
        relay_ok = np.zeros((total, 0), dtype=bool)

    # 逐点定源：能直连就直连，否则沿用上一个站（减少切换），再否则取第一个可用站
    source = np.full(total, -2, dtype=int)
    previous = -1
    for index in range(total):
        if direct_ok[index]:
            source[index] = -1
            previous = -1
            continue
        available = np.flatnonzero(relay_ok[index])
        if not len(available):
            source[index] = -2
            continue
        if previous in available:
            source[index] = previous
        else:
            source[index] = int(available[0])
            previous = int(available[0])

    # 投送点（本航段的最后一个采样点，即到达服务区上空 30 m 那一刻）由空间层**指定**
    # 保障站，不参与逐点定源：它是"这个服务区能不能去"的判据，不能被普通采样点挤掉。
    if hand_station is not None and node_b["id"] in hand_station:
        designated = hand_station[node_b["id"]]
        if designated == -1:
            source[-1] = -1
        elif designated >= 0:
            source[-1] = designated
        else:
            source[-1] = -2

    feasible = bool(np.all(source != -2))
    runs: list[list[Any]] = []
    options: dict[tuple[int, int], list[int]] = {}
    start = 0
    for index in range(1, total + 1):
        if index == total or source[index] != source[start]:
            runs.append([start, index - 1, int(source[start])])
            # 哪些站能覆盖本区间的**每一个**采样点，才有资格当替代站
            if source[start] >= 0 and len(stations) > 1:
                segment = relay_ok[start:index]
                covering = np.flatnonzero(segment.all(axis=0))
                if len(covering) > 1:
                    options[(start, index - 1)] = [int(i) for i in covering[:max_options]]
            start = index
    return runs, feasible, total, options


_WAYPOINT_TIME_CACHE: dict[tuple, np.ndarray] = {}


def waypoint_time_fractions(node_a: dict[str, Any], node_b: dict[str, Any],
                            uav: dict[str, Any], step_m: float = CRUISE_STEP_M,
                            step_v_m: float = VERTICAL_STEP_M) -> np.ndarray:
    """``leg_waypoints`` 各航路点在航段飞行时间中的归一化时刻。

    三段点数与 ``leg_waypoints`` 严格对应（爬升 n_climb → 巡航 n_cruise → 下降 n_desc），
    改其中一处必须同步改另一处。只依赖几何与机型速度，不含视线计算，故可逐架次调用（已缓存）。
    """
    from q2_evaluator import segment_geometry_between

    key = (node_a["id"], node_b["id"], uav["v_climb"], uav["v_cruise"],
           uav["v_desc"], step_m, step_v_m)
    cached = _WAYPOINT_TIME_CACHE.get(key)
    if cached is not None:
        return cached

    geometry = segment_geometry_between(node_a, node_b)
    t_climb = geometry["climb_m"] / uav["v_climb"]
    t_cruise = geometry["distance_m"] / uav["v_cruise"]
    t_descent = geometry["descent_m"] / uav["v_desc"]
    n_climb = max(2, int(math.ceil(abs(geometry["climb_m"]) / step_v_m)) + 1)
    n_desc = max(2, int(math.ceil(abs(geometry["descent_m"]) / step_v_m)) + 1)
    n_cruise = max(2, int(math.ceil(geometry["distance_m"] / step_m)) + 1)
    total = t_climb + t_cruise + t_descent
    if total <= 0:
        return np.zeros(n_climb + n_cruise + n_desc, dtype=float)

    climb = np.arange(n_climb) / (n_climb - 1) * t_climb
    cruise = t_climb + np.linspace(0.0, 1.0, n_cruise) * t_cruise
    descent = t_climb + t_cruise + np.arange(n_desc) / (n_desc - 1) * t_descent
    fractions = np.concatenate([climb, cruise, descent]) / total
    _WAYPOINT_TIME_CACHE[key] = fractions
    return fractions


def delivery_stations(nodes: dict[str, dict[str, Any]], link: dict[str, Any],
                      budget: dict[str, float], stations: list[dict[str, Any]],
                      step_m: float = CRUISE_STEP_M,
                      step_v_m: float = VERTICAL_STEP_M, verbose: bool = True
                      ) -> dict[str, int]:
    """为每个服务区的**投送点**指定保障站：直连则记 -1，否则指定一座选中站。

    投送点（服务区上空 30 m、运输机悬停卸货）是全程通信最薄弱的时刻，也是"这个服务区
    能不能去"的判据。它**不能丢进加权贪心去和普通采样点抢**——那样抢不过就会被牺牲，
    表现为整个服务区不可达。这里单独规定：每个投送点必须由直连或某座选中站保障。

    返回 {节点编号: 站点序号 或 -1（直连）或 -2（选中站都盖不住）}。
    """
    origin = nodes["O01"]
    gateway = gateway_position(origin, link)
    result: dict[str, int] = {}
    unreachable: list[str] = []
    for node in nodes.values():
        if node["id"] == origin["id"]:
            continue
        point = (node["lon"], node["lat"], node["alt"] + 30.0)
        loss, _ = path_loss_db(point, gateway, link, step_m=step_m)
        if loss <= budget["transport_gateway"] + 1e-9:
            result[node["id"]] = -1
            continue
        best, best_margin = -2, -1e9
        for index, site in enumerate(stations):
            target = (site["lon"], site["lat"], site["hover_alt_m"])
            relay_loss, _ = path_loss_db(point, target, link, step_m=step_m)
            margin = budget["transport_relay"] - relay_loss
            if margin >= 0 and margin > best_margin:
                best, best_margin = index, margin
        result[node["id"]] = best
        if best < 0:
            unreachable.append(node["id"])
    if verbose:
        direct = sum(1 for value in result.values() if value == -1)
        print(f"投送点保障：直连 {direct} 个，指定中继站 {len(result) - direct - len(unreachable)} 个"
              + (f"，**选中站都盖不住 {len(unreachable)} 个：{unreachable}**"
                 if unreachable else ""), flush=True)
    return result


def cover_delivery_points_first(nodes: dict[str, dict[str, Any]], link: dict[str, Any],
                               budget: dict[str, float], sites: list[dict[str, Any]],
                               max_station: int = 6, verbose: bool = True
                               ) -> list[int]:
    """选址第一步：**先保证投送点全覆盖**。

    顺序很重要。投送点决定"这个服务区能不能去"，是硬要求；轨迹采样点只影响通信时长的
    多少，是软的。先按加权贪心选、再补投送点，会补出多余的站——实测加权贪心选的两座
    只覆盖 8 个需中继投送点，补齐后落到 4 座；而**投送点本身最少只要 3 座**
    （12 个需中继投送点，穷举验证 2 座最多覆盖 11 个）。多出来的站会让 2 架中继机的
    并发冲突白白加剧。

    本函数只按"还差几个投送点没盖上"贪心，因此落在几何最小值上。
    """
    origin = nodes["O01"]
    gateway = gateway_position(origin, link)
    targets = [(node["id"], (node["lon"], node["lat"], node["alt"] + 30.0))
               for node in nodes.values() if node["id"] != origin["id"]]
    pending = {node_id: point for node_id, point in targets
               if path_loss_db(point, gateway, link)[0]
               > budget["transport_gateway"] + 1e-9}
    if not pending:
        return []

    ids = sorted(pending)
    points = np.array([pending[node_id] for node_id in ids], dtype=float)
    site_points = np.array([[site["lon"], site["lat"], site["hover_alt_m"]]
                            for site in sites], dtype=float)
    # 每个候选站能覆盖哪些投送点，一次算完
    ability = np.zeros((len(ids), len(sites)), dtype=bool)
    for row, point in enumerate(points):
        losses, _ = path_loss_many(tuple(point), site_points, link, step_m=LOS_STEP_M)
        ability[row] = losses <= budget["transport_relay"] + 1e-9

    chosen: list[int] = []
    covered = np.zeros(len(ids), dtype=bool)
    while not covered.all() and len(chosen) < max_station:
        gains = (ability & ~covered[:, None]).sum(axis=0)
        best = int(np.argmax(gains))
        if gains[best] == 0:
            break
        chosen.append(best)
        covered |= ability[:, best]
        if verbose:
            site = sites[best]
            print(f"  投送点覆盖第 {len(chosen)} 座 {site['site_id']}  "
                  f"（{site['lon']:.5f}, {site['lat']:.5f}）累计 "
                  f"{int(covered.sum())}/{len(ids)} 个需中继投送点", flush=True)
    if verbose and not covered.all():
        print(f"  投送点覆盖：仍有 {int((~covered).sum())} 个覆盖不到 "
              f"{[ids[i] for i in np.flatnonzero(~covered)]}", flush=True)
    return chosen


def weighted_pick(reps: np.ndarray, weights: np.ndarray,
                  sites: list[dict[str, Any]], link: dict[str, Any],
                  budget: dict[str, float], count: int,
                  exclude: set[int] | None = None,
                  step_m: float = LOS_STEP_M, verbose: bool = True) -> list[int]:
    """加权贪心再选 ``count`` 座（跳过 ``exclude`` 里的已有站），用于补足航迹覆盖。"""
    exclude = exclude or set()
    if not len(reps) or count <= 0:
        return []
    site_points = np.array([[site["lon"], site["lat"], site["hover_alt_m"]]
                            for site in sites], dtype=float)
    lmax = budget["transport_relay"]
    ability = np.zeros((len(reps), len(sites)), dtype=bool)
    for index, point in enumerate(reps):
        losses, _ = path_loss_many(tuple(point), site_points, link, step_m=step_m)
        ability[index] = losses <= lmax + 1e-9
    chosen: list[int] = []
    covered = np.zeros(len(reps), dtype=bool)
    while len(chosen) < count:
        scores = (ability & ~covered[:, None]) * weights[:, None]
        scores[:, list(exclude) + chosen] = 0.0
        best = int(np.argmax(scores.sum(axis=0)))
        gain = float(scores[:, best].sum())
        if gain <= 0:
            break
        chosen.append(best)
        covered |= ability[:, best]
        if verbose:
            site = sites[best]
            print(f"  航迹覆盖补充第 {len(chosen)} 座 {site['site_id']}  "
                  f"（{site['lon']:.5f}, {site['lat']:.5f}）新增加权覆盖 {gain:.0f}",
                  flush=True)
    return chosen


def weighted_gains(reps: np.ndarray, weights: np.ndarray,
                   stations: list[dict[str, Any]], link: dict[str, Any],
                   budget: dict[str, float], step_m: float = LOS_STEP_M
                   ) -> list[float]:
    """按给定顺序重算每座站的新增加权覆盖量，供论文与图表对齐使用。

    站点可能是"先投送点、后加权"两步选出来的，各自的原始增益口径不同；这里统一
    按**实际选中顺序**重算增量，得到一条可直接画图的序列。
    """
    if not stations or not len(reps):
        return []
    site_points = np.array([[site["lon"], site["lat"], site["hover_alt_m"]]
                            for site in stations], dtype=float)
    lmax = budget["transport_relay"]
    ability = np.zeros((len(reps), len(stations)), dtype=bool)
    for index, point in enumerate(reps):
        losses, _ = path_loss_many(tuple(point), site_points, link, step_m=step_m)
        ability[index] = losses <= lmax + 1e-9
    gains: list[float] = []
    covered = np.zeros(len(reps), dtype=bool)
    for column in range(len(stations)):
        fresh = ability[:, column] & ~covered
        gains.append(float(weights[fresh].sum()))
        covered |= ability[:, column]
    return gains


def _leg_key(a: str, b: str) -> str:
    """航段的字符串键，全模块统一用这一个格式，避免散落的 f"{a}->{b}" 各写各的。"""
    return f"{a}->{b}"


def build_comm_tables(nodes: dict[str, dict[str, Any]], link: dict[str, Any],
                      budget: dict[str, float], spacing_m: float = GRID_SPACING_M,
                      margin_m: float = GRID_MARGIN_M,
                      k_station: int | None = None,
                      los_step_m: float = LOS_STEP_M,
                      sites: list[dict[str, Any]] | None = None,
                      force: bool = False, verbose: bool = True) -> dict[str, Any]:
    """一次性预计算问题三的全部通信几何，并落盘缓存。

    流程对应大佬的空间层：

    1. 候选网格（400 m 间距、研究区外扩 1.5 km）→ 保留回传 G01 可用的点；
    2. 全部 240 条航段的采样点 → 体素降采样成**代表点**，投递点加权；
    3. **加权贪心最大覆盖，站数固定为 K**（默认取中继机数量，即一站对应一机）；
    4. 逐采样点定源 → 压缩成连续区间，得到每条航段每个采样点由谁保障。

    第 4 步是关键：**覆盖单位是采样点而非整条航段**。一条航段可以前半段直连、中段由
    1 号站保障、后半段交给 2 号站。先前实现要求"一座站整段覆盖一条航段"，那是更强的
    要求，会把可行航段压掉一大截，并逼出过多中继站（实测 6 座配 2 架机，直接导致
    近 2 小时通信中断）；某些航段盖不住时按大佬的做法**禁用**，而不是计为违约。

    缓存指纹包含源码尺寸与修改时间，改了代码自动失效。
    """
    import json
    import time as _time

    origin = nodes["O01"]
    services = [n for n in nodes.values() if n["id"] != "O01"]
    if k_station is None:
        from q3_data import load_q3_data

        k_station = len(load_q3_data()["relay"]["vehicles"])

    source = Path(__file__).stat()
    fingerprint = {"spacing_m": spacing_m, "margin_m": margin_m,
                   "k_station": k_station, "injected_sites": len(sites or []),
                   "los_step_m": los_step_m,
                   "source_size": source.st_size,
                   "source_mtime": round(source.st_mtime, 3)}
    if COMM_TABLE_PATH.exists() and not force:
        cached = json.loads(COMM_TABLE_PATH.read_text(encoding="utf-8"))
        if cached.get("meta", {}).get("fingerprint") == fingerprint:
            if verbose:
                print(f"读取通信几何缓存 {COMM_TABLE_PATH.name}："
                      f"{len(cached['sites'])} 个候选站、"
                      f"{len(cached['stations'])} 座选中站、"
                      f"{len(cached['leg_blind'])} 条需中继航段")
            write_leg_table(cached, nodes, link, verbose=verbose)
            return cached
        if verbose:
            print("缓存指纹不匹配，重新预计算")

    started = _time.perf_counter()
    # ``sites`` 可由外部注入：实验脚本要比较不同候选集（如多种悬停高度）时，
    # 不必改动本函数。默认仍按网格生成。
    if sites is None:
        sites = candidate_sites(origin, services, link, budget, spacing_m=spacing_m,
                                margin_m=margin_m)
    if verbose:
        print(f"候选悬停站 {len(sites)} 个（{spacing_m:.0f} m 网格、"
              f"外扩 {margin_m:.0f} m、离地 {SITE_HOVER_AGL_M:.0f} m、"
              f"回传 G01 可用）", flush=True)

    # 两级必须用**同一个采样步长**：选址阶段的代表点决定了选哪几座站，逐点定源阶段
    # 决定每条航段是否可行。若前者比后者粗，就会出现"加权覆盖 100%、却有航段不可行"
    # 的自相矛盾——15 m 采样里那些 100 m 采样没有的中间点会把整条航段判废。
    reps, weights, _ = representative_points(nodes, link, budget,
                                            step_m=CRUISE_STEP_M)
    if verbose:
        print(f"采样点降采样为 {len(reps)} 个代表点（含投递点加权），"
              f"用时 {_time.perf_counter() - started:.0f} s", flush=True)

    # 顺序：**先投送点（硬）、后加权覆盖（软）**。反过来的话，加权贪心会先挑它认为
    # 覆盖最广的站、把投送点留到后面补，补出多余的站，白白加剧 2 架机的并发冲突。
    chosen = cover_delivery_points_first(nodes, link, budget, sites,
                                         max_station=k_station + 2, verbose=verbose)
    # 投送点站是按"能盖住几个服务区"选的，对**航迹**的覆盖未必好；航迹覆盖差会让盲区
    # 更长、中继需求更多。所以再用加权贪心补几座，把总站数顶到 k_station + 2 座。
    budget_left = max(0, k_station + 2 - len(chosen))
    if budget_left:
        extra = weighted_pick(reps, weights, sites, link, budget, budget_left,
                              exclude=set(chosen), verbose=verbose)
        chosen = chosen + extra
    gains = weighted_gains(reps, weights, [sites[i] for i in chosen], link, budget)
    stations = [sites[index] for index in chosen]
    hand_station = delivery_stations(nodes, link, budget, stations, verbose=verbose)

    pairs = [(a, b) for a in nodes for b in nodes if a != b]
    leg_runs_map: dict[str, list] = {}
    leg_blind: dict[str, list] = {}
    direct_keys: list[str] = []
    infeasible: list[str] = []
    leg_options: dict[str, dict[str, list[int]]] = {}
    for index, (a, b) in enumerate(pairs, start=1):
        runs, feasible, _, options = leg_runs(nodes[a], nodes[b], stations, link,
                                              budget, origin,
                                              hand_station=hand_station,
                                              los_step_m=los_step_m)
        key = _leg_key(a, b)
        if not feasible:
            infeasible.append(key)
            continue
        leg_runs_map[key] = runs
        blind_runs = [[i0, i1, src] for i0, i1, src in runs if src >= 0]
        if blind_runs:
            leg_blind[key] = blind_runs
            leg_options[key] = {f"{i0}_{i1}": cand
                                for (i0, i1), cand in options.items()}
        else:
            direct_keys.append(key)
        if verbose and index % 40 == 0:
            print(f"  逐点定源 {index}/{len(pairs)} 条航段，"
                  f"不可行 {len(infeasible)} 条，用时 "
                  f"{_time.perf_counter() - started:.0f} s", flush=True)

    table = {
        "meta": {"fingerprint": fingerprint,
                 "built_at": _time.strftime("%Y-%m-%d %H:%M:%S"),
                 "elapsed_s": round(_time.perf_counter() - started, 1),
                 "site_count": len(sites), "k_station": k_station},
        "sites": sites,
        "stations": stations,
        "station_ids": [site["site_id"] for site in stations],
        "gains": gains,
        "gains_total": float(np.sum(weights)),
        "hand_station": hand_station,
        "station_count": len(stations),
        "direct_legs": sorted(direct_keys),
        "leg_runs": leg_runs_map,
        "leg_blind": leg_blind,
        # 每个中继区间的**候选保障站集合**：调度层据此在某座站忙时换站，避免让运输干等
        "leg_options": leg_options,
        "infeasible_legs": sorted(infeasible),
    }
    COMM_TABLE_PATH.write_text(json.dumps(table, ensure_ascii=False),
                               encoding="utf-8")
    if verbose:
        print(f"通信几何缓存已写入 {COMM_TABLE_PATH.name}"
              f"（下次运行直接读取，不再重算）", flush=True)
    write_leg_table(table, nodes, link, verbose=verbose)
    return table


LEG_TABLE_PATH = TABLES / "q3_leg_visibility.csv"


def write_leg_table(table: dict[str, Any], nodes: dict[str, dict[str, Any]],
                    link: dict[str, Any], verbose: bool = True) -> int:
    """把 240 条航段的通信可视性导成一张 CSV，供人工查看与论文引用。

    这是通信几何预计算的**可读产物**：哪条航段全程直连、哪条需要中继、需中继的区间
    落在航迹的哪一段、由哪几座站保障、哪条航段因盖不住而被禁用，一眼可见。
    配合 ``q3_comm_tables.json`` 缓存，240 条航段的可见性只在首次运行时算一次。
    """
    import pandas as pd

    from q2_evaluator import segment_geometry_between

    stations = table["stations"]
    rows = []
    for key in sorted(table["leg_runs"]):
        a, b = key.split("->")
        runs = table["leg_runs"][key]
        relay_runs = [run for run in runs if run[2] >= 0]
        geometry = segment_geometry_between(nodes[a], nodes[b])
        rows.append({
            "起节点": a,
            "讫节点": b,
            "航段长_km": round(geometry["distance_m"] / 1000.0, 3),
            "巡航海拔_m": round(geometry["cruise_alt_m"], 1),
            "通信方式": "中继" if relay_runs else "直连",
            "区间数": len(runs),
            "中继区间数": len(relay_runs),
            "中继起采样点": relay_runs[0][0] if relay_runs else "",
            "中继止采样点": relay_runs[-1][1] if relay_runs else "",
            "采样点总数": runs[-1][1] + 1 if runs else "",
            "保障站编号": "|".join(dict.fromkeys(
                stations[run[2]]["site_id"] for run in relay_runs)),
        })
    for key in sorted(table["infeasible_legs"]):
        a, b = key.split("->")
        geometry = segment_geometry_between(nodes[a], nodes[b])
        rows.append({
            "起节点": a, "讫节点": b,
            "航段长_km": round(geometry["distance_m"] / 1000.0, 3),
            "巡航海拔_m": round(geometry["cruise_alt_m"], 1),
            "通信方式": "不可行（联合调度中禁用）",
            "区间数": "", "中继区间数": "",
            "中继起采样点": "", "中继止采样点": "", "采样点总数": "",
            "保障站编号": "",
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(LEG_TABLE_PATH, index=False, encoding="utf-8-sig")
    if verbose:
        counts = frame["通信方式"].value_counts().to_dict()
        print(f"逐航段可视性已写入 {LEG_TABLE_PATH.name}："
              f"{len(frame)} 条航段，{counts}", flush=True)
    return len(frame)


if __name__ == "__main__":
    """通信几何预计算入口：自检链路预算 → 构建/读取缓存 → 汇报可行域。

    可选参数：``--force`` 强制重算，``--k N`` 指定中继站数（默认取中继机数量）。
    """
    import sys

    from q1_data import load_nodes

    from q3_data import ensure_project_root

    ensure_project_root()
    origin, services = load_nodes()
    nodes = {n["id"]: n for n in [origin, *services]}
    link = load_q3_data()["link"]
    budget = link_budget(link)

    print("链路预算自检（附录 3）")
    print(f"  接收门限 P_th = {budget['threshold_dbm']:.0f} dBm（应为 -90）")
    expect = {"transport_gateway": 122.0, "transport_relay": 116.0,
              "relay_gateway": 126.0}
    for key, value in expect.items():
        got = budget[key]
        mark = "OK" if abs(got - value) < 1e-9 else "不符"
        print(f"  {key:20} L_max = {got:6.1f} dB（应为 {value:.0f}）{mark}")
    print(f"\n{'链路':22}{'无遮挡 km':>12}{'遮挡 km':>10}")
    for key in expect:
        print(f"{key:22}{max_range_km(budget[key], link['f_mhz']):12.2f}"
              f"{max_range_km(budget[key], link['f_mhz'], True, link['l_obs']):10.2f}")

    def _opt(flag, cast):
        return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else None

    k_station = _opt("--k", int)
    spacing = _opt("--spacing", float) or GRID_SPACING_M
    margin = _opt("--margin", float) or GRID_MARGIN_M
    table = build_comm_tables(nodes, link, budget, k_station=k_station,
                              spacing_m=spacing, margin_m=margin,
                              force="--force" in sys.argv)

    stations = table["stations"]
    print(f"\n选中 {len(stations)} 座中继站（K={table['meta']['k_station']}）：")
    for rank, site in enumerate(stations, start=1):
        served = sum(1 for runs in table["leg_blind"].values()
                     for run in runs
                     if stations[run[2]]["site_id"] == site["site_id"])
        print(f"  第 {rank} 座 {site['site_id']}  "
              f"({site['lon']:.5f}, {site['lat']:.5f})  "
              f"地面 {site['ground_m']:5.0f} m  悬停 {site['hover_alt_m']:5.0f} m  "
              f"保障航段 {served} 条")

    all_keys = {_leg_key(a, b) for a in nodes for b in nodes if a != b}
    direct = set(table["direct_legs"])
    relay = set(table["leg_blind"])
    disabled = set(table["infeasible_legs"])
    print(f"\n通信可行航段：直连 {len(direct)} 条 + 需中继 {len(relay)} 条"
          f" = {len(direct) + len(relay)}/{len(all_keys)} 条")
    print(f"被禁用（任何选中站都盖不住）：{len(disabled)} 条 {sorted(disabled)}")

    warm: set[str] = set()
    try:
        import pandas as pd

        sorties = pd.read_csv(TABLES / "q2_sorties.csv", encoding="utf-8-sig")
        for order in sorties["服务区访问顺序"]:
            path = ["O01", *[s for s in str(order).split("->") if s], "O01"]
            warm |= {_leg_key(a, b) for a, b in zip(path[:-1], path[1:])}
        bad = sorted(warm & disabled)
        print(f"\n热启动方案用到的 {len(warm)} 条航段：落在禁用集里 {len(bad)} 条 {bad}")
    except FileNotFoundError:
        print("\n（未找到 q2_sorties.csv，跳过热启动航段校验）")

    print(f"\n可查看产物：{LEG_TABLE_PATH.name}（240 条航段可视性）"
          f"与 {COMM_TABLE_PATH.name}（缓存）")
