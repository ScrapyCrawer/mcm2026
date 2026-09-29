# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题二：给定多点架次方案的时间、能耗和时限评估器。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q1_data import load_uav_types
from utils.dem_utils import max_elev_along
from utils.flight_physics import (
    haversine_m,
    segment_energy,
    segment_time,
    sortie_soc,
)


def _node_operation_height(node: dict[str, Any]) -> float:
    """返回节点作业高度，O01 为地面高度，服务区为地面以上 30 m。"""
    return float(node["alt"] if node["id"] == "O01" else node["alt"] + 30.0)


_GEOMETRY_CACHE: dict[tuple[float, float, float, float, int], dict[str, float]] = {}


def segment_geometry_between(
    origin: dict[str, Any], destination: dict[str, Any], n_sample: int = 50
) -> dict[str, float]:
    """计算任意两个节点之间的直线航段几何量。

    几何量只取决于两端点坐标与 DEM 采样数，与载荷、机型无关；而沿线 DEM 采样
    占本函数绝大部分耗时，故按「起讫坐标 + 采样数」缓存。返回副本，调用方修改
    不会污染缓存。
    """
    cache_key = (
        origin["lon"], origin["lat"], destination["lon"], destination["lat"], n_sample,
    )
    cached = _GEOMETRY_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)
    distance = haversine_m(
        origin["lon"], origin["lat"], destination["lon"], destination["lat"]
    )
    max_ground = max_elev_along(
        origin["lon"], origin["lat"],
        destination["lon"], destination["lat"],
        n=n_sample,
    )
    cruise_alt = max_ground + 50.0
    origin_height = _node_operation_height(origin)
    destination_height = _node_operation_height(destination)
    result = {
        "distance_m": distance,
        "cruise_alt_m": cruise_alt,
        "climb_m": max(0.0, cruise_alt - origin_height),
        "descent_m": max(0.0, cruise_alt - destination_height),
    }
    _GEOMETRY_CACHE[cache_key] = result
    return dict(result)


def _ordered_boxes(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按应急优先系数降序、货箱编号升序安排交接顺序。"""
    return sorted(boxes, key=lambda box: (-box["priority"], box["box_id"]))


def evaluate_sortie(
    route: list[dict[str, Any]],
    deliveries: dict[str, list[dict[str, Any]]],
    uav_type: str,
    start_time: float = 0.0,
    uav_types: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """评估一个 O01 开始并返回 O01 的多点运输架次。

    Parameters
    ----------
    route:
        节点字典列表，格式为 O01、若干服务区、O01。
    deliveries:
        服务区编号到该架次投送货箱列表的映射。
    uav_type:
        A、B 或 C。
    start_time:
        架次开始时刻，单位 s。
    """
    if len(route) < 3 or route[0]["id"] != "O01" or route[-1]["id"] != "O01":
        raise ValueError("route 必须以 O01 开始并以 O01 结束")
    if uav_types is None:
        uav_types = load_uav_types()
    if uav_type not in uav_types:
        raise KeyError(f"未知机型: {uav_type}")

    uav = uav_types[uav_type]
    all_boxes = [box for service_boxes in deliveries.values() for box in service_boxes]
    total_mass = sum(box["mass"] for box in all_boxes)
    total_volume = sum(box["volume"] for box in all_boxes)
    if total_mass > uav["payload_max"] + 1e-9:
        raise ValueError("架次初始载荷超过机型结构最大载荷")
    if total_volume > uav["volume_max"] + 1e-12:
        raise ValueError("架次总体积超过机型装载体积")

    current_time = float(start_time) + uav["t_prep"]
    current_time += uav["t_load_box"] * len(all_boxes)
    remaining_payload = total_mass
    total_energy = 0.0
    segment_rows = []
    delivery_rows = []

    for origin, destination in zip(route[:-1], route[1:]):
        geometry = segment_geometry_between(origin, destination)
        flight_time = segment_time(
            uav,
            geometry["distance_m"],
            geometry["climb_m"],
            geometry["descent_m"],
        )
        energy = segment_energy(
            uav,
            geometry["distance_m"],
            geometry["climb_m"],
            remaining_payload,
        )
        segment_start = current_time
        current_time += flight_time
        total_energy += energy
        segment_rows.append({
            "origin": origin["id"],
            "destination": destination["id"],
            "payload_kg": remaining_payload,
            "distance_m": geometry["distance_m"],
            "cruise_alt_m": geometry["cruise_alt_m"],
            "flight_start_s": segment_start,
            "flight_end_s": current_time,
            "energy_kwh": energy,
        })

        if destination["id"] == "O01":
            continue
        service_boxes = _ordered_boxes(deliveries.get(destination["id"], []))
        current_time += uav["t_handover_base"]
        for box in service_boxes:
            current_time += uav["t_handover_box"]
            delivery_rows.append({
                "box_id": box["box_id"],
                "service_id": destination["id"],
                "delivery_time_s": current_time,
                "priority": box["priority"],
                "type": box["type"],
                "is_first": box["is_first"],
                "t_first": box["t_first"],
                "t_expect": box["t_expect"],
            })
        remaining_payload -= sum(box["mass"] for box in service_boxes)

    reserve = uav["soc_min"]
    energy_limit = uav["e_batt"] * (1.0 - reserve)
    returned_soc = sortie_soc(uav, total_energy) / 100.0
    first_violations = [
        row["box_id"] for row in delivery_rows
        if row["is_first"] and row["t_first"] is not None
        and row["delivery_time_s"] > row["t_first"] + 1e-9
    ]
    medical_violations = [
        row["box_id"] for row in delivery_rows
        if row["type"] == "医疗物资" and row["t_expect"] is not None
        and row["delivery_time_s"] > row["t_expect"] + 1e-9
    ]
    return {
        "uav_type": uav_type,
        "start_time_s": start_time,
        "end_time_s": current_time,
        "total_mass_kg": total_mass,
        "total_volume_m3": total_volume,
        "total_energy_kwh": total_energy,
        "energy_limit_kwh": energy_limit,
        "return_soc": returned_soc,
        "remaining_payload_kg": remaining_payload,
        "segments": segment_rows,
        "deliveries": delivery_rows,
        "feasible_energy": total_energy <= energy_limit + 1e-9,
        "first_deadline_violations": first_violations,
        "medical_deadline_violations": medical_violations,
    }
