# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""问题一：基于候选架次集合划分的分层整数规划组批。"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from q1_energy import max_safe_payload, roundtrip_energy_time, sortie_soc


def _candidate_sorties(boxes, uav_types, geom, delta):
    """枚举一个服务区内满足质量、体积和能量约束的候选架次。"""
    candidates = []
    for uav_type, uav in uav_types.items():
        safe_payload = max_safe_payload(uav, geom, delta=delta)
        mass_limit = min(uav["payload_max"], safe_payload)

        for size in range(1, len(boxes) + 1):
            for subset in combinations(boxes, size):
                mass = sum(box["mass"] for box in subset)
                volume = sum(box["volume"] for box in subset)
                if mass > mass_limit + 1e-9 or volume > uav["volume_max"] + 1e-12:
                    continue

                energy, flight_time = roundtrip_energy_time(uav, geom, mass)
                reserve = uav["soc_min"] if delta is None else delta
                if energy > uav["e_batt"] * (1.0 - reserve) + 1e-9:
                    continue

                ground_time = (
                    uav["t_prep"]
                    + uav["t_load_box"] * size
                    + uav["t_handover_base"]
                    + uav["t_handover_box"] * size
                )
                candidates.append({
                    "service_id": boxes[0]["service_id"],
                    "uav_type": uav_type,
                    "boxes": [box["box_id"] for box in subset],
                    "mass": mass,
                    "volume": volume,
                    "time_s": ground_time + flight_time,
                    "energy_kwh": energy,
                    "soc_back": sortie_soc(uav, energy),
                })
    return candidates


def _solve_layer(candidates, box_ids, objective, fixed=None):
    """求解一层 0-1 集合划分模型。"""
    box_index = {box_id: i for i, box_id in enumerate(box_ids)}
    matrix = np.zeros((len(box_ids), len(candidates)))
    for col, candidate in enumerate(candidates):
        for box_id in candidate["boxes"]:
            matrix[box_index[box_id], col] = 1.0

    constraints = [LinearConstraint(csc_matrix(matrix), 1.0, 1.0)]
    if fixed:
        for values, upper in fixed:
            constraints.append(
                LinearConstraint(csc_matrix(values.reshape(1, -1)), -np.inf, upper)
            )

    result = milp(
        c=np.asarray(objective, dtype=float),
        integrality=np.ones(len(candidates)),
        bounds=Bounds(0.0, 1.0),
        constraints=constraints,
        options={"time_limit": 120.0},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"整数规划求解失败: {result.message}")
    selected = [i for i, value in enumerate(result.x) if value > 0.5]
    return selected, float(result.fun), result


def pack_service(boxes, uav_types, type_order=None, geom=None, delta=None,
                 return_metadata=False):
    """对单个服务区进行架次、能耗、时间的字典序优化。"""
    if not boxes:
        return []
    if geom is None:
        raise ValueError("geom 不能为空")

    candidates = _candidate_sorties(boxes, uav_types, geom, delta)
    if not candidates:
        raise RuntimeError(f"{boxes[0]['service_id']} 没有可行候选架次")

    box_ids = [box["box_id"] for box in boxes]
    count_values = np.ones(len(candidates))
    energy_values = np.array([candidate["energy_kwh"] for candidate in candidates])
    time_values = np.array([candidate["time_s"] for candidate in candidates])

    selected, min_count, count_result = _solve_layer(
        candidates, box_ids, count_values
    )
    selected, min_energy, energy_result = _solve_layer(
        candidates,
        box_ids,
        energy_values,
        fixed=[(count_values, min_count + 1e-7)],
    )
    selected, min_time, time_result = _solve_layer(
        candidates,
        box_ids,
        time_values,
        fixed=[
            (count_values, min_count + 1e-7),
            (energy_values, min_energy + 1e-7),
        ],
    )
    sorties = [candidates[index] for index in selected]
    if not return_metadata:
        return sorties
    metadata = {
        "服务区": boxes[0]["service_id"],
        "候选架次数": len(candidates),
        "最少架次": round(min_count, 6),
        "最小总能耗_kWh": round(min_energy, 6),
        "最小累计时间_s": round(min_time, 6),
        "第一层状态": count_result.message,
        "第二层状态": energy_result.message,
        "第三层状态": time_result.message,
    }
    return sorties, metadata
