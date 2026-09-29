# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题二：实体无人机、共享电池和时间轴的列表调度解码器。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from q2_evaluator import evaluate_sortie
from utils.resource_state import ResourceState

SWAP_TIME_S = 0.0


def _initial_batteries(resources: dict[str, Any]) -> dict[str, list[ResourceState]]:
    batteries = {}
    for uav_type, config in resources["batteries"].items():
        batteries[uav_type] = [
            ResourceState(f"{uav_type}B{i:02d}")
            for i in range(1, config["count"] + 1)
        ]
    return batteries


def decode_schedule(
    plans: list[dict[str, Any]],
    data: dict[str, Any],
    start_time: float = 0.0,
    earliest_start: dict[int, float] | None = None,
) -> dict[str, Any]:
    """用 Least-Slack-First 解码架次，并分配无人机与共享电池。

    ``earliest_start`` 按 plan 下标给出该架次的最早开始时刻，用于问题三的「运输滞后」：
    中继来不及到位时，把对应运输架次整体推迟后重试。默认 None，行为与原实现逐位一致。
    """
    vehicles = deepcopy(data["resources"]["vehicles"])
    batteries = _initial_batteries(data["resources"])
    vehicle_states = {
        vehicle["id"]: {
            "id": vehicle["id"],
            "uav_type": vehicle["uav_type"],
            "available_at": start_time,
            "used": False,
        }
        for vehicle in vehicles
    }
    decoded = []
    infeasibilities = []
    pending = [
        (index, plan)
        for index, plan in enumerate(plans)
        if any(plan.get("deliveries", {}).values())
    ]

    def calculate_latest_start(plan: dict[str, Any]) -> float:
        try:
            preview = evaluate_sortie(
                route=plan["route"],
                deliveries=plan["deliveries"],
                uav_type=plan["uav_type"],
                uav_types=data["uav_types"],
            )
        except (KeyError, ValueError):
            return float("inf")
        slacks = [
            deadline - row["delivery_time_s"]
            for row in preview["deliveries"]
            for deadline in (row["t_first"], row["t_expect"])
            if deadline is not None
        ]
        return min(slacks, default=float("inf"))

    latest_starts = {
        index: calculate_latest_start(plan)
        for index, plan in pending
    }

    while pending:
        ranked = []
        for position, (index, plan) in enumerate(pending):
            uav_type = plan["uav_type"]
            vehicles = [
                vehicle for vehicle in vehicle_states.values()
                if vehicle["uav_type"] == uav_type
            ]
            batteries_for_type = batteries.get(uav_type, [])
            if not vehicles or not batteries_for_type:
                ranked.append((float("inf"), float("inf"), position, None, None))
                continue
            vehicle = min(vehicles, key=lambda item: item["available_at"])
            battery = min(batteries_for_type, key=lambda item: item.available_at)
            ranked.append((
                latest_starts[index],
                max(vehicle["available_at"], battery.available_at),
                position,
                vehicle,
                battery,
            ))

        _, _, position, vehicle, battery = min(ranked, key=lambda item: item[:3])
        plan_index, plan = pending.pop(position)
        uav_type = plan["uav_type"]
        if vehicle is None or battery is None:
            infeasibilities.append(f"架次 {len(decoded) + 1}: {uav_type} 资源库存不足")
            continue

        sortie_start = max(vehicle["available_at"], battery.available_at)
        if earliest_start:
            sortie_start = max(sortie_start, earliest_start.get(plan_index, 0.0))
        try:
            evaluation = evaluate_sortie(
                route=plan["route"],
                deliveries=plan["deliveries"],
                uav_type=uav_type,
                start_time=sortie_start,
                uav_types=data["uav_types"],
            )
        except (KeyError, ValueError) as error:
            infeasibilities.append(f"架次 {len(decoded) + 1}: {error}")
            continue

        if not evaluation["feasible_energy"]:
            infeasibilities.append(f"架次 {len(decoded) + 1}: 返航能量不足")
        if evaluation["first_deadline_violations"]:
            infeasibilities.append(
                f"架次 {len(decoded) + 1}: 首批货箱超时 {evaluation['first_deadline_violations']}"
            )
        if evaluation["medical_deadline_violations"]:
            infeasibilities.append(
                f"架次 {len(decoded) + 1}: 医疗物资超时 {evaluation['medical_deadline_violations']}"
            )

        end_time = evaluation["end_time_s"]
        battery.finish_sortie(end_time, evaluation["return_soc"])
        charge_time = battery.charge_to_full(
            data["resources"]["batteries"][uav_type]["full_charge_time_s"]
        )
        vehicle["available_at"] = end_time
        vehicle["used"] = True
        decoded.append({
            "sortie_id": f"Q2-{len(decoded) + 1:03d}",
            "plan_index": plan_index,
            "vehicle_id": vehicle["id"],
            "battery_id": battery.resource_id,
            "swap_time_s": SWAP_TIME_S,
            "charge_time_s": charge_time,
            "evaluation": evaluation,
        })

    all_deliveries = [
        delivery
        for sortie in decoded
        for delivery in sortie["evaluation"]["deliveries"]
    ]
    return {
        "sorties": decoded,
        "deliveries": all_deliveries,
        "infeasibilities": infeasibilities,
        "feasible": not infeasibilities,
        "makespan_s": max(
            (sortie["evaluation"]["end_time_s"] for sortie in decoded),
            default=start_time,
        ),
    }
