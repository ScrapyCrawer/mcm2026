"""问题二：实体无人机、共享电池和时间轴的列表调度解码器。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from q2_evaluator import evaluate_sortie
from utils.resource_state import ResourceState

SWAP_TIME_S = 300.0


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
) -> dict[str, Any]:
    """按给定架次顺序分配最早可用的同型无人机和电池。

    每个 plan 至少包含：uav_type、route、deliveries。
    首次使用某架无人机不计换电时间；之后再次执行任务时计入 300 s。
    电池任务结束后立即按两阶段模型充电，充满后才可再次使用。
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

    for index, plan in enumerate(plans, start=1):
        uav_type = plan["uav_type"]
        candidates = [
            vehicle for vehicle in vehicle_states.values()
            if vehicle["uav_type"] == uav_type
        ]
        battery_candidates = batteries.get(uav_type, [])
        if not candidates or not battery_candidates:
            infeasibilities.append(f"架次 {index}: {uav_type} 资源库存不足")
            continue

        vehicle = min(candidates, key=lambda item: item["available_at"])
        battery = min(battery_candidates, key=lambda item: item.available_at)
        swap_time = SWAP_TIME_S if vehicle["used"] else 0.0
        sortie_start = max(vehicle["available_at"] + swap_time, battery.available_at)

        try:
            evaluation = evaluate_sortie(
                route=plan["route"],
                deliveries=plan["deliveries"],
                uav_type=uav_type,
                start_time=sortie_start,
                uav_types=data["uav_types"],
            )
        except (KeyError, ValueError) as error:
            infeasibilities.append(f"架次 {index}: {error}")
            continue

        if not evaluation["feasible_energy"]:
            infeasibilities.append(f"架次 {index}: 返航能量不足")
        if evaluation["first_deadline_violations"]:
            infeasibilities.append(
                f"架次 {index}: 首批货箱超时 {evaluation['first_deadline_violations']}"
            )
        if evaluation["medical_deadline_violations"]:
            infeasibilities.append(
                f"架次 {index}: 医疗物资超时 {evaluation['medical_deadline_violations']}"
            )

        end_time = evaluation["end_time_s"]
        return_soc = evaluation["return_soc"]
        uav = data["uav_types"][uav_type]
        battery_config = data["resources"]["batteries"][uav_type]
        battery.finish_sortie(end_time, return_soc)
        charge_time = battery.charge_to_full(
            battery_config["full_charge_time_s"]
        )
        vehicle["available_at"] = end_time
        vehicle["used"] = True
        decoded.append({
            "sortie_id": f"Q2-{index:03d}",
            "vehicle_id": vehicle["id"],
            "battery_id": battery.resource_id,
            "swap_time_s": swap_time,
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
