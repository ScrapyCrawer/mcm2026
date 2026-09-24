"""问题二：基于列表调度解码器的 ALNS 基线实现。"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q2_data import load_problem_data
from q2_decoder import decode_schedule
from q2_evaluator import evaluate_sortie
from utils.flight_physics import haversine_m

RESULT_DIR = PROJECT_ROOT / "results" / "tables"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

WEIGHTS = {"timeliness": 3.0, "makespan": 1.5, "energy": 1.0, "sorties": 0.5}


def initial_solution(data: dict[str, Any]) -> list[dict[str, Any]]:
    """读取问题一可行组批作为问题二搜索的初始解。"""
    origin = data["origin"]
    service_map = data["service_map"]
    box_map = {box["box_id"]: box for box in data["boxes"]}
    seed_path = RESULT_DIR / "q1_sorties.xlsx"
    if not seed_path.exists():
        raise FileNotFoundError(
            "缺少问题一组批结果，请先运行 code/q1_run.py 生成 q1_sorties.xlsx"
        )
    seed = pd.read_excel(seed_path)
    plans = []
    for _, row in seed.iterrows():
        service_id = str(row["服务区编号"])
        box_ids = str(row["货箱编号列表"]).split(",")
        boxes = [box_map[box_id] for box_id in box_ids]
        plans.append({
            "uav_type": str(row["机型编号"]),
            "route": [origin, service_map[service_id], origin],
            "deliveries": {service_id: copy.deepcopy(boxes)},
        })
    return _prioritize_urgent_plans(plans, data)


def _plan_boxes(plan: dict[str, Any]) -> list[dict[str, Any]]:
    return [box for boxes in plan["deliveries"].values() for box in boxes]


def _plan_service_ids(plan: dict[str, Any]) -> list[str]:
    return [node["id"] for node in plan["route"][1:-1]]


def _plan_urgency_key(
    plan: dict[str, Any], data: dict[str, Any]
) -> tuple[float, float, float]:
    boxes = _plan_boxes(plan)
    first_deadlines = [
        box["t_first"] for box in boxes
        if box["is_first"] and box["t_first"] is not None
    ]
    medical_deadlines = [
        box["t_expect"] for box in boxes
        if box["type"] == "医疗物资" and box["t_expect"] is not None
    ]
    expected_deadlines = [
        box["t_expect"] for box in boxes if box["t_expect"] is not None
    ]
    uav = data["uav_types"][plan["uav_type"]]
    estimated_flight = sum(
        haversine_m(
            origin["lon"], origin["lat"], destination["lon"], destination["lat"]
        ) / uav["v_cruise"]
        for origin, destination in zip(plan["route"][:-1], plan["route"][1:])
    )
    prep_and_load = uav["t_prep"] + uav["t_load_box"] * len(boxes)
    duration_estimate = estimated_flight + prep_and_load
    first_deadline = min(
        first_deadlines,
        default=min(medical_deadlines, default=min(expected_deadlines, default=float("inf"))),
    )
    medical_deadline = min(medical_deadlines, default=float("inf"))
    return (
        first_deadline - duration_estimate,
        medical_deadline - duration_estimate,
        duration_estimate,
    )


def _prioritize_urgent_plans(
    solution: list[dict[str, Any]], data: dict[str, Any]
) -> list[dict[str, Any]]:
    """保持首批和医疗物资所在架次优先调度。"""
    return sorted(
        solution,
        key=lambda plan: (
            not any(
                box["is_first"] or box["type"] == "医疗物资"
                for box in _plan_boxes(plan)
            ),
            _plan_urgency_key(plan, data),
        ),
    )


def _try_merge(
    first: dict[str, Any], second: dict[str, Any], data: dict[str, Any]
) -> dict[str, Any] | None:
    """尝试把两个单服务区架次合并成一个 C 型多点架次。"""
    services = _plan_service_ids(first) + _plan_service_ids(second)
    if len(set(services)) != len(services):
        return None
    deliveries = copy.deepcopy(first["deliveries"])
    for service_id, boxes in second["deliveries"].items():
        deliveries[service_id] = copy.deepcopy(boxes)
    boxes = [box for values in deliveries.values() for box in values]
    uav = data["uav_types"]["C"]
    if sum(box["mass"] for box in boxes) > uav["payload_max"]:
        return None
    if sum(box["volume"] for box in boxes) > uav["volume_max"]:
        return None
    service_map = data["service_map"]
    route = [data["origin"]]
    route.extend(service_map[service_id] for service_id in services)
    route.append(data["origin"])
    candidate = {"uav_type": "C", "route": route, "deliveries": deliveries}
    evaluation = decode_schedule([candidate], data)
    if not evaluation["feasible"]:
        return None
    return candidate


def _hard_violation_count(solution: list[dict[str, Any]], data: dict[str, Any]) -> int:
    decoded = decode_schedule(solution, data)
    return len(decoded["infeasibilities"])


def _repair_urgent_order(
    solution: list[dict[str, Any]], data: dict[str, Any]
) -> list[dict[str, Any]]:
    """尝试把首批或医疗违约架次提前，优先减少硬时限违约。"""
    current = copy.deepcopy(solution)
    best_count = _hard_violation_count(current, data)
    improved = True
    while improved:
        improved = False
        for source_index in range(1, len(current)):
            for target_index in range(source_index):
                candidate = copy.deepcopy(current)
                candidate[target_index], candidate[source_index] = (
                    candidate[source_index], candidate[target_index]
                )
                count = _hard_violation_count(candidate, data)
                if count < best_count:
                    current = candidate
                    best_count = count
                    improved = True
                    break
            if improved:
                break
    return current


def _repair_urgent_uav(
    solution: list[dict[str, Any]], data: dict[str, Any]
) -> list[dict[str, Any]]:
    """尝试将存在硬时限违约的 B 型架次升级为 C 型。"""
    current = copy.deepcopy(solution)
    best_count = _hard_violation_count(current, data)
    for index, plan in enumerate(current):
        if plan["uav_type"] == "C":
            continue
        candidate_plan = copy.deepcopy(plan)
        candidate_plan["uav_type"] = "C"
        if not decode_schedule([candidate_plan], data)["feasible"]:
            continue
        candidate = copy.deepcopy(current)
        candidate[index] = candidate_plan
        candidate = _prioritize_urgent_plans(candidate, data)
        count = _hard_violation_count(candidate, data)
        if count < best_count:
            current = candidate
            best_count = count
    return current


def _violation_box_ids(decoded: dict[str, Any]) -> list[str]:
    """返回当前解中首批或医疗时限违约的货箱编号。"""
    box_ids = []
    for sortie in decoded["sorties"]:
        evaluation = sortie["evaluation"]
        box_ids.extend(evaluation["first_deadline_violations"])
        box_ids.extend(evaluation["medical_deadline_violations"])
    return list(dict.fromkeys(box_ids))


def _remove_boxes(
    solution: list[dict[str, Any]], box_ids: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """从架次中移除指定货箱，并返回移出的货箱。"""
    remaining = []
    removed = []
    for plan in solution:
        candidate = copy.deepcopy(plan)
        for service_id, boxes in list(candidate["deliveries"].items()):
            kept = []
            for box in boxes:
                if box["box_id"] in box_ids:
                    removed.append(box)
                else:
                    kept.append(box)
            if kept:
                candidate["deliveries"][service_id] = kept
            else:
                candidate["deliveries"].pop(service_id)
        services = _plan_service_ids(candidate)
        if services:
            candidate["route"] = [
                candidate["route"][0],
                *[node for node in candidate["route"][1:-1] if node["id"] in services],
                candidate["route"][-1],
            ]
            remaining.append(candidate)
    return remaining, removed


def _route_with_service(
    plan: dict[str, Any], service_id: str, position: int, data: dict[str, Any]
) -> list[dict[str, Any]]:
    services = _plan_service_ids(plan)
    if service_id not in services:
        services.insert(max(0, min(position, len(services))), service_id)
    service_map = data["service_map"]
    return [data["origin"], *[service_map[item] for item in services], data["origin"]]


def _standalone_route_is_usable(plan: dict[str, Any], data: dict[str, Any]) -> bool:
    """只检查容量和能量，时限由完整列表调度统一判断。"""
    try:
        evaluation = evaluate_sortie(
            route=plan["route"],
            deliveries=plan["deliveries"],
            uav_type=plan["uav_type"],
            uav_types=data["uav_types"],
        )
    except (KeyError, ValueError):
        return False
    return evaluation["feasible_energy"]


def _urgent_repair_score(solution: list[dict[str, Any]], data: dict[str, Any]) -> tuple[int, float, float]:
    evaluation = _evaluate_solution(solution, data)
    decoded = evaluation["decoded"]
    late = sum(
        max(0.0, row["delivery_time_s"] - (row["t_first"] or row["t_expect"] or 0.0))
        for row in decoded["deliveries"]
        if row["box_id"] in _violation_box_ids(decoded)
    )
    return len(decoded["infeasibilities"]), late, evaluation["objective"]


def _repair_urgent_boxes(
    solution: list[dict[str, Any]], data: dict[str, Any]
) -> list[dict[str, Any]]:
    """移出违约货箱，优先插入早期架次，必要时新建紧急架次。"""
    current = copy.deepcopy(solution)
    # 不只修复已经迟到的箱子，提前拆出全部首批/医疗箱，避免修复一个违约又制造下一个。
    urgent_ids = {
        box["box_id"] for box in data["boxes"]
        if box["is_first"] or box["type"] == "医疗物资"
    }
    if not urgent_ids:
        return current
    reduced, removed = _remove_boxes(current, urgent_ids)
    if not removed:
        return current

    emergency_plans: list[dict[str, Any]] = []
    urgent_by_service: dict[str, list[dict[str, Any]]] = {}
    for box in removed:
        urgent_by_service.setdefault(box["service_id"], []).append(box)
    urgent_groups = sorted(
        urgent_by_service.values(),
        key=lambda boxes: min(
            box["t_first"] or box["t_expect"] or float("inf") for box in boxes
        ),
    )
    for boxes in urgent_groups:
        # 紧急货箱先独立成架次，避免塞回普通架次后再次排在时限之后。
        candidates = []
        for uav_type in ("A", "B", "C"):
            candidate_plan = {
                "uav_type": uav_type,
                "route": [data["origin"], data["service_map"][boxes[0]["service_id"]], data["origin"]],
                "deliveries": {boxes[0]["service_id"]: boxes},
            }
            if _standalone_route_is_usable(candidate_plan, data):
                decoded = decode_schedule(emergency_plans + [candidate_plan], data)
                delivery_times = [
                    row["delivery_time_s"]
                    for row in decoded["deliveries"]
                    if row["service_id"] == boxes[0]["service_id"]
                ]
                deadlines = [box["t_first"] or box["t_expect"] for box in boxes]
                late = sum(
                    max(0.0, delivery_time - deadline)
                    for delivery_time, deadline in zip(delivery_times, deadlines)
                    if deadline is not None
                )
                candidates.append((late, max(delivery_times), candidate_plan))
        if not candidates:
            return current
        emergency_plans.append(min(candidates, key=lambda item: (item[0], item[1]))[2])
    reduced.extend(emergency_plans)
    return _prioritize_urgent_plans(reduced, data)


def _repair_greedy_boxes(
    solution: list[dict[str, Any]], removed: list[dict[str, Any]], data: dict[str, Any]
) -> list[dict[str, Any]]:
    """按优先级将移出的货箱恢复为最小可用机型的单服务区架次。"""
    repaired = copy.deepcopy(solution)
    for box in sorted(
        removed,
        key=lambda item: (
            -(item["priority"] or 0.0),
            item["t_first"] or item["t_expect"] or float("inf"),
        ),
    ):
        inserted = False
        for uav_type in ("A", "B", "C"):
            plan = {
                "uav_type": uav_type,
                "route": [
                    data["origin"],
                    data["service_map"][box["service_id"]],
                    data["origin"],
                ],
                "deliveries": {box["service_id"]: [box]},
            }
            if _standalone_route_is_usable(plan, data):
                repaired.append(plan)
                inserted = True
                break
        if not inserted:
            return solution
    return _prioritize_urgent_plans(repaired, data)


def _destroy_random_boxes(
    solution: list[dict[str, Any]], data: dict[str, Any], rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    box_ids = [box["box_id"] for plan in solution for box in _plan_boxes(plan)]
    removed_ids = set(rng.sample(box_ids, min(len(box_ids), rng.randint(1, 3))))
    return _remove_boxes(solution, removed_ids)


def _destroy_worst_boxes(
    solution: list[dict[str, Any]], data: dict[str, Any], rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    decoded = decode_schedule(solution, data)
    lateness = {
        row["box_id"]: max(
            0.0,
            row["delivery_time_s"] - (row["t_expect"] or row["t_first"] or 0.0),
        )
        for row in decoded["deliveries"]
    }
    ranked = sorted(lateness, key=lambda box_id: lateness.get(box_id, 0.0), reverse=True)
    count = min(len(ranked), rng.randint(1, 3))
    return _remove_boxes(solution, set(ranked[:count]))


def _destroy_service(
    solution: list[dict[str, Any]], data: dict[str, Any], rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    service_ids = list({service_id for plan in solution for service_id in plan["deliveries"]})
    if not service_ids:
        return copy.deepcopy(solution), []
    service_id = rng.choice(service_ids)
    box_ids = {
        box["box_id"]
        for plan in solution
        for box in plan["deliveries"].get(service_id, [])
    }
    return _remove_boxes(solution, box_ids)


def _destroy_sorties(
    solution: list[dict[str, Any]], data: dict[str, Any], rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not solution:
        return [], []
    removed_indexes = set(rng.sample(range(len(solution)), min(len(solution), rng.randint(1, 2))))
    kept = [plan for index, plan in enumerate(solution) if index not in removed_indexes]
    removed = [box for index, plan in enumerate(solution) if index in removed_indexes for box in _plan_boxes(plan)]
    return kept, removed


def _destroy_repair(
    solution: list[dict[str, Any]],
    data: dict[str, Any],
    rng: random.Random,
    operator_weights: dict[str, float] | None = None,
):
    """五类破坏与两类修复：紧急修复和通用贪心重插入。"""
    destroy_names = ("random_box", "worst_box", "service", "sortie", "merge")
    destroy = rng.choices(
        destroy_names,
        weights=(
            [operator_weights[name] for name in destroy_names]
            if operator_weights is not None
            else (0.20, 0.20, 0.15, 0.15, 0.30)
        ),
        k=1,
    )[0]
    if destroy == "random_box":
        partial, removed = _destroy_random_boxes(solution, data, rng)
        return _repair_greedy_boxes(partial, removed, data), "random_box_greedy"
    if destroy == "worst_box":
        partial, removed = _destroy_worst_boxes(solution, data, rng)
        repaired = _repair_urgent_boxes(partial, data)
        return _repair_greedy_boxes(repaired, removed, data), "worst_box_urgent"
    if destroy == "service":
        partial, removed = _destroy_service(solution, data, rng)
        return _repair_urgent_boxes(_repair_greedy_boxes(partial, removed, data), data), "service_urgent"
    if destroy == "sortie":
        partial, removed = _destroy_sorties(solution, data, rng)
        return _repair_urgent_boxes(_repair_greedy_boxes(partial, removed, data), data), "sortie_urgent"
    if len(solution) < 2:
        return copy.deepcopy(solution), "merge"
    first_index, second_index = sorted(
        rng.sample(range(len(solution)), 2), reverse=True
    )
    first = solution.pop(first_index)
    second = solution.pop(second_index)
    merged = _try_merge(first, second, data)
    if merged is None:
        solution.extend([first, second])
        return _prioritize_urgent_plans(solution, data), "merge_failed"
    solution.append(merged)
    return _prioritize_urgent_plans(solution, data), "merge"


def _evaluate_solution(solution: list[dict[str, Any]], data: dict[str, Any]) -> dict[str, Any]:
    decoded = decode_schedule(solution, data)
    deliveries = decoded["deliveries"]
    weights = [row["priority"] for row in deliveries]
    if weights:
        total_weight = sum(weights)
        late = sum(
            weight * max(0.0, row["delivery_time_s"] - (row["t_expect"] or 0.0))
            for weight, row in zip(weights, deliveries)
            if row["t_expect"] is not None
        ) / total_weight
        average_delivery = sum(
            weight * row["delivery_time_s"]
            for weight, row in zip(weights, deliveries)
        ) / total_weight
    else:
        late = float("inf")
        average_delivery = float("inf")
    energy = sum(item["evaluation"]["total_energy_kwh"] for item in decoded["sorties"])
    makespan = decoded["makespan_s"]
    violation_penalty = 1e6 * len(decoded["infeasibilities"])
    objective = (
        WEIGHTS["timeliness"] * (late + 0.1 * average_delivery) / 3600.0
        + WEIGHTS["makespan"] * makespan / 3600.0
        + WEIGHTS["energy"] * energy / 50.0
        + WEIGHTS["sorties"] * len(solution) / 20.0
        + violation_penalty
    )
    return {
        "objective": objective,
        "timeliness_s": late,
        "average_delivery_s": average_delivery,
        "makespan_s": makespan,
        "energy_kwh": energy,
        "sorties": len(solution),
        "decoded": decoded,
    }


def run(iterations: int = 200, seed: int = 42) -> dict[str, Any]:
    data = load_problem_data()
    rng = random.Random(seed)
    current = initial_solution(data)
    current_eval = _evaluate_solution(current, data)
    best = copy.deepcopy(current)
    best_eval = current_eval
    temperature = max(1.0, current_eval["objective"] * 0.05)
    operator_weights = {
        "random_box": 1.0,
        "worst_box": 1.0,
        "service": 1.0,
        "sortie": 1.0,
        "merge": 1.0,
    }
    log_rows = []

    for iteration in range(iterations):
        candidate, operator = _destroy_repair(
            copy.deepcopy(current), data, rng, operator_weights
        )
        candidate_eval = _evaluate_solution(candidate, data)
        change = candidate_eval["objective"] - current_eval["objective"]
        accepted = change <= 0 or rng.random() < math.exp(-change / max(temperature, 1e-9))
        if accepted:
            current, current_eval = candidate, candidate_eval
        new_best = candidate_eval["objective"] < best_eval["objective"]
        if new_best:
            best, best_eval = copy.deepcopy(candidate), candidate_eval
        operator_name = next(
            name for name in operator_weights if operator.startswith(name)
        )
        reward = 5.0 if new_best else 0.0
        if accepted and change < 0.0:
            reward = max(reward, 3.0)
        elif accepted:
            reward = max(reward, 1.0)
        operator_weights[operator_name] = max(
            0.05,
            0.9 * operator_weights[operator_name] + 0.1 * reward,
        )
        log_rows.append({
            "iteration": iteration,
            "current_objective": current_eval["objective"],
            "best_objective": best_eval["objective"],
            "operator": operator,
            "accepted": accepted,
            "feasible": not candidate_eval["decoded"]["infeasibilities"],
            "temperature": temperature,
            "weight_" + operator_name: operator_weights[operator_name],
        })
        temperature *= 0.995

    pd.DataFrame(log_rows).to_csv(
        RESULT_DIR / "q2_alns_log.csv", index=False, encoding="utf-8-sig"
    )
    sortie_rows = []
    delivery_rows = []
    for sortie in best_eval["decoded"]["sorties"]:
        evaluation = sortie["evaluation"]
        sortie_rows.append({
            "架次编号": sortie["sortie_id"],
            "无人机编号": sortie["vehicle_id"],
            "电池编号": sortie["battery_id"],
            "机型": evaluation["uav_type"],
            "服务区访问顺序": "->".join(
                row["destination"] for row in evaluation["segments"]
                if row["destination"] != "O01"
            ),
            "开始时刻_s": evaluation["start_time_s"],
            "结束时刻_s": evaluation["end_time_s"],
            "总能耗_kWh": evaluation["total_energy_kwh"],
            "返航SOC_%": evaluation["return_soc"] * 100.0,
            "充电时间_s": sortie["charge_time_s"],
            "换电时间_s": sortie["swap_time_s"],
        })
        for delivery in evaluation["deliveries"]:
            delivery_rows.append({
                "架次编号": sortie["sortie_id"],
                "无人机编号": sortie["vehicle_id"],
                **delivery,
            })
    pd.DataFrame(sortie_rows).to_csv(
        RESULT_DIR / "q2_sorties.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(delivery_rows).to_csv(
        RESULT_DIR / "q2_deliveries.csv", index=False, encoding="utf-8-sig"
    )
    summary = {
        "objective": best_eval["objective"],
        "timeliness_s": best_eval["timeliness_s"],
        "makespan_s": best_eval["makespan_s"],
        "energy_kwh": best_eval["energy_kwh"],
        "sorties": best_eval["sorties"],
        "feasible": not best_eval["decoded"]["infeasibilities"],
        "infeasibilities": best_eval["decoded"]["infeasibilities"],
    }
    (RESULT_DIR / "q2_alns_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"plans": best, "evaluation": best_eval, "log": log_rows}


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        key: result["evaluation"][key]
        for key in ("objective", "timeliness_s", "makespan_s", "energy_kwh", "sorties")
    }, ensure_ascii=False, indent=2))
