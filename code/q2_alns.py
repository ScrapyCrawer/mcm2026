# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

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
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q2_data import load_problem_data
from q2_decoder import decode_schedule
from q2_evaluator import evaluate_sortie
from utils.flight_physics import haversine_m
from utils.helpers import PROJECT_ROOT, TABLES

RESULT_DIR = TABLES
RESULT_DIR.mkdir(parents=True, exist_ok=True)

WEIGHTS = {"timeliness": 3.0, "makespan": 1.5, "energy": 1.0, "sorties": 0.5}


def initial_solution(data: dict[str, Any]) -> list[dict[str, Any]]:
    """构造问题一风格的单点往返朴素初始解：每个服务区一趟，只保证可行。

    不读取问题一的组批结果，仅按各服务区货箱总量选取能一次承运的最小机型；
    任一机型都装不下时用 C 型按载荷分批。时限是否满足交由后续修复与搜索处理。
    """
    by_service: dict[str, list[dict[str, Any]]] = {}
    for box in data["boxes"]:
        by_service.setdefault(box["service_id"], []).append(box)

    origin = data["origin"]
    service_map = data["service_map"]
    plans: list[dict[str, Any]] = []
    for service_id in sorted(by_service):
        boxes = by_service[service_id]
        route = [origin, service_map[service_id], origin]
        total_mass = sum(box["mass"] for box in boxes)
        total_volume = sum(box["volume"] for box in boxes)
        for uav_type in ("A", "B", "C"):
            uav = data["uav_types"][uav_type]
            if (
                total_mass > uav["payload_max"] + 1e-9
                or total_volume > uav["volume_max"] + 1e-12
            ):
                continue
            plan = {
                "uav_type": uav_type,
                "route": route,
                "deliveries": {service_id: copy.deepcopy(boxes)},
            }
            if _standalone_route_is_usable(plan, data):
                plans.append(plan)
                break
        else:
            # 没有机型能一次承运：用 C 型按载荷分批装
            pending = list(boxes)
            while pending:
                uav = data["uav_types"]["C"]
                batch: list[dict[str, Any]] = []
                mass = volume = 0.0
                for box in sorted(pending, key=lambda item: -item["mass"]):
                    if (
                        mass + box["mass"] <= uav["payload_max"] + 1e-9
                        and volume + box["volume"] <= uav["volume_max"] + 1e-12
                    ):
                        batch.append(box)
                        mass += box["mass"]
                        volume += box["volume"]
                if not batch:
                    batch = [pending[0]]
                plans.append({
                    "uav_type": "C",
                    "route": route,
                    "deliveries": {service_id: copy.deepcopy(batch)},
                })
                taken = {box["box_id"] for box in batch}
                pending = [box for box in pending if box["box_id"] not in taken]
    return _prioritize_urgent_plans(_strip_empty_plans(plans), data)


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


def _strip_empty_plans(solution: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去掉没有任何货箱的空架次。"""
    cleaned = []
    for plan in solution:
        boxes = _plan_boxes(plan)
        if not boxes:
            continue
        services = _plan_service_ids(plan)
        if not services:
            continue
        # 清理 deliveries 中的空列表
        plan = copy.deepcopy(plan)
        plan["deliveries"] = {
            sid: boxes for sid, boxes in plan["deliveries"].items() if boxes
        }
        if not plan["deliveries"]:
            continue
        services = list(plan["deliveries"].keys())
        # 保持原 route 中仍存在的服务区顺序
        ordered = [n["id"] for n in plan["route"][1:-1] if n["id"] in plan["deliveries"]]
        if not ordered:
            ordered = services
        service_map = {n["id"]: n for n in plan["route"]}
        # route 节点可能只有部分，用 data 外的节点时在调用处重建；这里尽量用已有节点
        origin = plan["route"][0]
        mid = []
        for sid in ordered:
            if sid in service_map:
                mid.append(service_map[sid])
            else:
                # 从原 deliveries 无法取坐标时跳过（正常初始解不会发生）
                continue
        if not mid:
            continue
        plan["route"] = [origin, *mid, plan["route"][-1]]
        cleaned.append(plan)
    return cleaned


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


def _repair_urgent_boxes(
    solution: list[dict[str, Any]], data: dict[str, Any]
) -> list[dict[str, Any]]:
    """只移出实际违约货箱，再优先插回已有架次。"""
    current = copy.deepcopy(solution)
    decoded = decode_schedule(current, data)
    violation_ids = set(_violation_box_ids(decoded))
    if not violation_ids:
        return current
    reduced, removed = _remove_boxes(current, violation_ids)
    if not removed:
        return current

    candidates = [_repair_greedy_boxes(reduced, removed, data)]
    by_service: dict[str, list[dict[str, Any]]] = {}
    for box in removed:
        by_service.setdefault(box["service_id"], []).append(box)
    emergency = list(reduced)
    for service_id, boxes in by_service.items():
        placed = False
        for uav_type in ("A", "B", "C"):
            plan = {
                "uav_type": uav_type,
                "route": [
                    data["origin"],
                    data["service_map"][service_id],
                    data["origin"],
                ],
                "deliveries": {service_id: copy.deepcopy(boxes)},
            }
            if _standalone_route_is_usable(plan, data):
                emergency.append(plan)
                placed = True
                break
        if not placed:
            return current
    candidates.append(_prioritize_urgent_plans(emergency, data))

    def repair_key(candidate: list[dict[str, Any]]) -> tuple[int, float, int, float]:
        evaluation = _evaluate_solution(candidate, data)
        decoded = evaluation["decoded"]
        violation_ids = set(_violation_box_ids(decoded))
        late = sum(
            max(0.0, row["delivery_time_s"] - (row["t_first"] or row["t_expect"] or 0.0))
            for row in decoded["deliveries"]
            if row["box_id"] in violation_ids
        )
        return (
            len(decoded["infeasibilities"]),
            late,
            len(candidate),
            evaluation["energy_kwh"],
        )

    return min(candidates, key=repair_key)


def _try_insert_box_into_plan(
    plan: dict[str, Any], box: dict[str, Any], data: dict[str, Any]
) -> dict[str, Any] | None:
    """尝试把单个货箱插入已有架次（同区优先，必要时扩展为多点）。"""
    candidate = copy.deepcopy(plan)
    sid = box["service_id"]
    if sid in candidate["deliveries"]:
        candidate["deliveries"][sid].append(copy.deepcopy(box))
    else:
        # 限制：单架次最多 3 个服务区，避免路线过长
        if len(candidate["deliveries"]) >= 3:
            return None
        candidate["deliveries"][sid] = [copy.deepcopy(box)]
        # 将新服务区插到 route 中（放在返回 O01 之前）
        service_node = data["service_map"][sid]
        candidate["route"] = (
            candidate["route"][:-1] + [service_node] + candidate["route"][-1:]
        )
    # 机型不够大则升级。先用纯算术预筛容量，避免为注定超限的机型跑完整航段评估；
    # 容差与该机型评估器的容量判断逐字一致，保证「跳过」与「评估后失败」完全等价。
    boxes_in_plan = _plan_boxes(candidate)
    total_mass = sum(item["mass"] for item in boxes_in_plan)
    total_volume = sum(item["volume"] for item in boxes_in_plan)
    for uav_type in (candidate["uav_type"], "A", "B", "C"):
        uav = data["uav_types"].get(uav_type)
        if uav is None:
            continue
        if total_mass > uav["payload_max"] + 1e-9:
            continue
        if total_volume > uav["volume_max"] + 1e-12:
            continue
        trial = copy.deepcopy(candidate)
        trial["uav_type"] = uav_type
        if _standalone_route_is_usable(trial, data):
            return trial
    return None


def _repair_greedy_boxes(
    solution: list[dict[str, Any]],
    removed: list[dict[str, Any]],
    data: dict[str, Any],
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """优先塞回已有架次，实在不行再按服务区聚合新开架次（禁止无意义的一箱一趟扩散）。

    传入 rng 时对候选架次的装载量排序键施加 U(0.85, 1.15) 噪声：
    纯确定性的修复会让"破坏—修复"退化成固定映射，同一邻域反复得到同一个解。
    """
    repaired = _strip_empty_plans(copy.deepcopy(solution))
    pending = sorted(
        removed,
        key=lambda item: (
            -(item["priority"] or 0.0),
            item["t_first"] or item["t_expect"] or float("inf"),
        ),
    )
    leftover: list[dict[str, Any]] = []
    for box in pending:
        inserted = False
        # 1) 先尝试插入已有架次（同服务区优先）
        ranked_indices = sorted(
            range(len(repaired)),
            key=lambda idx: (
                0 if box["service_id"] in repaired[idx]["deliveries"] else 1,
                len(_plan_boxes(repaired[idx]))
                * (rng.uniform(0.85, 1.15) if rng is not None else 1.0),
            ),
        )
        for idx in ranked_indices:
            trial = _try_insert_box_into_plan(repaired[idx], box, data)
            if trial is not None:
                repaired[idx] = trial
                inserted = True
                break
        if not inserted:
            leftover.append(box)

    # 2) 剩余货箱按服务区聚合，尽量一区一趟（或少数趟）
    by_service: dict[str, list[dict[str, Any]]] = {}
    for box in leftover:
        by_service.setdefault(box["service_id"], []).append(box)

    for service_id, boxes in by_service.items():
        remaining_boxes = list(boxes)
        while remaining_boxes:
            placed = False
            for uav_type in ("A", "B", "C"):
                uav = data["uav_types"][uav_type]
                batch: list[dict[str, Any]] = []
                mass = 0.0
                vol = 0.0
                for box in sorted(remaining_boxes, key=lambda b: -b["mass"]):
                    if (
                        mass + box["mass"] <= uav["payload_max"] + 1e-9
                        and vol + box["volume"] <= uav["volume_max"] + 1e-12
                    ):
                        batch.append(box)
                        mass += box["mass"]
                        vol += box["volume"]
                if not batch:
                    continue
                plan = {
                    "uav_type": uav_type,
                    "route": [
                        data["origin"],
                        data["service_map"][service_id],
                        data["origin"],
                    ],
                    "deliveries": {service_id: copy.deepcopy(batch)},
                }
                if _standalone_route_is_usable(plan, data):
                    repaired.append(plan)
                    batch_ids = {b["box_id"] for b in batch}
                    remaining_boxes = [
                        b for b in remaining_boxes if b["box_id"] not in batch_ids
                    ]
                    placed = True
                    break
            if not placed:
                # 无法再装，放弃本次修复（返回原解更安全）
                return _strip_empty_plans(solution)

    return _prioritize_urgent_plans(_strip_empty_plans(repaired), data)


def _destroy_random_boxes(
    solution: list[dict[str, Any]], data: dict[str, Any], rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    box_ids = [box["box_id"] for plan in solution for box in _plan_boxes(plan)]
    removed_ids = set(rng.sample(box_ids, min(len(box_ids), rng.randint(3, 12))))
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
    count = min(len(ranked), rng.randint(3, 12))
    return _remove_boxes(solution, set(ranked[:count]))


def _destroy_service(
    solution: list[dict[str, Any]], data: dict[str, Any], rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    service_ids = sorted({service_id for plan in solution for service_id in plan["deliveries"]})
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


def _destroy_last_sorties(
    solution: list[dict[str, Any]],
    data: dict[str, Any],
    rng: random.Random,
    decoded: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """移出结束最晚（决定完工时间）的架次，直接攻击 makespan。

    架次结束时刻取决于解码后的资源可用时间，因此必须先有解码结果。
    decoded 传入调用方已有的评估结果可直接复用；约定其 plan_index 与 solution 的下标一一对应。
    """
    if decoded is None:
        decoded = decode_schedule(solution, data)
    ranked = sorted(
        decoded["sorties"],
        key=lambda item: item["evaluation"]["end_time_s"],
        reverse=True,
    )
    # 至少保留一个架次，否则整解被清空、修复阶段只能全量重建
    if len(ranked) < 2:
        return copy.deepcopy(solution), []
    target_indexes = {
        sortie["plan_index"]
        for sortie in ranked[: min(rng.randint(1, 2), len(ranked) - 1)]
    }
    kept = [
        plan for index, plan in enumerate(solution)
        if index not in target_indexes
    ]
    removed = [
        box for index, plan in enumerate(solution)
        if index in target_indexes
        for box in _plan_boxes(plan)
    ]
    return kept, removed


def _destroy_repair(
    solution: list[dict[str, Any]],
    data: dict[str, Any],
    rng: random.Random,
    operator_weights: dict[str, float] | None = None,
    decoded: dict[str, Any] | None = None,
):
    """五类破坏与两类修复：紧急修复和通用贪心重插入。

    decoded 为主循环已有的解码结果，仅末班架次移除会用到，传入可省一次完整解码。
    """
    destroy_names = ("random_box", "worst_box", "service", "sortie", "last")
    destroy = rng.choices(
        destroy_names,
        weights=(
            [operator_weights[name] for name in destroy_names]
            if operator_weights is not None
            else (0.20, 0.20, 0.15, 0.20, 0.25)
        ),
        k=1,
    )[0]
    if destroy == "random_box":
        partial, removed = _destroy_random_boxes(solution, data, rng)
        return _repair_greedy_boxes(partial, removed, data, rng), "random_box_greedy"
    if destroy == "worst_box":
        partial, removed = _destroy_worst_boxes(solution, data, rng)
        repaired = _repair_urgent_boxes(partial, data)
        return _repair_greedy_boxes(repaired, removed, data, rng), "worst_box_urgent"
    if destroy == "service":
        partial, removed = _destroy_service(solution, data, rng)
        return _repair_urgent_boxes(_repair_greedy_boxes(partial, removed, data, rng), data), "service_urgent"
    if destroy == "sortie":
        partial, removed = _destroy_sorties(solution, data, rng)
        return _repair_urgent_boxes(_repair_greedy_boxes(partial, removed, data, rng), data), "sortie_urgent"
    partial, removed = _destroy_last_sorties(solution, data, rng, decoded)
    return _repair_urgent_boxes(_repair_greedy_boxes(partial, removed, data, rng), data), "last_urgent"


def _refine_sortie_order(
    solution: list[dict[str, Any]],
    data: dict[str, Any],
    rng: random.Random,
    iterations: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """用交换架次排队顺序的局部搜索精修资源等待和硬时限。"""
    current = copy.deepcopy(solution)
    current_eval = _evaluate_solution(current, data)
    for _ in range(iterations):
        if len(current) < 2:
            break
        first_index, second_index = rng.sample(range(len(current)), 2)
        candidate = copy.deepcopy(current)
        candidate[first_index], candidate[second_index] = candidate[second_index], candidate[first_index]
        candidate_eval = _evaluate_solution(candidate, data)
        candidate_key = (
            len(candidate_eval["decoded"]["infeasibilities"]),
            candidate_eval["objective"],
        )
        current_key = (
            len(current_eval["decoded"]["infeasibilities"]),
            current_eval["objective"],
        )
        if candidate_key < current_key:
            current, current_eval = candidate, candidate_eval
    return current, current_eval


def _split_plan_by_type(
    plan: dict[str, Any], uav_type: str, data: dict[str, Any]
) -> list[dict[str, Any]] | None:
    """把架次的货箱改用 uav_type 承运；按服务区拆分，每趟尽量装满。

    任一货箱装不下、或任一新架次能量不可行时返回 None，调用方保持原方案。
    """
    uav = data["uav_types"].get(uav_type)
    if uav is None:
        return None
    origin = data["origin"]
    repacked: list[dict[str, Any]] = []
    for service_id, boxes in plan["deliveries"].items():
        pending = sorted(copy.deepcopy(boxes), key=lambda item: -item["mass"])
        while pending:
            batch: list[dict[str, Any]] = []
            mass = volume = 0.0
            for item in pending:
                if (
                    mass + item["mass"] <= uav["payload_max"] + 1e-9
                    and volume + item["volume"] <= uav["volume_max"] + 1e-12
                ):
                    batch.append(item)
                    mass += item["mass"]
                    volume += item["volume"]
            if not batch:
                return None
            candidate = {
                "uav_type": uav_type,
                "route": [origin, data["service_map"][service_id], origin],
                "deliveries": {service_id: batch},
            }
            if not _standalone_route_is_usable(candidate, data):
                return None
            repacked.append(candidate)
            taken = {item["box_id"] for item in batch}
            pending = [item for item in pending if item["box_id"] not in taken]
    return repacked


def _refine_uav_type(
    solution: list[dict[str, Any]],
    data: dict[str, Any],
    max_rounds: int = 200,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """机型重分配精修：反复执行收益最大的机型降级，直到无改善。

    机队为 A×4、B×2、C×2，而组批倾向选用大载荷机型，使 C 型成为串行瓶颈——
    完工时间由最忙的两架 C 型无人机串行若干趟决定，同时 4 架 A 型大量闲置。
    把一个架次改用更小机型承运（装不下就拆成多趟），可把 C 型的负载分摊出去，
    直接降低占目标约六成的完工时间项。
    """
    current = copy.deepcopy(solution)
    current_eval = _evaluate_solution(current, data)
    for _ in range(max_rounds):
        best: tuple[dict[str, Any], list[dict[str, Any]]] | None = None
        for index, plan in enumerate(current):
            if plan["uav_type"] == "A":
                continue
            for uav_type in ("A", "B"):
                if uav_type == plan["uav_type"]:
                    continue
                repacked = _split_plan_by_type(plan, uav_type, data)
                if repacked is None:
                    continue
                trial = _prioritize_urgent_plans(
                    [item for i, item in enumerate(current) if i != index] + repacked,
                    data,
                )
                trial_eval = _evaluate_solution(trial, data)
                if trial_eval["decoded"]["infeasibilities"]:
                    continue
                if trial_eval["objective"] >= current_eval["objective"] - 1e-9:
                    continue
                if best is None or trial_eval["objective"] < best[0]["objective"]:
                    best = (trial_eval, trial)
        if best is None:
            break
        current_eval, current = best
    return current, current_eval


def _nearest_service_order(
    service_ids: Any, data: dict[str, Any]
) -> list[str]:
    """给出从 O01 出发的最近邻服务区访问顺序。"""
    remaining = list(service_ids)
    service_map = data["service_map"]
    current = data["origin"]
    order: list[str] = []
    while remaining:
        nxt = min(
            remaining,
            key=lambda sid: haversine_m(
                current["lon"], current["lat"],
                service_map[sid]["lon"], service_map[sid]["lat"],
            ),
        )
        order.append(nxt)
        current = service_map[nxt]
        remaining.remove(nxt)
    return order


def _merge_candidates(
    first: dict[str, Any], second: dict[str, Any], data: dict[str, Any]
) -> list[dict[str, Any]]:
    """把两个架次并为多点架次的全部可行候选（含机型与访问顺序选择）。

    先用最大机型的容量做预筛，把注定装不下的组合挡在完整评估之外。
    """
    merged: dict[str, list[dict[str, Any]]] = {}
    for plan in (first, second):
        for service_id, boxes in plan["deliveries"].items():
            merged.setdefault(service_id, []).extend(copy.deepcopy(boxes))
    total_mass = sum(box["mass"] for boxes in merged.values() for box in boxes)
    total_volume = sum(box["volume"] for boxes in merged.values() for box in boxes)
    largest = data["uav_types"]["C"]
    if (
        total_mass > largest["payload_max"] + 1e-9
        or total_volume > largest["volume_max"] + 1e-12
    ):
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    orders = [_nearest_service_order(merged, data), list(merged)]
    for uav_type in ("C", "B", "A"):
        uav = data["uav_types"][uav_type]
        if (
            total_mass > uav["payload_max"] + 1e-9
            or total_volume > uav["volume_max"] + 1e-12
        ):
            continue
        for order in orders:
            key = (uav_type, tuple(order))
            if key in seen:
                continue
            seen.add(key)
            candidate = {
                "uav_type": uav_type,
                "route": [
                    data["origin"],
                    *[data["service_map"][sid] for sid in order],
                    data["origin"],
                ],
                "deliveries": {sid: merged[sid] for sid in order},
            }
            if _standalone_route_is_usable(candidate, data):
                out.append(candidate)
    return out


def _refine_merge(
    solution: list[dict[str, Any]],
    data: dict[str, Any],
    max_rounds: int = 200,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """合并精修：反复执行收益最大的架次合并，直到无改善。

    机型重分配精修改用更小机型承运时会拆出大量单点小架次（同一服务区被反复
    拆趟），本步骤把可并的架次并成多点架次：既收回架次数，也因总飞行距离缩短
    而降低能耗，同时用上问题二「一个架次可访问多个服务区」的能力。
    """
    current = copy.deepcopy(solution)
    current_eval = _evaluate_solution(current, data)
    for _ in range(max_rounds):
        best: tuple[dict[str, Any], list[dict[str, Any]]] | None = None
        count = len(current)
        for first_index in range(count):
            for second_index in range(first_index + 1, count):
                for candidate in _merge_candidates(
                    current[first_index], current[second_index], data
                ):
                    trial = _prioritize_urgent_plans(
                        [
                            plan
                            for index, plan in enumerate(current)
                            if index not in (first_index, second_index)
                        ]
                        + [candidate],
                        data,
                    )
                    trial_eval = _evaluate_solution(trial, data)
                    if trial_eval["decoded"]["infeasibilities"]:
                        continue
                    if trial_eval["objective"] >= current_eval["objective"] - 1e-9:
                        continue
                    if best is None or trial_eval["objective"] < best[0]["objective"]:
                        best = (trial_eval, trial)
        if best is None:
            break
        current_eval, current = best
    return current, current_eval


def _evaluate_solution(solution: list[dict[str, Any]], data: dict[str, Any]) -> dict[str, Any]:
    solution = _strip_empty_plans(solution)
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
        "plans": solution,
    }


def _search_score(evaluation: dict[str, Any]) -> float:
    """在综合目标外给可行多点架次保留探索奖励。"""
    multi_stop = sum(
        len([
            segment for segment in sortie["evaluation"]["segments"]
            if segment["destination"] != "O01"
        ]) > 1
        for sortie in evaluation["decoded"]["sorties"]
    )
    return evaluation["objective"] - 0.5 * multi_stop


def run(iterations: int = 2000, seed: int = 12, refinement_iterations: int = 1000) -> dict[str, Any]:
    data = load_problem_data()
    rng = random.Random(seed)
    progress_interval = max(1, min(50, iterations // 20))
    print(
        f"[ALNS] 开始：{iterations} 次迭代，"
        f"{refinement_iterations} 次顺序精修，随机种子={seed}",
        flush=True,
    )
    current = _strip_empty_plans(initial_solution(data))
    current = _repair_urgent_order(current, data)
    current = _repair_urgent_boxes(current, data)
    current = _repair_urgent_order(current, data)
    current_eval = _evaluate_solution(current, data)
    current = current_eval.get("plans", current)
    best = copy.deepcopy(current)
    best_eval = current_eval
    # 不让硬约束罚项（1e6/项）把退火温度放大到失去筛选作用。
    temperature = max(0.05, min(current_eval["objective"] * 0.05, 10.0))
    print(
        f"[ALNS] 初始解：架次={current_eval['sorties']}，"
        f"目标={current_eval['objective']:.4f}，"
        f"可行={not current_eval['decoded']['infeasibilities']}，"
        f"初始温度={temperature:.4f}",
        flush=True,
    )
    operator_weights = {
        "random_box": 1.0,
        "worst_box": 1.0,
        "service": 1.0,
        "sortie": 1.0,
        "last": 1.0,
    }
    operator_scores = {name: 0.0 for name in operator_weights}
    operator_counts = {name: 0 for name in operator_weights}
    log_rows = []
    accepted_count = 0
    # 权重更新周期：论文口径为每 100 次；短迭代时按预算的 1/10 收缩，避免一次都不触发
    update_interval = max(1, min(100, iterations // 10))

    for iteration in range(iterations):
        candidate, operator = _destroy_repair(
            copy.deepcopy(current), data, rng, operator_weights,
            current_eval["decoded"],
        )
        candidate_eval = _evaluate_solution(candidate, data)
        change = _search_score(candidate_eval) - _search_score(current_eval)
        accepted = change <= 0 or rng.random() < math.exp(-change / max(temperature, 1e-9))
        if (
            candidate_eval["decoded"]["feasible"]
            and candidate_eval["sorties"] < current_eval["sorties"]
        ):
            accepted = True
        if accepted:
            accepted_count += 1
            current = candidate_eval.get("plans", _strip_empty_plans(candidate))
            current_eval = candidate_eval
        new_best = candidate_eval["objective"] < best_eval["objective"]
        if new_best:
            best = copy.deepcopy(candidate_eval.get("plans", _strip_empty_plans(candidate)))
            best_eval = candidate_eval
        operator_name = next(
            name for name in operator_weights if operator.startswith(name)
        )
        reward = 5.0 if new_best else 0.0
        if accepted and change < 0.0:
            reward = max(reward, 3.0)
        elif accepted:
            reward = max(reward, 1.0)
        operator_scores[operator_name] += reward
        operator_counts[operator_name] += 1
        if (iteration + 1) % update_interval == 0:
            for name in operator_weights:
                if operator_counts[name] == 0:
                    continue
                average_score = operator_scores[name] / operator_counts[name]
                operator_weights[name] = max(
                    0.05,
                    0.5 * operator_weights[name] + 0.5 * average_score,
                )
            operator_scores = {name: 0.0 for name in operator_weights}
            operator_counts = {name: 0 for name in operator_weights}
        log_rows.append({
            "iteration": iteration,
            "current_objective": current_eval["objective"],
            "best_objective": best_eval["objective"],
            "current_timeliness_s": current_eval["timeliness_s"],
            "current_makespan_s": current_eval["makespan_s"],
            "current_energy_kwh": current_eval["energy_kwh"],
            "current_sorties": current_eval["sorties"],
            "best_timeliness_s": best_eval["timeliness_s"],
            "best_makespan_s": best_eval["makespan_s"],
            "best_energy_kwh": best_eval["energy_kwh"],
            "best_sorties": best_eval["sorties"],
            "operator": operator,
            "accepted": accepted,
            "feasible": not candidate_eval["decoded"]["infeasibilities"],
            "temperature": temperature,
            "weight_" + operator_name: operator_weights[operator_name],
        })
        temperature *= 0.995
        if (iteration + 1) % progress_interval == 0 or iteration == 0:
            print(
                f"[ALNS] {iteration + 1:>4}/{iterations}  "
                f"当前={current_eval['objective']:.4f}  "
                f"最优={best_eval['objective']:.4f}  "
                f"架次={best_eval['sorties']}  "
                f"可行={not best_eval['decoded']['infeasibilities']}  "
                f"接受率={accepted_count / (iteration + 1):.1%}",
                flush=True,
            )

    print(
        f"[ALNS] 搜索完成，开始 {refinement_iterations} 次顺序精修",
        flush=True,
    )
    best, best_eval = _refine_sortie_order(
        best, data, rng, refinement_iterations
    )
    print(
        f"[ALNS] 顺序精修完成：最优={best_eval['objective']:.4f}，"
        f"架次={best_eval['sorties']}",
        flush=True,
    )
    best, best_eval = _refine_uav_type(best, data)
    print(
        f"[ALNS] 机型重分配精修完成：最优={best_eval['objective']:.4f}，"
        f"架次={best_eval['sorties']}",
        flush=True,
    )
    best, best_eval = _refine_merge(best, data)
    best = _strip_empty_plans(best_eval.get("plans", best))
    best_eval = _evaluate_solution(best, data)
    best = best_eval.get("plans", best)
    print(
        f"[ALNS] 合并精修完成：最优={best_eval['objective']:.4f}，"
        f"架次={best_eval['sorties']}，"
        f"可行={not best_eval['decoded']['infeasibilities']}",
        flush=True,
    )

    pd.DataFrame(log_rows).to_csv(
        RESULT_DIR / "q2_alns_log.csv", index=False, encoding="utf-8-sig"
    )
    sortie_rows = []
    delivery_rows = []
    sortie_index = 0
    for sortie in best_eval["decoded"]["sorties"]:
        evaluation = sortie["evaluation"]
        # 跳过无交付的空架次
        if not evaluation["deliveries"]:
            continue
        sortie_index += 1
        sortie_id = f"Q2-{sortie_index:03d}"
        route_services = "->".join(
            row["destination"] for row in evaluation["segments"]
            if row["destination"] != "O01"
        )
        sortie_rows.append({
            "架次编号": sortie_id,
            "无人机编号": sortie["vehicle_id"],
            "电池编号": sortie["battery_id"],
            "机型": evaluation["uav_type"],
            "服务区访问顺序": route_services,
            "开始时刻_s": evaluation["start_time_s"],
            "结束时刻_s": evaluation["end_time_s"],
            "总能耗_kWh": evaluation["total_energy_kwh"],
            "返航SOC_%": evaluation["return_soc"] * 100.0,
            "充电时间_s": sortie["charge_time_s"],
            "换电时间_s": sortie["swap_time_s"],
        })
        for delivery in evaluation["deliveries"]:
            delivery_rows.append({
                "架次编号": sortie_id,
                "无人机编号": sortie["vehicle_id"],
                **delivery,
            })
    pd.DataFrame(sortie_rows).to_csv(
        RESULT_DIR / "q2_sorties.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(delivery_rows).to_csv(
        RESULT_DIR / "q2_deliveries.csv", index=False, encoding="utf-8-sig"
    )
    # 独立一致性摘要
    box_ids = [row["box_id"] for row in delivery_rows]
    multi_stop = sum(1 for row in sortie_rows if "->" in str(row["服务区访问顺序"]))
    summary = {
        "objective": best_eval["objective"],
        "timeliness_s": best_eval["timeliness_s"],
        "makespan_s": best_eval["makespan_s"],
        "energy_kwh": best_eval["energy_kwh"],
        "sorties": len(sortie_rows),
        "multi_stop_sorties": multi_stop,
        "delivered_boxes": len(box_ids),
        "unique_boxes": len(set(box_ids)),
        "empty_sorties_filtered": True,
        "alns_iterations": iterations,
        "refinement_iterations": refinement_iterations,
        "feasible": not best_eval["decoded"]["infeasibilities"],
        "infeasibilities": best_eval["decoded"]["infeasibilities"],
    }
    (RESULT_DIR / "q2_alns_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[ALNS] 结果已写入 {RESULT_DIR}："
        f"{len(sortie_rows)} 架次，能耗={best_eval['energy_kwh']:.3f} kWh",
        flush=True,
    )
    return {"plans": best, "evaluation": best_eval, "log": log_rows, "summary": summary}


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        key: result["evaluation"][key]
        for key in ("objective", "timeliness_s", "makespan_s", "energy_kwh", "sorties")
    }, ensure_ascii=False, indent=2))
    from q2_plot import main as plot_results

    print("[ALNS] 开始生成结果图", flush=True)
    plot_results()
