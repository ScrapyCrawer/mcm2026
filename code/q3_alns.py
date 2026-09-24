"""问题三：在通信可行航段上的 ALNS 搜索层。

设计要点（对应材料「3 技术路线」的末两行与「12.2 求解框架」）：

1. **热启动**取问题二的推荐方案——从 ``results/tables/q2_sorties.csv`` 与
   ``q2_deliveries.csv`` 重建解，而不是重跑问题二，保证继承的是落盘的那份权威结果；
2. **解空间算子复用问题二的**（随机货箱移除、服务区移除、架次移除、贪心修复）。
   问题二的两阶段精修不在此复用：它们内部按运输单目标评价，与本问题的联合目标冲突；
3. **评价器换成联合评价器**，通信盲区里被禁用的航段会在评价里计为硬约束违约，
   搜索自然回避——这就是"只在通信可行航段上搜索"的实现方式，无需额外过滤。

**初始解不要求满足通信约束**。这一点是刻意的：问题二的推荐方案是运输层最优解，
它未必落在通信可行航段集合里（实测有若干航段被禁用）。要求"热启动必须可行"会把
可行域压得极小、甚至为空，反而卡死；正确做法是照常从问题二方案出发，让架次评估器
在评价里拒绝不可行航段、由 ALNS 逐步搜到可行解——这与参考实现"初始解只保证货箱装得下、
通信约束交给评估器"的思路一致。

参数含义与问题二保持一致，便于对照。
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import pandas as pd

from q1_data import expand_boxes
from q2_alns import (
    _destroy_random_boxes,
    _destroy_service,
    _destroy_sorties,
    _repair_greedy_boxes,
    _strip_empty_plans,
)
from q2_data import load_problem_data
from q3_evaluator import contribution_breakdown, evaluate, search_score
from utils.helpers import TABLES

LOG_COLUMNS = ["迭代", "当前目标", "历史最优", "是否接受", "算子",
               "架次数", "中继架次", "完工时间_s", "总能耗_kWh", "中断时长_s"]


def load_warm_start(data: dict[str, Any]) -> list[dict[str, Any]]:
    """从问题二的落盘结果重建热启动解。

    重建而不是重跑：问题二的推荐方案已经写在结果表里，重跑既慢又可能因参数不同
    得到另一套数字，破坏「以问题二方案为热启动」的可追溯性。
    """
    sorties = pd.read_csv(TABLES / "q2_sorties.csv", encoding="utf-8-sig")
    deliveries = pd.read_csv(TABLES / "q2_deliveries.csv", encoding="utf-8-sig")
    box_by_id = {box["box_id"]: box for box in expand_boxes()}

    plans: list[dict[str, Any]] = []
    for _, row in sorties.iterrows():
        order = [s for s in str(row["服务区访问顺序"]).split("->") if s]
        rows = deliveries[deliveries["架次编号"] == row["架次编号"]]
        plan = {
            "uav_type": str(row["机型"]),
            "route": [
                data["origin"],
                *[data["service_map"][service_id] for service_id in order],
                data["origin"],
            ],
            "deliveries": {
                service_id: [
                    copy.deepcopy(box_by_id[box_id])
                    for box_id in rows[rows["service_id"] == service_id]["box_id"]
                ]
                for service_id in order
            },
        }
        plans.append(plan)
    return plans


def _shift_sortie(plan: dict[str, Any], rng: random.Random,
                  forward: bool = True) -> None:
    """把单个架次整体错开：写入或调整它的 ``min_start``。

    这是**时序算子**。问题二那套算子只改货箱分组与访问顺序，改不了时序；而问题三的
    违约与中断恰恰是**并发**造成的——同一时刻多座站同时要中继，而机只有几架。把架次
    在时间上错开，是让"少数几架机服务多座站"成为可能的唯一杠杆。
    """
    current = float(plan.get("min_start", 0.0))
    step = rng.uniform(180.0, 1800.0)
    if forward:
        plan["min_start"] = current + step
    else:
        plan["min_start"] = max(0.0, current - step)


def _apply_operator(picked: str, solution: list[dict[str, Any]],
                    data: dict[str, Any], rng: random.Random
                    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按名字施加破坏算子；``delay`` 是问题三新增的时序算子（不破坏货箱）。

    接收的参数是**架次列表**（与问题二同构），``delay`` 需要按时间序选一个架次整体
    错开，因此要先按解码后的开始时刻排序——这里复用问题二解码器给出的顺序信息。
    """
    if picked == "delay":
        if not solution:
            return copy.deepcopy(solution), []
        from q2_decoder import decode_schedule  # noqa: PLC0415

        decoded = decode_schedule(solution, data)
        ordered = sorted(decoded["sorties"], key=lambda s: s["evaluation"]["start_time_s"])
        target = ordered[-1] if rng.random() < 0.5 else ordered[0]
        shifted = copy.deepcopy(solution)
        _shift_sortie(shifted[target["plan_index"]], rng,
                      forward=rng.random() < 0.8)
        return shifted, []
    if picked == "random_box":
        return _destroy_random_boxes(solution, data, rng)
    if picked == "service":
        return _destroy_service(solution, data, rng)
    return _destroy_sorties(solution, data, rng)


def run(iterations: int = 4000, seed: int = 42, refinement_iterations: int = 1000,
        verbose: bool = True) -> dict[str, Any]:
    """在通信几何表上搜索联合调度方案。"""
    from q3_comms import build_comm_tables, link_budget
    from q3_data import load_q3_data

    q3 = load_q3_data()
    link, relay_params = q3["link"], q3["relay"]
    budget = link_budget(link)
    data = load_problem_data()
    nodes = {"O01": data["origin"], **data["service_map"]}
    table = build_comm_tables(nodes, link, budget, verbose=verbose)


    rng = random.Random(seed)
    current = _strip_empty_plans(load_warm_start(data))
    current_eval = evaluate(current, data, table, relay_params)
    best, best_eval = copy.deepcopy(current), current_eval
    if verbose:
        print(f"[Q3-ALNS] 初始解（问题二方案）：目标={current_eval['objective']:.4f} "
              f"运输架次={current_eval['transport_sorties']} "
              f"中继架次={current_eval['relay_sorties']} "
              f"完工={current_eval['makespan_s']:.0f} s "
              f"中断={current_eval['outage_s']:.0f} s "
              f"违约={current_eval['violations']}")
        print(f"[Q3-ALNS] 四项贡献占比 {contribution_breakdown(current_eval)}",
              flush=True)

    # 注意：曾经加过一个"用联合解码判超时、把关键货箱挪到最前"的紧急修复算子，
    # 实测反而把违约从 3 项推到 9 项——它把新架次插到解的最前并强行清掉整架次的推迟，
    # 打乱了已经排好的时序。故不纳入算子集；若要启用需先做逐架次的推迟调整。
    operators = ["random_box", "service", "sortie", "delay"]
    weights = {name: 1.0 for name in operators}
    temperature = max(0.05, min(current_eval["objective"] * 0.05, 10.0))
    update_interval = max(1, min(100, iterations // 10))
    scores: dict[str, list[float]] = {name: [] for name in operators}
    log_rows: list[dict[str, Any]] = []
    report_every = max(1, iterations // 20)
    if verbose:
        print(f"[Q3-ALNS] 开始搜索：{iterations} 次迭代 + {refinement_iterations} 次精修，"
              f"种子={seed}；每 {report_every} 次迭代报告一次进度", flush=True)
    search_started = time.perf_counter()

    for iteration in range(1, iterations + 1):
        picked = rng.choices(operators, weights=[weights[name] for name in operators])[0]
        candidate, removed = _apply_operator(picked, current, data, rng)
        candidate = _repair_greedy_boxes(candidate, removed, data, rng)

        candidate_eval = evaluate(candidate, data, table, relay_params)
        change = search_score(candidate_eval) - search_score(current_eval)
        accepted = change <= 0 or rng.random() < math.exp(
            -change / max(temperature, 1e-9))
        if candidate_eval["feasible"] and not current_eval["feasible"]:
            accepted = True
        if accepted:
            current, current_eval = candidate, candidate_eval
            reward = 1.0
            if candidate_eval["objective"] < best_eval["objective"]:
                best, best_eval = copy.deepcopy(candidate), candidate_eval
                reward = 5.0
            elif change < 0:
                reward = 3.0
            scores[picked].append(reward)
        else:
            scores[picked].append(0.0)

        temperature *= 0.995
        if iteration % update_interval == 0:
            for name in operators:
                history = scores[name][-update_interval:]
                if history:
                    average = sum(history) / len(history)
                    weights[name] = max(0.05, 0.5 * weights[name] + 0.5 * average)

        if iteration % report_every == 0 or iteration == iterations:
            log_rows.append({
                "迭代": iteration,
                "当前目标": current_eval["objective"],
                "历史最优": best_eval["objective"],
                "是否接受": accepted,
                "算子": picked,
                "架次数": current_eval["transport_sorties"],
                "中继架次": current_eval["relay_sorties"],
                "完工时间_s": current_eval["makespan_s"],
                "总能耗_kWh": current_eval["energy_kwh"],
                "中断时长_s": current_eval["outage_s"],
            })
            if verbose:
                elapsed = time.perf_counter() - search_started
                eta = elapsed / iteration * (iterations - iteration)
                print(f"[Q3-ALNS] 迭代 {iteration}/{iterations}"
                      f"（{iteration / iterations * 100:3.0f}%）"
                      f" 已用 {elapsed:5.0f} s 预计剩余 {eta:5.0f} s"
                      f" | 最优={best_eval['objective']:.4f}"
                      f" 可行={best_eval['feasible']}"
                      f" 中断={best_eval['outage_s']:.0f} s"
                      f" 违约={best_eval['violations']}", flush=True)

    # 收尾精修：只接受能改善联合目标的邻域移动（这里用与搜索相同的算子做贪心下降）
    started = time.perf_counter()
    report_every = max(1, refinement_iterations // 10)
    if verbose and refinement_iterations > 0:
        print(f"[Q3-ALNS] 进入收尾精修：{refinement_iterations} 次，"
              f"每 {report_every} 次报告一次", flush=True)
    for step in range(1, refinement_iterations + 1):
        picked = rng.choices(operators, weights=[weights[name] for name in operators])[0]
        candidate, removed = _apply_operator(picked, best, data, rng)
        candidate = _repair_greedy_boxes(candidate, removed, data, rng)
        candidate_eval = evaluate(candidate, data, table, relay_params)
        if search_score(candidate_eval) < search_score(best_eval):
            best, best_eval = candidate, candidate_eval
        if verbose and (step % report_every == 0 or step == refinement_iterations):
            elapsed = time.perf_counter() - started
            eta = elapsed / step * (refinement_iterations - step)
            print(f"[Q3-ALNS] 精修 {step}/{refinement_iterations}"
                  f"（{step / refinement_iterations * 100:3.0f}%）"
                  f" 已用 {elapsed:.0f} s 预计剩余 {eta:.0f} s"
                  f" | 最优={best_eval['objective']:.4f}", flush=True)
    if verbose:
        print(f"[Q3-ALNS] 精修 {refinement_iterations} 次，用时 "
              f"{time.perf_counter() - started:.1f} s，"
              f"最终目标={best_eval['objective']:.4f} 可行={best_eval['feasible']}")

    return {
        "plans": best,
        "evaluation": best_eval,
        "warm_start": current_eval,
        "log": log_rows,
        "table": table,
        "sites": table["sites"],
        "chosen_sites": table["station_ids"],
        "data": data,
        "relay_params": relay_params,
        "iterations": iterations,
        "seed": seed,
        "breakdown": contribution_breakdown(best_eval),
    }


if __name__ == "__main__":
    from q3_data import ensure_project_root

    ensure_project_root()
    result = run()
    print(json.dumps({
        "目标": result["evaluation"]["objective"],
        "运输架次": result["evaluation"]["transport_sorties"],
        "中继架次": result["evaluation"]["relay_sorties"],
        "完工时间_s": result["evaluation"]["makespan_s"],
        "总能耗_kWh": result["evaluation"]["energy_kwh"],
        "中断时长_s": result["evaluation"]["outage_s"],
        "可行": result["evaluation"]["feasible"],
        "四项贡献": result["breakdown"],
    }, ensure_ascii=False, indent=2))
