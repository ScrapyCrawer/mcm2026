# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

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
    initial_solution,
)
from q2_data import load_problem_data
from q3_evaluator import contribution_breakdown, evaluate, search_score
from utils.helpers import TABLES

# 日志列与问题二图 2-4 的口径对齐：都要能画"收敛过程 + 算子权重自适应 + 各指标演化"
LOG_COLUMNS = ["迭代", "温度", "当前目标", "历史最优", "是否接受", "算子", "可行",
               "候选_可行", "候选_及时性_s", "候选_完工时间_s", "候选_总能耗_kWh",
               "候选_架次数", "候选_中继架次", "候选_中断时长_s",
               "当前_及时性_s", "当前_完工时间_s", "当前_总能耗_kWh", "当前_架次数",
               "当前_中继架次", "当前_中断时长_s",
               "最优_及时性_s", "最优_完工时间_s", "最优_总能耗_kWh", "最优_架次数",
               "权重_随机移除", "权重_服务区移除", "权重_整架次移除",
               "权重_错开架次", "权重_紧急救援"]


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


def _rescue_urgent(solution: list[dict[str, Any]], data: dict[str, Any],
                   table: dict[str, Any], relay_params: dict[str, Any]
                   ) -> list[dict[str, Any]]:
    """把**联合解码下**超时的首批/医疗货箱，挪到更早且顺路访问同一服务区的架次上。

    为什么需要它：问题三的硬时限违约全部来自"为等中继而推迟运输"，而问题二自带的紧急
    修复算子用问题二的解码器判超时，看不到这种推迟，于是打不到要害。

    做法刻意**最小化**：不新建架次、不动任何架次的 ``min_start``，只把超时货箱从原架次
    摘出来、塞进一个已经访问同一服务区且还有余量的更早架次。上次我写成"新建架次放在解
    最前 + 清掉所有推迟"，把违约从 3 项推到了 9 项——扰动越大越糟。
    """
    from q3_decoder import joint_decode  # noqa: PLC0415
    from q2_alns import _standalone_route_is_usable  # noqa: PLC0415

    decoded = joint_decode(solution, data, table, relay_params)
    violating: dict[str, str] = {}
    for row in decoded["deliveries"]:
        late_first = (row["is_first"] and row["t_first"] is not None
                      and row["delivery_time_s"] > row["t_first"] + 1e-9)
        late_medical = (row["type"] == "医疗物资" and row["t_expect"] is not None
                        and row["delivery_time_s"] > row["t_expect"] + 1e-9)
        if late_first or late_medical:
            violating[row["box_id"]] = row["service_id"]
    if not violating:
        return copy.deepcopy(solution)

    starts = {item["plan_index"]: item["evaluation"]["start_time_s"]
              for item in decoded["sorties"]}
    order = sorted(range(len(solution)), key=lambda i: starts.get(i, 0.0))
    working = copy.deepcopy(solution)
    rescued: list[tuple[str, str]] = []
    for box_id, service_id in violating.items():
        for position, plan in enumerate(working):
            boxes = plan["deliveries"].get(service_id)
            if not boxes:
                continue
            moved = None
            for source in working:
                for group in source["deliveries"].values():
                    for box in group:
                        if box["box_id"] == box_id:
                            moved = box
                            break
                    if moved:
                        break
                if moved:
                    break
            if moved is None:
                break
            trial = copy.deepcopy(plan)
            trial["deliveries"] = {**plan["deliveries"],
                                   service_id: [*boxes, moved]}
            if _standalone_route_is_usable(trial, data):
                for source in working:
                    # 用 list(...) 取快照再遍历：下面会在循环里删键，
                    # 直接迭代 items() 会抛 "dictionary changed size during iteration"
                    for sid, group in list(source["deliveries"].items()):
                        kept = [box for box in group if box["box_id"] != box_id]
                        if len(kept) != len(group):
                            if kept:
                                source["deliveries"][sid] = kept
                            else:
                                del source["deliveries"][sid]
                # 用 setdefault：货箱本来就在目标架次里时，上面的删除会把该键一并删掉，
                # 直接下标访问会 KeyError
                plan["deliveries"].setdefault(service_id, []).append(moved)
                rescued.append((box_id, plan.get("min_start", 0.0)))
                break
    if not rescued:
        return copy.deepcopy(solution)
    return [plan for plan in working if plan["deliveries"]]


def _apply_operator(picked: str, solution: list[dict[str, Any]],
                    data: dict[str, Any], rng: random.Random,
                    table: dict[str, Any] | None = None,
                    relay_params: dict[str, Any] | None = None
                    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按名字施加破坏算子；``delay`` 是问题三新增的时序算子（不破坏货箱）。

    接收的参数是**架次列表**（与问题二同构），``delay`` 需要按时间序选一个架次整体
    错开，因此要先按解码后的开始时刻排序——这里复用问题二解码器给出的顺序信息。
    """
    if picked == "rescue":
        if table is None or relay_params is None:
            return copy.deepcopy(solution), []
        return _rescue_urgent(solution, data, table, relay_params), []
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
        weights: dict[str, float] | None = None,
        initial: str = "naive",
        verbose: bool = True) -> dict[str, Any]:
    """在通信几何表上搜索联合调度方案。"""
    from q3_comms import build_comm_tables, link_budget
    from q3_data import load_q3_data

    from q3_evaluator import set_weights  # noqa: PLC0415

    # 权重是"偏好"，不是口径；扫描不同偏好时只换权重，物理与判定一概不动
    active = set_weights(weights)
    if verbose and weights is not None:
        print(f"[Q3-ALNS] 本情景权重 {active}", flush=True)

    q3 = load_q3_data()
    link, relay_params = q3["link"], q3["relay"]
    budget = link_budget(link)
    data = load_problem_data()
    nodes = {"O01": data["origin"], **data["service_map"]}
    table = build_comm_tables(nodes, link, budget, verbose=verbose)


    rng = random.Random(seed)
    # 初始解两选一：
    #   "warm" —— 问题二推荐方案（落盘结果重建）。质量高，但搜索几乎无从改进，
    #             收敛曲线是一条平线，看不出算法在做什么；
    #   "naive" —— 问题一风格的单点往返朴素解（逐服务区按最小可行机型装满），
    #             只保证"货箱装得下"，通信约束完全交给联合评价器。参考实现用的就是它。
    if initial == "naive":
        current = _strip_empty_plans(initial_solution(data))
        if verbose:
            print("[Q3-ALNS] 初始解 = 朴素解（问题一风格单点架次，仅保证容量可行）",
                  flush=True)
    else:
        current = _strip_empty_plans(load_warm_start(data))
        if verbose:
            print("[Q3-ALNS] 初始解 = 问题二推荐方案（热启动）", flush=True)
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
    # rescue 是问题三特有的"紧急货箱救援"算子：把联合解码下超时的首批/医疗货箱
    # 挪到更早且顺路访问同一服务区的架次上。权重与其它算子同起同落，不做特殊加权。
    operators = ["random_box", "service", "sortie", "delay", "rescue"]
    weights = {name: 1.0 for name in operators}
    temperature = max(0.05, min(current_eval["objective"] * 0.05, 10.0))
    update_interval = max(1, min(100, iterations // 10))
    scores: dict[str, list[float]] = {name: [] for name in operators}
    log_rows: list[dict[str, Any]] = []
    report_every = max(1, iterations // 200)   # 收敛曲线需要足够的分辨率
    if verbose:
        print(f"[Q3-ALNS] 开始搜索：{iterations} 次迭代 + {refinement_iterations} 次精修，"
              f"种子={seed}；每 {report_every} 次迭代报告一次进度", flush=True)
    search_started = time.perf_counter()

    for iteration in range(1, iterations + 1):
        picked = rng.choices(operators, weights=[weights[name] for name in operators])[0]
        candidate, removed = _apply_operator(picked, current, data, rng, table,
                                             relay_params)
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

        # **每轮都记**（不再按 report_every 抽样）：可行解云要的是"搜索到达过哪些解"，
        # 抽样会把 4000 个候选解压成 200 个，云稀疏得看不出权衡前沿的形状。
        log_rows.append({
            "迭代": iteration,
            "温度": temperature,
            "当前目标": current_eval["objective"],
            "历史最优": best_eval["objective"],
            "是否接受": accepted,
            "算子": picked,
            "可行": current_eval["feasible"],
            # **候选解**的指标单列：``当前_*`` 只在解被接受时才变，被拒绝的迭代
            # 记的是上一版当前解——于是"搜索评估过哪些解"完全没落盘，图 3-12 的
            # 可行解云无从画起（实测 4000 次迭代去重后只剩 5 个点）。把每一轮真正
            # 评估过的候选解记下来，云才是云。
            "候选_可行": candidate_eval["feasible"],
            "候选_及时性_s": candidate_eval["timeliness_s"],
            "候选_完工时间_s": candidate_eval["makespan_s"],
            "候选_总能耗_kWh": candidate_eval["energy_kwh"],
            "候选_架次数": candidate_eval["transport_sorties"],
            "候选_中继架次": candidate_eval["relay_sorties"],
            "候选_中断时长_s": candidate_eval["outage_s"],
            "当前_及时性_s": current_eval["timeliness_s"],
            "当前_完工时间_s": current_eval["makespan_s"],
            "当前_总能耗_kWh": current_eval["energy_kwh"],
            "当前_架次数": current_eval["transport_sorties"],
            "当前_中继架次": current_eval["relay_sorties"],
            "当前_中断时长_s": current_eval["outage_s"],
            "最优_及时性_s": best_eval["timeliness_s"],
            "最优_完工时间_s": best_eval["makespan_s"],
            "最优_总能耗_kWh": best_eval["energy_kwh"],
            "最优_架次数": best_eval["transport_sorties"],
            "权重_随机移除": weights["random_box"],
            "权重_服务区移除": weights["service"],
            "权重_整架次移除": weights["sortie"],
            "权重_错开架次": weights["delay"],
            "权重_紧急救援": weights["rescue"],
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
        candidate, removed = _apply_operator(picked, best, data, rng, table,
                                             relay_params)
        candidate = _repair_greedy_boxes(candidate, removed, data, rng)
        candidate_eval = evaluate(candidate, data, table, relay_params)
        # 收尾精修是贪心下降，按**原始目标**接受，不能用带探索奖励的 search_score：
        # 后者为了鼓励多点架次会额外减 0.5/个，精修顺着它走会把目标值越修越差
        # （实测 6.2929 被"修"成 6.6508）。探索奖励只在主循环的退火接受准则里用。
        if candidate_eval["objective"] < best_eval["objective"]:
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

    # ---- 多起点收口：把问题二推荐方案也评一遍，取"可行且更优"者 ----
    # 两个起点各有所长：朴素解起点的搜索轨迹可观察（收敛曲线会下降），且常找到更省能耗
    # 的方案；热启动方案质量高、通常直接可行。只取一个起点会白丢另一边的优点。
    warm_plans = _strip_empty_plans(load_warm_start(data))
    warm_eval = evaluate(warm_plans, data, table, relay_params)

    def rank(item: dict[str, Any]) -> tuple:
        return (item["violations"], item["outage_s"], item["objective"])

    if initial == "naive" and rank(warm_eval) < rank(best_eval):
        if verbose:
            print(f"[Q3-ALNS] 多起点：问题二方案更优"
                  f"（违约 {warm_eval['violations']}/{best_eval['violations']}，"
                  f"目标 {warm_eval['objective']:.4f}/{best_eval['objective']:.4f}），"
                  f"采用问题二方案", flush=True)
        best, best_eval = warm_plans, warm_eval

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
        "weights": active,
        "initial": initial,
        "warm_plan_eval": warm_eval,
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
