"""问题三：运输与中继放在同一条时间轴上的联合列表调度解码器。

对应材料「12.2 求解框架」：

1. 运输架次按最早开始时刻排序，取同型最早可用的无人机与电池得到试开始时刻；
2. 把该架次的通信需求区间平移到绝对时间，逐个向对应中继站「申请保障」；
3. 中继来不及到位时，把该架次整体推迟到「最早可保障时刻」后重试（最多若干轮）。

**站是空间层给定的，不再由解码器挑**：``build_comm_tables`` 已经逐采样点定源，
压缩成「连续同源区间」（``leg_blind``），每个区间直接指向某座选中站。解码器只负责
把区间换算成绝对时间、交给中继列表调度。
"""

from __future__ import annotations

from typing import Any

from q2_decoder import decode_schedule
from q3_comms import DIRECT, OUTAGE, RELAY, waypoint_time_fractions
from q3_relay import schedule_relays

MAX_ROUNDS = 6


def _leg_key(a: str, b: str) -> str:
    return f"{a}->{b}"


def _run_window(segment: dict[str, Any], run: list[int], fractions: Any
                ) -> tuple[float, float]:
    """把「区间在航迹上的采样点下标」换算成绝对时间区间。

    下标到时刻的映射只依赖几何与机型速度，不含视线计算，故可逐架次现算（已加缓存）。
    """
    start_fraction = fractions[run[0]]
    end_fraction = fractions[run[1]]
    duration = segment["flight_end_s"] - segment["flight_start_s"]
    start = segment["flight_start_s"] + start_fraction * duration
    end = segment["flight_start_s"] + end_fraction * duration
    return (start, min(end, segment["flight_end_s"]))


def collect_demands(decoded: dict[str, Any], nodes: dict[str, dict[str, Any]],
                    table: dict[str, Any], uav_types: dict[str, dict[str, Any]]
                    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把运输时序转换成逐站的中继服务需求区间。

    返回 (需求列表, 结构性缺口列表)。结构性缺口指该航段连候选站都没有——那是运输方案
    本身不可行，必须报为硬约束违约让搜索改航段（大佬的做法是**禁用**这些航段）。

    **注意请求与响应**：需求区间按空间层给定的站生成，解码器不做站的选择；站的分配
    已在 ``leg_blind`` 里逐采样点定好。
    """
    infeasible = set(table.get("infeasible_legs", []))
    leg_blind = table["leg_blind"]
    stations = table["stations"]

    demands: list[dict[str, Any]] = []
    structural: list[dict[str, Any]] = []
    for sortie in decoded["sorties"]:
        evaluation = sortie["evaluation"]
        uav = uav_types[evaluation["uav_type"]]
        for segment in evaluation["segments"]:
            key = _leg_key(segment["origin"], segment["destination"])
            runs = leg_blind.get(key)
            if key in infeasible:
                structural.append({
                    "sortie_id": sortie["sortie_id"],
                    "plan_index": sortie["plan_index"],
                    "leg": key,
                })
                continue
            if not runs:
                continue
            fractions = waypoint_time_fractions(
                nodes[segment["origin"]], nodes[segment["destination"]], uav)
            for run in runs:
                window = _run_window(segment, run, fractions)
                if window[1] - window[0] <= 1e-9:
                    continue
                station = stations[run[2]]
                demands.append({
                    "station_key": station["site_id"],
                    "site_id": station["site_id"],
                    "start_s": window[0],
                    "end_s": window[1],
                    "ref": sortie["sortie_id"],
                    "plan_index": sortie["plan_index"],
                    "leg": key,
                })
    return demands, structural


def joint_decode(plans: list[dict[str, Any]], data: dict[str, Any],
                 table: dict[str, Any], relay_params: dict[str, Any],
                 start_time: float = 0.0,
                 max_rounds: int = MAX_ROUNDS) -> dict[str, Any]:
    """联合解码：运输列表调度 + 中继列表调度，必要时推迟运输架次后重试。"""
    nodes = {"O01": data["origin"], **data["service_map"]}
    origin = data["origin"]
    # 架次可自带 ``min_start``（搜索层的时序算子写入），作为该架次的最早开始时刻。
    # 用"计划自带字段"而不是"按下标传入"，是因为搜索会把架次在列表里挪来挪去，
    # 下标会变，而字段跟着架次走。
    earliest: dict[int, float] = {
        index: float(plan.get("min_start", 0.0))
        for index, plan in enumerate(plans)
    }
    history: list[dict[str, Any]] = []
    relay_result: dict[str, Any] = {"sessions": [], "delays": {}, "unserved": [],
                                    "relay_makespan_s": 0.0, "relay_energy_kwh": 0.0,
                                    "relay_sorties": 0}
    structural: list[dict[str, Any]] = []
    sites_by_id = {site["site_id"]: site for site in table["stations"]}
    decoded = decode_schedule(plans, data, start_time=start_time)

    for round_index in range(max_rounds + 1):
        decoded = decode_schedule(plans, data, start_time=start_time,
                                  earliest_start=earliest)
        demands, structural = collect_demands(decoded, nodes, table,
                                              data["uav_types"])
        relay_result = schedule_relays(demands, sites_by_id, relay_params, origin)
        delays = relay_result["delays"]
        history.append({
            "round": round_index,
            "relay_sorties": relay_result["relay_sorties"],
            "delayed_plans": len(delays),
            "covered": relay_result["covered_count"],
            "demands": relay_result["demand_count"],
            "structural": len(structural),
            "makespan_s": max(decoded["makespan_s"],
                              relay_result["relay_makespan_s"]),
        })
        if not delays and not structural:
            decoded.update({
                "relay": relay_result,
                "comm": comm_timeline(decoded, table, nodes, data["uav_types"]),
                "structural_gaps": [],
                "delay_rounds": round_index,
                "history": history,
                "comm_feasible": True,
            })
            return decoded
        if structural:
            break
        # 把 serve 返回的推迟量回灌给对应运输架次：需求区间随架次开始时刻平移，
        # 所以"把该架次推迟 delay 秒"正是 serve 要求的处置方式（中继准入、运输滞后）。
        sortie_by_plan = {s["plan_index"]: s for s in decoded["sorties"]}
        progressed = False
        for plan_index, delay in delays.items():
            sortie = sortie_by_plan.get(plan_index)
            if sortie is None or delay <= 1e-9:
                continue
            current_start = sortie["evaluation"]["start_time_s"]
            proposed = current_start + delay
            if proposed > earliest.get(plan_index, 0.0) + 1e-9:
                earliest[plan_index] = proposed
                progressed = True
        if not progressed:
            break

    decoded.update({
        "relay": relay_result,
        "comm": comm_timeline(decoded, table, nodes, data["uav_types"]),
        "structural_gaps": structural,
        "delay_rounds": round_index,
        "history": history,
        "comm_feasible": False,
    })
    return decoded


def comm_timeline(decoded: dict[str, Any], table: dict[str, Any],
                  nodes: dict[str, dict[str, Any]],
                  uav_types: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """逐航段的通信状态时间线：每个采样点区间由直连还是哪座站保障。"""
    infeasible = set(table.get("infeasible_legs", []))
    stations = table["stations"]
    rows: list[dict[str, Any]] = []
    for sortie in decoded["sorties"]:
        evaluation = sortie["evaluation"]
        uav = uav_types[evaluation["uav_type"]]
        for segment in evaluation["segments"]:
            key = _leg_key(segment["origin"], segment["destination"])
            runs = table["leg_runs"].get(key)
            if key in infeasible or runs is None:
                rows.append({
                    "架次编号": sortie["sortie_id"],
                    "航段起点": segment["origin"],
                    "航段终点": segment["destination"],
                    "区间起_s": segment["flight_start_s"],
                    "区间止_s": segment["flight_end_s"],
                    "保障方式": OUTAGE,
                    "保障站编号": "",
                })
                continue
            fractions = waypoint_time_fractions(
                nodes[segment["origin"]], nodes[segment["destination"]], uav)
            for run in runs:
                start, end = _run_window(segment, run, fractions)
                rows.append({
                    "架次编号": sortie["sortie_id"],
                    "航段起点": segment["origin"],
                    "航段终点": segment["destination"],
                    "区间起_s": start,
                    "区间止_s": end,
                    "保障方式": DIRECT if run[2] < 0 else RELAY,
                    "保障站编号": "" if run[2] < 0 else stations[run[2]]["site_id"],
                })
    return rows
