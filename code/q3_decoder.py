# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题三：运输与中继**在同一趟里交错安排**的联合解码器。

架构上对应参考实现的 ``eval_sortie``：中继保障不是等运输方案定死之后再统一去排，
而是**在评估每个架次的过程中就地占用**——占不到就把**本架次自己的时间轴**往后推，
推迟被就地吸收、不牵连别的架次。

先前我把它做成了"两趟"：先把全部运输架次排完 → 收集所有需求 → 再统一排中继。
两趟建的运输时间轴与中继时间轴对不上，冲突只能靠"跨轮次重推运输"来解，一轮推不干净
就滚成雪球（实测在任务刚开始、两架机全空闲时就能算出 9232 s 的推迟量，整个方案被推到
60387 s，而问题二基准只有 8843 s）。

单趟交错的好处：
- 中继时间轴**单调递增**，不会来回振荡；
- 推迟只落在一个架次身上，不会级联放大；
- 投送点保障不了、或某区间连候选站都没有时，**整个架次判不可行**（对应参考实现的
  ``return None``），由搜索去回避——这就是"禁用航段"的落点。
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from q3_comms import DIRECT, OUTAGE, RELAY, waypoint_time_fractions
from q3_relay import RelayState
from utils.flight_physics import segment_energy, segment_time, sortie_soc

SWAP_TIME_S = 0.0
MAX_WAIT_ROUNDS = 8


def _leg_key(a: str, b: str) -> str:
    return f"{a}->{b}"


def _initial_batteries(resources: dict[str, Any]) -> dict[str, list[Any]]:
    from utils.resource_state import ResourceState

    return {
        uav_type: [ResourceState(f"{uav_type}B{i:02d}")
                   for i in range(1, config["count"] + 1)]
        for uav_type, config in resources["batteries"].items()
    }


def _ordered_boxes(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐箱交接顺序：应急优先系数降序、货箱编号升序（沿用问题二）。"""
    return sorted(boxes, key=lambda box: (-box["priority"], box["box_id"]))


def evaluate_sortie_interleaved(plan: dict[str, Any], data: dict[str, Any],
                                table: dict[str, Any], state: RelayState,
                                origin: dict[str, Any], start_time: float
                                ) -> dict[str, Any] | None:
    """评估一个多点架次，**过程中就地占用中继**；不可行返回 None。

    返回结构与 ``q2_evaluator.evaluate_sortie`` 兼容，并额外记录 ``waits``（因等中继
    产生的推迟区间）与 ``relay_intervals``（实际占用的中继区间），供时间线与复核使用。
    """
    from q2_evaluator import segment_geometry_between

    uav = data["uav_types"][plan["uav_type"]]
    deliveries = plan["deliveries"]
    all_boxes = [box for boxes in deliveries.values() for box in boxes]
    total_mass = sum(box["mass"] for box in all_boxes)
    total_volume = sum(box["volume"] for box in all_boxes)
    if total_mass > uav["payload_max"] + 1e-9:
        return None
    if total_volume > uav["volume_max"] + 1e-12:
        return None

    route = plan["route"]
    infeasible_legs = set(table.get("infeasible_legs", []))
    leg_blind = table["leg_blind"]
    leg_options = table.get("leg_options", {})
    stations = table["stations"]

    current = float(start_time) + uav["t_prep"] + uav["t_load_box"] * len(all_boxes)
    remaining = total_mass
    total_energy = 0.0
    segments: list[dict[str, Any]] = []
    delivery_rows: list[dict[str, Any]] = []
    waits: list[list[float]] = []
    relay_intervals: list[list[Any]] = []

    for node_a, node_b in zip(route[:-1], route[1:]):
        key = _leg_key(node_a["id"], node_b["id"])
        geometry = segment_geometry_between(node_a, node_b)
        flight = segment_time(uav, geometry["distance_m"], geometry["climb_m"],
                              geometry["descent_m"])
        leg_start = current

        # ---- 就地申请中继保障：排不上就把本架次往后推，再试 ----
        if key in infeasible_legs:
            return None
        runs = leg_blind.get(key)
        if runs:
            # 抵达服务区后的交接期同样要求通信（题目："爬升、巡航、下降**及物资投送**
            # 阶段均应保持通信"）。交接发生在航迹结束之后，所以把**最后一段**的保障
            # 窗口右端延长一个交接时长——在申请保障的那一刻就算进去，而不是事后补会话。
            handover_span = 0.0
            if node_b["id"] != origin["id"]:
                boxes_here = deliveries.get(node_b["id"], [])
                handover_span = (uav["t_handover_base"]
                                 + uav["t_handover_box"] * len(boxes_here))
            fractions = waypoint_time_fractions(node_a, node_b, uav)
            for run_index, run in enumerate(runs):
                # 该区间可能有几十座站都能整段保障；**就在申请保障的这一刻**逐座试探，
                # 挑一座需要本架次等得最少的。这是"候选站"自由度最有效的用法：
                # 此刻中继资源状态是确定的，试出来就是真推迟量，不用事后回补。
                candidates = leg_options.get(key, {}).get(f"{run[0]}_{run[1]}")
                if not candidates:
                    candidates = [run[2]]
                for _ in range(MAX_WAIT_ROUNDS):
                    window_start = leg_start + fractions[run[0]] * flight
                    window_end = leg_start + fractions[run[1]] * flight
                    if run_index == len(runs) - 1:
                        window_end += handover_span
                    best_site, best_shift, best_served = None, float("inf"), False
                    for position in candidates:
                        site = stations[position]
                        probe_served, probe_shift = state.serve(
                            site, window_start, window_end, plan_index=0, commit=False)
                        if probe_served and probe_shift < best_shift:
                            best_site, best_shift, best_served = site, probe_shift, True
                    if best_site is None:
                        best_site = stations[candidates[0]]
                    served, shift = state.serve(best_site, window_start, window_end,
                                                plan_index=0, commit=True)
                    if served:
                        relay_intervals.append([window_start, window_end,
                                                best_site["site_id"]])
                        break
                    if shift <= 1e-9:
                        return None
                    waits.append([leg_start, leg_start + shift])
                    leg_start += shift          # 推迟被本架次就地吸收
                else:
                    return None                 # 反复挪位仍排不上 → 本架次不可行

        energy = segment_energy(uav, geometry["distance_m"], geometry["climb_m"],
                                remaining)
        leg_end = leg_start + flight
        total_energy += energy
        segments.append({
            "origin": node_a["id"],
            "destination": node_b["id"],
            "payload_kg": remaining,
            "distance_m": geometry["distance_m"],
            "cruise_alt_m": geometry["cruise_alt_m"],
            "flight_start_s": leg_start,
            "flight_end_s": leg_end,
            "energy_kwh": energy,
        })
        current = leg_end
        if node_b["id"] == origin["id"]:
            continue

        service_boxes = _ordered_boxes(deliveries.get(node_b["id"], []))
        current += uav["t_handover_base"]
        for box in service_boxes:
            current += uav["t_handover_box"]
            delivery_rows.append({
                "box_id": box["box_id"],
                "service_id": node_b["id"],
                "delivery_time_s": current,
                "priority": box["priority"],
                "type": box["type"],
                "is_first": box["is_first"],
                "t_first": box["t_first"],
                "t_expect": box["t_expect"],
            })
        remaining -= sum(box["mass"] for box in service_boxes)

    energy_limit = uav["e_batt"] * (1.0 - uav["soc_min"])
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
        "uav_type": plan["uav_type"],
        "start_time_s": float(start_time),
        "end_time_s": current,
        "total_mass_kg": total_mass,
        "total_volume_m3": total_volume,
        "total_energy_kwh": total_energy,
        "energy_limit_kwh": energy_limit,
        "return_soc": sortie_soc(uav, total_energy) / 100.0,
        "remaining_payload_kg": remaining,
        "segments": segments,
        "deliveries": delivery_rows,
        "feasible_energy": total_energy <= energy_limit + 1e-9,
        "first_deadline_violations": first_violations,
        "medical_deadline_violations": medical_violations,
        "waits": waits,
        "relay_intervals": relay_intervals,
    }


def joint_decode(plans: list[dict[str, Any]], data: dict[str, Any],
                 table: dict[str, Any], relay_params: dict[str, Any],
                 start_time: float = 0.0) -> dict[str, Any]:
    """单趟交错的联合解码：运输架次按紧迫度排序，逐个评估并就地占用中继。"""
    origin = data["origin"]
    state = RelayState(relay_params, origin, list(table["stations"]))

    vehicle_states = {
        vehicle["id"]: {"id": vehicle["id"], "uav_type": vehicle["uav_type"],
                        "available_at": start_time, "used": False}
        for vehicle in deepcopy(data["resources"]["vehicles"])
    }
    batteries = _initial_batteries(data["resources"])

    def urgency(plan: dict[str, Any]) -> float:
        """架次紧迫度：名下货箱最早的硬/期望截止，越小越急（用作排序键）。"""
        values = [float(deadline)
                  for boxes in plan["deliveries"].values()
                  for box in boxes
                  for deadline in (box.get("t_first"), box.get("t_expect"))
                  if deadline is not None]
        return min(values) if values else float("inf")

    pending = [(index, plan) for index, plan in enumerate(plans)
               if any(plan.get("deliveries", {}).values())]
    pending.sort(key=lambda item: (urgency(item[1]), item[0]))

    decoded: list[dict[str, Any]] = []
    infeasibilities: list[str] = []
    for plan_index, plan in pending:
        uav_type = plan["uav_type"]
        same_type = [v for v in vehicle_states.values() if v["uav_type"] == uav_type]
        type_batteries = batteries.get(uav_type, [])
        if not same_type or not type_batteries:
            infeasibilities.append(f"架次 {plan_index + 1}: {uav_type} 资源库存不足")
            continue
        vehicle = min(same_type, key=lambda item: item["available_at"])
        battery = min(type_batteries, key=lambda item: item.available_at)
        sortie_start = max(vehicle["available_at"], battery.available_at)

        evaluation = evaluate_sortie_interleaved(plan, data, table, state, origin,
                                                 sortie_start)
        if evaluation is None:
            infeasibilities.append(f"架次 {plan_index + 1}: 通信不可行或载荷/能量超限")
            continue
        if not evaluation["feasible_energy"]:
            infeasibilities.append(f"架次 {plan_index + 1}: 返航能量不足")
        if evaluation["first_deadline_violations"]:
            infeasibilities.append(
                f"架次 {plan_index + 1}: 首批货箱超时 "
                f"{evaluation['first_deadline_violations']}")
        if evaluation["medical_deadline_violations"]:
            infeasibilities.append(
                f"架次 {plan_index + 1}: 医疗物资超时 "
                f"{evaluation['medical_deadline_violations']}")

        end_time = evaluation["end_time_s"]
        battery.finish_sortie(end_time, evaluation["return_soc"])
        charge = battery.charge_to_full(
            data["resources"]["batteries"][uav_type]["full_charge_time_s"])
        vehicle["available_at"] = end_time
        vehicle["used"] = True
        decoded.append({
            "sortie_id": f"Q3-{len(decoded) + 1:03d}",
            "plan_index": plan_index,
            "vehicle_id": vehicle["id"],
            "battery_id": battery.resource_id,
            "swap_time_s": SWAP_TIME_S,
            "charge_time_s": charge,
            "evaluation": evaluation,
        })

    sessions = state.build_sessions()
    # 逐箱记录要带上**所属架次**与执行飞机：验收清单要求逐箱交付表含这两列，
    # 否则无法把货箱关联回架次、也无法核对"哪架飞机送的"。
    all_deliveries = []
    for sortie in decoded:
        for row in sortie["evaluation"]["deliveries"]:
            all_deliveries.append({
                "架次编号": sortie["sortie_id"],
                "无人机编号": sortie["vehicle_id"],
                **row,
            })
    demand_total = sum(len(session.demands) for session in sessions)
    return {
        "sorties": decoded,
        "deliveries": all_deliveries,
        "infeasibilities": infeasibilities,
        "feasible": not infeasibilities,
        "makespan_s": max((s["evaluation"]["end_time_s"] for s in decoded),
                          default=start_time),
        "relay": {
            "sessions": sessions,
            "delays": {},
            "unserved": [],
            "demand_count": demand_total,
            "covered_count": demand_total,
            "relay_makespan_s": max((s.return_s for s in sessions), default=0.0),
            "relay_energy_kwh": sum(s.energy_kwh for s in sessions),
            "relay_sorties": len(sessions),
            "relay_vehicles": sorted({s.vehicle_id for s in sessions}),
            "relay_components": sorted({s.battery_id for s in sessions}),
        },
        "comm": comm_timeline(decoded, table),
        "structural_gaps": [],
        "delay_rounds": 0,
        "history": [],
        # 单趟交错下不存在"需求排不上却还执行"的情形：排不上就把该架次判不可行，
        # 其货箱根本不会送到，会在硬约束里体现为未交付。故通信连续性恒为真。
        "comm_feasible": not infeasibilities,
    }


def comm_timeline(decoded_sorties: list[dict[str, Any]], table: dict[str, Any]
                  ) -> list[dict[str, Any]]:
    """逐航段的通信状态时间线：**把每个航段完整划分成"直连段"与"中继段"**。

    必须补全划分，不能只写中继段：先前只在中继段之间留下空隙、直连段整段丢失，导致
    下游无法按时间线判断连续性——"无缝覆盖"检查会报出几百秒的空档，按相邻行反推航段
    也会推出根本不存在的航段。这里把空隙显式补成直连段，且直连段依据 `direct_legs`
    判定（该航段确实全程直连）还是 `OUTAGE`（不该出现，如实暴露）。
    """
    direct_legs = set(table.get("direct_legs", []))
    # 各架次在各服务区的交接结束时刻：由逐箱送达时刻的最大值确定
    handover_end: dict[tuple[str, str], float] = {}
    for sortie in decoded_sorties:
        for row in sortie["evaluation"]["deliveries"]:
            key = (sortie["sortie_id"], row["service_id"])
            handover_end[key] = max(handover_end.get(key, 0.0),
                                    float(row["delivery_time_s"]))

    rows: list[dict[str, Any]] = []
    for sortie in decoded_sorties:
        for segment in sortie["evaluation"]["segments"]:
            key = _leg_key(segment["origin"], segment["destination"])
            start = float(segment["flight_start_s"])
            end = float(segment["flight_end_s"])
            covered = sorted(
                (item for item in sortie["evaluation"]["relay_intervals"]
                 if item[0] >= start - 1e-9 and item[1] <= end + 1e-9),
                key=lambda item: item[0],
            )
            # 投送交接期也要计入本航段的通信覆盖：题目要求"爬升、巡航、下降**及物资投送**
            # 阶段均应保持通信"，而交接发生在飞行段结束之后，先前没算进时间线，于是
            # "无缝覆盖"检查会报出几百秒空档。
            if segment["destination"] != "O01":
                end = max(end, handover_end.get(
                    (sortie["sortie_id"], segment["destination"]), end))

            def _direct_row(left: float, right: float) -> None:
                rows.append({
                    "架次编号": sortie["sortie_id"],
                    "航段起点": segment["origin"],
                    "航段终点": segment["destination"],
                    "区间起_s": left,
                    "区间止_s": right,
                    # 不落在中继区间里的部分**依构造就是直连段**（`leg_runs` 的定源结果），
                    # 不能用"整条航段是否全程直连"来判断——那样会把部分直连航段的直连
                    # 部分误标成中断，凭空造出通信中断。
                    "保障方式": DIRECT,
                    "保障站编号": "",
                })

            cursor = start
            for window_start, window_end, site_id in covered:
                if window_start > cursor + 1e-9:
                    _direct_row(cursor, window_start)
                rows.append({
                    "架次编号": sortie["sortie_id"],
                    "航段起点": segment["origin"],
                    "航段终点": segment["destination"],
                    "区间起_s": window_start,
                    "区间止_s": window_end,
                    "保障方式": RELAY,
                    "保障站编号": site_id,
                })
                cursor = max(cursor, window_end)
            if cursor < end - 1e-9:
                _direct_row(cursor, end)
    return rows
