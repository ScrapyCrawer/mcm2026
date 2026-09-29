# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题三：联合评价器（六指标 + 硬约束 + 通信中断诊断）。

运输侧四项指标（及时性、完工时间、能耗、架次）的口径**逐行照抄**问题二的
``q2_alns._evaluate_solution``，权重直接 import ``q2_alns.WEIGHTS``，保证两个问题
用的是同一把尺子；在此基础上按材料 §12(6) 把中继的量并进来：

- 联合完成时间取运输与中继架次返回的最晚时刻；
- 总能耗为运输 + 中继；
- 架次数为运输架次 + 中继架次；
- 通信中断时长另计罚项，**只作诊断用**——最终方案必须零中断，否则算硬约束违约。
"""

from __future__ import annotations

from typing import Any

from q2_alns import WEIGHTS as _Q2_WEIGHTS
from q2_alns import _strip_empty_plans
from q3_decoder import joint_decode

# 本问题自己的权重副本：初值与问题二一致，权重扫描时**就地覆盖**它。
# 不能直接用问题二的 ``WEIGHTS`` 对象——改它会污染问题二。
WEIGHTS: dict[str, float] = dict(_Q2_WEIGHTS)


def set_weights(overrides: dict[str, float] | None) -> dict[str, float]:
    """覆盖四项权重（``None`` 表示恢复问题二的初值）。返回覆盖后的权重。"""
    WEIGHTS.clear()
    WEIGHTS.update(_Q2_WEIGHTS if overrides is None else overrides)
    return dict(WEIGHTS)


# 硬约束违约的罚值，与问题二同量级（问题二是 1e6/项）
HARD_PENALTY_PER_ITEM = 1e6

# 指标归一化分母。问题二用 /50 与 /20；问题三的总能耗与总架次都会上升，
# 沿用会改变四项在目标里的相对话语权，故提成常量便于按四项贡献占比调整。
ENERGY_NORMALIZER = 50.0
SORTIE_NORMALIZER = 20.0

# 材料 §12(6)：每中断 1 h 罚 100。材料同时给了"每中断 5 min 罚 5"，
# 两者折算率不一致（5 min × 12 = 1 h 折 60 而非 100），故实现为阶梯：
# 满 1 h 计 100，不足 1 h 的部分每满 5 min 计 5。论文里须写明此处口径。
OUTAGE_PENALTY_PER_HOUR = 100.0
OUTAGE_PENALTY_PER_STEP = 5.0
OUTAGE_STEP_S = 300.0


def outage_penalty(seconds: float) -> float:
    """中断时长罚值（材料 §12(6) 的阶梯口径）。"""
    if seconds <= 0:
        return 0.0
    hours = int(seconds // 3600.0)
    remainder = seconds - hours * 3600.0
    steps = int(remainder / OUTAGE_STEP_S)
    penalty = OUTAGE_PENALTY_PER_HOUR * hours + OUTAGE_PENALTY_PER_STEP * steps
    if remainder - steps * OUTAGE_STEP_S > 1e-9:
        penalty += OUTAGE_PENALTY_PER_STEP
    return penalty


def outage_seconds(decoded: dict[str, Any]) -> float:
    """本次解码**未能按时保障**的需求总时长。

    中继调度器 ``serve`` 返回推迟量而不是报错，所以残余的 ``unserved`` 就是推迟到
    最后一轮仍未排上的需求——按材料口径，它们的时长就是通信中断时长。
    """
    return float(sum(
        max(0.0, item["end_s"] - item["start_s"])
        for item in decoded["relay"].get("unserved", [])
    ))


def evaluate(solution: list[dict[str, Any]], data: dict[str, Any],
             table: dict[str, Any], relay_params: dict[str, Any],
             decoded: dict[str, Any] | None = None) -> dict[str, Any]:
    """联合评价一个运输方案。``decoded`` 可由调用方传入以复用解码结果。"""
    solution = _strip_empty_plans(solution)
    if decoded is None:
        decoded = joint_decode(solution, data, table, relay_params)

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

    transport_energy = sum(item["evaluation"]["total_energy_kwh"]
                           for item in decoded["sorties"])
    relay = decoded["relay"]
    energy = transport_energy + relay["relay_energy_kwh"]
    transport_makespan = decoded["makespan_s"]
    makespan = max(transport_makespan, relay["relay_makespan_s"])
    transport_sorties = len(decoded["sorties"])
    relay_sorties = relay["relay_sorties"]

    violations = (len(decoded["infeasibilities"])
                  + len(decoded["structural_gaps"]))
    outage_s = outage_seconds(decoded)

    objective = (
        WEIGHTS["timeliness"] * (late + 0.1 * average_delivery) / 3600.0
        + WEIGHTS["makespan"] * makespan / 3600.0
        + WEIGHTS["energy"] * energy / ENERGY_NORMALIZER
        + WEIGHTS["sorties"] * (transport_sorties + relay_sorties) / SORTIE_NORMALIZER
        + HARD_PENALTY_PER_ITEM * violations
        + outage_penalty(outage_s)
    )
    # 说明：通信中断按材料 §12(6) 计**阶梯罚项**（每 1 h 罚 100），不并入硬违约计数。
    # 题目把"连续通信"列为约束，故最终方案仍要求 outage_s == 0；罚项的作用是在搜索
    # 过程中给出朝可行方向爬坡的梯度——若也塞进 1e6 那一档，它会盖过其余四项（合计才
    # 2~3），任何邻域移动都改不动它，搜索会原地死掉。
    return {
        "objective": objective,
        "timeliness_s": late,
        "average_delivery_s": average_delivery,
        "makespan_s": makespan,
        "transport_makespan_s": transport_makespan,
        "energy_kwh": energy,
        "transport_energy_kwh": transport_energy,
        "relay_energy_kwh": relay["relay_energy_kwh"],
        "sorties": transport_sorties + relay_sorties,
        "transport_sorties": transport_sorties,
        "relay_sorties": relay_sorties,
        "violations": violations,
        "outage_s": outage_s,
        "feasible": violations == 0 and outage_s <= 1e-9,
        "decoded": decoded,
        "plans": solution,
    }


def contribution_breakdown(evaluation: dict[str, Any]) -> dict[str, float]:
    """四项指标对目标的贡献占比，用于判断归一化分母是否需要调整。"""
    timeliness = WEIGHTS["timeliness"] * (
        evaluation["timeliness_s"] + 0.1 * evaluation["average_delivery_s"]) / 3600.0
    makespan = WEIGHTS["makespan"] * evaluation["makespan_s"] / 3600.0
    energy = WEIGHTS["energy"] * evaluation["energy_kwh"] / ENERGY_NORMALIZER
    sorties = WEIGHTS["sorties"] * evaluation["sorties"] / SORTIE_NORMALIZER
    total = timeliness + makespan + energy + sorties
    if total <= 0:
        return {"及时性": 0.0, "完成时间": 0.0, "能耗": 0.0, "架次": 0.0}
    return {
        "及时性": timeliness / total,
        "完成时间": makespan / total,
        "能耗": energy / total,
        "架次": sorties / total,
    }


def search_score(evaluation: dict[str, Any]) -> float:
    """搜索用打分：在综合目标外给可行多点架次保留探索奖励（与问题二一致）。"""
    multi_stop = sum(
        len([
            segment for segment in sortie["evaluation"]["segments"]
            if segment["destination"] != "O01"
        ]) > 1
        for sortie in evaluation["decoded"]["sorties"]
    )
    return evaluation["objective"] - 0.5 * multi_stop
