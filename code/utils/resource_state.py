# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""公共资源状态：SOC、两阶段充电和架次周转时间。"""

from __future__ import annotations

from dataclasses import dataclass


def recharge_time(soc: float, full_charge_time: float) -> float:
    """按附录两阶段模型计算从当前 SOC 充到 100% 的时间，单位 s。"""
    soc = min(max(soc, 0.0), 1.0)
    if soc < 0.9:
        return full_charge_time * (0.65 * (0.90 - soc) / 0.90 + 0.35)
    return full_charge_time * 0.35 * (1.0 - soc) / 0.10


@dataclass
class ResourceState:
    """可充电无人机电池或中继能源组件的最小状态。"""

    resource_id: str
    soc: float = 1.0
    available_at: float = 0.0

    def finish_sortie(self, end_time: float, soc_after: float) -> None:
        self.soc = min(max(soc_after, 0.0), 1.0)
        self.available_at = end_time

    def charge_to_full(self, full_charge_time: float) -> float:
        duration = recharge_time(self.soc, full_charge_time)
        self.available_at += duration
        self.soc = 1.0
        return duration


def sortie_turnaround_time(
    flight_time: float,
    preparation_time: float,
    loading_time: float,
    handover_time: float,
    box_count: int,
) -> float:
    """计算准备、装载、飞行和交接组成的架次总时间。"""
    return (
        preparation_time
        + loading_time * box_count
        + handover_time
        + flight_time
    )