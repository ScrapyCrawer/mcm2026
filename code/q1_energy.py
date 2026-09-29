# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""问题一兼容层：公共航段物理计算统一放在 ``utils.flight_physics``。"""

from utils.flight_physics import (
    G,
    haversine_m,
    max_safe_payload as _max_safe_payload,
    range_eq,
    roundtrip_energy_time,
    segment_energy,
    segment_geometry,
    segment_time,
    sortie_soc as _sortie_soc,
)


def max_safe_payload(uav, geom, delta=None, tol=0.05):
    """保留第一问原参数名，转发到公共最大安全载荷函数。"""
    return _max_safe_payload(uav, geom, reserve=delta, tol=tol)


def sortie_soc(uav, energy, delta=None):
    """保留第一问原参数名；SOC 下限由调用方负责检查。"""
    return _sortie_soc(uav, energy)

__all__ = [
    "G",
    "haversine_m",
    "max_safe_payload",
    "range_eq",
    "roundtrip_energy_time",
    "segment_energy",
    "segment_geometry",
    "segment_time",
    "sortie_soc",
]
