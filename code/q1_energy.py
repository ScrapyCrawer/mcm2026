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
