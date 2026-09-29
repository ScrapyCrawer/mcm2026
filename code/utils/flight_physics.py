# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""公共航段物理计算：距离、地形净空、时间、能耗与载荷约束。"""

from __future__ import annotations

import numpy as np

from utils.dem_utils import max_elev_along

G = 9.81


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """计算两经纬度点之间的球面水平距离，单位 m。"""
    radius = 6371000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return float(2 * radius * np.arcsin(np.sqrt(a)))


def segment_geometry(o01: dict, service: dict, n_sample: int = 50) -> dict:
    """计算 O01 与服务区之间的单程几何量。"""
    distance = haversine_m(o01["lon"], o01["lat"], service["lon"], service["lat"])
    max_ground = max_elev_along(
        o01["lon"], o01["lat"], service["lon"], service["lat"], n=n_sample
    )
    cruise_alt = max_ground + 50.0
    origin_height = o01["alt"]
    service_height = service["alt"] + 30.0
    return {
        "d_horiz": distance,
        "cruise_alt": cruise_alt,
        "climb_go": max(0.0, cruise_alt - origin_height),
        "desc_go": max(0.0, cruise_alt - service_height),
        "climb_back": max(0.0, cruise_alt - service_height),
        "desc_back": max(0.0, cruise_alt - origin_height),
    }


def range_eq(uav: dict, payload: float) -> float:
    """按题目附录的 3/2 次方载荷关系计算等效航程。"""
    payload_max = uav["payload_max"]
    if payload <= 0:
        return uav["range_empty"]
    if payload >= payload_max:
        return uav["range_full"]
    ratio = payload / payload_max
    return uav["range_empty"] - (
        uav["range_empty"] - uav["range_full"]
    ) * ratio ** 1.5


def segment_time(uav: dict, distance: float, climb: float, descent: float) -> float:
    """计算单航段飞行时间，单位 s。"""
    return (
        climb / uav["v_climb"]
        + distance / uav["v_cruise"]
        + descent / uav["v_desc"]
    )


def segment_energy(
    uav: dict, distance: float, climb: float, payload: float
) -> float:
    """计算单航段能耗，单位 kWh；下降附加能耗按 0 处理。"""
    equivalent_range = range_eq(uav, payload)
    horizontal = (
        distance / equivalent_range * uav["e_batt"]
        if equivalent_range > 0
        else np.inf
    )
    total_mass = uav["mass_empty"] + payload
    efficiency = max(uav["eta_climb"], 1e-6)
    climb_energy = total_mass * G * climb / efficiency / 3.6e6
    return float(horizontal + climb_energy)


def roundtrip_energy_time(uav: dict, geometry: dict, payload: float) -> tuple[float, float]:
    """计算单点往返能耗和飞行时间，去程带载、回程空载。"""
    energy = segment_energy(uav, geometry["d_horiz"], geometry["climb_go"], payload)
    energy += segment_energy(uav, geometry["d_horiz"], geometry["climb_back"], 0.0)
    flight_time = segment_time(
        uav, geometry["d_horiz"], geometry["climb_go"], geometry["desc_go"]
    )
    flight_time += segment_time(
        uav, geometry["d_horiz"], geometry["climb_back"], geometry["desc_back"]
    )
    return energy, flight_time


def max_safe_payload(
    uav: dict, geometry: dict, reserve: float | None = None, tol: float = 0.05
) -> float:
    """用二分法求满足返航能量余量的最大安全载荷。"""
    reserve = uav["soc_min"] if reserve is None else reserve
    energy_limit = uav["e_batt"] * (1.0 - reserve)

    def feasible(payload: float) -> bool:
        energy, _ = roundtrip_energy_time(uav, geometry, payload)
        return energy <= energy_limit + 1e-9

    lower, upper = 0.0, uav["payload_max"]
    if not feasible(lower):
        return 0.0
    if feasible(upper):
        return upper
    while upper - lower > tol:
        middle = (lower + upper) / 2
        if feasible(middle):
            lower = middle
        else:
            upper = middle
    return lower


def sortie_soc(uav: dict, energy: float) -> float:
    """根据架次能耗计算返航 SOC 百分比。"""
    return (uav["e_batt"] - energy) / uav["e_batt"] * 100.0
