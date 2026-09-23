# -*- coding: utf-8 -*-
"""
航段时间/能耗 + 最大安全载荷（二分）
【把关】附录2公式若与下列不一致，只改 marked 函数
"""
import numpy as np
from utils.dem_utils import elev_at, max_elev_along

G = 9.81  # m/s^2


def haversine_m(lon1, lat1, lon2, lat2):
    R = 6371000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def segment_geometry(o01, si, n_sample=50):
    """O01 ↔ Si 单程几何量（去程与回程对称用同一套水平/地形）"""
    d_horiz = haversine_m(o01["lon"], o01["lat"], si["lon"], si["lat"])
    z_max = max_elev_along(o01["lon"], o01["lat"], si["lon"], si["lat"], n=n_sample)
    cruise_alt = z_max + 50.0
    h_o = o01["alt"]                 # O01 作业高度 = 地面
    h_s = si["alt"] + 30.0           # 服务区作业高度 = 地面+30
    # 去程：O01作业 -> 巡航 -> Si作业
    climb_go = max(0.0, cruise_alt - h_o)
    desc_go = max(0.0, cruise_alt - h_s)
    # 回程：Si作业 -> 巡航 -> O01作业
    climb_back = max(0.0, cruise_alt - h_s)
    desc_back = max(0.0, cruise_alt - h_o)
    return {
        "d_horiz": d_horiz,
        "cruise_alt": cruise_alt,
        "climb_go": climb_go,
        "desc_go": desc_go,
        "climb_back": climb_back,
        "desc_back": desc_back,
    }


def range_eq(uav, mass_payload):
    """【公式1-可核对】载荷 m 下等效航程"""
    m_max = uav["payload_max"]
    if mass_payload >= m_max:
        return uav["range_full"]
    if mass_payload <= 0:
        return uav["range_empty"]
    return uav["range_empty"] - (uav["range_empty"] - uav["range_full"]) * (mass_payload / m_max)


def segment_time(uav, d_horiz, h_climb, h_desc):
    """【公式2-可核对】单航段飞行时间"""
    t = h_climb / uav["v_climb"] + d_horiz / uav["v_cruise"] + h_desc / uav["v_desc"]
    return t


def segment_energy(uav, d_horiz, h_climb, mass_payload):
    """
    【公式3-可核对】单航段能耗 = 水平 + 爬升附加
    水平：按等效航程比例消耗电池
    爬升：势能 / 效率，质量取 空载+载荷
    下降效率为0，不计下降附加
    """
    r = range_eq(uav, mass_payload)
    e_horiz = (d_horiz / r) * uav["e_batt"] if r > 0 else np.inf
    m_total = uav["mass_empty"] + mass_payload
    # J -> kWh: / 3.6e6
    eta = max(uav["eta_climb"], 1e-6)
    e_climb = (m_total * G * h_climb / eta) / 3.6e6
    return e_horiz + e_climb


def roundtrip_energy_time(uav, geom, mass_payload):
    """单点往返：去程带载荷，回程空载"""
    e_go = segment_energy(uav, geom["d_horiz"], geom["climb_go"], mass_payload)
    e_back = segment_energy(uav, geom["d_horiz"], geom["climb_back"], 0.0)
    t_go = segment_time(uav, geom["d_horiz"], geom["climb_go"], geom["desc_go"])
    t_back = segment_time(uav, geom["d_horiz"], geom["climb_back"], geom["desc_back"])
    return e_go + e_back, t_go + t_back


def max_safe_payload(uav, geom, delta=None, tol=0.05):
    """
    二分最大安全载荷
    约束: E_rt(m) <= E_batt * (1 - delta)
    同时 m <= payload_max
    """
    if delta is None:
        delta = uav["soc_min"]
    e_lim = uav["e_batt"] * (1.0 - delta)

    def feasible(m):
        e, _ = roundtrip_energy_time(uav, geom, m)
        return e <= e_lim + 1e-9

    lo, hi = 0.0, uav["payload_max"]
    if not feasible(0.0):
        return 0.0  # 空载都飞不回，需检查模型/数据
    if feasible(hi):
        return hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo


def sortie_soc(uav, e_total, delta=None):
    if delta is None:
        delta = uav["soc_min"]
    soc = (uav["e_batt"] - e_total) / uav["e_batt"] * 100.0
    return soc