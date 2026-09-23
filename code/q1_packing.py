# -*- coding: utf-8 -*-
"""单服务区货箱组批：优先最少架次，再能耗、时间"""
import numpy as np
from itertools import combinations
from q1_energy import roundtrip_energy_time, sortie_soc


def pack_service(boxes, uav_types, type_order, geom, delta=None):
    """
    boxes: 该服务区货箱列表
    type_order: 机型尝试顺序，如 ["C","B","A"]（先大后小）
    返回架次列表
    """
    remaining = {b["box_id"]: b for b in boxes}
    sorties = []
    sid = boxes[0]["service_id"] if boxes else None

    while remaining:
        placed = False
        for k in type_order:
            uav = uav_types[k]
            m_max = uav["payload_max"]
            # 用能量允许的上限（若已算过 m_safe 可传入，这里现场算）
            from q1_energy import max_safe_payload
            m_safe = max_safe_payload(uav, geom, delta=delta)
            m_lim = min(m_max, m_safe)
            v_lim = uav["volume_max"]

            # First-Fit Decreasing by mass
            items = sorted(remaining.values(), key=lambda x: -x["mass"])
            batch, mass, vol = [], 0.0, 0.0
            for b in items:
                if mass + b["mass"] <= m_lim + 1e-9 and vol + b["volume"] <= v_lim + 1e-12:
                    batch.append(b)
                    mass += b["mass"]
                    vol += b["volume"]
            if not batch:
                continue

            e, t_fly = roundtrip_energy_time(uav, geom, mass)
            # 作业时间：准备+装载+交接+飞行（第1问累计作业时间用）
            t_ground = uav["t_prep"] + uav["t_load_box"] * len(batch) \
                       + uav["t_handover_base"] + uav["t_handover_box"] * len(batch)
            t_total = t_ground + t_fly
            soc = sortie_soc(uav, e, delta=delta)
            if soc < (uav["soc_min"] if delta is None else delta) * 100 - 1e-6:
                continue

            sorties.append({
                "service_id": sid,
                "uav_type": k,
                "boxes": [b["box_id"] for b in batch],
                "mass": mass,
                "volume": vol,
                "time_s": t_total,
                "energy_kwh": e,
                "soc_back": soc,
            })
            for b in batch:
                del remaining[b["box_id"]]
            placed = True
            break

        if not placed:
            # 单箱都装不下
            left = next(iter(remaining.values()))
            raise RuntimeError(
                f"{sid} 无法装入货箱 {left['box_id']} "
                f"(m={left['mass']}, V={left['volume']})，请检查 m_safe/机型"
            )
    return sorties