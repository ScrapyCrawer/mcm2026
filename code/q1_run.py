# -*- coding: utf-8 -*-
"""问题一主流程：最大安全载荷表 + 组批 + 导出"""
from pathlib import Path
import pandas as pd
from q1_data import load_nodes, load_uav_types, expand_boxes
from q1_energy import segment_geometry, max_safe_payload
from q1_packing import pack_service

OUT_DIR = Path("result")
OUT_DIR.mkdir(exist_ok=True)

def main(delta=None):
    o01, services = load_nodes()
    uav_types = load_uav_types()
    boxes = expand_boxes()
    svc_map = {s["id"]: s for s in services}

    # ----- 1. 最大安全载荷 3×15 -----
    rows_m = []
    geoms = {}
    for s in services:
        geom = segment_geometry(o01, s)
        geoms[s["id"]] = geom
        for k, uav in uav_types.items():
            m_safe = max_safe_payload(uav, geom, delta=delta)
            rows_m.append({
                "服务区": s["id"],
                "机型": k,
                "水平距离_m": round(geom["d_horiz"], 1),
                "巡航高度_m": round(geom["cruise_alt"], 1),
                "最大安全载荷_kg": round(m_safe, 2),
                "结构最大载重_kg": uav["payload_max"],
            })
    df_m = pd.DataFrame(rows_m)
    df_m.to_excel(OUT_DIR / "q1_max_safe_payload.xlsx", index=False)
    print(df_m.head(10))

    # ----- 2. 各服务区组批 -----
    type_order = ["C", "B", "A"]  # 先重载
    all_sorties = []
    for s in services:
        sb = [b for b in boxes if b["service_id"] == s["id"]]
        if not sb:
            continue
        sorties = pack_service(sb, uav_types, type_order, geoms[s["id"]], delta=delta)
        all_sorties.extend(sorties)

    # 编号并导出模板格式
    out_rows = []
    for i, so in enumerate(all_sorties, 1):
        out_rows.append({
            "架次编号": f"Q1-{i:03d}",
            "服务区编号": so["service_id"],
            "机型编号": so["uav_type"],
            "货箱编号列表": ",".join(so["boxes"]),
            "总质量（kg）": round(so["mass"], 3),
            "总体积（m³）": round(so["volume"], 4),
            "往返时间（s）": round(so["time_s"], 1),
            "架次能耗（kWh）": round(so["energy_kwh"], 4),
            "返航SOC（%）": round(so["soc_back"], 2),
        })
    df_s = pd.DataFrame(out_rows)
    df_s.to_excel(OUT_DIR / "q1_sorties.xlsx", index=False)

    print(f"总架次: {len(df_s)}")
    print(f"总能耗 kWh: {df_s['架次能耗（kWh）'].sum():.3f}")
    print(f"总时间 s: {df_s['往返时间（s）'].sum():.1f}")
    print("已写入 result/q1_max_safe_payload.xlsx 与 result/q1_sorties.xlsx")
    return df_m, df_s


if __name__ == "__main__":
    main(delta=None)  # None = 用各机型自带 20%