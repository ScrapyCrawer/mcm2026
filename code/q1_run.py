# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""问题一主流程：最大安全载荷表 + 组批 + 导出"""
from pathlib import Path
import pandas as pd
from utils.helpers import TABLES
from q1_data import load_nodes, load_uav_types, expand_boxes
from q1_energy import segment_geometry, max_safe_payload
from q1_packing import pack_service

OUT_DIR = TABLES
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    all_sorties = []
    solver_rows = []
    for s in services:
        sb = [b for b in boxes if b["service_id"] == s["id"]]
        if not sb:
            continue
        sorties, solver_metadata = pack_service(
            sb,
            uav_types,
            geom=geoms[s["id"]],
            delta=delta,
            return_metadata=True,
        )
        solver_rows.append(solver_metadata)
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
    df_m.to_csv(OUT_DIR / "q1_max_safe_payload.csv", index=False, encoding="utf-8-sig")
    df_s.to_csv(OUT_DIR / "q1_sorties.csv", index=False, encoding="utf-8-sig")

    assigned_ids = df_s["货箱编号列表"].str.split(",").explode()
    source_ids = {box["box_id"] for box in boxes}
    assigned_set = set(assigned_ids)
    constraint_rows = [{
        "检查项": "需求货箱总数",
        "数值": len(source_ids),
        "是否通过": len(source_ids) == len(boxes),
    }, {
        "检查项": "已分配货箱数",
        "数值": len(assigned_ids),
        "是否通过": len(assigned_ids) == len(source_ids),
    }, {
        "检查项": "唯一货箱数",
        "数值": assigned_ids.nunique(),
        "是否通过": assigned_ids.nunique() == len(source_ids),
    }, {
        "检查项": "重复货箱数",
        "数值": int(assigned_ids.duplicated().sum()),
        "是否通过": assigned_ids.duplicated().sum() == 0,
    }, {
        "检查项": "未分配货箱数",
        "数值": len(source_ids - assigned_set),
        "是否通过": len(source_ids - assigned_set) == 0,
    }, {
        "检查项": "最低返航SOC（%）",
        "数值": float(df_s["返航SOC（%）"].min()),
        "是否通过": bool((
            df_s["返航SOC（%）"]
            >= (min(uav["soc_min"] for uav in uav_types.values()) if delta is None else delta) * 100
            - 1e-6
        ).all()),
    }]
    pd.DataFrame(constraint_rows).to_csv(
        OUT_DIR / "q1_constraint_check.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(solver_rows).to_csv(
        OUT_DIR / "q1_solver_summary.csv", index=False, encoding="utf-8-sig"
    )

    print(f"总架次: {len(df_s)}")
    print(f"总能耗 kWh: {df_s['架次能耗（kWh）'].sum():.3f}")
    print(f"总时间 s: {df_s['往返时间（s）'].sum():.1f}")
    print("结果已统一写入 results/tables/")
    return df_m, df_s


if __name__ == "__main__":
    main(delta=None)  # None = 用各机型自带 20%