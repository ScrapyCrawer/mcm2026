# -*- coding: utf-8 -*-
# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""D题 问题一：数据读取与货箱展开"""
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("./data/raw/无人机应急物资运输基础数据")

def load_nodes():
    df = pd.read_excel(DATA_DIR / "调度中心与服务区.xlsx", header=None)
    # O01
    o01 = {
        "id": "O01",
        "name": str(df.iloc[2, 1]),
        "lon": float(df.iloc[2, 2]),
        "lat": float(df.iloc[2, 3]),
        "alt": float(df.iloc[2, 4]),
    }
    # S001-S015
    services = []
    for i in range(6, 21):
        services.append({
            "id": str(df.iloc[i, 0]),
            "name": str(df.iloc[i, 1]),
            "lon": float(df.iloc[i, 2]),
            "lat": float(df.iloc[i, 3]),
            "alt": float(df.iloc[i, 4]),
            "pop": int(df.iloc[i, 5]),
        })
    return o01, services


def load_uav_types():
    df = pd.read_excel(DATA_DIR / "运输无人机数据.xlsx", header=None)
    types = {}
    for i in range(2, 5):
        k = str(df.iloc[i, 0])
        types[k] = {
            "name": str(df.iloc[i, 1]),
            "mass_empty": float(df.iloc[i, 2]),      # 含电池空载总质量 kg
            "payload_max": float(df.iloc[i, 3]),     # 最大载货质量 kg
            "volume_max": float(df.iloc[i, 4]),       # m³
            "v_cruise": float(df.iloc[i, 5]),         # m/s
            "range_empty": float(df.iloc[i, 6]),      # m
            "range_full": float(df.iloc[i, 7]),       # m
            "e_batt": float(df.iloc[i, 8]),           # kWh
            "soc_min": float(df.iloc[i, 9]) / 100.0,  # 返航电量下限
            "t_prep": float(df.iloc[i, 10]),          # 工位准备 s
            "t_load_box": float(df.iloc[i, 11]),      # 每箱装载 s
            "t_handover_base": float(df.iloc[i, 12]),
            "t_handover_box": float(df.iloc[i, 13]),
            "v_climb": float(df.iloc[i, 14]),
            "v_desc": float(df.iloc[i, 15]),
            "eta_climb": float(df.iloc[i, 16]),
            "eta_desc": float(df.iloc[i, 17]),
        }
    return types


def expand_boxes():
    """把物资表展开为80个不可拆货箱"""
    df = pd.read_excel(DATA_DIR / "物资需求与配送时限.xlsx", header=0)
    boxes = []
    bid = 1
    for _, row in df.iterrows():
        sid = str(row["服务区编号"])
        typ = str(row["物资类型"])
        n = int(row["总需求箱数"])
        n_first = int(row["首批必须送达箱数"]) if not pd.isna(row["首批必须送达箱数"]) else 0
        mass = float(row["单箱质量（kg）"])
        vol = float(row["单箱体积（m³）"])
        prio = float(row["应急优先系数"])
        t_first = row["首批截止时间（s）"]
        t_expect = row["期望送达时间（s）"]
        for j in range(n):
            boxes.append({
                "box_id": f"B{bid:03d}",
                "service_id": sid,
                "type": typ,
                "mass": mass,
                "volume": vol,
                "priority": prio,
                "is_first": j < n_first,
                "t_first": None if pd.isna(t_first) else float(t_first),
                "t_expect": None if pd.isna(t_expect) else float(t_expect),
            })
            bid += 1
    return boxes


if __name__ == "__main__":
    o01, services = load_nodes()
    types = load_uav_types()
    boxes = expand_boxes()
    print("O01:", o01)
    print("服务区数:", len(services))
    print("机型:", list(types.keys()))
    print("货箱数:", len(boxes))
    assert len(boxes) == 80, f"货箱数应为80，当前{len(boxes)}"