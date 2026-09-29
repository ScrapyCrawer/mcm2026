# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题二数据与资源读取。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from q1_data import expand_boxes, load_nodes, load_uav_types

DATA_DIR = Path("data/raw/无人机应急物资运输基础数据")


def load_resources() -> dict[str, Any]:
    """读取实体运输无人机和共享电池资源。"""
    path = DATA_DIR / "运输无人机数据.xlsx"
    frame = pd.read_excel(path, header=None)

    vehicles = []
    for row in range(8, 16):
        if pd.isna(frame.iloc[row, 0]):
            continue
        vehicles.append({
            "id": str(frame.iloc[row, 0]),
            "uav_type": str(frame.iloc[row, 1]),
            "initial_node": str(frame.iloc[row, 2]),
        })

    batteries = {}
    for row in range(19, 22):
        if pd.isna(frame.iloc[row, 0]):
            continue
        uav_type = str(frame.iloc[row, 0])
        batteries[uav_type] = {
            "count": int(frame.iloc[row, 1]),
            "full_charge_time_s": float(frame.iloc[row, 2]),
        }

    return {"vehicles": vehicles, "batteries": batteries}


def load_problem_data() -> dict[str, Any]:
    """读取问题二所需的节点、机型、货箱和资源。"""
    origin, services = load_nodes()
    return {
        "origin": origin,
        "services": services,
        "service_map": {service["id"]: service for service in services},
        "uav_types": load_uav_types(),
        "boxes": expand_boxes(),
        "resources": load_resources(),
    }
