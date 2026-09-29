# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题三输入：中继无人机参数与通信链路参数（附录 2、附录 3 的配套数据）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# 数据目录按本文件位置推导，不依赖当前工作目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "无人机应急物资运输基础数据"


def ensure_project_root() -> None:
    """把工作目录切到项目根，并把 ``code/`` 与项目根加进模块搜索路径。

    项目里既有的读取模块（``q1_data`` 等）用的是 ``./data/raw/...`` 这类相对路径，
    所以工作目录必须是项目根。直接点编辑器里的 Run 按钮时，若解释器把工作目录设成
    脚本所在目录，相对路径就会全部失效——本函数是这一情形的兜底。
    """
    for path in (str(PROJECT_ROOT / "code"), str(PROJECT_ROOT)):
        if path not in sys.path:
            sys.path.insert(0, path)
    if Path.cwd() != PROJECT_ROOT:
        os.chdir(PROJECT_ROOT)

# 中继机型参数表的列位置（表头在第 2 行，数据在第 3 行）
_RELAY_COLUMNS = {
    "id": 0,
    "name": 1,
    "mass_empty": 2,          # 含能源组件空载总质量 kg
    "comm_mass": 3,           # 中继通信模块质量 kg
    "takeoff_mass": 4,        # 计划起飞总质量 kg
    "v_cruise": 5,            # 计划巡航速度 m/s
    "p_cruise": 6,            # 巡航功率 kW
    "energy": 7,              # 能源组件可用能量 kWh
    "soc_min": 8,             # 返航电量下限 %
    "t_prep": 9,              # 工位固定准备时间 s
    "t_link": 10,             # 建链时间 s
    "t_turn": 11,             # 架次周转时间 s
    "v_climb": 12,            # 最大爬升速度 m/s
    "v_desc": 13,             # 最大下降速度 m/s
    "eta_climb": 14,          # 爬升能耗效率
    "eta_desc": 15,           # 下降能耗效率
    "p_hover": 16,            # 悬停功率 kW
    "p_comm": 17,             # 通信附加功率 kW
    "hover_agl_max": 18,      # 最大悬停离地高度 m
}


def _find_row(frame: pd.DataFrame, label: str, start: int = 0) -> int:
    """在首列里找标签所在行，找不到返回 -1。"""
    for row in range(start, len(frame)):
        if str(frame.iloc[row, 0]).strip() == label:
            return row
    return -1


def load_relay_params() -> dict[str, Any]:
    """读取中继机机型、逐架清单和共享能源组件库存。"""
    frame = pd.read_excel(DATA_DIR / "中继无人机数据.xlsx", header=None)

    type_row = _find_row(frame, "R")
    config: dict[str, Any] = {}
    for key, column in _RELAY_COLUMNS.items():
        value = frame.iloc[type_row, column]
        config[key] = str(value) if key in ("id", "name") else float(value)
    config["soc_min"] /= 100.0

    vehicles = []
    vehicle_header = _find_row(frame, "中继无人机编号")
    for row in range(vehicle_header + 1, len(frame)):
        if pd.isna(frame.iloc[row, 0]):
            break
        vehicles.append({
            "id": str(frame.iloc[row, 0]),
            "uav_type": str(frame.iloc[row, 1]),
            "initial_node": str(frame.iloc[row, 2]),
        })

    batteries: dict[str, dict[str, Any]] = {}
    battery_header = _find_row(frame, "机型编号", vehicle_header)
    for row in range(battery_header + 1, len(frame)):
        if pd.isna(frame.iloc[row, 0]):
            break
        batteries[str(frame.iloc[row, 0])] = {
            "count": int(frame.iloc[row, 1]),
            "full_charge_time_s": float(frame.iloc[row, 2]),
        }

    return {"type": config, "vehicles": vehicles, "batteries": batteries}


# 通信链路参数表的「类别 + 名称」到内部键的映射
_LINK_KEYS = {
    ("传播参数", "载波频率（MHz）"): "f_mhz",
    ("传播参数", "系统损耗（dB）"): "l_sys",
    ("传播参数", "地形遮挡附加损耗（dB）"): "l_obs",
    ("接收参数", "接收灵敏度（dBm）"): "p_sens",
    ("接收参数", "衰落裕量（dB）"): "fade_margin",
}

# 各端点的发射功率与天线增益（同一端点收发共用一组参数，见附录 3 的链路预算式）
_ENDPOINTS = {
    "运输无人机": "transport",
    "中继接入端": "relay_in",
    "中继回传端": "relay_out",
    "固定网关 G01": "gateway",
}


def load_link_params() -> dict[str, Any]:
    """读取传播参数、接收参数与各通信端点的发射参数。"""
    frame = pd.read_excel(DATA_DIR / "通信链路参数.xlsx", header=None)

    params: dict[str, Any] = {}
    endpoints: dict[str, dict[str, float]] = {}
    gateway_agl = None

    for row in range(len(frame)):
        category = str(frame.iloc[row, 0]).strip()
        name = str(frame.iloc[row, 1]).strip()
        value = frame.iloc[row, 4]
        if pd.isna(value):
            continue

        if (category, name) in _LINK_KEYS:
            params[_LINK_KEYS[(category, name)]] = float(value)
        elif category in _ENDPOINTS and name == "发射功率（dBm）":
            endpoints.setdefault(_ENDPOINTS[category], {})["pt_db"] = float(value)
        elif category in _ENDPOINTS and name == "天线增益（dBi）":
            endpoints.setdefault(_ENDPOINTS[category], {})["g_dbi"] = float(value)
        elif category == "固定网关 G01" and name == "天线离地高度（m）":
            gateway_agl = float(value)

    params["endpoints"] = endpoints
    params["gateway_agl"] = gateway_agl
    return params


def load_q3_data() -> dict[str, Any]:
    """问题三所需的通信侧输入。"""
    return {"relay": load_relay_params(), "link": load_link_params()}


if __name__ == "__main__":
    data = load_q3_data()
    relay = data["relay"]
    print("中继机型:", relay["type"])
    print("中继清单:", relay["vehicles"])
    print("能源组件库存:", relay["batteries"])
    print("链路参数:", data["link"])
