"""问题三：与队友口径的对照实验。

队友的《第三问完整思路与数学模型》里有三条与我当前实现不同的地方，本脚本把差异
隔离出来逐条对照，看它们各自对结果的影响：

  A. 现状（本文当前实现）
  B. 队友口径 = 三条差异全开
  A1/A2/A3 = 只开其中一条，用于定位差异来源

差异清单：

1. **悬停高度**：队友"离地高度先比较 100、200、300 m"；我固定 300 m。
   悬停越高覆盖越广，但爬升能耗越大。
2. **候选剔除**：队友还剔除"飞抵返航不满足能量"的候选；我只按回传可用筛。
3. **中继有效巡航面**：队友取「地形净空高度与两端作业海拔的最大值」；我用
   「净向上/净向下位移」折算——后者在悬停海拔高于巡航面时靠一个补丁兜住。

直接运行本脚本即可看到对照结果；不会写入 results/ 里的正式结果表。
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# 本文件在 code/q3_test/ 下，上溯一层才是 code/（q3_* 模块所在处）
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q3_data import ensure_project_root  # noqa: E402

ensure_project_root()

import q3_relay  # noqa: E402
from q3_comms import (  # noqa: E402
    GRID_MARGIN_M, GRID_SPACING_M, candidate_sites, gateway_position, link_budget,
    max_range_km, path_loss_many,
)
from q3_data import load_q3_data  # noqa: E402
from q3_decoder import joint_decode  # noqa: E402
from q3_evaluator import evaluate  # noqa: E402
from q2_data import load_problem_data  # noqa: E402
from q3_alns import load_warm_start  # noqa: E402
from utils.dem_utils import max_elev_along  # noqa: E402

# ---------------------------------------------------------------- 队友口径的巡航面


def teammate_relay_geometry(origin: dict[str, Any], site: dict[str, Any]) -> dict[str, float]:
    """队友口径的中继往返几何：**有效巡航面取地形净空与两端作业海拔的最大值**。

    原文：「可将中继有效巡航面取为地形净空高度与两端作业海拔的最大值，并在假设中
    说明；不能直接算出负下降时间。」

    这样保证爬升/下降高度恒非负、各阶段距离非负，也不需要我原先那个"悬停海拔高于
    巡航面时把下降段改成继续爬升"的补丁。
    """
    from utils.flight_physics import haversine_m

    distance = haversine_m(origin["lon"], origin["lat"], site["lon"], site["lat"])
    terrain_clearance = max_elev_along(origin["lon"], origin["lat"],
                                       site["lon"], site["lat"], n=200) + 50.0
    origin_height = float(origin["alt"])
    hover_height = float(site["hover_alt_m"])
    cruise = max(terrain_clearance, origin_height, hover_height)
    return {
        "distance_m": distance,
        "cruise_alt_m": cruise,
        "climb_out_m": max(0.0, cruise - origin_height),
        "descent_out_m": max(0.0, cruise - hover_height),
        "climb_back_m": max(0.0, cruise - hover_height),
        "descent_back_m": max(0.0, cruise - origin_height),
    }


# ---------------------------------------------------------------- 候选集构造


def build_sites(origin, services, link, budget, hover_heights, energy_filter: bool,
                verbose: bool = True):
    """按给定的一组悬停高度生成候选站，可选剔除往返能量都不够的候选。"""
    relay = load_q3_data()["relay"]["type"]
    budget_kwh = relay["energy"] * (1.0 - relay["soc_min"])
    combined: list[dict[str, Any]] = []
    for height in hover_heights:
        sites = candidate_sites(origin, services, link, budget,
                                spacing_m=GRID_SPACING_M, margin_m=GRID_MARGIN_M,
                                hover_agl_m=height)
        for site in sites:
            site["site_id"] = f"R{len(combined) + 1:04d}"
            combined.append(site)
    if energy_filter:
        kept = []
        for site in combined:
            geometry = teammate_relay_geometry(origin, site)
            e_out, e_back = q3_relay.relay_leg_energy(relay, geometry)
            if e_out + e_back < budget_kwh:
                kept.append(site)
        dropped = len(combined) - len(kept)
        combined = kept
    else:
        dropped = 0
    if verbose:
        print(f"  候选悬停高度 {hover_heights} -> 候选站 {len(combined)} 个"
              + (f"（剔除往返能量不足 {dropped} 个）" if dropped else ""), flush=True)
    return combined


# ---------------------------------------------------------------- 对照运行


def run_variant(name: str, data, table, relay_params, verbose: bool = True) -> dict[str, Any]:
    plans = load_warm_start(data)
    started = time.perf_counter()
    decoded = joint_decode(plans, data, table, relay_params)
    evaluation = evaluate(plans, data, table, relay_params, decoded=decoded)
    elapsed = time.perf_counter() - started
    stations = table["stations"]
    print(f"[{name}] 站 {len(stations)} 座 "
          f"| 可行航段 {len(table['leg_runs'])}/240 "
          f"| 禁用 {len(table['infeasible_legs'])} "
          f"| 违约 {evaluation['violations']} "
          f"| 中断 {evaluation['outage_s']:.0f} s "
          f"| 中继架次 {evaluation['relay_sorties']} "
          f"| 联合完工 {evaluation['makespan_s']:.0f} s "
          f"| 总能耗 {evaluation['energy_kwh']:.2f} kWh "
          f"| 耗时 {elapsed:.1f} s", flush=True)
    return {
        "方案": name,
        "中继站数": len(stations),
        "可行航段": len(table["leg_runs"]),
        "禁用航段": len(table["infeasible_legs"]),
        "硬约束违约": evaluation["violations"],
        "通信中断_s": round(evaluation["outage_s"], 1),
        "中继架次": evaluation["relay_sorties"],
        "联合完工_s": round(evaluation["makespan_s"], 1),
        "运输能耗_kWh": round(evaluation["transport_energy_kwh"], 3),
        "中继能耗_kWh": round(evaluation["relay_energy_kwh"], 3),
        "总能耗_kWh": round(evaluation["energy_kwh"], 3),
        "_decoded": decoded,
        "_table": table,
    }


def main() -> None:
    import q3_comms
    from q3_comms import build_comm_tables

    # 把预计算缓存重定向到测试路径：对照实验不得覆盖正式结果表
    q3_comms.COMM_TABLE_PATH = (CODE_DIR.parent / "results" / "tables"
                                / "q3_test_tables.json")
    q3_comms.LEG_TABLE_PATH = (CODE_DIR.parent / "results" / "tables"
                               / "q3_test_leg_visibility.csv")

    data = load_problem_data()
    q3 = load_q3_data()
    link, relay_params = q3["link"], q3["relay"]
    budget = link_budget(link)
    origin = data["origin"]
    services = list(data["service_map"].values())
    nodes = {"O01": origin, **data["service_map"]}

    # 队友口径的巡航面需要替换掉中继几何函数，并清掉它自带的缓存
    original_geometry = q3_relay.relay_leg_geometry
    q3_relay._GEOMETRY_CACHE.clear()
    q3_relay.relay_leg_geometry = teammate_relay_geometry

    rows = []
    variants = [
        ("A  现状（300 m 单一高度、无能量筛、本文巡航面）", [300.0], False, original_geometry),
        ("A1 仅改悬停高度（100/200/300）", [100.0, 200.0, 300.0], False, original_geometry),
        ("A2 仅改巡航面（队友取法）", [300.0], False, teammate_relay_geometry),
        ("A3 仅加能量筛", [300.0], True, teammate_relay_geometry),
        ("B  队友口径（三条全开）", [100.0, 200.0, 300.0], True, teammate_relay_geometry),
    ]
    for name, heights, energy_filter, geometry in variants:
        print(f"\n{'=' * 72}\n{name}\n{'=' * 72}")
        q3_relay.relay_leg_geometry = geometry
        q3_relay._GEOMETRY_CACHE.clear()
        sites = build_sites(origin, services, link, budget, heights, energy_filter)
        table = build_comm_tables(nodes, link, budget, sites=copy.deepcopy(sites),
                                  force=True, verbose=False)
        rows.append(run_variant(name.split()[0], data, table, relay_params))

    q3_relay.relay_leg_geometry = original_geometry
    q3_relay._GEOMETRY_CACHE.clear()

    # 再对 A / B 各跑一次同参数搜索：热启动的差距不代表搜索结果，得让搜索说话
    print(f"\n{'=' * 72}\n对 A / B 各跑 4000 次迭代搜索\n{'=' * 72}")
    import random

    from q3_alns import _apply_operator, _repair_greedy_boxes, _strip_empty_plans
    for row in rows:
        if row["方案"] not in ("A", "B"):
            continue
        rng = random.Random(42)
        solution = _strip_empty_plans(load_warm_start(data))
        best_eval = evaluate(solution, data, row["_table"], relay_params)
        best = solution
        for _ in range(4000):
            picked = rng.choices(["random_box", "service", "sortie", "delay"],
                                 weights=[1.0] * 4)[0]
            candidate, removed = _apply_operator(picked, best, data, rng)
            candidate = _repair_greedy_boxes(candidate, removed, data, rng)
            trial = evaluate(candidate, data, row["_table"], relay_params)
            if (trial["violations"], trial["outage_s"], trial["objective"]) < \
               (best_eval["violations"], best_eval["outage_s"], best_eval["objective"]):
                best, best_eval = candidate, trial
        row["搜索后违约"] = best_eval["violations"]
        row["搜索后中断_s"] = round(best_eval["outage_s"], 1)
        row["搜索后联合完工_s"] = round(best_eval["makespan_s"], 1)
        print(f"  [{row['方案']}] 搜索后：违约 {best_eval['violations']}，"
              f"中断 {best_eval['outage_s']:.0f} s，"
              f"完工 {best_eval['makespan_s']:.0f} s", flush=True)

    print(f"\n{'=' * 72}\n对照汇总\n{'=' * 72}")
    import pandas as pd

    frame = pd.DataFrame([{k: v for k, v in row.items() if not k.startswith("_")}
                          for row in rows])
    print(frame.to_string(index=False))
    print("\n说明：本脚本只做对照，不写入 results/ 的正式结果表；"
          "正式结果仍由 q3_run.py 产出。")


if __name__ == "__main__":
    main()
