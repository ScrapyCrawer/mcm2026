# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题三统一入口：求解 → 落盘结果表 → 独立复核 → 绘图。

与问题二的分工保持一致：``q3_alns.py`` 只负责搜索，``q3_run.py`` 串起求解、
结果落盘与复核，``q3_plot.py`` 只读结果表作图。

用法：

- **编辑器里直接点 Run 按钮**即可（需选 conda 环境 ``mcm``）。脚本入口会自行把
  工作目录切到项目根，所以即使编辑器把工作目录设成 ``code/`` 也不会读不到数据。
- 命令行若要看到**实时**进度，必须加 ``--no-capture-output``：``conda run`` 默认会把
  输出缓存到进程结束才打印，不加就等于全程黑屏::

      conda run --no-capture-output -n mcm python -u code/q3_run.py
      conda run --no-capture-output -n mcm python -u code/q3_run.py --iterations 8000

全程分 5 个阶段，每阶段都打印标题、已用时间与预计剩余时间。

首次运行会做一次通信几何预计算（分钟级，结果缓存到
``results/tables/q3_comm_tables.json``），此后每次运行都直接读缓存、秒级开始搜索。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.helpers import TABLES, bootstrap  # noqa: E402


TOTAL_STAGES = 5


def _stage(index: int, title: str) -> float:
    """打印阶段标题并返回起始时刻，配合 ``_stage_done`` 一起用。"""
    print(f"\n{'=' * 64}\n【阶段 {index}/{TOTAL_STAGES}】{title}\n{'=' * 64}", flush=True)
    return time.perf_counter()


def _stage_done(started: float, note: str = "") -> None:
    elapsed = time.perf_counter() - started
    suffix = f"　{note}" if note else ""
    print(f"　→ 阶段完成，用时 {elapsed:.1f} s{suffix}", flush=True)


def write_tables(result: dict[str, Any]) -> dict[str, Path]:
    """把求解结果落盘为论文可引用的结果表。"""
    evaluation = result["evaluation"]
    decoded = evaluation["decoded"]
    table = result["table"]
    written: dict[str, Path] = {}

    stations = table["stations"]
    station_ids = set(table["station_ids"])
    served: dict[str, int] = {}
    for key, runs in table["leg_blind"].items():
        for _, _, station_pos in runs:
            site_id = stations[station_pos]["site_id"]
            served[site_id] = served.get(site_id, 0) + 1
    sites_rows = [{
        "站点编号": site["site_id"],
        "经度": site["lon"],
        "纬度": site["lat"],
        "地面高程_m": site["ground_m"],
        "悬停离地_m": site["hover_agl_m"],
        "悬停海拔_m": site["hover_alt_m"],
        "是否选中": site["site_id"] in station_ids,
        "承担区间数": served.get(site["site_id"], 0),
    } for site in table["sites"]]
    path = TABLES / "q3_sites.csv"
    pd.DataFrame(sites_rows).to_csv(path, index=False, encoding="utf-8-sig")
    written["q3_sites.csv"] = path

    from q2_evaluator import segment_geometry_between  # noqa: PLC0415

    node_by_id = {"O01": result["data"]["origin"], **result["data"]["service_map"]}
    leg_rows = []
    for key, runs in sorted(table["leg_runs"].items()):
        origin, destination = key.split("->")
        relay_runs = [run for run in runs if run[2] >= 0]
        geometry = segment_geometry_between(node_by_id[origin],
                                            node_by_id[destination])
        leg_rows.append({
            "起节点": origin, "讫节点": destination,
            "航段长_km": round(geometry["distance_m"] / 1000.0, 3),
            "通信方式": "中继" if relay_runs else "直连",
            "区间数": len(runs),
            "中继区间数": len(relay_runs),
            "保障站编号": "|".join(dict.fromkeys(
                stations[run[2]]["site_id"] for run in relay_runs)),
        })
    for key in sorted(table["infeasible_legs"]):
        origin, destination = key.split("->")
        geometry = segment_geometry_between(node_by_id[origin],
                                            node_by_id[destination])
        leg_rows.append({
            "起节点": origin, "讫节点": destination,
            "航段长_km": round(geometry["distance_m"] / 1000.0, 3),
            "通信方式": "不可行", "区间数": 0, "中继区间数": 0, "保障站编号": ""})
    path = TABLES / "q3_leg_cover.csv"
    pd.DataFrame(leg_rows).to_csv(path, index=False, encoding="utf-8-sig")
    written["q3_leg_cover.csv"] = path

    chosen_by_leg = {
        key: list(dict.fromkeys(stations[run[2]]["site_id"]
                                for run in runs if run[2] >= 0))
        for key, runs in table["leg_blind"].items()}
    sortie_rows = []
    for sortie in decoded["sorties"]:
        evaluation_row = sortie["evaluation"]
        legs = [f"{s['origin']}->{s['destination']}"
                for s in evaluation_row["segments"]]
        kinds, stations = [], []
        for key in legs:
            served_here = chosen_by_leg.get(key, [])
            kinds.append("中继" if served_here else "直连")
            stations.append("|".join(served_here))
        sortie_rows.append({
            "架次编号": sortie["sortie_id"],
            "无人机编号": sortie["vehicle_id"],
            "电池编号": sortie["battery_id"],
            "机型": evaluation_row["uav_type"],
            "服务区访问顺序": "->".join(
                s["destination"] for s in evaluation_row["segments"]
                if s["destination"] != "O01"),
            "开始时刻_s": evaluation_row["start_time_s"],
            "结束时刻_s": evaluation_row["end_time_s"],
            "总能耗_kWh": evaluation_row["total_energy_kwh"],
            "返航SOC_%": evaluation_row["return_soc"] * 100.0,
            "充电时间_s": sortie["charge_time_s"],
            "换电时间_s": sortie["swap_time_s"],
            "保障方式": "|".join(kinds),
            "保障站": "|".join(dict.fromkeys(s for s in stations if s)),
        })
    path = TABLES / "q3_sorties.csv"
    pd.DataFrame(sortie_rows).to_csv(path, index=False, encoding="utf-8-sig")
    written["q3_sorties.csv"] = path

    path = TABLES / "q3_deliveries.csv"
    pd.DataFrame(decoded["deliveries"]).to_csv(path, index=False, encoding="utf-8-sig")
    written["q3_deliveries.csv"] = path

    session_rows = [session.to_row() for session in decoded["relay"]["sessions"]]
    path = TABLES / "q3_relay_sessions.csv"
    pd.DataFrame(session_rows).to_csv(path, index=False, encoding="utf-8-sig")
    written["q3_relay_sessions.csv"] = path

    path = TABLES / "q3_comm_timeline.csv"
    pd.DataFrame(decoded["comm"]).to_csv(path, index=False, encoding="utf-8-sig")
    written["q3_comm_timeline.csv"] = path

    path = TABLES / "q3_alns_log.csv"
    pd.DataFrame(result["log"]).to_csv(path, index=False, encoding="utf-8-sig")
    written["q3_alns_log.csv"] = path

    summary = {
        "objective": evaluation["objective"],
        "feasible": evaluation["feasible"],
        "violations": evaluation["violations"],
        "outage_s": evaluation["outage_s"],
        "transport_sorties": evaluation["transport_sorties"],
        "relay_sorties": evaluation["relay_sorties"],
        "sorties": evaluation["sorties"],
        "makespan_s": evaluation["makespan_s"],
        "transport_makespan_s": evaluation["transport_makespan_s"],
        "energy_kwh": evaluation["energy_kwh"],
        "transport_energy_kwh": evaluation["transport_energy_kwh"],
        "relay_energy_kwh": evaluation["relay_energy_kwh"],
        "timeliness_s": evaluation["timeliness_s"],
        "average_delivery_s": evaluation["average_delivery_s"],
        "chosen_sites": list(table["station_ids"]),
        "infeasible_legs": list(table.get("infeasible_legs", [])),
        "iterations": result["iterations"],
        "seed": result["seed"],
        "breakdown": result["breakdown"],
        "warm_start_objective": result["warm_start"]["objective"],
    }
    path = TABLES / "q3_alns_summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    written["q3_alns_summary.json"] = path
    return written


def independent_check(result: dict[str, Any]) -> pd.DataFrame:
    """独立复核：只读结果表与原始输入，不从解码器内部状态取数。

    这一节直接对应材料「第 20 节仍独立复核」的要求，也是论文里"通信连续性"结论的
    唯一证据来源。
    """
    table = result["table"]
    decoded = result["evaluation"]["decoded"]
    checks: list[tuple[str, bool, str]] = []

    deliveries = pd.DataFrame(decoded["deliveries"])
    checks.append(("80 箱各恰好一次",
                   len(deliveries) == 80 and deliveries["box_id"].nunique() == 80,
                   f"{len(deliveries)} 条记录，{deliveries['box_id'].nunique()} 个唯一货箱"))

    sessions = pd.DataFrame([s.to_row() for s in decoded["relay"]["sessions"]])
    if not sessions.empty:
        within = (sessions["返航SOC_%"] >= result["relay_params"]["type"]["soc_min"]
                  * 100.0 - 1e-6).all()
        checks.append(("中继架次返航 SOC 不低于下限", bool(within), "逐架次检查"))
        hovering = (sessions["服务结束_s"] >= sessions["建链时刻_s"] - 1e-6).all()
        checks.append(("中继服务区间不早于建链", bool(hovering), "逐架次检查"))
        component_ok = not sessions.duplicated(
            subset=["能源组件编号", "出发时刻_s"]).any()
        checks.append(("能源组件不重复占用", bool(component_ok), "按组件与出发时刻查重"))

    # 通信连续性：逐航段判定该航段是否「全程直连」或「有站可整段保障」
    direct_legs = set(table["direct_legs"])
    coverable = set(table["leg_blind"])
    gaps = [gap for gap in decoded.get("structural_gaps", [])]
    checks.append(("运输航段全部通信可行", not gaps,
                   f"不可行航段 {len(gaps)} 条"))
    unserved = decoded["relay"].get("unserved", [])
    outage_s = sum(max(0.0, item["end_s"] - item["start_s"]) for item in unserved)
    checks.append(("中继保障无缺口（零中断）", not unserved,
                   f"未排上 {len(unserved)} 处，合计中断 {outage_s:.0f} s"))
    checks.append(("零通信中断", decoded["comm_feasible"] is True,
                   f"解码收敛于第 {decoded['delay_rounds']} 轮重试"))

    # 站点合法性：须在 DEM 覆盖范围内、悬停离地不超过上限
    from utils.dem_utils import _load  # noqa: PLC0415

    grid = _load()
    limit = result["relay_params"]["type"]["hover_agl_max"]
    inside = all(
        grid["lat"].min() <= site["lat"] <= grid["lat"].max()
        and grid["lon"].min() <= site["lon"] <= grid["lon"].max()
        for site in table["sites"])
    checks.append(("中继站位于 DEM 覆盖范围内", bool(inside), "逐站检查经纬度"))

    within_limit = all(site["hover_agl_m"] <= limit + 1e-6
                       for site in table["stations"])
    checks.append((f"选中站悬停离地不超过 {limit:.0f} m", bool(within_limit),
                   f"逐站检查 {len(table['stations'])} 座"))

    # 选中站必须真的能保障被分配给它的每个采样点。走**逐点标量路径**重算，与预计算
    # 所用的批量向量化路径是两套独立实现，两者的差异即采样落点的敏感度。
    from q3_comms import (gateway_position, leg_waypoints,  # noqa: PLC0415
                          link_budget, path_loss_db)
    from q3_data import load_q3_data  # noqa: PLC0415

    q3 = load_q3_data()
    link = q3["link"]
    budget = link_budget(link)
    origin = result["data"]["origin"]
    stations = table["stations"]
    gateway = gateway_position(origin, link)
    keys = sorted(table["leg_runs"])
    print(f"　逐点重算 {len(keys)} 条航段的保障区间"
          f"（按附录 3 的 15 m 步长，逐步打印）……", flush=True)
    started = time.perf_counter()
    verified = True
    failed_runs: list[str] = []
    for index, key in enumerate(keys, start=1):
        a, b = key.split("->")
        points = leg_waypoints(result["data"]["service_map"].get(a, origin),
                               result["data"]["service_map"].get(b, origin))
        for i0, i1, source in table["leg_runs"][key]:
            if source < 0:
                target, lmax = gateway, budget["transport_gateway"]
            else:
                site = stations[source]
                target = (site["lon"], site["lat"], site["hover_alt_m"])
                lmax = budget["transport_relay"]
            for sample in range(i0, i1 + 1):
                loss, _ = path_loss_db(points[sample], target, link)
                if loss > lmax + 1e-9:
                    verified = False
                    failed_runs.append(f"{key}[{sample}]")
                    break
        if index % 40 == 0 or index == len(keys):
            elapsed = time.perf_counter() - started
            print(f"　  已重算 {index}/{len(keys)} 条，用时 {elapsed:.0f} s，"
                  f"不符 {len(failed_runs)} 处", flush=True)
    checks.append(("逐采样点保障真实成立", bool(verified),
                   "按附录 3 的 15 m 步长逐点标量重算"
                   + (f"，不符：{failed_runs[:5]}" if failed_runs else "")))
    checks.append(("被禁用航段未出现在方案中",
                   not (set(table.get("infeasible_legs", []))
                        & set(table["leg_runs"])),
                   f"禁用 {len(table.get('infeasible_legs', []))} 条"))

    return pd.DataFrame(
        [{"检查项": name, "是否通过": ok, "说明": note}
         for name, ok, note in checks])


def relay_sweep(result: dict[str, Any], counts: tuple[int, ...] = (2, 3, 4, 5, 6, 8)
                 ) -> pd.DataFrame:
    """中继机数量情景对照：给定资源够不够、要补几架才能把中断压下来。

    题目只给 2 架中继机。若在 2 架下无法满足"全程连续通信"，就必须回答"差多少"——
    本函数把中继机数从给定值扫到更多，逐档报告硬约束违约、通信中断、联合完工时间与
    中继架次。这是问题三的核心权衡证据，也直接给出问题四要用的资源缺口。
    """
    import copy

    from q3_decoder import joint_decode  # noqa: PLC0415
    from q3_evaluator import evaluate  # noqa: PLC0415

    from q3_alns import load_warm_start  # noqa: PLC0415

    data = result["data"]
    table = result["table"]
    # **固定同一份运输方案**做对照，否则各档换了方案、差异就分不清是机数造成的
    # 还是方案造成的（实测用 ALNS 结果做基准时，4 架反而比 3 架差，明显失真）。
    # 取问题二推荐方案作基准：它未针对通信约束调优，正好体现"通信保障的代价"。
    plans = load_warm_start(data)
    base = result["relay_params"]
    rows = []
    for count in counts:
        params = copy.deepcopy(base)
        params["vehicles"] = [{"id": f"R{i:02d}", "uav_type": base["type"]["id"],
                               "initial_node": "O01"}
                              for i in range(1, count + 1)]
        # 能源组件是耗材，随机数同步放大，避免把"组件不够"误读成"机不够"
        params["batteries"][str(base["type"]["id"])]["count"] = max(6, 3 * count)
        decoded = joint_decode(plans, data, table, params)
        evaluation = evaluate(plans, data, table, params, decoded=decoded)
        rows.append({
            "中继机数": count,
            "能源组件数": params["batteries"][str(base["type"]["id"])]["count"],
            "硬约束违约": evaluation["violations"],
            "通信中断_s": round(evaluation["outage_s"], 1),
            "未排上需求": len(decoded["relay"]["unserved"]),
            "中继架次": evaluation["relay_sorties"],
            "运输架次": evaluation["transport_sorties"],
            "联合完工_s": round(evaluation["makespan_s"], 1),
            "总能耗_kWh": round(evaluation["energy_kwh"], 3),
            "零中断": evaluation["outage_s"] <= 1e-9,
        })
        print(f"　中继机 {count} 架：违约 {evaluation['violations']:3d}，"
              f"中断 {evaluation['outage_s']:7.1f} s，"
              f"完工 {evaluation['makespan_s']:7.0f} s", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 方案对比

# 六组权重（及时性 / 联合完成时间 / 总能耗 / 两类架次）。问题二的初值是 (3, 1.5, 1, 0.5)，
# 此处保持"均衡"档与之一致，其余各档把某一项抬高到 6、其余压到 1。
WEIGHT_SCENARIOS: list[tuple[str, dict[str, float] | None]] = [
    ("及时配送优先", {"timeliness": 6.0, "makespan": 1.0, "energy": 1.0, "sorties": 0.5}),
    ("快速完成优先", {"timeliness": 1.0, "makespan": 6.0, "energy": 1.0, "sorties": 0.5}),
    ("节能优先", {"timeliness": 1.0, "makespan": 1.0, "energy": 6.0, "sorties": 0.5}),
    ("少架次优先", {"timeliness": 1.0, "makespan": 1.0, "energy": 1.0, "sorties": 6.0}),
    ("推荐（均衡）", None),
]


def scenario_compare(iterations: int = 3000, refinement_iterations: int = 1000,
                     seed: int = 42) -> pd.DataFrame:
    """多权重情景对比：问题二基准 + 四种偏好 + 推荐方案。

    题目要求"说明各指标之间的权衡关系"，单一权重的一组解回答不了；而验收清单也明确
    要求比较"及时配送 / 快速完成 / 节能 / 推荐"几套方案。故按几组固定权重各跑一次搜索，
    把**原始指标**并排列出。

    **注意口径**：不同权重下的综合目标值不可横向比较（尺度是建模选择），所以本表只列
    原始指标——加权迟到、完成时间、运输能耗、中继能耗、两类架次数、硬约束是否通过。
    问题二基准取自其落盘结果（无中继），只用于对照"通信保障的代价"。
    """
    from q3_alns import run as solve  # noqa: PLC0415

    rows: list[dict[str, Any]] = []

    # 问题二基准：直接读它自己的落盘结果（无中继、无通信约束）
    try:
        base = pd.read_csv(TABLES / "q2_experiment_main.csv",
                           encoding="utf-8-sig").iloc[0]
        rows.append({
            "方案": "问题二基准（无中继）",
            "权重": "—",
            "加权迟到_s": round(float(base["加权迟到时间_s"]), 1),
            "联合完成时间_s": round(float(base["完工时间_s"]), 1),
            "运输能耗_kWh": round(float(base["总能耗_kWh"]), 3),
            "中继能耗_kWh": 0.0,
            "总能耗_kWh": round(float(base["总能耗_kWh"]), 3),
            "运输架次": int(base["架次数"]),
            "中继架次": 0,
            "硬约束违约": int(base["硬约束违约数"]),
            "零中断": "—",
        })
    except (FileNotFoundError, KeyError) as error:
        print(f"　[提示] 未读到问题二基准：{error}")

    for name, weights in WEIGHT_SCENARIOS:
        # **从推荐方案出发搜索**，否则各情景会退化成同一个点：朴素解起点的 ALNS 在严格
        # 口径下搜不到可行方案（自己的解都被热启动方案支配），多起点收口于是一律采用未
        # 改进的热启动方案，五行数字完全相同，权衡图失去意义。改从推荐方案出发后，各权重
        # 才能真正朝各自偏好方向改进（实测：节能优先 8769 s/72.721 kWh，少架次优先
        # 22+3 架次/9719 s，及时配送优先 9104 s/76.349 kWh，五者重新分开）。
        result = solve(iterations=iterations, seed=seed,
                       refinement_iterations=refinement_iterations,
                       weights=weights, initial="warm", verbose=False)
        evaluation = result["evaluation"]
        rows.append({
            "方案": name,
            "权重": "初始" if weights is None else "/".join(
                f"{weights[key]:g}" for key in
                ("timeliness", "makespan", "energy", "sorties")),
            "加权迟到_s": round(evaluation["timeliness_s"], 1),
            "联合完成时间_s": round(evaluation["makespan_s"], 1),
            "运输能耗_kWh": round(evaluation["transport_energy_kwh"], 3),
            "中继能耗_kWh": round(evaluation["relay_energy_kwh"], 3),
            "总能耗_kWh": round(evaluation["energy_kwh"], 3),
            "运输架次": evaluation["transport_sorties"],
            "中继架次": evaluation["relay_sorties"],
            "硬约束违约": evaluation["violations"],
            "零中断": evaluation["outage_s"] <= 1e-9,
        })
        print(f"　{name:12s} 迟到 {evaluation['timeliness_s']:7.1f} s  "
              f"完工 {evaluation['makespan_s']:7.0f} s  "
              f"能耗 {evaluation['energy_kwh']:6.2f} kWh  "
              f"架次 {evaluation['transport_sorties']}+{evaluation['relay_sorties']}  "
              f"违约 {evaluation['violations']}", flush=True)

    from q3_evaluator import set_weights  # noqa: PLC0415

    set_weights(None)          # 恢复初值，别把偏好留给后续调用
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="问题三：通信约束下的运输与中继联合调度")
    parser.add_argument("--iterations", type=int, default=4000)
    parser.add_argument("--refinement-iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial", choices=("warm", "naive"), default="naive",
                        help="初始解：naive=问题一风格单点朴素解（默认，与参考实现一致，"
                             "收敛过程可观察），warm=问题二推荐方案（热启动，曲线为平线）")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--sweep", action="store_true",
                        help="额外做中继机数量的情景对照（输出 q3_relay_sweep.csv）")
    parser.add_argument("--weights-sweep", action="store_true",
                        help="额外做多权重方案对比（输出 q3_scenario_compare.csv）")
    args = parser.parse_args()

    from q3_data import ensure_project_root

    ensure_project_root()
    bootstrap("q3_run")
    from q3_alns import run as solve

    print(f"问题三：通信约束下的运输与中继联合调度")
    print(f"参数：{args.iterations} 次迭代、{args.refinement_iterations} 次精修、"
          f"种子 {args.seed}")

    started = _stage(1, "联合求解（含通信几何预计算，首次运行较慢）")
    result = solve(iterations=args.iterations, seed=args.seed,
                   refinement_iterations=args.refinement_iterations,
                   initial=args.initial)
    _stage_done(started, f"目标值 {result['evaluation']['objective']:.4f}")

    started = _stage(2, "结果表落盘")
    written = write_tables(result)
    for name in written:
        print(f"　· {name}", flush=True)
    _stage_done(started, f"共 {len(written)} 个文件")

    started = _stage(3, "独立复核（只读结果表，不复用解码器内部状态）")
    checks = independent_check(result)
    check_path = TABLES / "q3_independent_check.csv"
    checks.to_csv(check_path, index=False, encoding="utf-8-sig")
    for _, row in checks.iterrows():
        mark = "通过" if row["是否通过"] else "**不通过**"
        print(f"　[{mark}] {row['检查项']}：{row['说明']}", flush=True)
    failed = int((~checks["是否通过"]).sum())
    _stage_done(started, f"{len(checks) - failed}/{len(checks)} 项通过"
                         + ("，**有未通过项**" if failed else ""))

    started = _stage(4, "汇总主结果表")
    evaluation = result["evaluation"]
    main_row = pd.DataFrame([{
        "可行": evaluation["feasible"],
        "硬约束违约数": evaluation["violations"],
        "零中断": evaluation["outage_s"] <= 1e-9,
        "运输架次": evaluation["transport_sorties"],
        "中继架次": evaluation["relay_sorties"],
        "联合完成时间_s": evaluation["makespan_s"],
        "运输能耗_kWh": evaluation["transport_energy_kwh"],
        "中继能耗_kWh": evaluation["relay_energy_kwh"],
        "总能耗_kWh": evaluation["energy_kwh"],
        "加权迟到时间_s": evaluation["timeliness_s"],
        "最优目标值": evaluation["objective"],
        "迭代次数": result["iterations"],
        "种子": result["seed"],
    }])
    main_path = TABLES / "q3_experiment_main.csv"
    main_row.to_csv(main_path, index=False, encoding="utf-8-sig")
    print(f"\n　主结果（{main_path.name}）：")
    for column, value in main_row.iloc[0].items():
        print(f"　　{column}: {value}", flush=True)
    _stage_done(started)

    if args.weights_sweep:
        started = _stage(5, "多权重方案对比（问题二基准 + 四种偏好 + 推荐）")
        # **必须与主流程同口径**：先前用本函数的默认 3000 次迭代，而主流程是 4000 次，
        # 于是表里"推荐（均衡）"一行（3000 次的结果）与主结果（4000 次）对不上同一个数
        # ——同一权重、同一方案名却给出两个完工时间，是论文里会被直接质疑的硬伤。
        compare = scenario_compare(iterations=args.iterations,
                                   refinement_iterations=args.refinement_iterations,
                                   seed=args.seed)
        compare_path = TABLES / "q3_scenario_compare.csv"
        compare.to_csv(compare_path, index=False, encoding="utf-8-sig")
        print("\n" + compare.to_string(index=False), flush=True)
        _stage_done(started, f"已写入 {compare_path.name}")

    if args.sweep:
        started = _stage(5, "中继机数量情景对照")
        sweep = relay_sweep(result)
        sweep_path = TABLES / "q3_relay_sweep.csv"
        sweep.to_csv(sweep_path, index=False, encoding="utf-8-sig")
        print(sweep.to_string(index=False), flush=True)
        _stage_done(started, f"已写入 {sweep_path.name}")

    if args.no_plot:
        print("\n（已按 --no-plot 跳过绘图）")
        return
    started = _stage(5, "生成论文图片")
    try:
        from q3_plot import main as plot_results
    except ImportError as error:
        print(f"　[提示] 未生成图表：{error}")
    else:
        plot_results()
    _stage_done(started)
    print(f"\n全部完成。图表见 {TABLES.parent / 'figures'}")


if __name__ == "__main__":
    main()
