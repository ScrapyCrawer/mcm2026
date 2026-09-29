# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题四统一入口：救援任务分区与资源配置优化。

以问题三通过独立复核的联合调度方案为**冻结输入**，把 15 个服务区划成 K 个任务组，
核算各组独立执行所需的运输无人机、共享电池、中继无人机与中继能源组件，并从配置
规模、冗余、组间均衡、库存缺口四个维度比较不同分区方式。

三个口径必须先说清楚（论文须显式声明）：

1. **原子执行单元**：题目只规定"同一运输架次同时涉及多个服务区，则这些服务区应划入
   同一任务组"。按该规则求连通分量得到的不可拆单元，就是后续划分的最小单位。不能用
   坐标聚类替代——那会拆散同一架次的服务区。
2. **中继口径**：题目要求"中继任务安排及通信保障关系不变"，同时要求"资源不得跨组
   调配"。两条同时成立只有一种自洽解释——**保障关系（哪座站在哪个时段保障哪条航段）
   不变，但中继机与能源组件按组独立配置**。否则一条中继架次归属某组之后，它保障的
   另一组航段就无人保障，两条约束必然互相矛盾。分区导致中继资源被复制，正是题目要
   考察的代价。
3. **资源不跨组**：每类资源在组内独立闭环，组间不共享、不周转。

求解用**全枚举**而不是整数规划：缩并后的单元数 m 很小时，K 组划分只有 $2^{m-1}-1$
（K=2）或 Stirling 数 $S(m,K)$（K=3）种，全枚举即可给出**经证明的全局最优**，不存在
"限时未证最优"的问题。

用法::

    conda run --no-capture-output -n mcm python -u code/q4_run.py
    conda run --no-capture-output -n mcm python -u code/q4_run.py --K 2 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
for _path in (CODE_DIR, PROJECT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from utils.helpers import TABLES, bootstrap  # noqa: E402

from q2_data import load_problem_data, load_resources  # noqa: E402
from q3_data import load_relay_params  # noqa: E402
from q3_relay import RelayState  # noqa: E402


# 资源类别顺序：论文表、图与结果文件统一按此排列
RESOURCE_KEYS = ["plane_A", "plane_B", "plane_C",
                 "batt_A", "batt_B", "batt_C", "relay", "comp"]

RESOURCE_LABEL = {
    "plane_A": "运输无人机A", "plane_B": "运输无人机B", "plane_C": "运输无人机C",
    "batt_A": "共享电池A", "batt_B": "共享电池B", "batt_C": "共享电池C",
    "relay": "中继无人机", "comp": "中继能源组件",
}

# 加权缺口的权重：无人机与中继机是整机装备，权重 3；电池与组件是周转耗材，权重 1。
# 这是本文的决策选择（题目未指定权重），论文须显式声明。
GAP_WEIGHT = {"plane": 3, "relay": 3, "batt": 1, "comp": 1}

# 方案 A 的均衡上限。**这条约束是必需的**：不分区（联合执行）的缺口为 0，比任何分区
# 都省，所以"最小化缺口"在"必须分成 K 组"的约束下必然趋向"尽量贴近不分区"。实测若不加
# 限制，K=2 的最优解退化成「14 个服务区 | S011」（工作量 98%/2%）——形式上有两组，实质
# 上还是一组，回答不了本题"不同任务分区方式对资源配置的影响"。加上 β ≤ 0.10 后，
# K=2 得 53%/47%、K=3 得 42%/32%/26%，才是名副其实的任务分区。
BALANCE_CAP = 0.10


def _weight_of(key: str) -> int:
    return GAP_WEIGHT[key.split("_")[0]] if "_" in key else GAP_WEIGHT[key]


# ---------------------------------------------------------------- 输入冻结


def load_frozen_solution() -> dict[str, Any]:
    """读取问题三冻结的联合调度方案（运输架次 + 通信保障时间线 + 中继站）。"""
    sorties = pd.read_csv(TABLES / "q3_sorties.csv", encoding="utf-8-sig")
    timeline = pd.read_csv(TABLES / "q3_comm_timeline.csv", encoding="utf-8-sig")
    sites = pd.read_csv(TABLES / "q3_sites.csv", encoding="utf-8-sig")

    chosen = sites[sites["是否选中"].astype(str).str.strip().str.lower() == "true"]
    stations = {
        str(row["站点编号"]): {
            "site_id": str(row["站点编号"]),
            "lon": float(row["经度"]),
            "lat": float(row["纬度"]),
            "ground_m": float(row["地面高程_m"]),
            "hover_alt_m": float(row["悬停海拔_m"]),
        }
        for _, row in chosen.iterrows()
    }
    return {"sorties": sorties, "timeline": timeline, "stations": stations}


def atomic_units(sorties: pd.DataFrame) -> list[list[str]]:
    """按题目的显式耦合规则求不可拆单元：同一运输架次的服务区必须同组。

    对"服务区相连"关系取传递闭包（并查集）。只检查单个架次会漏掉传递关系——
    架次 p1 访问甲、乙，架次 p2 访问乙、丙，则甲乙丙必须同组。
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, row in sorties.iterrows():
        seq = [s.strip() for s in str(row["服务区访问顺序"]).split("->")
               if s.strip().startswith("S")]
        for site in seq:
            find(site)                    # 单服务区架次也要注册进并查集
        for other in seq[1:]:
            union(seq[0], other)

    groups: dict[str, list[str]] = defaultdict(list)
    for site_id in sorted(parent):
        groups[find(site_id)].append(site_id)
    units = [sorted(v) for v in groups.values()]
    # 按单元规模降序、再按服务区编号升序，保证输出稳定可复现
    units.sort(key=lambda u: (-len(u), u))
    return units


# ---------------------------------------------------------------- 资源需求


def peak_overlap(intervals: Iterable[tuple[float, float]]) -> int:
    """最大同时占用数。区间左闭右开：同一时刻释放的资源可立即被下一任务使用。

    区间图是完美图，色数等于最大团数，也就等于最大重叠数。因此按开始时刻贪心分配
    "最早空闲泳道"恰好用满这个数，且不可能更少——这就是该组该类资源的最少配置。

    **端点按毫秒量化后再比较**：上一架次的"返回 + 充满"与本架次的"领用"在数学上应当
    恰好相等（列表调度正是照着这个等式排的），但两者分别由加法和减法算出，浮点尾数
    可能差 1e-6 s。不量化就会把这种无缝衔接判成重叠，虚增一组电池（实测 C 型电池
    峰值被算成 5 而实际只需 4，恰好卡在库存 4 上）。
    """
    events: list[tuple[float, int]] = []
    for start, end in intervals:
        events.append((round(start, 3), 1))
        events.append((round(end, 3), -1))
    events.sort()                      # 同刻 -1 排在 +1 前 → 左闭右开
    current = best = 0
    for _, delta in events:
        current += delta
        best = max(best, current)
    return best


def assign_lanes(intervals: Iterable[tuple[float, float, str]]) -> dict[str, int]:
    """按开始时刻贪心分配"最早空闲泳道"，返回 {任务标识: 资源编号(从 1 起)}。

    泳道号就是问题四要求提交的"具体资源编号"：第 k 条泳道 = 第 k 架飞机 / 第 k 块电池。
    区间图是完美图，贪心泳道数恰好等于最大重叠数，因此编号不会超过 :func:`peak_overlap`
    给出的最少配置。端点同样按毫秒量化，避免无缝衔接被误判成重叠。
    """
    free: list[float] = []
    order: dict[str, int] = {}
    for start, end, tag in sorted(intervals,
                                  key=lambda x: (round(x[0], 3), round(x[1], 3))):
        begin, finish = round(start, 3), round(end, 3)
        slot = next((i for i, f in enumerate(free) if f <= begin + 1e-9), None)
        if slot is None:
            free.append(finish)
            slot = len(free) - 1
        else:
            free[slot] = finish
        order[tag] = slot + 1
    return order


def relaxed_min_config(legs: list[dict[str, Any]], slack_s: float = 1800.0,
                       max_res: int = 8) -> dict[str, tuple[int, int]]:
    """允许组内架次开始时刻平移时，各机型的最少 (机数, 电池数)。

    固定时序是分区代价的主要来源之一：资源不能跨组周转，就只能靠"增配"来覆盖原本
    可以错峰的部分。本函数回答反向问题——**若允许组内平级架次重新排序**（不改路线、
    组批与电池周转规则，且组完成时间最多推迟 ``slack_s``），资源需求能降到多少。

    采用列表调度：按原开始时刻先后，每个架次指派给"可用最早的那架飞机与那块电池"，
    新的开始时刻取两者可用时刻的较大者。机型不通用，故 A/B/C 各自独立调度。
    """
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for leg in legs:
        by_type[leg["type"]].append(leg)

    answer: dict[str, tuple[int, int]] = {}

    for type_id, items in by_type.items():
        ordered = sorted(items, key=lambda x: (x["start"], x["end"]))
        # 上限按**该机型自己**的原完成时刻算，不用整组的 makespan：组内不同机型是并行
        # 工作的，若拿整组 makespan 当上限，就等于允许某型机把所有架次串行拖到组结束
        # （实测 A 型被算成"固定 4 架 → 平移后 1 架"，那只是把并行改成了慢悠悠串行，
        # 不是"平级架次平移"的本意）。
        limit = max(x["end"] for x in items) + slack_s
        found = None
        for n_aircraft in range(1, max_res + 1):
            for n_battery in range(1, max_res + 1):
                uav_free = [0.0] * n_aircraft
                batt_free = [0.0] * n_battery
                feasible = True
                for leg in ordered:
                    uav = min(range(n_aircraft), key=lambda i: uav_free[i])
                    batt = min(range(n_battery), key=lambda i: batt_free[i])
                    begin = max(uav_free[uav], batt_free[batt])
                    finish = begin + (leg["end"] - leg["start"])
                    if finish > limit:
                        feasible = False
                        break
                    uav_free[uav] = finish
                    batt_free[batt] = finish + leg["charge"]
                if feasible:
                    found = (n_aircraft, n_battery)
                    break
            if found:
                break
        answer[type_id] = found or (max_res, max_res)
    return answer


def relay_demands(timeline: pd.DataFrame, leg_unit: dict[str, int],
                  units: list[list[str]]) -> list[dict[str, int]]:
    """把通信时间线整理成"每项中继需求属于哪个单元"的清单。"""
    rows = []
    for _, row in timeline.iterrows():
        if str(row["保障方式"]).strip() != "中继":
            continue
        leg = str(row["架次编号"])
        unit = leg_unit.get(leg)
        if unit is None:
            continue
        rows.append({
            "unit": unit,
            "site_id": str(row["保障站编号"]),
            "start_s": float(row["区间起_s"]),
            "end_s": float(row["区间止_s"]),
            "ref": leg,
        })
    return rows


class RelaySolver:
    """按组求中继最少配置。

    直接复用问题三的中继调度状态机（``schedule_relays``），因此周转、建链、悬停能耗、
    能源组件充电等口径与问题三**完全一致**，不是另起一套近似模型。

    最少配置通过**递增资源数量直到零推迟**求得：给定机数与组件数，若全部需求都被按时
    保障，则该配置可行。由于 :class:`RelayState` 已把"一架机可服务多座站""组件充满前
    不可复用""单架次续航不足要分段接力"等约束内化，这里搜到的就是真实可行配置。
    """

    def __init__(self, relay_params: dict[str, Any], origin: dict[str, Any],
                 stations: dict[str, dict[str, Any]], max_aircraft: int = 6,
                 max_components: int = 6) -> None:
        self.base = relay_params
        self.origin = origin
        self.stations = stations
        self.max_aircraft = max_aircraft
        self.max_components = max_components
        self._cache: dict[frozenset[int], tuple[int, int, float]] = {}

    def _params_with(self, n_aircraft: int, n_components: int) -> dict[str, Any]:
        """复制一份资源数量可控的中继参数。"""
        params = json.loads(json.dumps(self.base, default=str))
        type_id = str(params["type"]["id"])
        params["vehicles"] = [
            {"id": f"R{i:02d}", "type": type_id} for i in range(1, n_aircraft + 1)
        ]
        config = params["batteries"][type_id]
        config["count"] = n_components
        return params

    def _feasible(self, demands: list[dict[str, Any]], n_aircraft: int,
                  n_components: int) -> list[Any] | None:
        """资源数量给定后，按**时间顺序**逐条申请保障；全部按时排上才返回会话列表。

        这里不走 ``schedule_relays``：它按**需求时长降序**处理，那是为了让长需求先抢
        机位；而分区核算要复现的是问题三解码器的**时间推进**语义——会话应当从最早的
        需求起自然向后延伸。用时长降序会把 R509 那条横跨 8350 s 的长会话从中间切开，
        实测把只需 2 架中继机的方案抬到 5 架。
        """
        params = self._params_with(n_aircraft, n_components)
        state = RelayState(params, self.origin, list(self.stations.values()))
        for demand in sorted(demands, key=lambda d: (d["start_s"], d["end_s"])):
            site = self.stations[demand["site_id"]]
            served, shift = state.serve(
                site, demand["start_s"], demand["end_s"],
                plan_index=0, ref=demand["ref"], commit=True)
            if not served or shift > 1e-9:
                return None               # 排不上，或排上但要推迟运输（时刻被改动）
        return state.build_sessions()

    def solve(self, unit_ids: frozenset[int], demands: list[dict[str, Any]]
              ) -> tuple[int, int, float, list[Any]]:
        """返回 (中继机数, 组件数, 中继设备占用时长, 会话列表)。"""
        cached = self._cache.get(unit_ids)
        if cached is not None:
            return cached

        mine = [d for d in demands if d["unit"] in unit_ids]
        if not mine:
            answer = (0, 0, 0.0, [])
            self._cache[unit_ids] = answer
            return answer

        payload = [{"site_id": d["site_id"], "start_s": d["start_s"],
                    "end_s": d["end_s"], "plan_index": index, "ref": d["ref"]}
                   for index, d in enumerate(mine)]

        # 第一轮：组件给足，求最少中继机数
        aircraft = None
        for n_aircraft in range(1, self.max_aircraft + 1):
            if self._feasible(payload, n_aircraft, self.max_components) is not None:
                aircraft = n_aircraft
                break
        if aircraft is None:
            raise RuntimeError(f"单元 {sorted(unit_ids)} 的中继需求在机数上限内无可行配置")

        # 第二轮：机数固定，求最少组件数
        components = None
        for n_components in range(1, self.max_components + 1):
            result = self._feasible(payload, aircraft, n_components)
            if result is not None:
                components = n_components
                break
        if components is None:
            raise RuntimeError(f"单元 {sorted(unit_ids)} 的组件需求在库存上限内无可行配置")

        final = self._feasible(payload, aircraft, components)
        assert final is not None
        # 中继设备占用时长：每架次从出发到组件的充电结束，占用期间不可复用
        busy = sum(session.return_s - session.depart_s + session.charge_time_s
                   for session in final)
        answer = (aircraft, components, busy, final)
        self._cache[unit_ids] = answer
        return answer


# ---------------------------------------------------------------- 评价


def enumerate_partitions(m: int, k: int) -> list[list[list[int]]]:
    """枚举 *m* 个单元分成 *k* 组、组无标签且非空的全部方案（受限增长串）。

    固定首个单元进入第 1 组、按首次出现次序命名其余组，天然消除组名互换的对称重复。
    """
    out: list[list[list[int]]] = []
    groups: list[list[int]] = [[0]]

    def rec(index: int) -> None:
        if index == m:
            if len(groups) == k:
                out.append([list(g) for g in groups])
            return
        for group in groups:
            group.append(index)
            rec(index + 1)
            group.pop()
        if len(groups) < k:
            groups.append([index])
            rec(index + 1)
            groups.pop()

    if k == 1:
        return [[list(range(m))]] if m >= 1 else []
    rec(1)
    return out


def pick_endpoints(frame: pd.DataFrame) -> tuple[Any, Any, Any]:
    """从全部分区里挑出三个代表性方案。

    - **缺口下界**：全枚举中加权缺口最小者。它可能退化成"一个组几乎包揽全部任务"，
      故仅作参照，用来量化"名义分区"的代价。
    - **方案 A**：均衡偏差不超过 :data:`BALANCE_CAP` 的前提下缺口最小者，即推荐方案。
    - **方案 B**：均衡优先端点（先最小化均衡偏差，再最小化缺口）。
    """
    gap_bound = frame.sort_values(["加权缺口", "冗余", "均衡偏差"]).iloc[0]
    feasible = frame[frame["均衡偏差"] <= BALANCE_CAP]
    if not len(feasible):
        feasible = frame
    plan_a = feasible.sort_values(["加权缺口", "冗余", "均衡偏差"]).iloc[0]
    plan_b = frame.sort_values(["均衡偏差", "加权缺口"]).iloc[0]
    return gap_bound, plan_a, plan_b


def main() -> None:
    parser = argparse.ArgumentParser(description="问题四：任务分区与资源配置")
    parser.add_argument("--K", type=int, nargs="+", default=[2, 3],
                        help="任务组数（默认 2 和 3）")
    parser.add_argument("--max-aircraft", type=int, default=6,
                        help="中继机搜索上限")
    parser.add_argument("--max-components", type=int, default=6,
                        help="中继能源组件搜索上限")
    args = parser.parse_args()

    bootstrap(__file__)
    started = time.perf_counter()

    # ---------------------------------------------------------- 阶段 1 冻结输入
    print("=" * 64, flush=True)
    print("【阶段 1/4】冻结问题三的联合调度方案", flush=True)
    print("=" * 64, flush=True)

    frozen = load_frozen_solution()
    sorties, timeline, stations = frozen["sorties"], frozen["timeline"], frozen["stations"]
    data = load_problem_data()
    origin = data["origin"]
    resources = load_resources()
    relay_params = load_relay_params()

    print(f"　运输架次 {len(sorties)} 个，通信时间线 {len(timeline)} 行，"
          f"选中中继站 {len(stations)} 座：{'、'.join(sorted(stations))}", flush=True)

    units = atomic_units(sorties)
    unit_of_site = {site: index for index, unit in enumerate(units) for site in unit}
    leg_unit: dict[str, int] = {}
    for _, row in sorties.iterrows():
        seq = [s.strip() for s in str(row["服务区访问顺序"]).split("->")
               if s.strip().startswith("S")]
        if seq:
            leg_unit[str(row["架次编号"])] = unit_of_site[seq[0]]

    print(f"　原子执行单元 m = {len(units)}", flush=True)
    for index, unit in enumerate(units, start=1):
        legs = [leg for leg, u in leg_unit.items() if u == index - 1]
        print(f"　　U{index:02d}（{len(unit)} 区）：{'、'.join(unit)}　[{len(legs)} 架次]",
              flush=True)

    # ---------------------------------------------------------- 阶段 2 库存基准
    inventory: dict[str, int] = {}
    plane_count = Counter(v["uav_type"] for v in resources["vehicles"])
    for type_id in "ABC":
        inventory[f"plane_{type_id}"] = int(plane_count.get(type_id, 0))
        inventory[f"batt_{type_id}"] = int(resources["batteries"][type_id]["count"])
    relay_type = str(relay_params["type"]["id"])
    inventory["relay"] = len(relay_params["vehicles"])
    inventory["comp"] = int(relay_params["batteries"][relay_type]["count"])

    print(f"\n　库存基准：" + "　".join(
        f"{RESOURCE_LABEL[k]}={inventory[k]}" for k in RESOURCE_KEYS), flush=True)

    # ---------------------------------------------------------- 阶段 3 分区枚举
    print("\n" + "=" * 64, flush=True)
    print("【阶段 3/4】枚举全部任务分区并核算独立执行所需资源", flush=True)
    print("=" * 64, flush=True)

    solver = RelaySolver(relay_params, origin, stations,
                         args.max_aircraft, args.max_components)
    demands = relay_demands(timeline, leg_unit, units)

    # 每个单元的运输架次与资源占用区间
    unit_legs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for _, row in sorties.iterrows():
        leg = str(row["架次编号"])
        if leg not in leg_unit:
            continue
        unit_legs[leg_unit[leg]].append({
            "leg": leg,
            "type": str(row["机型"]),
            "start": float(row["开始时刻_s"]),
            "end": float(row["结束时刻_s"]),
            "charge": float(row["充电时间_s"]),
        })

    def evaluate(unit_ids: frozenset[int]) -> dict[str, Any]:
        """核算一个任务组独立执行所需的 8 类资源。"""
        need: dict[str, int] = {}
        for type_id in "ABC":
            legs = [x for u in unit_ids for x in unit_legs[u] if x["type"] == type_id]
            need[f"plane_{type_id}"] = peak_overlap(
                [(x["start"], x["end"]) for x in legs]) if legs else 0
            # 电池占用区间右端延长到**充满电**为止：充电期间不可复用
            need[f"batt_{type_id}"] = peak_overlap(
                [(x["start"], x["end"] + x["charge"]) for x in legs]) if legs else 0
        aircraft, components, busy, _ = solver.solve(unit_ids, demands)
        need["relay"] = aircraft
        need["comp"] = components
        # 工作量：全部设备的任务持续时长之和（含中继设备占用与充电周转）
        work = sum(x["end"] - x["start"] for u in unit_ids for x in unit_legs[u]) + busy
        return {"need": need, "work": work}

    evaluation_cache: dict[frozenset[int], dict[str, Any]] = {}

    def cached(unit_ids: frozenset[int]) -> dict[str, Any]:
        got = evaluation_cache.get(unit_ids)
        if got is None:
            got = evaluate(unit_ids)
            evaluation_cache[unit_ids] = got
        return got

    merged = cached(frozenset(range(len(units))))
    base_scale = sum(merged["need"].values())
    print(f"\n　集中基准自检（全部 {len(units)} 个单元归一组）：", flush=True)
    print("　　" + "　".join(f"{RESOURCE_LABEL[k]}={merged['need'][k]}"
                             for k in RESOURCE_KEYS), flush=True)
    actual = Counter(str(v) for v in relay_params["vehicles"])
    print(f"　　问题三实际用量：运输机 {plane_count.get('A',0)}/{plane_count.get('B',0)}"
          f"/{plane_count.get('C',0)}，中继机 {len(actual)}", flush=True)

    reports: dict[int, pd.DataFrame] = {}
    for k in args.K:
        rows = []
        for partition in enumerate_partitions(len(units), k):
            total = Counter()
            works = []
            for group in partition:
                got = cached(frozenset(group))
                total.update(got["need"])
                works.append(got["work"])
            scale = sum(total[key] for key in RESOURCE_KEYS)
            gaps = {key: max(0, total[key] - inventory[key]) for key in RESOURCE_KEYS}
            weighted = sum(_weight_of(key) * value for key, value in gaps.items())
            share = [w / sum(works) for w in works]
            rows.append({
                "划分": " | ".join("{" + ",".join(f"U{i+1}" for i in group) + "}"
                                   for group in partition),
                **{RESOURCE_LABEL[key]: total[key] for key in RESOURCE_KEYS},
                "配置规模": scale,
                "冗余": scale - base_scale,
                "加权缺口": weighted,
                "缺口件数": sum(gaps.values()),
                "均衡偏差": max(abs(s - 1.0 / k) for s in share),
                "工作量份额": " / ".join(f"{s*100:.0f}%" for s in share),
                "_groups": [sorted(group) for group in partition],
                "_need": {key: total[key] for key in RESOURCE_KEYS},
                "_gaps": {key: value for key, value in gaps.items() if value > 0},
            })
        frame = pd.DataFrame(rows)
        frame = frame.sort_values(["加权缺口", "冗余", "均衡偏差"]).reset_index(drop=True)
        reports[k] = frame

        print(f"\n　K={k}：共 {len(frame)} 种划分", flush=True)
        head = frame.drop(columns=["_groups", "_need", "_gaps"])
        print(head.to_string(index=False, max_colwidth=28), flush=True)
        gap_bound, plan_a, plan_b = pick_endpoints(frame)
        print(f"　　→ 缺口下界（仅作参照）：缺口 {gap_bound['加权缺口']}　"
              f"份额 {gap_bound['工作量份额']}", flush=True)
        print(f"　　→ 方案 A（β≤{BALANCE_CAP} 下缺口最小，推荐）：{plan_a['划分']}　"
              f"规模 {plan_a['配置规模']}　缺口 {plan_a['加权缺口']}　"
              f"份额 {plan_a['工作量份额']}", flush=True)

    # ---------------------------------------------------------- 阶段 4 落盘
    print("\n" + "=" * 64, flush=True)
    print("【阶段 4/4】导出结果", flush=True)
    print("=" * 64, flush=True)

    written: dict[str, Path] = {}
    unit_rows = []
    for index, unit in enumerate(units, start=1):
        legs = [x for u in [index - 1] for x in unit_legs[u]]
        unit_rows.append({
            "原子单元": f"U{index:02d}",
            "服务区数": len(unit),
            "服务区": "、".join(unit),
            "运输架次": len(legs),
            "架次时长_s": round(sum(x["end"] - x["start"] for x in legs), 1),
        })
    path = TABLES / "q4_atomic_units.csv"
    pd.DataFrame(unit_rows).to_csv(path, index=False, encoding="utf-8-sig")
    written["q4_atomic_units.csv"] = path

    sheets: dict[str, pd.DataFrame] = {
        "1_原子执行单元": pd.DataFrame(unit_rows),
    }
    for k, frame in reports.items():
        sheets[f"{k}_K{k}全部划分"] = frame.drop(columns=["_groups", "_need", "_gaps"])
        path = TABLES / f"q4_partition_k{k}.csv"
        frame.drop(columns=["_groups", "_need", "_gaps"]).to_csv(
            path, index=False, encoding="utf-8-sig")
        written[f"q4_partition_k{k}.csv"] = path

        # 两个端点方案各自生成：逐组配置、具体资源分配（题目要求提交）、时序松弛
        _, plan_a, plan_b = pick_endpoints(frame)
        picks = [("A", plan_a), ("B", plan_b)]
        for tag, best in picks:
            detail: list[dict[str, Any]] = []
            assign_rows: list[dict[str, Any]] = []
            relax_rows: list[dict[str, Any]] = []
            for position, group in enumerate(best["_groups"], start=1):
                group_legs = [x for i in group for x in unit_legs[i]]
                got = cached(frozenset(group))
                detail.append({
                    "任务组": f"G{position}",
                    "服务区": "、".join(s for i in group for s in units[i]),
                    **{RESOURCE_LABEL[key]: got["need"][key] for key in RESOURCE_KEYS},
                })
                for type_id in "ABC":
                    subset = [x for x in group_legs if x["type"] == type_id]
                    if not subset:
                        continue
                    plane_of = assign_lanes(
                        [(x["start"], x["end"], x["leg"]) for x in subset])
                    batt_of = assign_lanes(
                        [(x["start"], x["end"] + x["charge"], x["leg"]) for x in subset])
                    for leg in sorted(subset, key=lambda x: x["start"]):
                        assign_rows.append({
                            "任务组": f"G{position}",
                            "架次编号": leg["leg"],
                            "机型": type_id,
                            # 编号带组前缀：各组资源**不跨组调配**，若每组都从 01 起编号，
                            # 跨组的编号就会重复，全局唯一性与泳道数都会失真
                            # （实测 K=3 的中继峰值被算成 3 而泳道只有 2）。
                            "无人机编号": f"G{position}-{type_id}{plane_of[leg['leg']]:02d}",
                            "电池编号": f"G{position}-{type_id}B{batt_of[leg['leg']]:02d}",
                            "占用开始_s": round(leg["start"], 1),
                            "占用结束_s": round(leg["end"], 1),
                            "电池充满_s": round(leg["end"] + leg["charge"], 1),
                        })
                for session in solver.solve(frozenset(group), demands)[3]:
                    assign_rows.append({
                        "任务组": f"G{position}",
                        "架次编号": session.session_id,
                        "机型": "R",
                        "无人机编号": f"G{position}-{session.vehicle_id}",
                        "电池编号": f"G{position}-{session.battery_id}",
                        "站点": session.site_id,
                        "占用开始_s": round(session.depart_s, 1),
                        "占用结束_s": round(session.return_s, 1),
                        "电池充满_s": round(session.return_s + session.charge_time_s, 1),
                    })
                for type_id, (n_aircraft, n_battery) in sorted(
                        relaxed_min_config(group_legs).items()):
                    relax_rows.append({
                        "任务组": f"G{position}",
                        "机型": type_id,
                        "固定时序无人机": got["need"][f"plane_{type_id}"],
                        "固定时序电池": got["need"][f"batt_{type_id}"],
                        "平移后无人机": n_aircraft,
                        "平移后电池": n_battery,
                    })

            sheets[f"{k}_K{k}方案{tag}配置"] = pd.DataFrame(detail)
            sheets[f"{k}_K{k}方案{tag}分配"] = pd.DataFrame(assign_rows)
            sheets[f"{k}_K{k}方案{tag}松弛"] = pd.DataFrame(relax_rows)
            for name, rows in ((f"q4_recommended_k{k}_{tag}", detail),
                               (f"q4_assign_k{k}_{tag}", assign_rows),
                               (f"q4_relax_k{k}_{tag}", relax_rows)):
                path = TABLES / f"{name}.csv"
                pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
                written[f"{name}.csv"] = path

    summary = []
    for k, frame in reports.items():
        gap_bound, plan_a, plan_b = pick_endpoints(frame)
        for tag, row in (("缺口下界", gap_bound), ("方案A", plan_a), ("方案B", plan_b)):
            summary.append({
                "任务组数K": k,
                "口径": tag,
                "划分": row["划分"],
                **{RESOURCE_LABEL[key]: row[RESOURCE_LABEL[key]] for key in RESOURCE_KEYS},
                "配置规模": row["配置规模"],
                "冗余": row["冗余"],
                "加权缺口": row["加权缺口"],
                "缺口件数": row["缺口件数"],
                "均衡偏差": round(row["均衡偏差"], 4),
                "工作量份额": row["工作量份额"],
                "缺口明细": "；".join(f"{RESOURCE_LABEL[key]}缺 {value}"
                                      for key, value in row["_gaps"].items()) or "无",
            })
    baseline = {
        "任务组数K": "联合执行",
        "口径": "不分区基准",
        "划分": "{U1,...,U%d}" % len(units),
        **{RESOURCE_LABEL[key]: merged["need"][key] for key in RESOURCE_KEYS},
        "配置规模": base_scale,
        "冗余": 0,
        "加权缺口": sum(_weight_of(key) * max(0, merged["need"][key] - inventory[key])
                     for key in RESOURCE_KEYS),
        "缺口件数": sum(max(0, merged["need"][key] - inventory[key])
                     for key in RESOURCE_KEYS),
        "均衡偏差": 0.0,
        "工作量份额": "100%",
        "缺口明细": "；".join(
            f"{RESOURCE_LABEL[key]}缺 {merged['need'][key] - inventory[key]}"
            for key in RESOURCE_KEYS if merged["need"][key] > inventory[key]) or "无",
    }
    frame = pd.DataFrame([baseline] + summary)
    path = TABLES / "q4_experiment_main.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    written["q4_experiment_main.csv"] = path
    sheets["0_主结果"] = frame

    path = TABLES / "q4_results.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, sheet in sheets.items():
            sheet.to_excel(writer, sheet_name=name[:31], index=False)
    written["q4_results.xlsx"] = path

    print("\n　主结果：", flush=True)
    print(frame.drop(columns=["缺口明细"]).to_string(index=False, max_colwidth=26),
          flush=True)
    print("\n　已写出：", flush=True)
    for name, path in written.items():
        print(f"　　{name}", flush=True)
    print(f"\n　总用时 {time.perf_counter() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
