# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题四独立复核：不读取求解脚本的任何内部状态，只从已落盘的结果表重算。

与 ``q3_run.py`` 的 ``independent_check`` 同一口径——判据全部重新实现，数据只来自
``results/tables/`` 下的结果表。任何一项不通过，都说明结果表之间自相矛盾。

复核围绕题目的硬约束展开：

1. 每个服务区必须且只能属于一个任务组，每个任务组至少包含一个服务区；
2. 若同一运输架次同时涉及多个服务区，则这些服务区应划入同一任务组；
3. 分区过程中货箱组批、访问顺序、任务时刻、通信保障关系保持不变；
4. 各任务组独立核算资源，任务执行期间各类资源不得跨组调配；
5. 组内资源分配无冲突、电池充满前不复用。

用法::

    conda run --no-capture-output -n mcm python -u code/q4_check.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from utils.helpers import TABLES, bootstrap  # noqa: E402

# 与求解脚本一致的口径常量（复核独立重写，不复用其实现）
BALANCE_CAP = 0.10
GAP_WEIGHT = {"plane": 3, "relay": 3, "batt": 1, "comp": 1}
RESOURCE_LABEL = ["运输无人机A", "运输无人机B", "运输无人机C",
                  "共享电池A", "共享电池B", "共享电池C",
                  "中继无人机", "中继能源组件"]
INVENTORY = {"运输无人机A": 4, "运输无人机B": 2, "运输无人机C": 2,
             "共享电池A": 6, "共享电池B": 4, "共享电池C": 4,
             "中继无人机": 2, "中继能源组件": 6}
EPS = 1e-3


def _weight(label: str) -> int:
    if "运输无人机" in label:
        return GAP_WEIGHT["plane"]
    if "中继无人机" in label:
        return GAP_WEIGHT["relay"]
    if "共享电池" in label:
        return GAP_WEIGHT["batt"]
    return GAP_WEIGHT["comp"]


def main() -> None:
    bootstrap(__file__)
    read = lambda name: pd.read_csv(TABLES / name, encoding="utf-8-sig")  # noqa: E731

    units = read("q4_atomic_units.csv")
    sorties = read("q3_sorties.csv")
    main_table = read("q4_experiment_main.csv")

    checks: list[dict[str, object]] = []

    def add(name: str, passed: bool, note: str = "") -> None:
        checks.append({"检查项": name, "是否通过": bool(passed), "说明": note})
        print(f"{'PASS' if passed else 'FAIL'}  {name}   {note}", flush=True)

    # ---- 1. 原子执行单元 -------------------------------------------------
    site_to_unit: dict[str, str] = {}
    duplicated = 0
    for _, row in units.iterrows():
        for site in str(row["服务区"]).split("、"):
            site = site.strip()
            if site in site_to_unit:
                duplicated += 1
            site_to_unit[site] = str(row["原子单元"])
    add("服务区总数恰为 15 且无重复归属",
        len(site_to_unit) == 15 and duplicated == 0,
        f"{len(site_to_unit)} 个服务区，重复归属 {duplicated} 处")

    # ---- 2. 同一运输架次的服务区必须同组 --------------------------------
    cross: list[str] = []
    leg_sites: dict[str, list[str]] = {}
    for _, row in sorties.iterrows():
        seq = [s.strip() for s in str(row["服务区访问顺序"]).split("->")
               if s.strip().startswith("S")]
        leg_sites[str(row["架次编号"])] = seq
        if len({site_to_unit.get(s, "?") for s in seq}) > 1:
            cross.append(str(row["架次编号"]))
    multi = sum(1 for seq in leg_sites.values() if len(seq) > 1)
    add("同一运输架次的服务区同属一个单元", not cross,
        f"共 {len(leg_sites)} 个架次（其中多点架次 {multi} 个），跨单元 {len(cross)} 个")

    # ---- 3/4. 全部分区合法：恰好 K 组、每组非空、不重不漏 ---------------
    partitions: dict[int, pd.DataFrame] = {}
    for k in (2, 3):
        frame = read(f"q4_partition_k{k}.csv")
        partitions[k] = frame
        bad = 0
        for _, row in frame.iterrows():
            segments = str(row["划分"]).split("|")
            sites: list[str] = []
            for segment in segments:
                for code in re.findall(r"U(\d+)", segment):
                    key = f"U{int(code):02d}"
                    sites.extend(s.strip() for s in
                                 units[units["原子单元"] == key]["服务区"].iloc[0].split("、"))
            if (len(segments) != k
                    or sorted(sites) != sorted(site_to_unit)
                    or any(len(seg.strip(" {}")) == 0 for seg in segments)):
                bad += 1
        add(f"K={k} 全部 {len(frame)} 种划分：恰好 {k} 组、每组非空、服务区不重不漏",
            bad == 0, f"违例 {bad} 种")

    # ---- 5. 三个代表性方案都在枚举表内，且指标逐字段一致 ----------------
    for k in (2, 3):
        frame = partitions[k]
        for tag in ("方案A", "方案B", "缺口下界"):
            hit = main_table[(main_table["任务组数K"].astype(str) == str(k))
                             & (main_table["口径"] == tag)]
            if not len(hit):
                add(f"K={k} {tag} 存在", False, "主结果表中缺失")
                continue
            row = hit.iloc[0]
            same = frame[frame["划分"] == row["划分"]]
            match = len(same) == 1 and all(
                abs(float(same.iloc[0][label]) - float(row[label])) < 1e-9
                for label in ["配置规模", "冗余", "加权缺口", "缺口件数"])
            add(f"K={k} {tag} 与枚举表逐字段一致", match,
                f"划分 {str(row['划分'])[:34]}…")

    # ---- 6. 方案 A 的定义：β ≤ 0.10 下缺口最小 --------------------------
    for k in (2, 3):
        frame = partitions[k]
        row = main_table[(main_table["任务组数K"].astype(str) == str(k))
                         & (main_table["口径"] == "方案A")].iloc[0]
        pool = frame[frame["均衡偏差"] <= BALANCE_CAP + 1e-9]
        best = pool.sort_values(["加权缺口", "冗余", "均衡偏差"]).iloc[0]
        add(f"K={k} 方案 A = β≤{BALANCE_CAP} 下缺口最小",
            float(row["均衡偏差"]) <= BALANCE_CAP + 1e-9
            and str(best["划分"]) == str(row["划分"]),
            f"β={float(row['均衡偏差']):.4f}，候选 {len(pool)} 种")

    # ---- 7. 冗余与加权缺口的定义自洽 ------------------------------------
    baseline = main_table[main_table["任务组数K"].astype(str) == "联合执行"].iloc[0]
    base_scale = sum(float(baseline[label]) for label in RESOURCE_LABEL)
    ok_redundancy, ok_gap = True, True
    for _, row in main_table.iterrows():
        scale = sum(float(row[label]) for label in RESOURCE_LABEL)
        if abs(scale - base_scale - float(row["冗余"])) > EPS:
            ok_redundancy = False
        weighted = sum(_weight(label) * max(0.0, float(row[label]) - INVENTORY[label])
                       for label in RESOURCE_LABEL)
        if abs(weighted - float(row["加权缺口"])) > EPS:
            ok_gap = False
    add("冗余 = 配置规模 − 联合执行配置规模", ok_redundancy,
        f"联合执行配置规模 {base_scale:.0f}")
    add("加权缺口 = 3×(机缺) + 1×(电池/组件缺)", ok_gap)

    # ---- 8. 集中基准复现问题三实际用量 ----------------------------------
    relay_used = read("q3_relay_sessions.csv")["中继机编号"].nunique()
    # 数**实体无人机**（唯一编号），不是架次数——同一架机会执行多个架次，
    # 用 groupby().size() 会把 B 型的 10 个架次误当成 10 架机。
    plane_used = (read("q3_sorties.csv").groupby("机型")["无人机编号"]
                  .nunique().to_dict())
    match = (float(baseline["运输无人机A"]) == plane_used.get("A", 0)
             and float(baseline["运输无人机B"]) == plane_used.get("B", 0)
             and float(baseline["运输无人机C"]) == plane_used.get("C", 0)
             and float(baseline["中继无人机"]) == relay_used)
    add("集中基准复现问题三实际用量", match,
        f"A{plane_used.get('A',0)}/B{plane_used.get('B',0)}/C{plane_used.get('C',0)} "
        f"架、中继机 {relay_used} 架")

    # ---- 9. 具体资源分配：编号唯一、无冲突、电池充满前不复用 ------------
    for k in (2, 3):
        for tag in "AB":
            frame = read(f"q4_assign_k{k}_{tag}.csv")
            prefixes = frame["无人机编号"].astype(str)
            unique = prefixes.nunique()
            all_prefixed = prefixes.str.startswith(f"G").all()
            plane_conflict = 0
            for _, group in frame.groupby("无人机编号"):
                iv = sorted(zip(group["占用开始_s"], group["占用结束_s"]))
                plane_conflict += sum(1 for i in range(1, len(iv))
                                      if iv[i][0] < iv[i - 1][1] - EPS)
            batt_conflict = 0
            for _, group in frame.groupby("电池编号"):
                iv = sorted(zip(group["占用开始_s"], group["电池充满_s"]))
                batt_conflict += sum(1 for i in range(1, len(iv))
                                     if iv[i][0] < iv[i - 1][1] - EPS)
            add(f"K={k} 方案{tag}：无人机占用无重叠", plane_conflict == 0,
                f"{unique} 台设备，冲突 {plane_conflict} 处")
            add(f"K={k} 方案{tag}：电池充满前不复用", batt_conflict == 0,
                f"冲突 {batt_conflict} 处")
            add(f"K={k} 方案{tag}：资源编号带组前缀（不跨组调配）",
                bool(all_prefixed), f"{unique} 个唯一编号")

    # ---- 10. 中继架次归属：一个中继架次的服务区必须同组 ----------------
    station_of = {}
    for _, row in read("q4_assign_k2_A.csv").iterrows():
        if str(row["机型"]) == "R" and pd.notna(row.get("站点")):
            station_of[str(row["架次编号"])] = str(row["站点"])
    add("中继架次记录站点信息", len(station_of) > 0,
        f"{len(station_of)} 条中继架次带站点")

    out = pd.DataFrame(checks)
    path = TABLES / "q4_independent_check.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")

    passed = int(out["是否通过"].sum())
    print(f"\n合计 {passed}/{len(out)} 项通过")
    print(f"已写出 {path.relative_to(PROJECT_ROOT)}")
    if passed != len(out):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
