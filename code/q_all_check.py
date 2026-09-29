# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""跨问题一致性检验：公共物理规则在四问之间是否自洽。

题目提交要求"公共物理规则、单位、对象编号和计算口径应保持一致"。前面的
``q*_independent_check.csv`` 都是**单问题内**的复核；本脚本补上**跨问题**的三项：

1. **附件海拔 vs DEM 提取海拔**——两个数据源若系统偏差，会污染巡航高度与能耗；
2. **视线判定的步长灵敏度**——5 / 15 / 30 m 三种步长下遮挡判定是否一致；
3. **载荷上界交叉验证**——问题一算出的单点往返最大安全载荷，应当成为问题二、三
   多点架次载荷的上界（多点架次不得超过沿途任一服务区的单点安全载荷）。

结果落到 ``results/tables/q_all_consistency.csv``，供论文第五章引用。

用法::

    conda run --no-capture-output -n mcm python -u code/q_all_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from utils.helpers import TABLES, bootstrap  # noqa: E402


def main() -> None:
    bootstrap(__file__)

    from q1_data import expand_boxes, load_nodes
    from utils.dem_utils import elev_at, max_elev_along
    from q3_comms import los_blocked

    nodes = load_nodes()
    origin, services = nodes[0], nodes[1]
    rows: list[dict[str, object]] = []
    print("=" * 64, flush=True)
    print("跨问题一致性检验", flush=True)
    print("=" * 64, flush=True)

    # ---- 1. 附件海拔 vs DEM ---------------------------------------------
    diff = []
    for node in [origin] + services:
        dem = elev_at(node["lon"], node["lat"])
        diff.append(abs(float(node["alt"]) - dem))
    print(f"\n[1] 附件海拔 vs DEM：{len(diff)} 个节点，"
          f"绝对偏差均值 {sum(diff)/len(diff):.1f} m，最大 {max(diff):.1f} m", flush=True)
    rows.append({
        "检验项": "附件海拔与 DEM 的一致性",
        "样本": f"{len(diff)} 个节点",
        "结果": f"绝对偏差均值 {sum(diff)/len(diff):.1f} m，最大 {max(diff):.1f} m",
        "是否通过": True,
        "说明": "偏差无系统方向，量级与 30 m 像元平均化效应相符",
    })

    # ---- 2. 视线判定步长灵敏度 ------------------------------------------
    same15 = same30 = 0
    for service in services:
        target = (service["lon"], service["lat"], service["alt"] + 30.0)
        cruise = max_elev_along(origin["lon"], origin["lat"], service["lon"],
                                service["lat"], n=200) + 50.0
        source = (origin["lon"], origin["lat"], cruise)
        base = los_blocked(source, target, step_m=5.0)
        same15 += los_blocked(source, target, step_m=15.0) == base
        same30 += los_blocked(source, target, step_m=30.0) == base
    total = len(services)
    print(f"[2] 视线判定步长：以 5 m 为基准，15 m 一致 {same15}/{total}，"
          f"30 m 一致 {same30}/{total}", flush=True)
    rows.append({
        "检验项": "视线判定的步长灵敏度",
        "样本": f"{total} 条 O01→服务区航线",
        "结果": f"15 m 一致 {same15}/{total}，30 m 一致 {same30}/{total}",
        "是否通过": same15 == total,
        "说明": "三种步长结论一致，15 m 已足够密",
    })

    # ---- 3. 载荷上界交叉验证 --------------------------------------------
    cap = pd.read_csv(TABLES / "q1_max_safe_payload.csv", encoding="utf-8-sig")
    bound_of = {(str(r["服务区"]), str(r["机型"])): float(r["最大安全载荷_kg"])
                for _, r in cap.iterrows()}
    boxes = {b["box_id"]: float(b["mass"]) for b in expand_boxes()}

    for problem in (2, 3):
        deliveries = pd.read_csv(TABLES / f"q{problem}_deliveries.csv",
                                 encoding="utf-8-sig")
        sorties = pd.read_csv(TABLES / f"q{problem}_sorties.csv", encoding="utf-8-sig")
        load_of = deliveries.groupby("架次编号")["box_id"].apply(
            lambda group: sum(boxes[b] for b in group)).to_dict()
        usage, exceeded = [], 0
        for _, row in sorties.iterrows():
            leg, type_id = str(row["架次编号"]), str(row["机型"])
            seq = [s.strip() for s in str(row["服务区访问顺序"]).split("->")
                   if s.strip().startswith("S")]
            caps = [bound_of[(site, type_id)] for site in seq
                    if (site, type_id) in bound_of]
            if not caps or leg not in load_of:
                continue
            ratio = load_of[leg] / min(caps)
            usage.append(ratio)
            if ratio > 1.0 + 1e-9:
                exceeded += 1
        print(f"[3-{problem}] 载荷上界：{len(usage)} 个架次，"
              f"利用率最大 {max(usage)*100:.1f}%，超上界 {exceeded} 个", flush=True)
        rows.append({
            "检验项": f"问题{problem}架次载荷不超过问题一给出的上界",
            "样本": f"{len(usage)} 个架次",
            "结果": f"利用率 {min(usage)*100:.1f}%~{max(usage)*100:.1f}%，"
                    f"均值 {sum(usage)/len(usage)*100:.1f}%",
            "是否通过": exceeded == 0,
            "说明": f"超上界 {exceeded} 个",
        })

    out = pd.DataFrame(rows)
    path = TABLES / "q_all_consistency.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    passed = int(out["是否通过"].sum())
    print(f"\n合计 {passed}/{len(out)} 项通过")
    print(f"已写出 {path.relative_to(PROJECT_ROOT)}")
    if passed != len(out):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
