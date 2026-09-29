# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""问题一：返航安全余量敏感性分析。"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q1_data import expand_boxes, load_nodes, load_uav_types
from q1_energy import max_safe_payload, segment_geometry
from q1_packing import pack_service

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# 论文建议至少报告这四个情景；0.20 是题目参数中的基准情景。
DEFAULT_RESERVES = (0.10, 0.20, 0.30, 0.40)


def run_scenario(reserve: float, o01: dict, services: list[dict],
                 uav_types: dict, boxes: list[dict]):
    """在给定统一返航安全余量下计算载荷表和整数规划组批结果。"""
    geometries = {
        service["id"]: segment_geometry(o01, service)
        for service in services
    }

    payload_rows = []
    for service in services:
        geometry = geometries[service["id"]]
        for uav_type, uav in uav_types.items():
            payload_rows.append({
                "返航安全余量": reserve,
                "服务区": service["id"],
                "机型": uav_type,
                "最大安全载荷_kg": max_safe_payload(
                    uav, geometry, delta=reserve
                ),
                "结构最大载重_kg": uav["payload_max"],
            })

    sorties = []
    infeasible_reason = ""
    for service in services:
        service_boxes = [
            box for box in boxes if box["service_id"] == service["id"]
        ]
        if not service_boxes:
            continue
        try:
            sorties.extend(
                pack_service(
                    service_boxes,
                    uav_types,
                    geom=geometries[service["id"]],
                    delta=reserve,
                )
            )
        except RuntimeError as error:
            infeasible_reason = f"{service['id']}: {error}"
            break

    feasible = not infeasible_reason
    type_counts = Counter(sortie["uav_type"] for sortie in sorties) if feasible else {}
    summary = {
        "返航安全余量": reserve,
        "是否可行": feasible,
        "不可行原因": infeasible_reason,
        "总架次": len(sorties) if feasible else float("nan"),
        "总能耗_kWh": sum(sortie["energy_kwh"] for sortie in sorties) if feasible else float("nan"),
        "累计时间_s": sum(sortie["time_s"] for sortie in sorties) if feasible else float("nan"),
        "A型架次": type_counts.get("A", 0),
        "B型架次": type_counts.get("B", 0),
        "C型架次": type_counts.get("C", 0),
        "最低返航SOC_%": min(
            (sortie["soc_back"] for sortie in sorties),
            default=float("nan"),
        ),
        "货箱数": sum(len(sortie["boxes"]) for sortie in sorties) if feasible else float("nan"),
    }
    if not feasible:
        summary.update({
            "A型架次": float("nan"),
            "B型架次": float("nan"),
            "C型架次": float("nan"),
            "最低返航SOC_%": float("nan"),
        })
    return pd.DataFrame(payload_rows), pd.DataFrame([summary])


def main(reserves: tuple[float, ...] = DEFAULT_RESERVES):
    """运行多个返航余量情景并导出对比结果。"""
    o01, services = load_nodes()
    uav_types = load_uav_types()
    boxes = expand_boxes()

    payload_tables = []
    summary_tables = []
    for reserve in reserves:
        if not 0 <= reserve < 1:
            raise ValueError(f"返航安全余量必须位于 [0, 1): {reserve}")
        print(f"正在计算返航安全余量 {reserve:.0%} ...")
        payload_table, summary_table = run_scenario(
            reserve, o01, services, uav_types, boxes
        )
        payload_tables.append(payload_table)
        summary_tables.append(summary_table)

    payload_result = pd.concat(payload_tables, ignore_index=True)
    summary_result = pd.concat(summary_tables, ignore_index=True)

    payload_result["最大安全载荷_kg"] = payload_result["最大安全载荷_kg"].round(2)
    summary_result["总能耗_kWh"] = summary_result["总能耗_kWh"].round(3)
    summary_result["累计时间_s"] = summary_result["累计时间_s"].round(1)
    summary_result["最低返航SOC_%"] = summary_result["最低返航SOC_%"].round(2)

    payload_path = TABLE_DIR / "q1_sensitivity_payload.xlsx"
    summary_path = TABLE_DIR / "q1_sensitivity_summary.xlsx"
    payload_result.to_excel(payload_path, index=False)
    summary_result.to_excel(summary_path, index=False)
    payload_result.to_csv(
        TABLE_DIR / "q1_sensitivity_payload.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_result.to_csv(
        TABLE_DIR / "q1_sensitivity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n返航安全余量敏感性分析结果：")
    print(summary_result.to_string(index=False))
    print(f"\n已写入 {payload_path}")
    print(f"已写入 {summary_path}")
    return payload_result, summary_result


if __name__ == "__main__":
    main()
