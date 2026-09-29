# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""导出第一问的 QGIS 三维场景数据。"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q1_data import load_nodes
from q1_energy import max_safe_payload, segment_geometry
from q1_data import load_uav_types

QGIS_DIR = PROJECT_ROOT / "qgz"
DEM_TIF = (
    PROJECT_ROOT
    / "data/raw/镇龙乡地理空间数据/镇龙乡及周边地理数据"
    / "数字高程数据（DEM）/镇龙乡及周边30米DEM.tif"
)
# 实际目录名含中文“数字高程模型数据（DEM）”。
DEM_TIF = (
    PROJECT_ROOT
    / "data/raw/镇龙乡地理空间数据/镇龙乡及周边地理数据"
    / "数字高程模型数据（DEM）/镇龙乡及周边30米DEM.tif"
)
PAYLOAD_TABLE = PROJECT_ROOT / "results/tables/q1_max_safe_payload.xlsx"


def feature_collection(features: list[dict]) -> dict:
    return {
        "type": "FeatureCollection",
        "name": "CPMCM_问题一",
        "crs": {"type": "name", "properties": {"name": "EPSG:4326"}},
        "features": features,
    }


def write_geojson(path: Path, features: list[dict]) -> None:
    path.write_text(
        json.dumps(feature_collection(features), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    QGIS_DIR.mkdir(parents=True, exist_ok=True)
    o01, services = load_nodes()
    uav_types = load_uav_types()
    payload = pd.read_excel(PAYLOAD_TABLE)

    node_features = [{
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [o01["lon"], o01["lat"], o01["alt"]],
        },
        "properties": {
            "id": o01["id"],
            "name": o01["name"],
            "node_type": "调度中心",
            "alt_m": o01["alt"],
        },
    }]
    for service in services:
        node_features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [service["lon"], service["lat"], service["alt"]],
            },
            "properties": {
                "id": service["id"],
                "name": service["name"],
                "node_type": "服务区",
                "alt_m": service["alt"],
                "population": service["pop"],
            },
        })
    write_geojson(QGIS_DIR / "q1_nodes_3d.geojson", node_features)

    route_features = []
    for service in services:
        geometry = segment_geometry(o01, service)
        payload_rows = payload[payload["服务区"] == service["id"]]
        safe_by_type = {
            row["机型"]: float(row["最大安全载荷_kg"])
            for _, row in payload_rows.iterrows()
        }
        for direction, coordinates in (
            (
                "去程",
                [
                    [o01["lon"], o01["lat"], o01["alt"]],
                    [o01["lon"], o01["lat"], geometry["cruise_alt"]],
                    [service["lon"], service["lat"], geometry["cruise_alt"]],
                    [service["lon"], service["lat"], service["alt"] + 30.0],
                ],
            ),
            (
                "回程",
                [
                    [service["lon"], service["lat"], service["alt"] + 30.0],
                    [service["lon"], service["lat"], geometry["cruise_alt"]],
                    [o01["lon"], o01["lat"], geometry["cruise_alt"]],
                    [o01["lon"], o01["lat"], o01["alt"]],
                ],
            ),
        ):
            route_features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coordinates},
                "properties": {
                    "service_id": service["id"],
                    "direction": direction,
                    "distance_m": round(geometry["d_horiz"], 2),
                    "cruise_alt_m": round(geometry["cruise_alt"], 2),
                    "climb_go_m": round(geometry["climb_go"], 2),
                    "desc_go_m": round(geometry["desc_go"], 2),
                    "safe_payload_A_kg": safe_by_type.get("A"),
                    "safe_payload_B_kg": safe_by_type.get("B"),
                    "safe_payload_C_kg": safe_by_type.get("C"),
                },
            })
    write_geojson(QGIS_DIR / "q1_routes_3d.geojson", route_features)

    route_summary = []
    for service in services:
        geometry = segment_geometry(o01, service)
        rows = payload[payload["服务区"] == service["id"]]
        properties = {
            "service_id": service["id"],
            "distance_m": round(geometry["d_horiz"], 2),
            "cruise_alt_m": round(geometry["cruise_alt"], 2),
        }
        for _, row in rows.iterrows():
            properties[f"safe_payload_{row['机型']}_kg"] = round(
                float(row["最大安全载荷_kg"]), 2
            )
        route_summary.append({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [
                    [o01["lon"], o01["lat"], o01["alt"]],
                    [service["lon"], service["lat"], geometry["cruise_alt"]],
                ],
            },
            "properties": properties,
        })
    write_geojson(QGIS_DIR / "q1_service_routes_3d.geojson", route_summary)

    if DEM_TIF.exists():
        shutil.copy2(DEM_TIF, QGIS_DIR / DEM_TIF.name)
    else:
        print(f"警告：未找到 DEM GeoTIFF：{DEM_TIF}")

    (QGIS_DIR / "README.md").write_text(
        """# 第一问 QGIS 三维场景数据

加载顺序建议：

1. `镇龙乡及周边30米DEM.tif`：DEM 地形底图。
2. `q1_nodes_3d.geojson`：O01 与 15 个服务区三维点。
3. `q1_routes_3d.geojson`：去程和回程三维航线，含巡航高度属性。
4. `q1_service_routes_3d.geojson`：每个服务区一条汇总航线，适合按载荷属性渲染。

所有矢量坐标为 EPSG:4326，经度、纬度和 Z 高程单位分别为度、度和米。
QGIS 中打开 View -> 3D Map Views，在 Terrain 中选择 DEM 图层；
航线图层可在 3D 符号化中使用几何 Z 值，或用 `cruise_alt_m` 做高度属性。
""",
        encoding="utf-8",
    )
    print(f"已导出 QGIS 数据到：{QGIS_DIR}")


if __name__ == "__main__":
    main()