# 第一问 QGIS 三维场景数据

加载顺序建议：

1. `镇龙乡及周边30米DEM.tif`：DEM 地形底图。
2. `q1_nodes_3d.geojson`：O01 与 15 个服务区三维点。
3. `q1_routes_3d.geojson`：去程和回程三维航线，含巡航高度属性。
4. `q1_service_routes_3d.geojson`：每个服务区一条汇总航线，适合按载荷属性渲染。

所有矢量坐标为 EPSG:4326，经度、纬度和 Z 高程单位分别为度、度和米。
QGIS 中打开 View -> 3D Map Views，在 Terrain 中选择 DEM 图层；
航线图层可在 3D 符号化中使用几何 Z 值，或用 `cruise_alt_m` 做高度属性。
