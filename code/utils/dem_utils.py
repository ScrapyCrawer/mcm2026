# -*- coding: utf-8 -*-
"""DEM 读取与航段最高地面高程"""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import map_coordinates

DEM_PATH = Path("./data/raw/镇龙乡地理空间数据/镇龙乡及周边地理数据/数字高程模型数据（DEM）/镇龙乡及周边30米DEM.mat")

_dem = None


def _load():
    global _dem
    if _dem is not None:
        return _dem
    mat = loadmat(str(DEM_PATH))
    dem = np.array(mat["dem"], dtype=np.float64)
    lat = np.array(mat["latitude"]).ravel()
    lon = np.array(mat["longitude"]).ravel()
    nodata = float(np.array(mat["nodata"]).ravel()[0])
    dem[dem == nodata] = np.nan
    _dem = {"z": dem, "lat": lat, "lon": lon}
    return _dem


def elev_at(lon, lat):
    """双线性插值取一点高程"""
    d = _load()
    # lat 行、lon 列；假设 lat 递减或递增都处理
    lon_grid = d["lon"]
    lat_grid = d["lat"]
    col = np.interp(lon, lon_grid, np.arange(len(lon_grid)))
    # lat 可能从北到南递减
    if lat_grid[0] > lat_grid[-1]:
        row = np.interp(lat, lat_grid[::-1], np.arange(len(lat_grid))[::-1])
    else:
        row = np.interp(lat, lat_grid, np.arange(len(lat_grid)))
    val = map_coordinates(d["z"], [[row], [col]], order=1, mode="nearest")[0]
    return float(val)


def max_elev_along(lon1, lat1, lon2, lat2, n=50):
    """航段上采样 n 点，取最大地面高程"""
    lons = np.linspace(lon1, lon2, n)
    lats = np.linspace(lat1, lat2, n)
    zs = [elev_at(lo, la) for lo, la in zip(lons, lats)]
    return float(np.nanmax(zs))