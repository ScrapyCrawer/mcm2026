# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""问题一 DEM 图：高程分布与航线地形剖面。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q1_data import load_nodes
from q1_energy import haversine_m, segment_geometry
from utils.dem_utils import _load, elev_at
from utils.plot_style import PALETTE, INK, save, setup


def _profile(origin: dict, service: dict, n_sample: int = 200) -> dict:
    """生成一条航线的像元高程散点、采样线和巡航高度。"""
    dem = _load()
    lons = np.linspace(origin["lon"], service["lon"], n_sample)
    lats = np.linspace(origin["lat"], service["lat"], n_sample)
    distances = np.array([
        haversine_m(origin["lon"], origin["lat"], lon, lat)
        for lon, lat in zip(lons, lats)
    ])
    sampled = np.array([elev_at(lon, lat) for lon, lat in zip(lons, lats)])

    cols = np.rint(np.interp(lons, dem["lon"], np.arange(len(dem["lon"])))).astype(int)
    if dem["lat"][0] > dem["lat"][-1]:
        rows = np.rint(np.interp(
            lats, dem["lat"][::-1], np.arange(len(dem["lat"]))[::-1]
        )).astype(int)
    else:
        rows = np.rint(np.interp(
            lats, dem["lat"], np.arange(len(dem["lat"]))
        )).astype(int)
    rows = np.clip(rows, 0, len(dem["lat"]) - 1)
    cols = np.clip(cols, 0, len(dem["lon"]) - 1)
    raw = dem["z"][rows, cols]
    valid = np.isfinite(raw)

    return {
        "distance": distances,
        "raw_distance": distances[valid],
        "raw": raw[valid],
        "sampled": sampled,
        "cruise_alt": segment_geometry(origin, service)["cruise_alt"],
    }


def plot_elevation_distribution() -> None:
    """绘制 DEM 有效像元数量关于高程的分布。"""
    dem = _load()
    elevations = dem["z"][np.isfinite(dem["z"])]

    setup(base_fontsize=10.5, style="paper")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    counts, bins, _ = ax.hist(
        elevations,
        bins=30,
        color=PALETTE[0],
        alpha=0.88,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.axvline(
        np.mean(elevations),
        color=PALETTE[1],
        linestyle="--",
        linewidth=1.6,
        label=f"均值 {np.mean(elevations):.1f} m",
    )
    ax.set_xlabel("高程（m）")
    ax.set_ylabel("像元数量")
    ax.set_title("DEM 有效像元数量的高程分布")
    ax.legend(frameon=False)
    ax.text(
        0.99,
        0.97,
        f"有效像元：{len(elevations):,}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=INK["secondary"],
    )
    fig.tight_layout()
    save(fig, "1_2", "DEM像元高程分布")
    plt.close(fig)


def plot_route_profiles() -> None:
    """绘制 O01 至各服务区的地形与计划巡航海拔剖面。"""
    origin, services = load_nodes()
    profiles = [(service, _profile(origin, service)) for service in services]

    setup(base_fontsize=8.5, style="paper")
    fig, axes = plt.subplots(3, 5, figsize=(12.5, 7.2), sharey=True)
    for ax, (service, profile) in zip(axes.flat, profiles):
        ax.scatter(
            profile["raw_distance"] / 1000,
            profile["raw"],
            s=7,
            color=INK["secondary"],
            alpha=0.55,
            label="原始像元高程",
        )
        ax.plot(
            profile["distance"] / 1000,
            profile["sampled"],
            color=PALETTE[0],
            linewidth=1.4,
            label="采样线",
        )
        ax.axhline(
            profile["cruise_alt"],
            color=PALETTE[1],
            linestyle="--",
            linewidth=1.3,
            label="计划巡航海拔",
        )
        ax.set_title(service["id"])
        ax.set_xlabel("水平距离（km）")
        ax.grid(axis="x", visible=False)

    for ax in axes[:, 0]:
        ax.set_ylabel("高程（m）")
    axes[0, 0].legend(loc="upper left", fontsize=7, frameon=False)
    fig.suptitle("各服务区航线地形剖面与计划巡航海拔", y=1.01)
    fig.tight_layout()
    save(fig, "1_3", "航线地形剖面与计划巡航海拔")
    plt.close(fig)


def main() -> None:
    plot_elevation_distribution()
    plot_route_profiles()


if __name__ == "__main__":
    main()