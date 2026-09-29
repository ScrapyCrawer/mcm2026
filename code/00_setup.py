# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""
00_setup.py —— 环境检查 / 公共配置 / 路径定义

每次开工前跑一遍，确认包齐、路径对、中文不乱码。

    python code/00_setup.py

全部通过时退出码为 0，缺必需包时为 1（方便接到别的流程里）。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 让 `from utils.xxx import ...` 在直接运行本脚本时也能工作
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.helpers import (DATA_PROCESSED, DATA_RAW, FIGURES, LOGS,  # noqa: E402
                           PROJECT_ROOT, TABLES)

# {import 名: (conda 包名, 说明)}
# 两者不一定相同！sklearn 的 conda 包名是 scikit-learn，
# 写成 conda install sklearn 会直接装不上。
REQUIRED = {
    "numpy":      ("numpy",        "数值计算"),
    "scipy":      ("scipy",        "优化 / 插值 / 统计"),
    "pandas":     ("pandas",       "数据处理"),
    "matplotlib": ("matplotlib",   "绘图"),
    "sklearn":    ("scikit-learn", "机器学习"),
    "openpyxl":   ("openpyxl",     "读写 Excel（赛题数据常是 xlsx）"),
}

# 按需 —— 缺了不报错，用到再装
OPTIONAL = {
    "statsmodels": ("statsmodels", "统计建模 / 时间序列"),
    "networkx":    ("networkx",    "图论"),
    "sympy":       ("sympy",       "符号计算"),
    "pulp":        ("pulp",        "线性 / 整数规划"),
    "cvxpy":       ("cvxpy",       "凸优化"),
    "tabulate":    ("tabulate",    "表格导出 markdown"),
    "seaborn":     ("seaborn",     "统计绘图"),
}


def check_packages() -> list[str]:
    """检查包是否可导入，返回缺失的必需包列表。"""
    import importlib

    print("=" * 56)
    print("依赖包")
    print("=" * 56)

    missing = []
    for mod, (pkg, desc) in REQUIRED.items():
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "?")
            print(f"  [OK]   {mod:<14} {ver:<12} {desc}")
        except ImportError:
            print(f"  [缺失] {mod:<14} {'':<12} {desc}")
            missing.append(pkg)      # 收集 conda 包名，用于拼安装命令

    print("\n按需包：")
    for mod, (pkg, desc) in OPTIONAL.items():
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "?")
            print(f"  [OK]   {mod:<14} {ver:<12} {desc}")
        except ImportError:
            print(f"  [--]   {mod:<14} {'':<12} {desc}")

    return missing


def check_dirs() -> None:
    """确认所有输出目录存在。"""
    print("\n" + "=" * 56)
    print("目录")
    print("=" * 56)

    for label, path in [
        ("项目根",       PROJECT_ROOT),
        ("原始数据(只读)", DATA_RAW),
        ("清洗后数据",    DATA_PROCESSED),
        ("论文用图",      FIGURES),
        ("论文用表",      TABLES),
        ("运行日志",      LOGS),
    ]:
        mark = "OK  " if path.exists() else "缺失"
        rel = path.relative_to(PROJECT_ROOT) if path != PROJECT_ROOT else "."
        print(f"  [{mark}] {label:<14} {rel}")


def check_fonts() -> bool:
    """确认 matplotlib 能找到中文字体。出图中文变方块是数模最常见的翻车点。"""
    print("\n" + "=" * 56)
    print("中文字体")
    print("=" * 56)

    # 延迟导入：matplotlib 未装时也要能走到这里，报告问题而不是崩溃
    try:
        from matplotlib import font_manager as fm
        from utils.plot_style import CJK_FONTS
    except ImportError as exc:
        print(f"  [!!]   无法检查：{exc}")
        print("  请先安装 numpy 与 matplotlib。")
        return False

    available = {f.name for f in fm.fontManager.ttflist}
    for name in CJK_FONTS:
        if name in available:
            print(f"  [OK]   命中：{name}")
            print(f"\n  中文字体正常，出图不会出现方块。")
            return True

    print("  [!!]   未找到任何可用中文字体，出图中文会显示为方块。")
    print(f"  已尝试：{', '.join(CJK_FONTS)}")
    print("  建议：conda install -c conda-forge fonts-anaconda")
    return False


def main() -> int:
    print(f"\n项目根目录：{PROJECT_ROOT}\n")

    missing = check_packages()
    check_dirs()
    font_ok = check_fonts()

    print("\n" + "=" * 56)
    if missing:
        print(f"缺少必需包：{', '.join(missing)}")
        print("安装（conda，不要用 pip）：")
        print(f"  conda install -c conda-forge {' '.join(missing)}")
        return 1

    print("环境检查全部通过，可以开工。")
    if not font_ok:
        print("（但中文字体有问题，出图前务必解决）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
