# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09

"""
公共工具函数 —— 各编号脚本共用

包含：路径常量、随机种子、计时、存表、日志。
绘图样式与图片保存见同目录的 ``plot_style.py``。

用法
----
    from utils.helpers import save_table, timer, get_logger, set_seed

依赖
----
``save_table`` 导出 markdown 需要 ``tabulate``；未安装时会自动回退为
代码块格式，不会报错。要拿到漂亮的表格：

    conda install -c conda-forge tabulate
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

# 注意：pandas 是**延迟导入**的，不在模块顶层 import。
# 这样即使 pandas 没装，本模块也能被导入 —— 否则 00_setup.py 会在
# 报告「pandas 缺失」之前就先崩溃，环境检查就失去意义了。

# ---------------------------------------------------------------- 路径
#
# 本文件位于 code/utils/，上溯两层即项目根。

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW       = PROJECT_ROOT / "data" / "raw"        # 赛题原始数据（只读！）
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"  # 代码生成的清洗后数据
RESULTS        = PROJECT_ROOT / "results"
FIGURES        = RESULTS / "figures"                  # 论文用图
TABLES         = RESULTS / "tables"                   # 论文用表
LOGS           = RESULTS / "logs"                     # 运行日志

# 确保输出目录存在（缺失时自动创建，避免脚本中途报错）
for _d in (DATA_PROCESSED, FIGURES, TABLES, LOGS):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 可复现

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """固定所有随机源。

    论文写作要求结果可复现，**任何含随机的脚本开头都必须调用**。
    用 ``numpy.random.default_rng(SEED)`` 时把 ``set_seed()`` 的返回值传进去。
    """
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    return None


def rng(seed: int = SEED):
    """返回固定种子的 numpy 随机数生成器（推荐用法）。"""
    import numpy as np

    return np.random.default_rng(seed)


# ---------------------------------------------------------------- 计时


@contextmanager
def timer(label: str = "任务"):
    """计时上下文管理器，结束时打印耗时。

        with timer("问题一求解"):
            solve()
        # → [计时] 问题一求解 耗时 12.34 秒
    """
    t0 = time.perf_counter()
    yield
    print(f"[计时] {label} 耗时 {time.perf_counter() - t0:.2f} 秒")


# ---------------------------------------------------------------- 日志


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """创建同时输出到控制台和 ``results/logs/<name>.log`` 的日志器。

    4 天赛程里一定会出现「昨晚那个结果是怎么跑出来的」这类问题，
    日志是唯一能回答它的东西。
    """
    logger = logging.getLogger(name)
    if logger.handlers:          # 避免重复添加 handler
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                            datefmt="%H:%M:%S")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = logging.FileHandler(LOGS / f"{name}.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger


# ---------------------------------------------------------------- 存表


def save_table(df: pd.DataFrame, number: str, name: str,
               float_fmt: str = "%.4f", index: bool = False) -> list[Path]:
    """保存表格到 ``results/tables/``，同时输出 csv 与 markdown 两份。

    论文手需要能直接复制粘贴的表格，不该为了看一眼数据去开 Excel；
    你之后复现也需要机器可读的 csv。两份都出。

    Parameters
    ----------
    df : pd.DataFrame
    number : str
        论文正文中的表号，如 ``"3_1"`` 对应「表 3-1」。
    name : str
        表格内容简述，如 ``"各方案权重对比"``。
    float_fmt : str
        浮点格式。统一位数，避免论文里小数位参差不齐。

    Returns
    -------
    list[Path]
        实际写出的文件路径。
    """
    written = []

    csv_path = TABLES / f"tab_{number}_{name}.csv"
    df.to_csv(csv_path, index=index, float_format=float_fmt, encoding="utf-8-sig")
    written.append(csv_path)

    md_path = TABLES / f"tab_{number}_{name}.md"
    try:
        md_text = df.to_markdown(index=index, floatfmt=".4f")
    except ImportError:
        # 未装 tabulate：回退为代码块，内容依然完整可读
        md_text = "```\n" + df.to_csv(index=index, float_format=float_fmt) + "```\n"
    md_path.write_text(md_text, encoding="utf-8")
    written.append(md_path)

    for p in written:
        print(f"  已保存  {p.relative_to(PROJECT_ROOT)}")
    return written


def load_processed(name: str, **kwargs) -> pd.DataFrame:
    """从 ``data/processed/`` 读取数据。"""
    import pandas as pd

    return pd.read_csv(DATA_PROCESSED / name, **kwargs)


def load_raw(name: str, **kwargs) -> pd.DataFrame:
    """从 ``data/raw/`` 读取赛题原始数据（只读，不要往这里写）。"""
    import pandas as pd

    return pd.read_csv(DATA_RAW / name, **kwargs)


# ---------------------------------------------------------------- 脚本入口模板


def bootstrap(script_name: str):
    """编号脚本的通用开头：修好 import 路径 + 返回日志器 + 固定随机种子。

        logger = bootstrap("02_q1_model")
        logger.info("开始求解问题一")
    """
    # 让 `from utils.xxx import ...` 在直接运行脚本时也能工作
    code_dir = Path(__file__).resolve().parent.parent
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))

    set_seed()
    return get_logger(script_name)
