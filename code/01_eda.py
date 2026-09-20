"""
01_eda.py —— 数据探索性分析

目标：在动手建模之前，把数据摸清楚，并把结论**出成图**给建模手看。
这一步的产出直接决定建模方向，不要跳过。

    python code/01_eda.py

产出
----
- results/figures/  探索图（给建模手看，不一定是论文用图）
- results/logs/01_eda.log
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.helpers import DATA_RAW, bootstrap, save_table  # noqa: E402
from utils.plot_style import PALETTE, save, setup  # noqa: E402

logger = bootstrap("01_eda")


def load_all():
    """读取赛题原始数据。

    TODO: 按实际文件名与格式改写。
    赛题数据常见形式：xlsx / csv / 多个附件表 / 图片 / 文本。
    注意 data/raw/ 是只读的，不要往里面写。
    """
    raise NotImplementedError("等赛题确定后填写")


def overview(df):
    """数据总览：行列数、字段类型、缺失率、重复行。"""
    # TODO: df.info() / df.describe() / df.isna().mean()
    raise NotImplementedError


def check_quality(df):
    """数据质量：缺失值、异常值、量纲、时间戳连续性。

    这一栏最容易被忽略，却往往是拉开差距的地方 —— 论文里
    「数据预处理」一节就靠这里的内容。
    """
    # TODO: 缺失值的处理策略要写进 notes.md，论文里要交代
    raise NotImplementedError


def explore(df):
    """分布、相关性、时间趋势、分组差异。

    每个发现都出一张图，图是给建模手看的东西 —— 他看到图才能判断
    该用回归还是分类、有没有周期性、要不要做变换。
    """
    # TODO: 直方图 / 箱线图 / 相关热力图 / 时间序列图
    # 用 save(fig, "xx", "名称") 保存，会自动进 results/figures/
    raise NotImplementedError


def main():
    logger.info("开始数据探索")
    setup()

    # TODO: 取消注释并填写
    # df = load_all()
    # overview(df)
    # check_quality(df)
    # explore(df)

    logger.info("数据探索完成")


if __name__ == "__main__":
    main()
