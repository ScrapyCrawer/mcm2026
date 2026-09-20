"""
05_sensitivity.py —— 灵敏度分析与稳健性检验

这是**拉开差距**的一节。多数队伍的模型本身差不多，差别在于
有没有证明自己的结论是稳的。

    python code/05_sensitivity.py

两件事不要混
------------
灵敏度分析：固定其他条件，扰动某个参数，看结果变化幅度
            → 回答「哪个参数最关键」
稳健性检验：改变方法/数据/假设，看结论是否依然成立
            → 回答「结论是不是碰巧得到的」

产出
----
- results/figures/  灵敏度曲线、龙卷风图
- results/tables/   灵敏度系数表
- results/logs/05_sensitivity.log
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.helpers import bootstrap, save_table, timer  # noqa: E402
from utils.plot_style import PALETTE, save, setup  # noqa: E402

logger = bootstrap("05_sensitivity")

# 待扰动的参数：{参数名: 基准值}
# TODO: 从模型里挑出真正有实际含义的参数（物理量、权重、增长率……）
# 不要扰动那些只是为了凑数设的系数 —— 论文里说不通
PARAMS = {}


def perturb(param: str, baseline, ratio: float = 0.1, n: int = 11):
    """让参数在基准值 ±ratio 范围内等距取值。

    TODO: 返回参数序列
    """
    raise NotImplementedError


def analyze():
    """逐个参数扰动，记录目标值的变化。

    TODO: 结果整理成表：参数 | 变化范围 | 目标值范围 | 敏感度
    敏感度建议用无量纲的形式（如弹性系数），便于跨参数比较。
    """
    raise NotImplementedError


def tornado():
    """画龙卷风图：把所有参数的敏感度横向排列，一眼看出主次。

    TODO: 这是论文里最讨喜的一张图，值得花时间调好
    """
    raise NotImplementedError


def robustness():
    """稳健性检验。

    TODO: 换一种方法或换一组合理假设重跑，看结论是否一致。
    如果不一致，**这本身就是有价值的发现** —— 说明结论依赖某个
    前提条件，论文里写清楚反而显得严谨。
    """
    raise NotImplementedError


def main():
    logger.info("灵敏度分析：开始")
    setup()

    with timer("灵敏度分析"):
        pass  # TODO: analyze() / tornado() / robustness()

    logger.info("灵敏度分析：完成")


if __name__ == "__main__":
    main()
