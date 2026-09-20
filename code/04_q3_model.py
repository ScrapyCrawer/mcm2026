"""
04_q3_model.py —— 问题三模型

    python code/04_q3_model.py

产出
----
- results/figures/  问题三相关图
- results/tables/   问题三相关表
- results/logs/04_q3_model.log
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.helpers import bootstrap, load_processed, save_table, timer  # noqa: E402
from utils.plot_style import PALETTE, save, setup  # noqa: E402

logger = bootstrap("04_q3_model")


def build_model(data, prior_results=None):
    """建立问题三的数学模型。

    TODO: 问题三常是开放性的（如提建议、给方案），此时重点不是
    模型多复杂，而是**论证扎实** —— 每个建议都要有数据支撑，
    并说明它的适用边界。
    """
    raise NotImplementedError


def solve(model):
    """求解。"""
    raise NotImplementedError


def validate(result, data):
    """结果合理性检验。"""
    raise NotImplementedError


def main():
    logger.info("问题三：开始")
    setup()
    data = load_processed("q3_input.csv")   # TODO: 改成实际文件名

    with timer("问题三求解"):
        pass  # TODO

    logger.info("问题三：完成")


if __name__ == "__main__":
    main()
