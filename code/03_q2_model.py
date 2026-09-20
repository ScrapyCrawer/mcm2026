"""
03_q2_model.py —— 问题二模型

    python code/03_q2_model.py

问题二通常要沿用问题一的结论或数据，先把问题一跑通再动这里。

产出
----
- results/figures/  问题二相关图
- results/tables/   问题二相关表
- results/logs/03_q2_model.log
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.helpers import bootstrap, load_processed, save_table, timer  # noqa: E402
from utils.plot_style import PALETTE, save, setup  # noqa: E402

logger = bootstrap("03_q2_model")


def build_model(data, q1_result=None):
    """建立问题二的数学模型。

    TODO: 若问题二建立在问题一之上，考虑把问题一的代码抽成函数复用，
    不要在两个文件里各写一遍 —— 后面改参数时会漏改一处。
    """
    raise NotImplementedError


def solve(model):
    """求解。"""
    raise NotImplementedError


def validate(result, data):
    """结果合理性检验。"""
    raise NotImplementedError


def main():
    logger.info("问题二：开始")
    setup()
    data = load_processed("q2_input.csv")   # TODO: 改成实际文件名

    with timer("问题二求解"):
        pass  # TODO

    logger.info("问题二：完成")


if __name__ == "__main__":
    main()
