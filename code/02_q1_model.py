"""
02_q1_model.py —— 问题一模型

    python code/02_q1_model.py

建模思路以 docs/notes.md 为准（建模手写的），本脚本负责实现与求解。

产出
----
- results/figures/  问题一相关图
- results/tables/   问题一相关表
- results/logs/02_q1_model.log
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.helpers import bootstrap, load_processed, save_table, timer  # noqa: E402
from utils.plot_style import PALETTE, save, setup  # noqa: E402

logger = bootstrap("02_q1_model")


def build_model(data):
    """建立问题一的数学模型。

    TODO: 把 docs/notes.md 里的思路翻译成代码。
    写完先别急着优化，先让模型能跑通、出个数 —— 4 天赛程里
    「能跑的粗糙模型」远好过「跑不通的完美模型」。
    """
    raise NotImplementedError


def solve(model):
    """求解。

    TODO: 求解前先估一下规模 —— 变量多少个、约束多少条。
    规模大就先用小规模算例验证正确性，再上全量。
    """
    raise NotImplementedError


def validate(result, data):
    """结果合理性检验。

    TODO: 不要跳过。论文的「模型检验」一节就靠这里的产出。
    常用手法：与已知结论对比、量纲检查、边界条件验证、
    用另一套方法交叉验证。
    """
    raise NotImplementedError


def main():
    logger.info("问题一：开始")
    setup()
    data = load_processed("q1_input.csv")   # TODO: 改成实际文件名

    with timer("问题一求解"):
        pass  # TODO: model = build_model(data); result = solve(model)

    # TODO: validate(result, data)
    # TODO: save_table(结果表, "3_1", "问题一结果")
    # TODO: save(fig, "3_1", "问题一图示")

    logger.info("问题一：完成")


if __name__ == "__main__":
    main()
