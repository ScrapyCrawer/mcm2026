# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：GitHub Copilot（模型 ChatGPT 5.6 Luna）
# 开发机构/公司：OpenAI    版本颁布日期：2026-07-09
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题二统一入口：运行新版 ALNS 求解并生成结果图。"""

from __future__ import annotations

import argparse

from q2_alns import run
from q2_plot import main as plot_results


def main() -> None:
    parser = argparse.ArgumentParser(description="运行问题二新版 ALNS 求解与绘图")
    parser.add_argument("--iterations", type=int, default=2000, help="ALNS 迭代次数")
    parser.add_argument(
        "--refinement-iterations",
        type=int,
        default=1000,
        help="架次顺序精修次数",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    print(
        f"开始问题二 ALNS：{args.iterations} 次迭代，"
        f"{args.refinement_iterations} 次顺序精修，换电时间为 0 s"
    )
    result = run(
        iterations=args.iterations,
        seed=args.seed,
        refinement_iterations=args.refinement_iterations,
    )
    evaluation = result["evaluation"]
    print(
        "求解完成："
        f"目标值={evaluation['objective']:.4f}，"
        f"架次={evaluation['sorties']}，"
        f"可行={not evaluation['decoded']['infeasibilities']}"
    )

    print("开始生成问题二结果图")
    plot_results()
    print("问题二求解与绘图全部完成")


if __name__ == "__main__":
    main()