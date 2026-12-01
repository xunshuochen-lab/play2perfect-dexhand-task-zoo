"""方柱插墙 · 第 6 课：失败集中在墙上哪个位置？（只读评估结果，不启动 Isaac Sim，几秒钟）

运行：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss6_where_fails.py --tag R3_ep1125_on_ch0

读 logs\\ss4_results_sym8_<tag>.json 里每一局的记录（ss4_eval.py 第 6 课起会存），
按墙分开，把孔座的位置（沿墙方向 x 3 段，高度 x 3 段）切成 9 格，打印每格的整个任务成功率。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WALLS = ["后墙", "x- 侧墙", "x+ 侧墙"]
ALONG = {0: (0, "x"), 1: (1, "y"), 2: (1, "y")}  # 沿墙方向用孔座位置的哪个分量
RANGES = {0: (-0.15, 0.15), 1: (-0.05, 0.15), 2: (-0.05, 0.15)}
HEIGHT = (0.22, 0.42)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    r = json.loads((HERE / "logs" / f"ss4_results_sym8_{args.tag}.json").read_text(encoding="utf-8"))
    pe = r["per_env"]
    valid = np.array(pe["valid"], bool)
    slot = np.array(pe["slot"])
    hole = np.array(pe["hole"])
    ok = np.array(pe["retract"], bool)
    off = np.array(pe["stuck_tip_off_mm"])
    stuck = (np.array(pe["succ"]) == 1) & valid
    print(f"{args.tag}：整个任务成功 {ok[valid].mean() * 100:.1f}%（{valid.sum()} 局）")
    for w, name in enumerate(WALLS):
        m = valid & (slot == w)
        comp, cname = ALONG[w]
        lo, hi = RANGES[w]
        a_edges = np.linspace(lo, hi, 4)
        h_edges = np.linspace(*HEIGHT, 4)
        print(f"\n{name}（{m.sum()} 局，成功 {ok[m].mean() * 100:.0f}%）：成功率 / 局数；行 = 离桌面高度，列 = 沿墙 {cname}")
        print("    高度 \\ " + cname + "  " + "".join(f"{a_edges[j]:+.2f}~{a_edges[j + 1]:+.2f}  " for j in range(3)))
        for i in reversed(range(3)):
            cells = []
            for j in range(3):
                c = m & (hole[:, comp] >= a_edges[j]) & (hole[:, comp] <= a_edges[j + 1]) \
                    & (hole[:, 2] >= h_edges[i]) & (hole[:, 2] <= h_edges[i + 1])
                cells.append(f"{ok[c].mean() * 100:5.0f}% / {c.sum():3d}  " if c.sum() else "      -       ")
            print(f"    {h_edges[i]:.2f}~{h_edges[i + 1]:.2f}  " + "".join(cells))
        s = stuck & (slot == w)
        if s.any():
            print(f"    卡在孔口的 {s.sum()} 局：端头偏离孔轴 中位数 {np.median(off[s]):.1f} mm（四分位 "
                  f"{np.percentile(off[s], 25):.1f}~{np.percentile(off[s], 75):.1f}）")


if __name__ == "__main__":
    main()
