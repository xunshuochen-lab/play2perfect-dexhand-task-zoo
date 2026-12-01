"""方柱插墙 · 第 2 课（上）：撤离门槛定多大？——"插进去就算"，换成判据里的一个数。

运行（viewer 环境，MuJoCo，不用显卡，约 1 分钟）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss2_retract_threshold.py

做法：用第 1 课的"硬手"把方柱推到不同的深度就停手、松手，2 秒后看：
  - 方柱还在不在孔里、内端还剩多深；
  - 判据误差（按最近的等价目标量，第 3 课的补丁就是这么量的）。
再看几个候选门槛，各自把哪些深度算成"插进去了"。
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ss1_preview_mujoco as S  # noqa: E402
from ss_design import KEYPOINT_SCALE, PegDesign, PlaqueDesign, WallsDesign, rot  # noqa: E402

CANDIDATES_MM = (7.5, 15.0, 22.5, 30.0)  # retract_success_tolerance = 0.005 / 0.01 / 0.015 / 0.02（再乘 1.5）


def main() -> None:
    peg, plaque, walls = PegDesign(), PlaqueDesign(), WallsDesign()
    print(f"孔深 {plaque.hole_depth * 100:.0f} cm，每边间隙 {plaque.clearance * 1000:.1f} mm。"
          "硬手推到某个深度停手、松手，2 秒后：")
    head = "".join(f"{f'≤{c:g}mm':>9s}" for c in CANDIDATES_MM)
    print(f"  {'推到':>8s} {'拿着时误差':>10s} {'松手后还剩':>10s} {'下垂':>6s} {'还在孔里':>8s} {'判据误差':>9s}   {head}")
    rows = []
    for push_to in (None, 0.045, 0.04, 0.035, 0.03, 0.025, 0.02, 0.015, 0.01):
        r = S.run_push(peg, plaque, walls, rot("x", 0), 0.0, push_to=push_to)
        label = "插到底" if push_to is None else f"{push_to * 100:.1f} cm"
        ok = "".join(f"{('过' if r['still_in'] and r['e8'] * 1000 <= c else '-'):>9s}" for c in CANDIDATES_MM)
        print(f"  {label:>8s} {r['held_e8'] * 1000:8.1f} mm {r['depth_after'] * 100:8.1f} cm {r['sag_deg']:5.1f}°"
              f" {'是' if r['still_in'] else '否':>7s} {r['e8'] * 1000:7.1f} mm   {ok}")
        rows.append((label, r))
    print("\n（'过' = 方柱还在孔里，而且误差在门槛以内。门槛 = retract_success_tolerance x "
          f"{KEYPOINT_SCALE}，比如 0.01 x 1.5 = 15 mm）")


if __name__ == "__main__":
    main()
