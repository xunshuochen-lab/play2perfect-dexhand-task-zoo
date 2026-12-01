"""方柱插墙 · 第 1 课：对称性带来的问题有多大？——只用 numpy 算，不用仿真。

运行：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss1_symmetry.py

回答两个问题：
  1. 方柱插好了，只是转了 90° 或者掉了个头（物理上完全一样），Play 的判据会说误差多少？
  2. 只给一个目标 vs 给"8 个等价目标里最近的那个"，策略平均要把方柱转多少度？
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ss_design import (  # noqa: E402
    FIXED_SIZE, KEYPOINT_CORNERS, KEYPOINT_SCALE, OBJECT_BASE_SIZE, PegDesign, R_GOAL, keypoint_error,
    obs_keypoints, reward_keypoints, rot, symmetries,
)

REPO = Path(r"D:\play2perfect")
TOL_SUCCESS = 0.01 * KEYPOINT_SCALE  # 子目标算到：insertion_success_tolerance 0.01 x keypoint_scale = 15 mm
TOL_RETRACT = 0.005 * KEYPOINT_SCALE  # 撤离成功：retract_success_tolerance 0.005 x 1.5 = 7.5 mm


def check_constants() -> None:
    """ss_design.py 里抄的数，和仓库源码里的一样吗？（直接读源码文本，不用启动 Isaac Sim）"""
    cfg = (REPO / "isaacsimenvs/tasks/play/play_env_cfg.py").read_text(encoding="utf-8")
    obs = (REPO / "isaacsimenvs/tasks/play/utils/obs_utils.py").read_text(encoding="utf-8")

    def num(name):
        return float(re.search(rf"^\s*{name}: float = ([\d.]+)", cfg, re.M).group(1))

    fixed = tuple(float(v) for v in re.search(r"fixed_size: tuple\[float, float, float\] = \(([^)]*)\)", cfg)
                  .group(1).split(","))
    corners = re.search(r"KEYPOINT_CORNERS[^=]*= \(\s*(.*?)\n\)", obs, re.S).group(1)
    corners = np.array(re.findall(r"\((-?1), (-?1), (-?1)\)", corners), dtype=float)
    ok = (np.isclose(num("keypoint_scale"), KEYPOINT_SCALE) and np.isclose(num("object_base_size"), OBJECT_BASE_SIZE)
          and np.allclose(fixed, FIXED_SIZE) and np.array_equal(corners, KEYPOINT_CORNERS))
    print(f"[核对仓库常数] keypoint_scale={num('keypoint_scale')}, object_base_size={num('object_base_size')}, "
          f"fixed_size={fixed}, 4 个角={corners.astype(int).tolist()} -> {'一致' if ok else '不一致，先改 ss_design.py!'}")


def angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """两个姿态之间要转多少度（绕某根轴的最小转角）。"""
    c = (np.trace(R1.T @ R2) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def main() -> None:
    peg = PegDesign()
    check_constants()
    kp_r, kp_o = reward_keypoints(), obs_keypoints(peg)
    print("\n判成功用的关键点（所有物体一样）：沿 x ±{:.1f} cm，y ±{:.1f} cm，z ±{:.1f} cm".format(*(kp_r[0] * 100)))
    print("给策略看的关键点（按方柱尺寸）：  沿 x ±{:.1f} cm，y ±{:.1f} cm，z ±{:.1f} cm".format(*(kp_o[0] * 100)))

    # ---- 问题 1：物理上一模一样的 8 种插法，判据说误差多少？----
    print("\n[问题 1] 方柱插到底，位置完全对，只是换了一种等价的姿态。仓库的判据怎么看？")
    print(f"  （子目标算到要 <= {TOL_SUCCESS * 1000:.1f} mm，撤离成功要 <= {TOL_RETRACT * 1000:.1f} mm）")
    print(f"  {'姿态':18s} {'转角':>6s} {'判成功的误差':>12s} {'观测里的误差':>12s}   判据")
    zero = np.zeros(3)
    for name, g in symmetries():
        R = R_GOAL @ g
        e_r = keypoint_error(kp_r, zero, R, zero, R_GOAL)
        e_o = keypoint_error(kp_o, zero, R, zero, R_GOAL)
        verdict = "算插好" if e_r <= TOL_RETRACT else "算没插好"
        print(f"  {name:18s} {angle_deg(R, R_GOAL):5.0f}° {e_r * 1000:10.1f} mm {e_o * 1000:10.1f} mm   {verdict}")

    # ---- 问题 2：要转多少度？----
    # 目标姿态放到世界坐标里：孔座贴在后墙上（yaw 90°），方柱水平、沿 -y 插进去。
    # 方柱平躺时朝向是随机的（绕竖直轴均匀随机），所以换成两面侧墙（yaw 0° / 180°），统计结果一模一样。
    rng = np.random.default_rng(0)
    R_goal_w = rot("z", 90.0) @ R_GOAL
    goals = [R_goal_w @ g for _, g in symmetries()]
    twist_goals = [R_goal_w @ g for name, g in symmetries() if "掉头" not in name]

    def stats(starts):
        one = np.array([angle_deg(R, R_goal_w) for R in starts])
        four = np.array([min(angle_deg(R, G) for G in twist_goals) for R in starts])
        eight = np.array([min(angle_deg(R, G) for G in goals) for R in starts])
        return one, four, eight

    print("\n[问题 2] 从起始姿态转到目标（水平插进墙上的孔），最少要转多少度？（每种情况 20000 个随机起点）")
    print(f"  {'起始姿态':34s} {'只有 1 个目标':>14s} {'4 个（只算绕轴）':>16s} {'8 个（再加掉头）':>16s}")
    cases = {
        "完全随机（比如已经拿在手里）": [random_rotation(rng) for _ in range(20000)],
        # 方柱平躺在桌上：长边水平，朝向随机（绕竖直轴随机转），哪个面朝下随机（绕长轴转 0/90/180/270°）
        "平躺在桌上（开局掉到桌上以后）": [rot("z", rng.uniform(0, 360)) @ rot("x", 90.0 * rng.integers(4))
                               for _ in range(20000)],
        # 已经对准孔的轴线，只差绕长轴的转角（随机）
        "已经对准孔的轴线，只差绕长轴转": [R_goal_w @ rot("x", rng.uniform(-180, 180)) for _ in range(20000)],
    }
    for name, starts in cases.items():
        cols = [f"{a.mean():5.0f}° / {a.max():3.0f}°" for a in stats(starts)]
        print(f"  {name:30s} " + "".join(f"{c:>17s}" for c in cols))
    print("  （每格：平均 / 最多）")


if __name__ == "__main__":
    main()
