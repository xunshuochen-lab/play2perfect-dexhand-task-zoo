"""方柱插墙 · 第 6 课：检查"横向对准"奖励补丁量的东西对不对。（约 1.5 分钟）

运行（Isaac Sim 环境，要显卡）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss6_lateral_check.py

做法：把目标设成"插好位"（最后一个子目标），把方柱直接摆到插好位附近，横向挪开已知的距离、
或者让长轴歪一个已知的角度，看补丁算出来的"端头偏离孔轴"是不是和手算的一样。
8 个等价姿态各试一遍（方柱掉头以后，"往孔里那一端"换成了另一端）。
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

if not sys.flags.utf8_mode:
    import subprocess

    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\play2perfect")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

TASK_ID = "Isaacsimenvs-ShapeSorter-Direct-v0"
# (横向 y mm, 横向 z mm, 绕 z 歪多少度)；端头到中心 6 cm，歪 θ 端头横向挪 60 mm x sin θ
CASES = [(0, 0, 0), (2, 0, 0), (0, -3, 0), (3, 4, 0), (0, 0, 2.0), (1, 0, -3.0)]


def main() -> None:
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    app = AppLauncher(la).app

    import torch
    from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul

    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import _instantiate_env, _load_env_cfg
    from ss_design import PegDesign, PlaqueDesign, insert_pose, mat_to_quat_wxyz

    cfg = _load_env_cfg(TASK_ID)
    S = 8
    N = S * len(CASES)
    cfg.scene.num_envs = N
    cfg.precise_assembly.insertion_lateral_reward_scale = 2000.0
    cfg.precise_assembly.insertion_tip_dist = PegDesign().length / 2
    env = _instantiate_env(TASK_ID, cfg)
    env.reset()
    dev, o = env.device, env.scene.env_origins
    peg, plaque = PegDesign(), PlaqueDesign()
    p_ins, R_ins = insert_pose(peg, plaque)

    env._successes[:] = 1  # 最后一个子目标：插好位
    env._write_goal_pose(torch.arange(N, device=dev))
    sym = env._goal_sym_quats
    idx = torch.arange(N, device=dev)
    member, case = idx % S, idx // S
    off = torch.tensor([[0.0, c[0] / 1000, c[1] / 1000] for c in CASES], device=dev)[case]
    tilt = torch.tensor([math.radians(c[2]) for c in CASES], device=dev)[case]
    z = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3)
    q_loc = quat_mul(quat_from_angle_axis(tilt, z),  # 在孔座坐标系里绕 z 歪一下（转轴过方柱中心）
                     quat_mul(torch.tensor(mat_to_quat_wxyz(R_ins), dtype=torch.float32, device=dev).expand(N, 4),
                              sym[member]))
    p_loc = torch.tensor(p_ins, dtype=torch.float32, device=dev).expand(N, 3) + off
    hq = env.hole_quat_wxyz
    env.object.write_root_pose_to_sim(torch.cat([o + env.hole_pos + quat_apply(hq, p_loc), quat_mul(hq, q_loc)], -1))
    env._update_symmetric_goal(None, free=True)
    lat, active = env._insertion_lateral()

    half = peg.length / 2
    print(f"[ss6] 端头到中心 {half * 100:.0f} cm；8 个等价姿态各一套桌子；补丁算的 vs 手算的（mm）", flush=True)
    for ci, (dy, dz, deg) in enumerate(CASES):
        m = case == ci
        # 手算：方柱中心横向偏 (dy, dz)，绕 z 歪 deg：往里那一端（中心往 -x 走 6 cm）再横向挪 -6 cm x sin(deg) 到 y 上
        ty = dy / 1000 - half * math.sin(math.radians(deg))
        want = math.hypot(ty, dz / 1000) * 1000
        got = lat[m] * 1000
        print(f"[ss6]   中心偏 ({dy:+d}, {dz:+d}) mm，歪 {deg:+.1f}°：手算 {want:5.2f}，"
              f"补丁 {got.min():5.2f} ~ {got.max():5.2f}，算在最后一个子目标里：{bool(active[m].all())}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
