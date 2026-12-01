"""方柱插墙 · 第 2 课（末）：在 Isaac Sim 里把新任务跑起来，检查两处补丁和配置管不管用。（约 3 分钟）

运行（Isaac Sim 环境，要显卡）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss2_smoke_test.py

检查：
  1. 任务 id 找得到；YAML 里的 hole_slots、撤离门槛读进来了
  2. 桌子带三面墙也能建场景（补丁 1：只读第一个碰撞长方体当桌板，桌板半高应是 0.15）
  3. 孔座每回合随机贴到一面墙上（补丁 2）：三面墙各占约 1/3，位置、高度、朝向都在设定范围里
  4. 第 1 个子目标（预插位）= 孔座坐标系里 (0.12, 0, 0)，换到世界坐标后和环境算的一致
  5. 手臂不动（动作全 0）跑 2 秒：孔座和墙纹丝不动，方柱掉到桌上停住，没有被墙弹飞
"""

from __future__ import annotations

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
N = 300


def say(msg: str) -> None:
    print(f"[ss2] {msg}", flush=True)


def main() -> None:
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    import argparse

    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    app = AppLauncher(la).app

    import numpy as np
    import torch
    from isaaclab.utils.math import matrix_from_quat, quat_apply

    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import _instantiate_env, _load_env_cfg
    from ss_design import R_GOAL, WALL_SLOTS, PegDesign, PlaqueDesign, insert_pose, pre_insert_pose

    cfg = _load_env_cfg(TASK_ID)
    cfg.scene.num_envs = N
    pc = cfg.precise_assembly
    say(f"[检查 1] 任务 {TASK_ID}：problem = {pc.problem}，hole_slots {len(pc.hole_slots)} 个，"
        f"撤离门槛 {pc.retract_success_tolerance * cfg.reward.keypoint_scale * 1000:.1f} mm，"
        f"连续保持 {pc.retract_hold_steps} 步")
    env = _instantiate_env(TASK_ID, cfg)
    say(f"[检查 2] 桌子 URDF {cfg.assets.table_urdf}：桌板半高 {env._table_half_height:.3f} m（应是 0.150）")
    env.reset()

    o = env.scene.env_origins
    table_top = env._table_z_per_env + env._table_half_height
    table_xy = torch.tensor([float(v) for v in cfg.reset.table_reset_xy], device=env.device)
    rel = env.hole_pos.clone()
    rel[:, :2] -= table_xy
    rel[:, 2] -= table_top
    yaw = torch.rad2deg(torch.atan2(2 * (env.hole_quat_wxyz[:, 0] * env.hole_quat_wxyz[:, 3]),
                                    1 - 2 * env.hole_quat_wxyz[:, 3] ** 2))
    say(f"[检查 3] {N} 个环境里孔座贴在哪面墙（第 2 处补丁）：")
    for k, (key, (name, yaw_deg, _, _)) in enumerate(WALL_SLOTS.items()):
        m = env.hole_slot == k
        r = rel[m]
        y = yaw[m] % 360
        say(f"    {name:6s} {int(m.sum()):3d} 个：x {r[:, 0].min():+.3f} ~ {r[:, 0].max():+.3f}，"
            f"y {r[:, 1].min():+.3f} ~ {r[:, 1].max():+.3f}，离桌面 {r[:, 2].min():.3f} ~ {r[:, 2].max():.3f} m，"
            f"yaw {y.min():.1f} ~ {y.max():.1f}°（设定 {yaw_deg:.0f}°）")
    say(f"    没分到墙的（slot = -1）：{int((env.hole_slot < 0).sum())} 个")

    # 预插位：孔座坐标系里的位姿，换到世界坐标
    peg, plaque = PegDesign(), PlaqueDesign()
    p_pre, _ = pre_insert_pose(peg, plaque)
    Rh = matrix_from_quat(env.hole_quat_wxyz)
    want_p = env.hole_pos + torch.einsum("nij,j->ni", Rh, torch.tensor(p_pre, dtype=torch.float32, device=env.device))
    got_p = env.goal_viz.data.root_pos_w - o
    want_R = Rh @ torch.tensor(R_GOAL, dtype=torch.float32, device=env.device)
    got_R = matrix_from_quat(env.goal_viz.data.root_quat_w)
    dp = (got_p - want_p).norm(dim=-1).max()
    dR = (got_R - want_R).abs().amax(dim=(1, 2)).max()
    say(f"[检查 4] 第 1 个子目标和预插位（孔座坐标系 {tuple(round(float(v), 3) for v in p_pre)}）："
        f"位置最多差 {dp * 1000:.2f} mm，姿态矩阵最多差 {dR:.4f}")

    hole0 = env.hole.data.root_pos_w.clone()
    act = torch.zeros(N, env.cfg.action_space, device=env.device)
    was_reset = torch.zeros(N, dtype=torch.bool, device=env.device)
    reasons = {}  # 环境第一次 step 之后才有 _termination_reasons
    for _ in range(120):
        _, _, term, trunc, _ = env.step(act)
        done = term | trunc
        was_reset |= done  # 回合结束 = 环境自动重开，孔座会被重新随机到另一面墙上
        for k, m in env._termination_reasons.items():
            reasons[k] = reasons.get(k, 0) + int((m & done).sum())
    keep = ~was_reset
    moved = (env.hole.data.root_pos_w - hole0).norm(dim=-1)[keep].max()
    obj = (env.object.data.root_pos_w - o)[keep]
    vel = env.object.data.root_lin_vel_w.norm(dim=-1)[keep]
    z_above = obj[:, 2] - (env._table_z_per_env + env._table_half_height)[keep]
    inside = (obj[:, 0].abs() < 0.35) & (obj[:, 1] > -0.25)
    say(f"[检查 5] 动作全 0 跑 2 秒（120 步）：中途结束、自动重开的回合 {int(was_reset.sum())} 个，"
        f"原因 {', '.join(f'{k} {v}' for k, v in reasons.items() if v)}")
    say(f"    没重开的 {int(keep.sum())} 个环境：孔座最多挪了 {moved * 1000:.2f} mm；"
        f"方柱速度中位数 {vel.median() * 1000:.1f} mm/s，离桌面中位数 {z_above.median() * 100:.1f} cm；"
        f"方柱都在三面墙围起来的范围里：{bool(inside.all())}")
    env.close()
    app.close()


if __name__ == "__main__":
    main()
