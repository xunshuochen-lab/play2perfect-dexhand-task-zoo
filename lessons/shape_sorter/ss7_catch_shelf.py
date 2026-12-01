"""方柱插墙 · 第 7 课：补上 x- 侧墙和桌子之间的空当（托板），检查方柱掉下来落在哪儿。

1) 生成新场地的 URDF（只要 numpy，几秒；原来的场地文件不动）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss7_catch_shelf.py
   -> D:\\play2perfect\\assets\\urdf\\shape_sorter\\table_three_walls_catch_xm\\table_three_walls_catch_xm.urdf
   同时检查：用原来的设计再生成一遍，和仓库里原来的 table_three_walls.urdf 一字不差。

2) 落体检查（Isaac Sim，要显卡，约 2 分钟）：在 x- 空当上方 30 cm 松开方柱（24 种位置 / 姿态），
   物理跑 2 秒，看它停在哪儿。
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss7_catch_shelf.py --drop --table old
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss7_catch_shelf.py --drop --table new
   --images：再拍一张图（figures\\ss7_drop_<table>.png）；两张都拍了以后加 --combine 拼成 figures\\ss7_drop.png。
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\play2perfect")
sys.path.insert(0, str(HERE))

TASK_ID = "Isaacsimenvs-ShapeSorter-Direct-v0"
NEW_REL = "assets/urdf/shape_sorter/table_three_walls_catch_xm/table_three_walls_catch_xm.urdf"
OLD_REL = "assets/urdf/shape_sorter/table_three_walls/table_three_walls.urdf"
# 落体位置（桌子坐标系，m）：x 在空当里（桌子左边 -0.2375，侧墙 -0.35），y 沿侧墙；两种姿态
DROP_X = (-0.33, -0.295, -0.26)
DROP_Y = (-0.20, 0.0, 0.12, 0.22)
POSES = ("顺着墙平躺", "竖着")
DROP_HEIGHT = 0.30  # 离桌面多高松手（孔座高度 22–42 cm）


def say(msg: str = "") -> None:
    print(f"[ss7] {msg}", flush=True)


def make_urdf() -> None:
    import numpy as np

    from ss1_make_parts import write_urdf
    from ss_design import WallsDesign

    comment_old = ("  桌子 + 三面墙（后面、左右两侧），开口朝机器人（+y）。第一块是桌板，后面三块是墙。\n"
                   "  注意：仓库读桌子高度时要求桌子 URDF 只有一个碰撞长方体（scene_utils.py 的 _urdf_box_size），第 2 课处理。")
    with tempfile.TemporaryDirectory() as td:  # 原来的设计再生成一遍，确认 catch_xm=False 时和以前一字不差
        tmp = Path(td) / "old.urdf"
        wb = WallsDesign().boxes()
        write_urdf(tmp, "table_three_walls", wb, wb, 500.0, np.zeros(3), np.eye(3) * 1000.0, comment_old)
        same = tmp.read_text(encoding="utf-8") == (REPO / OLD_REL).read_text(encoding="utf-8")
    say(f"原来的场地：catch_xm=False 重新生成，和仓库里的 table_three_walls.urdf {'一字不差' if same else '不一样！'}")

    walls = WallsDesign(catch_xm=True)
    b = walls.catch_xm_box()
    tx, ty, tz = walls.table
    say(f"托板：{b.size[0] * 100:.2f} x {b.size[1] * 100:.0f} x {b.size[2] * 100:.0f} cm，中心 "
        f"({b.center[0]:+.4f}, {b.center[1]:+.3f}, {b.center[2]:+.3f})（桌子坐标系）")
    say(f"  x 从 {-walls.side_x:+.4f}（侧墙内侧面）到 {-tx / 2:+.4f}（桌子左边），"
        f"y 从 {walls.back_y:+.3f}（后墙）到 {walls.front_y:+.3f}（侧墙前端），上表面 z = {b.center[2] + tz / 2:+.3f} = 桌面")
    wb = walls.boxes()
    write_urdf(REPO / NEW_REL, "table_three_walls_catch_xm", wb, wb, 500.0, np.zeros(3), np.eye(3) * 1000.0,
               "  桌子 + 三面墙 + x- 托板（第 7 课）。第一块是桌板，接着三块墙，最后一块是托板：\n"
               "  填满 x- 侧墙和桌子之间的空当，上表面和桌面齐平，方柱掉下来落在托板上，回合不会因为掉到地上而结束。")


def drop(args) -> None:  # noqa: C901
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    la.enable_cameras = bool(args.images)
    if args.images:
        la.kit_args = "--/app/vulkan=false"  # 这台机器开渲染要用 D3D12
    app = AppLauncher(la).app
    try:
        _drop(args)
    finally:
        app.close()


def _drop(args) -> None:
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.utils.math import quat_from_angle_axis

    sys.path.insert(0, str(REPO))
    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import _load_env_cfg
    from ss3_isaac_test import hide_goal, save_grid, snap, step_once
    from ss_design import PegDesign, WallsDesign

    cases = [(x, y, p) for p in range(len(POSES)) for y in DROP_Y for x in DROP_X]
    N = len(cases)
    cfg = _load_env_cfg(TASK_ID)
    cfg.scene.num_envs = N
    cfg.scene.env_spacing = 2.0
    cfg.seed = 0
    cfg.assets.table_urdf = NEW_REL if args.table == "new" else OLD_REL
    if args.images:
        cfg.viewer.resolution = (960, 720)
        cfg.sim.render.rendering_mode = "quality"
        cfg.sim.render.antialiasing_mode = "DLAA"
    say(f"场地：{cfg.assets.table_urdf}")
    mod, cls = gym.spec(TASK_ID).entry_point.split(":")
    env = getattr(__import__(mod, fromlist=[cls]), cls)(cfg=cfg, render_mode="rgb_array" if args.images else None)
    env.reset()
    dev, o = env.device, env.scene.env_origins
    walls, peg = WallsDesign(), PegDesign()
    table = env.table.data.root_pos_w - o  # 桌板中心（每套桌子高度有 ±1 cm 的随机）
    top = table[:, 2] + walls.top  # 桌面高度（相对每套桌子的原点）

    xy = torch.tensor([[x, y] for x, y, _ in cases], device=dev)
    pos = torch.cat([table[:, :2] + xy, (top + DROP_HEIGHT).unsqueeze(-1)], -1)
    z = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3)
    yax = torch.tensor([0.0, 1.0, 0.0], device=dev).expand(N, 3)
    pose_id = torch.tensor([p for _, _, p in cases], device=dev)
    q_flat = quat_from_angle_axis(torch.full((N,), np.pi / 2, device=dev), z)  # 长边转到沿 y（顺着墙）
    q_up = quat_from_angle_axis(torch.full((N,), np.pi / 2 - 0.15, device=dev), yax)  # 长边竖起来，略歪一点
    q = torch.where((pose_id == 0).unsqueeze(-1), q_flat, q_up)
    env.object.write_root_pose_to_sim(torch.cat([o + pos, q], -1))
    env.object.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
    for _ in range(240):  # 物理 2 秒（1/120 s 一步）；机器人保持开局姿势，不跑策略
        step_once(env)

    p = env.object.data.root_pos_w - o
    above = p[:, 2] - top  # 方柱中心离桌面多高
    fell = p[:, 2] < 0.1  # 仓库判"掉了"的条件（termination_utils.py：物体 z < 0.1，回合结束）
    on_top = ~fell & (above < peg.length / 2 + 0.01)
    say(f"在 x- 空当上方 {DROP_HEIGHT * 100:.0f} cm 松开方柱，{N} 种位置 / 姿态，物理跑 2 秒：")
    for k, name in enumerate(POSES):
        m = pose_id == k
        say(f"  {name}：掉到地上（回合会结束）{int((fell & m).sum())} / {int(m.sum())}，"
            f"停在桌面高度 {int((on_top & m).sum())}，停在更高处（孔座上之类）{int((~fell & ~on_top & m).sum())}")
    say("  每一个（桌子坐标系 x, y -> 停下时中心的 x, y, 离桌面高度；cm）：")
    for i, (x, y, k) in enumerate(cases):
        px, py = (p[i, :2] - table[i, :2]).tolist()
        say(f"    {POSES[k]:5s} ({x * 100:+5.1f}, {y * 100:+5.1f}) -> ({px * 100:+6.1f}, {py * 100:+6.1f}, "
            f"{float(above[i]) * 100:+6.1f})" + ("  掉到地上" if bool(fell[i]) else ""))

    if args.images:
        hide_goal(env, torch)
        i = 1  # 平躺、x = -0.295（空当正中）、y = -0.20 的那一套
        base = o[i] + table[i] + torch.tensor([0.0, 0.0, walls.top], device=dev)  # 桌面中心
        eye = base + torch.tensor([-0.20, 0.10, 0.60], device=dev)  # 桌子左边上方，几乎竖直往下看进空当
        img = snap(env, eye, base + torch.tensor([-0.30, -0.17, -0.45], device=dev))
        cap = "原来的场地：方柱掉到地上，回合结束" if args.table == "old" else "第 7 课：托板（深色）接住了方柱"
        save_grid([img], [cap], 1, HERE / "figures" / f"ss7_drop_{args.table}.png", scale=0.6)
    env.close()


def combine() -> None:
    """两次落体检查的图左右拼成一张（教程用）。"""
    from PIL import Image

    a, b = (Image.open(HERE / "figures" / f"ss7_drop_{t}.png") for t in ("old", "new"))
    out = Image.new("RGB", (a.width + b.width + 8, max(a.height, b.height)), "white")
    out.paste(a, (0, 0))
    out.paste(b, (a.width + 8, 0))
    out.save(HERE / "figures" / "ss7_drop.png")
    say(f"已保存 {HERE / 'figures' / 'ss7_drop.png'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", action="store_true", help="落体检查（Isaac Sim）")
    ap.add_argument("--table", choices=("old", "new"), default="new")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--combine", action="store_true", help="把 old / new 两张图拼成 figures\\ss7_drop.png")
    args = ap.parse_args()
    if args.combine:
        combine()
        return
    if not args.drop:
        make_urdf()
        return
    if not sys.flags.utf8_mode:
        import subprocess

        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    drop(args)


if __name__ == "__main__":
    main()
