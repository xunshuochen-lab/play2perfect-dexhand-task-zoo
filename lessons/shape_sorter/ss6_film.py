"""方柱插墙 · 第 6 课：给一个策略"拍照"——三面墙各跟一局，拍下 4 个关键时刻，拼成一张图。（约 3 分钟）

运行（Isaac Sim 环境，要显卡；会开渲染相机，用 D3D12）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss6_film.py --checkpoint <.pth> --tag final --set precise_assembly.goal_xy_obs_noise=0.0
        -> shape_sorter\\figures\\ss6_film_<tag>.png：3 行（后墙 / x- 侧墙 / x+ 侧墙）x 4 列
           （举起来 / 到预插位 / 插好 / 松手撤开、保持中）
    --problem shape_sorter_square_ch8   在带漏斗的孔座上拍

和评估一样：关掉随机扰动，动作取均值（确定性）。开 32 套桌子，每面墙跟拍开局时的前 3 套，
最后每面墙留走得最远的那一套；没走到的格子写"没做到"。
"""

from __future__ import annotations

import argparse
import json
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
AGENT = "rl_games_sapg_cfg_entry_point"
WALLS = ["后墙", "x- 侧墙", "x+ 侧墙"]
MOMENTS = ["举起来", "到预插位", "插好", "松手撤开（保持中）"]


def say(msg: str) -> None:
    print(f"[ss6] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--problem", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--num_envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1500)
    args = ap.parse_args()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    la.enable_cameras = True
    la.kit_args = "--/app/vulkan=false"  # 这台机器开渲染要用 D3D12
    app = AppLauncher(la).app
    try:
        run(args)
    finally:
        app.close()


def run(args) -> None:  # noqa: C901
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.utils.math import quat_apply

    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import _apply_env_overrides, _configure_agent, _load_env_cfg
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from rl_games.torch_runner import Runner, _load_checkpoint_weights
    from ss3_isaac_test import save_grid, snap

    cfg = _load_env_cfg(TASK_ID)
    pc = cfg.precise_assembly
    extra, agent_extra = {}, {}
    for it in args.set:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        k = k[4:] if k.startswith("env.") else k
        (agent_extra if k.startswith("agent.") else extra)[k] = v  # agent.* 交给 rl_games（比如 player.sapg_block）
    if args.problem:
        extra["precise_assembly.problem"] = args.problem
    _apply_env_overrides(cfg, problem=pc.problem, goal_mode=pc.goal_mode, random_goal_fraction=0.0,
                         insertion_success_tolerance=None, retract_success_tolerance=float(pc.retract_success_tolerance),
                         num_envs=args.num_envs, sim_device="cuda:0", sdf=False, keep_dr=False, extra_overrides=extra)
    cfg.scene.env_spacing = 2.0  # 拍近景时别把隔壁的墙拍进来
    cfg.viewer.resolution = (960, 720)
    cfg.sim.render.rendering_mode = "quality"
    cfg.sim.render.antialiasing_mode = "DLAA"
    mod, cls = gym.spec(TASK_ID).entry_point.split(":")
    env = getattr(__import__(mod, fromlist=[cls]), cls)(cfg=cfg, render_mode="rgb_array")
    agent_cfg = _configure_agent(TASK_ID, AGENT, rl_device="cuda:0", num_envs=args.num_envs,
                                 deterministic=True, games=10**9, extra_overrides=agent_extra)
    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_act = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = register_rlgames_env(env, rl_device="cuda:0", clip_obs=clip_obs, clip_actions=clip_act)
    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.set_weights(_load_checkpoint_weights(player, args.checkpoint))
    player.has_batch_dimension = True
    player.reset()

    N, dev = env.num_envs, env.device
    o = env.scene.env_origins

    def camera(i):
        """对着第 i 套桌子的孔座：从孔座前方偏向桌子中间、略高处看，方柱从哪边来都拍得到。"""
        q = env.hole_quat_wxyz[i:i + 1]
        face = o[i] + env.hole_pos[i] + quat_apply(q, torch.tensor([[0.06, 0.0, 0.0]], device=dev))[0]
        n = quat_apply(q, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0]
        side = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0], device=dev), n)
        tx, ty = (float(v) for v in env.cfg.reset.table_reset_xy)
        to_c = o[i] + torch.tensor([tx, ty, 0.0], device=dev) - face
        if float((to_c[:2] * side[:2]).sum()) < 0:
            side = -side
        eye = face + 0.42 * n + 0.22 * side + torch.tensor([0.0, 0.0, 0.20], device=dev)
        return eye, face + 0.12 * n + torch.tensor([0.0, 0.0, -0.04], device=dev)

    # 一遍跑完：开局时每面墙挑前 3 套桌子跟拍（9 套），每到一个关键时刻就拍一张；最后每面墙留走得最远的那套
    obs = player.env_reset(wrapped)
    slot0 = env.hole_slot.clone()
    follow = []
    for w in range(3):
        follow += (slot0 == w).nonzero().squeeze(-1)[:3].tolist()
    done = torch.zeros(N, dtype=torch.bool, device=dev)
    stage = torch.zeros(N, dtype=torch.long, device=dev)  # 走到了第几个关键时刻
    got = {}
    for step in range(args.steps):
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        dones = dones.reshape(-1).to(dev).bool()
        live = ~done
        newly = dones & live
        done |= newly
        cont = live & ~newly
        s = env._successes
        now = torch.zeros(N, dtype=torch.long, device=dev)
        now = torch.where(env._lifted_object, torch.ones_like(now), now)
        now = torch.where(s >= 1, torch.full_like(now, 2), now)
        now = torch.where(s >= 2, torch.full_like(now, 3), now)
        now = torch.where(env.retract_phase & (env._retract_hold >= 30), torch.full_like(now, 4), now)
        new = cont & (now > stage)
        for i in follow:
            if bool(new[i]):
                eye, tgt = camera(i)
                img = snap(env, eye, tgt)
                for m in range(int(stage[i]) + 1, int(now[i]) + 1):
                    got[(i, m)] = img
                say(f"  第 {i} 套（{WALLS[int(slot0[i])]}）第 {step} 步：{MOMENTS[int(now[i]) - 1]}")
        stage = torch.where(cont, torch.maximum(stage, now), stage)
        if bool(done[follow].all()):
            break
    pick = []
    for w in range(3):
        cand = [i for i in follow if int(slot0[i]) == w]
        if cand:
            best = max(cand, key=lambda i: int(stage[i]))
            pick.append(best)
            say(f"{WALLS[w]}：跟拍的 {len(cand)} 套走到第 {[int(stage[i]) for i in cand]} 步，用第 {best} 套")

    blank = np.full((720, 960, 3), 235, dtype=np.uint8)
    tiles, caps = [], []
    for i in pick:
        for m in range(1, 5):
            img = got.get((i, m))
            tiles.append(img if img is not None else blank)
            caps.append(f"{WALLS[int(slot0[i])]}：{MOMENTS[m - 1]}" + ("" if img is not None else "——没做到"))
    out = HERE / "figures" / f"ss6_film_{args.tag}.png"
    save_grid(tiles, caps, 4, out, scale=0.4)
    env.close()


if __name__ == "__main__":
    main()
