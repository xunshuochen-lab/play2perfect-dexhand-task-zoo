"""方柱插墙 · 第 7 课：方柱掉在桌面 / 托板上以后，策略有没有再拿起来重试？（约 3 分钟）

运行（Isaac Sim 环境，要显卡）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss7_retry_check.py --checkpoint <.pth> --tag R5_ep2000
        -> logs\\ss7_retry_<tag>.json

和评估一样：关掉随机扰动、动作取均值（确定性）、goal_xy_obs_noise=0。默认只用 x- 侧墙（孔座都贴在 x- 侧墙上，
掉下来的回合多，统计才够），场地用第 7 课的新场地（带托板）。每套桌子只看第 1 个回合：
    拿起来过 -> 方柱又平躺在桌面高度（连续 5 步离桌面 < 2.5 cm）= "掉了一次"
    掉了以后又举到离桌面 6 cm 以上 = "重新拿起来了"
    回合怎么结束：成功（插好、松手、撤开、保持 1 秒）/ 超时 / 掉到地上
--wall all：三面墙随机（和平时的评估一样）；--table old：原来的场地（掉进空当就直接结束）。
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
NEW_REL = "assets/urdf/shape_sorter/table_three_walls_catch_xm/table_three_walls_catch_xm.urdf"
XM_SLOT = [[-0.35, -0.35, -0.05, 0.15, 0.22, 0.42, 0.0]]  # ShapeSorter.yaml 里 hole_slots 的第 2 个：x- 侧墙
TABLE_LEFT = -0.2375  # 桌子左边（桌子坐标系 x）；比它更靠 x- 就是在托板上


def say(msg: str) -> None:
    print(f"[ss7] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--table", choices=("old", "new"), default="new")
    ap.add_argument("--wall", choices=("xm", "all"), default="xm")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=2500)
    args = ap.parse_args()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    app = AppLauncher(la).app
    try:
        run(args)
    finally:
        app.close()


def run(args) -> None:  # noqa: C901
    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import _apply_env_overrides, _configure_agent, _load_env_cfg
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from rl_games.torch_runner import Runner, _load_checkpoint_weights

    cfg = _load_env_cfg(TASK_ID)
    pc = cfg.precise_assembly
    extra = {"precise_assembly.goal_xy_obs_noise": 0.0}
    if args.table == "new":
        extra["assets.table_urdf"] = NEW_REL
    if args.wall == "xm":
        extra["precise_assembly.hole_slots"] = XM_SLOT
    agent_extra = {}
    for it in args.set:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        k = k[4:] if k.startswith("env.") else k
        (agent_extra if k.startswith("agent.") else extra)[k] = v
    _apply_env_overrides(cfg, problem=pc.problem, goal_mode=pc.goal_mode, random_goal_fraction=0.0,
                         insertion_success_tolerance=None, retract_success_tolerance=float(pc.retract_success_tolerance),
                         num_envs=args.num_envs, sim_device="cuda:0", sdf=False, keep_dr=False, extra_overrides=extra)
    say(f"场地 {cfg.assets.table_urdf}；孔座 {'只在 x- 侧墙' if args.wall == 'xm' else '三面墙随机'}；{args.num_envs} 套桌子")
    mod, cls = gym.spec(TASK_ID).entry_point.split(":")
    env = getattr(__import__(mod, fromlist=[cls]), cls)(cfg=cfg)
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
    half_tz = env._table_half_height
    zeros_b = lambda: torch.zeros(N, dtype=torch.bool, device=dev)  # noqa: E731
    zeros_l = lambda v=0: torch.full((N,), v, dtype=torch.long, device=dev)  # noqa: E731
    done, lifted, dropped, relifted = zeros_b(), zeros_b(), zeros_b(), zeros_b()
    rest = zeros_l()  # 连续平躺了几步
    drop_step, relift_step, drop_stage = zeros_l(-1), zeros_l(-1), zeros_l(-1)
    drop_on_shelf = zeros_b()
    end = zeros_l(-1)  # 0 成功 1 超时 2 掉到地上 3 其他
    end_step = zeros_l(-1)

    obs = player.env_reset(wrapped)
    slot0 = env.hole_slot.clone()
    for step in range(args.steps):
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        dones = dones.reshape(-1).to(dev).bool()
        live = ~done
        newly = dones & live
        cont = live & ~newly
        reasons = env._termination_reasons
        e = torch.full((N,), 3, dtype=torch.long, device=dev)
        e = torch.where(reasons["timeout"], torch.ones_like(e), e)
        e = torch.where(reasons["fall"], torch.full_like(e, 2), e)
        e = torch.where(reasons["max_successes"], torch.zeros_like(e), e)
        end = torch.where(newly, e, end)
        end_step = torch.where(newly, torch.full_like(end_step, step), end_step)
        done |= newly

        # 只用还在第 1 回合里的（回合刚结束的那一步，位置已经是重开后的了）
        table = env.table.data.root_pos_w - o
        p = env.object.data.root_pos_w - o
        above = p[:, 2] - (table[:, 2] + half_tz)
        x_tab = p[:, 0] - table[:, 0]
        lifted |= cont & env._lifted_object
        lying = cont & lifted & (above < 0.025) & (above > -0.01)
        rest = torch.where(lying, rest + 1, torch.zeros_like(rest))
        new_drop = (rest >= 5) & ~dropped
        drop_step = torch.where(new_drop, torch.full_like(drop_step, step), drop_step)
        drop_stage = torch.where(new_drop, env._successes.long(), drop_stage)
        drop_on_shelf |= new_drop & (x_tab < TABLE_LEFT)
        dropped |= new_drop
        new_relift = cont & dropped & ~relifted & (above > 0.06)
        relift_step = torch.where(new_relift, torch.full_like(relift_step, step), relift_step)
        relifted |= new_relift
        if step % 300 == 0:
            say(f"  {step} 步：第 1 回合已结束 {int(done.sum())}/{N}")
        if bool(done.all()):
            break

    done_np = done.cpu().numpy()
    endn, dr, rl = end.cpu().numpy(), dropped.cpu().numpy(), relifted.cpu().numpy()
    shelf, stage = drop_on_shelf.cpu().numpy(), drop_stage.cpu().numpy()
    ds, rs = drop_step.cpu().numpy(), relift_step.cpu().numpy()
    n = int(done_np.sum())
    v = done_np

    def pct(a, b):
        return f"{100.0 * a / max(b, 1):.1f}%（{a}/{b}）"

    res = {"checkpoint": args.checkpoint, "table": args.table, "wall": args.wall, "n": n,
           "unfinished": int((~done_np).sum()),
           "success": float((endn[v] == 0).mean()), "timeout": float((endn[v] == 1).mean()),
           "fall": float((endn[v] == 2).mean())}
    say(f"第 1 回合结束的 {n} 局（没结束的 {res['unfinished']}）：成功 {pct(int((endn[v] == 0).sum()), n)}，"
        f"超时 {pct(int((endn[v] == 1).sum()), n)}，掉到地上 {pct(int((endn[v] == 2).sum()), n)}")
    d = v & dr
    nd = int(d.sum())
    res.update(dropped=nd, dropped_on_shelf=int((d & shelf).sum()),
               dropped_after_pre=int((d & (stage >= 1)).sum()),
               relifted=int((d & rl).sum()), success_after_drop=int((d & (endn == 0)).sum()),
               timeout_after_drop=int((d & (endn == 1)).sum()))
    say(f"拿起来以后又掉在桌面 / 托板上：{pct(nd, n)}；其中落在托板上 {pct(res['dropped_on_shelf'], nd)}，"
        f"掉的时候已经到过预插位 {pct(res['dropped_after_pre'], nd)}")
    say(f"  掉了以后重新拿起来 {pct(res['relifted'], nd)}；最后成功 {pct(res['success_after_drop'], nd)}，"
        f"超时 {pct(res['timeout_after_drop'], nd)}")
    k = d & rl
    if k.any():
        res["relift_delay_s_median"] = float(np.median(rs[k] - ds[k]) / 60.0)
        say(f"  从掉下到重新拿起来（中位数）{res['relift_delay_s_median']:.1f} s")
    nod = v & ~dr
    res["success_no_drop"] = float((endn[nod] == 0).mean()) if nod.any() else 0.0
    say(f"没掉过的回合成功 {pct(int((nod & (endn == 0)).sum()), int(nod.sum()))}")
    if args.wall == "all":
        sl = slot0.cpu().numpy()
        for w, name in enumerate(["后墙", "x- 侧墙", "x+ 侧墙"]):
            m = v & (sl == w)
            say(f"  {name}：成功 {pct(int((m & (endn == 0)).sum()), int(m.sum()))}，掉了又拿起来 "
                f"{int((m & dr & rl).sum())}/{int((m & dr).sum())}")
    out = HERE / "logs" / f"ss7_retry_{args.tag}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"结果存到 {out}")
    env.close()


if __name__ == "__main__":
    main()
