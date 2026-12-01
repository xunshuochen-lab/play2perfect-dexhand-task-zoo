"""方柱插墙 · 第 3 课（准备）：补丁关着的时候，环境的行为和打补丁之前一模一样吗？（每次约 3 分钟）

做法：同一个随机种子、同一串随机动作，在 64 套桌子上跑 150 步，把每一步的奖励和最后一步的观测存下来。
打补丁前跑一次（--tag before），打补丁后、把 goal_symmetries 设成空再跑一次（--tag after_off），
最后 --compare 两个文件逐个数字比较。全部相同 = "默认关闭时和原来完全一样"。

运行（Isaac Sim 环境，要显卡）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss3_regression.py --tag before
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss3_regression.py --tag after_off
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss3_regression.py --compare before after_off
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if not sys.flags.utf8_mode:
    import subprocess

    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\play2perfect")
LOGS = HERE / "logs"
sys.path.insert(0, str(REPO))

TASK_ID = "Isaacsimenvs-ShapeSorter-Direct-v0"
N, STEPS = 64, 150


def compare(a: str, b: str) -> None:
    import torch

    A = torch.load(LOGS / f"ss3_regression_{a}.pt")
    B = torch.load(LOGS / f"ss3_regression_{b}.pt")
    print(f"[ss3] 比较 {a} 和 {b}（{N} 套桌子 × {STEPS} 步）：")
    same_all = True
    for k in A:
        same = torch.equal(A[k], B[k])
        same_all &= same
        diff = (A[k].double() - B[k].double()).abs().max().item()
        print(f"    {k:14s} 形状 {tuple(A[k].shape)}：{'完全相同' if same else f'不同！最大差 {diff:.3g}'}")
    print(f"[ss3] 结论：{'每个数字都一样（逐位相同）' if same_all else '有差别，要查'}")


def run(tag: str) -> None:
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    app = AppLauncher(la).app

    import torch

    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import _instantiate_env, _load_env_cfg

    cfg = _load_env_cfg(TASK_ID)
    cfg.scene.num_envs = N
    cfg.seed = 0
    if hasattr(cfg.precise_assembly, "goal_symmetries"):  # 打补丁之后才有这一项；这里要的是"关着"
        cfg.precise_assembly.goal_symmetries = ()
    env = _instantiate_env(TASK_ID, cfg)
    obs, _ = env.reset()
    gen = torch.Generator(device=env.device).manual_seed(123)
    rewards, dones = [], []
    for _ in range(STEPS):
        act = (torch.randn(N, env.cfg.action_space, device=env.device, generator=gen) * 0.5).clamp(-1, 1)
        obs, rew, term, trunc, _ = env.step(act)
        rewards.append(rew.clone())
        dones.append((term | trunc).clone())
    out = {
        "reward": torch.stack(rewards).cpu(),
        "done": torch.stack(dones).cpu(),
        "obs_last": obs["policy"].cpu(),
        "goal_quat": env.goal_viz.data.root_quat_w.cpu(),
        "object_pos": (env.object.data.root_pos_w - env.scene.env_origins).cpu(),
    }
    LOGS.mkdir(exist_ok=True)
    path = LOGS / f"ss3_regression_{tag}.pt"
    torch.save(out, path)
    print(f"[ss3] {tag}：{STEPS} 步，奖励总和 {out['reward'].sum():.4f}，回合结束 {int(out['done'].sum())} 次；"
          f"存到 {path}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args.tag)
