"""挂牌挂钩 · 第 4 课：不微调，直接用 Play 预训练策略做挂牌任务（零样本评估）——测基线、找出卡在哪一步。

运行（Isaac Sim 环境，要显卡；每组实验约 3–5 分钟）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht4_zero_shot.py
        -> 依次跑两组实验，每组 1024 个回合，最后打印对比表：
             wall   = 真墙：正式的挂牌挂钩任务
             nowall = 隐形墙：墙板和挂钩看得见、但没有碰撞体，目标位姿完全一样（对照实验）
    ... ht4_zero_shot.py --variants wall
        -> 只跑真墙
    ... ht4_zero_shot.py --checkpoint <某个 .pth> --variants wall --tag ep2000
        -> 换一个策略来评（第 5 课评估微调结果时用）。--tag 给结果起名，不会覆盖第 4 课的基线
    ... ht4_zero_shot.py --film
        -> 不做统计，只开 1 套桌子、打开渲染相机，拍下一次完整的挂牌过程，拼成
           hang_tag\\figures\\ht4_zero_shot_rollout.png（没挂上的回合会自动跳过）
    ... ht4_zero_shot.py --film --checkpoint <某个 .pth> --tag ep2000
        -> 拍微调后的策略，存成 hang_tag\\figures\\ht5_rollout_ep2000.png；策略松手撤离了，后两格就拍松手的过程

    ... ht4_zero_shot.py --variants wall --problem hang_tag_hole3 --checkpoint <.pth> --tag T --slide --hold 1
        -> 第 8 课：挂牌沿挂钩停在哪都算挂好，撤离成功的条件要连续保持 1 秒
    ... 再加 --back --retract_dist 0.12
        -> 第 8 课：撤离距离改成"指尖往后（沿挂钩朝外）退出 12 cm"

评估规则和仓库的 evaluation\\eval_offline.py 一样（直接复用了它用的函数）：
    每个并行环境只算第 1 个回合，1024 个环境 = 1024 次独立试验；
    关掉训练时的各种随机扰动；动作取策略输出的均值（确定性）；
    第 1 个回合不到 100 步就结束的算"开局不稳定"（第 3 课的"弹飞"），不计入。
在此之上，本脚本还记录每个回合走到了哪一步，没走到的差在哪（位置？角度？翻面？）。
第 5 课又加了一项：子目标 2 阶段挂牌的方框停在挂钩的哪儿（下面 / 已穿进 / 钩尖前面……，见 classify_vs_peg）。
每组实验的完整日志存在 hang_tag\\logs\\ht4_<组名>.log。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

if not sys.flags.utf8_mode:
    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\play2perfect")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

TASK_ID = "Isaacsimenvs-HangTag-Direct-v0"
AGENT = "rl_games_sapg_cfg_entry_point"
DEFAULT_CKPT = REPO / "pretrained_policy" / "model.pth"
LOG_DIR = HERE / "logs"
PREFIX = "RESULT_JSON "
VARIANTS = {"wall": "真墙", "nowall": "隐形墙"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=2500, help="最多跑多少控制步（60 步 = 1 秒）")
    ap.add_argument("--min_episode_steps", type=int, default=100)
    ap.add_argument("--tag", default="", help="给这次评估起个名字：日志和结果存成 ht4_<组名>_<tag>.log / ht4_results_<tag>.json，"
                                           "不会覆盖第 4 课的基线")
    ap.add_argument("--problem", default="hang_tag",
                    help="评哪个版本的任务：hang_tag（4 cm 孔，默认）或 hang_tag_hole3（3 cm 孔，第 6 课）。"
                         "不是默认版本时，结果文件名里会带上任务名")
    ap.add_argument("--retract_dist", type=float, default=None,
                    help="第 7 课：撤离判据里'指尖到挂牌原点的平均距离'要超过多少米（不给 = YAML 里的 0.1）")
    ap.add_argument("--slide", action="store_true",
                    help="第 8 课：挂牌沿挂钩停在哪都算挂好（挂好位从一个点换成钩上的一段，"
                         "范围见 hang_tag_design.hook_slide_range）")
    ap.add_argument("--back", action="store_true",
                    help="第 8 课：撤离距离改成'指尖往后（沿挂钩朝外）退了多远'，要退多远由 --retract_dist 给")
    ap.add_argument("--hold", type=float, default=0.0,
                    help="第 8 课：撤离成功的条件要连续保持多少秒（0 = 只看一步，原来的判据）")
    ap.add_argument("--film", action="store_true", help="只开 1 套桌子拍一组关键时刻的图（不做统计）")
    ap.add_argument("--seed", type=int, default=None,
                    help="--film 用：给个数，拍到的开局就不一样（不给 = 和以前拍的图一样，rl_games 的种子 42）")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--variant", default="wall", help=argparse.SUPPRESS)
    return ap.parse_args()


def say(msg: str) -> None:
    print(f"[ht4] {msg}", flush=True)


def criterion_overrides(args) -> dict:
    """撤离判据相关的环境设置（第 7 课的 --retract_dist，第 8 课的 --slide / --back / --hold）。
    第 8 课的三个开关对应仓库里的本地补丁（precise_assembly_env_cfg.py 里的 retract_axis 等），默认全关。"""
    from hang_tag_design import HookDesign, hook_slide_range, tag_for_problem

    ex = {}
    if args.retract_dist is not None:
        ex["env.precise_assembly.retract_distance_threshold"] = float(args.retract_dist)
    if args.slide or args.back:
        ex["env.precise_assembly.retract_axis"] = "y"  # 挂钩坐标系的 +y：沿挂钩、离墙越远越大
    if args.slide:
        lo, hi = hook_slide_range(tag_for_problem(args.problem), HookDesign())
        ex["env.precise_assembly.retract_slide_min"] = float(lo)
        ex["env.precise_assembly.retract_slide_max"] = float(hi)
    if args.back:
        ex["env.precise_assembly.retract_back_along_axis"] = True
    if args.hold > 0:
        ex["env.precise_assembly.retract_hold_steps"] = int(round(args.hold * 60))  # 60 步 = 1 秒
    return ex


def criterion_text(cfg) -> str:
    """把环境里实际生效的撤离判据写成一句话。"""
    pc = cfg.precise_assembly
    tol = float(pc.retract_success_tolerance) * float(cfg.reward.keypoint_scale) * 1000
    d = float(pc.retract_distance_threshold) * 100
    axis = getattr(pc, "retract_axis", "")
    hand = (f"指尖平均往后（沿挂钩朝外）退出 > {d:.0f} cm" if axis and pc.retract_back_along_axis
            else f"指尖到挂牌原点平均 > {d:.0f} cm")
    obj = f"挂牌 <= {tol:.1f} mm"
    if axis and pc.retract_slide_max > pc.retract_slide_min:
        obj += f"（沿挂钩 {pc.retract_slide_min * 100:+.0f} ~ {pc.retract_slide_max * 100:+.0f} cm 都算，只量其余方向）"
    hold = int(getattr(pc, "retract_hold_steps", 0))
    when = f"，连续保持 {hold} 步（{hold / 60:.1f} 秒）" if hold > 1 else "，同一步里满足"
    return f"{hand}，且{obj}{when}"


def run_suffix(problem: str, tag: str) -> str:
    """结果文件名的后缀：默认任务 + 不起名 = ""（第 4 课的基线 ht4_results.json）；
    否则是 "<任务名>_<tag>"，默认任务省掉任务名（第 5 课的 ht4_results_ep2000.json 照旧）。"""
    return "_".join(x for x in ("" if problem == "hang_tag" else problem, tag) if x)


# =============================================================================
# 隐形墙：外观和真墙一样，碰撞体只有一个 1 cm 的小方块，藏在桌面下 3 m
# =============================================================================
def make_ghost_wall_urdf() -> Path:
    import numpy as np

    from hang_tag_design import Box, HookDesign, composite_inertia
    from ht1_make_parts import write_urdf

    hook = HookDesign()
    boxes = hook.boxes()
    _, com, _ = composite_inertia(boxes)
    hidden = [Box("hidden", (0.01, 0.01, 0.01), (0.0, 0.0, -3.0), 1000.0, (0, 0, 0, 1))]
    path = HERE / "urdf_nowall" / "hook_wall_ghost.urdf"
    write_urdf(path, "hook_wall_ghost", boxes, hook.mass, com, np.eye(3) * 0.1,
               "  第 4 课对照实验用的'隐形墙'：外观和 hook_wall 一样，但碰撞体只有桌面下 3 m 的一个小方块。",
               collision_boxes=hidden)
    return path


# =============================================================================
# 第 5 课加的：子目标 2 阶段（到了预挂位、还没挂好），挂牌的方框相对挂钩在哪？
# 起因：第 4 课的回放里看到，有的回合挂牌钻到了挂钩下面，一直往上顶、上不去。这里把它数出来。
# =============================================================================
PEG_STATES = {"under": "在挂钩下面（往上顶）", "threaded": "已穿进挂钩（差位置/角度）",
              "front": "还在钩尖前面", "above": "在挂钩上面", "other": "其他（顶在钩尖、偏在一边等）"}


def classify_vs_peg(p, R, tag=None):
    """p (N,3) 挂牌原点、R (N,3,3) 挂牌姿态，都在挂钩坐标系里（x 左右，y 沿挂钩伸出方向，z 上下）。

    返回 (N,) 的类别编号，顺序和 PEG_STATES 一样。只看方框（带孔的那头），尺寸全部来自 hang_tag_design.py。
    tag：挂牌设计（不给就是 4 cm 孔的默认版本）。
    """
    import torch

    from hang_tag_design import HookDesign, TagDesign

    tag, hook = tag or TagDesign(), HookDesign()
    x0, x1 = tag.handle_len / 2, tag.handle_len / 2 + tag.head_len
    hw, ht = tag.head_width / 2, tag.thickness / 2
    corners = torch.tensor([[x, y, z] for x in (x0, x1) for y in (-hw, hw) for z in (-ht, ht)],
                           dtype=p.dtype, device=p.device)  # 方框的 8 个角（挂牌坐标系）
    pts = p.unsqueeze(1) + torch.einsum("nij,kj->nki", R, corners)
    lo, hi = pts.min(dim=1).values, pts.max(dim=1).values
    hole = p + R[:, :, 0] * tag.head_center_x  # 孔中心
    half = hook.peg_size / 2
    peg_bot, peg_top = hook.peg_top_height - hook.peg_size, hook.peg_top_height
    clear = (min(tag.hole_len, tag.hole_width) - hook.peg_size) / 2  # 孔比挂钩每边宽多少（4 cm 孔：1 cm）
    tol = 0.005
    overlap = (lo[:, 0] < half) & (hi[:, 0] > -half) & (lo[:, 1] < hook.peg_tip_y)  # 俯视：方框和挂钩有重叠
    under = overlap & (hi[:, 2] <= peg_bot + tol)  # 方框最高点在挂钩下表面以下
    above = overlap & (lo[:, 2] >= peg_top - tol)  # 方框最低点在挂钩上表面以上
    threaded = ((hole[:, 1] < hook.peg_tip_y) & (hole[:, 0].abs() <= clear + tol)
                & ((hole[:, 2] - hook.peg_center_z).abs() <= clear + tol))  # 孔中心已过钩尖，挂钩在孔里
    front = lo[:, 1] > hook.peg_tip_y  # 整个方框还在钩尖前面
    cat = torch.full(p.shape[:1], 4, dtype=torch.long, device=p.device)
    cat[front] = 2
    cat[above] = 3
    cat[threaded] = 1
    cat[under] = 0
    return cat


# =============================================================================
# Worker：在一个 Isaac Sim 进程里评估一组实验
# =============================================================================
def run_worker(args) -> None:  # noqa: C901
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    app = AppLauncher(la).app

    import torch
    from isaaclab.utils.math import axis_angle_from_quat, matrix_from_quat, quat_apply, quat_inv, quat_mul

    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import _apply_env_overrides, _configure_agent, _instantiate_env, _load_env_cfg
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from rl_games.torch_runner import Runner, _load_checkpoint_weights

    from hang_tag_design import tag_for_problem

    problem = args.problem
    tag_d = tag_for_problem(problem)  # 这个任务用的挂牌设计（第 6 课起有 4 cm / 3 cm 两个版本）
    say(f"任务 {problem}：孔 {tag_d.hole_len * 100:.0f} x {tag_d.hole_width * 100:.0f} cm")
    if args.variant == "nowall":
        from dataclasses import replace

        from evaluation.problems import PROBLEM_REGISTRY

        ghost = make_ghost_wall_urdf()
        problem = f"{args.problem}_nowall"  # 只在这个进程里临时登记，不改仓库
        PROBLEM_REGISTRY[problem] = replace(PROBLEM_REGISTRY[args.problem], name=problem, receptive_urdf=str(ghost))
        say(f"隐形墙 URDF：{ghost}")

    cfg = _load_env_cfg(TASK_ID)
    retract_tol = float(cfg.precise_assembly.retract_success_tolerance)  # 用 YAML 里的值，别被默认参数盖掉
    extra = criterion_overrides(args)  # 第 7 课：撤离距离；第 8 课：挂在钩上哪儿都算 / 往后退 / 保持几秒
    _apply_env_overrides(cfg, problem=problem, goal_mode="preInsertAndFinal", random_goal_fraction=0.0,
                         insertion_success_tolerance=None, retract_success_tolerance=retract_tol,
                         num_envs=args.num_envs, sim_device="cuda:0", sdf=False, keep_dr=False,
                         extra_overrides=extra)
    retract_dist = float(cfg.precise_assembly.retract_distance_threshold)
    say("撤离判据：" + criterion_text(cfg))
    env = _instantiate_env(TASK_ID, cfg)
    agent_cfg = _configure_agent(TASK_ID, AGENT, rl_device="cuda:0", num_envs=args.num_envs,
                                 deterministic=True, games=10**9, extra_overrides={})
    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_act = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = register_rlgames_env(env, rl_device="cuda:0", clip_obs=clip_obs, clip_actions=clip_act)
    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.set_weights(_load_checkpoint_weights(player, str(args.checkpoint)))
    player.has_batch_dimension = True
    player.reset()
    obs = player.env_reset(wrapped)

    N, dev = env.num_envs, env.device
    o = env.scene.env_origins
    kp = env._keypoint_offsets_fixed  # (N, 4, 3) 判成功用的固定关键点
    flip_q = torch.tensor([0.0, 1.0, 0.0, 0.0], device=dev).expand(N, 4)  # 绕挂牌 x 轴（手柄）转 180°

    def kp_dist(pos_a, q_a, pos_b, q_b):
        pa = pos_a.unsqueeze(1) + quat_apply(q_a.unsqueeze(1).expand(-1, 4, -1), kp)
        pb = pos_b.unsqueeze(1) + quat_apply(q_b.unsqueeze(1).expand(-1, 4, -1), kp)
        return (pa - pb).norm(dim=-1).max(dim=-1).values

    z = lambda: torch.zeros(N, device=dev)  # noqa: E731
    zb = lambda: torch.zeros(N, dtype=torch.bool, device=dev)  # noqa: E731
    done, first_len, succ, retract = zb(), torch.zeros(N, dtype=torch.long, device=dev), z(), zb()
    reason = {k: zb() for k in ("timeout", "fall", "hand_far", "max_successes", "dropped")}
    lifted, t_lift, t_g0, t_g1 = zb(), z() - 1, z() - 1, z() - 1
    min_d = [z() + 9.0, z() + 9.0]  # 离子目标 0 / 1 最近的关键点误差
    snap = [dict(op=torch.zeros(N, 3, device=dev), oq=torch.zeros(N, 4, device=dev),
                 gp=torch.zeros(N, 3, device=dev), gq=torch.zeros(N, 4, device=dev)) for _ in range(2)]
    prev_s = env._successes.clone()
    # 撤离阶段（两个子目标都到了以后）：挂牌离挂好位 <= 7.5 mm / <= 15 mm 的步数
    # 撤离的引导奖励只在 <= 7.5 mm 时才给（precise_assembly_env.py 第 723–732 行）
    tol_ret = retract_tol * float(cfg.reward.keypoint_scale)
    tol_ins = float(cfg.precise_assembly.insertion_success_tolerance) * float(cfg.reward.keypoint_scale)
    rp_steps, rp_ret, rp_ins, rp_d = z(), z(), z(), z()
    # 子目标 2 阶段：每一步看挂牌相对挂钩在哪（classify_vs_peg），记下最后的状态、有没有到过挂钩下面
    last_cat = torch.full((N,), -1, dtype=torch.long, device=dev)
    ever_under, under_steps = zb(), z()

    def tag_in_hook_frame():
        Rh_T = matrix_from_quat(env.hole_quat_wxyz).transpose(1, 2)
        p = torch.einsum("nij,nj->ni", Rh_T, env.object.data.root_pos_w - o - env.hole_pos)
        return p, Rh_T @ matrix_from_quat(env.object.data.root_quat_w)

    # 第 5 课加的：撤离成功那一刻，手到底离开了多远？
    # 环境判撤离成功 = 5 个指尖到挂牌原点（手柄中点）的平均距离 > 10 cm，且挂牌离挂好位 <= 7.5 mm。
    # 成功的那一步环境就自动重开了，所以每步记下"上一步"的手，成功时取上一步的值。
    tag_boxes = tag_d.boxes()
    box_c = torch.tensor([b.center for b in tag_boxes], device=dev)  # 挂牌 5 块长方体的中心和半边长（挂牌坐标系）
    box_h = torch.tensor([[s / 2 for s in b.size] for b in tag_boxes], device=dev)
    hand_ids = [i for i, n in enumerate(env.robot.data.body_names) if n.startswith("left_")]  # 手上的连杆
    wrist_id = env.robot.data.body_names.index("iiwa14_link_7")  # 手腕（手掌装在这节上）

    def hand_tag_gap():  # 手上各连杆原点到挂牌表面的最近距离（连杆原点在手指里面，贴着时约 1 cm）
        R = matrix_from_quat(env.object.data.root_quat_w)
        pts = env.robot.data.body_pos_w[:, hand_ids] - env.object.data.root_pos_w.unsqueeze(1)
        rel = torch.einsum("nji,nlj->nli", R, pts).unsqueeze(2) - box_c
        return (rel.abs() - box_h).clamp(min=0).norm(dim=-1).flatten(1).min(dim=1).values

    prev_ftd, prev_gap, prev_wrist = z(), z(), torch.zeros(N, 3, device=dev)
    wrist_at_hang = torch.zeros(N, 3, device=dev)
    ret_ftd, ret_gap, ret_move = z(), z(), z()
    # 第 7 课第二轮加的：撤离成功前，挂牌是静静停在挂好位，还是晃着"路过"了 7.5 mm？
    # 环境在成功那一步就重开了，看不到成功那一步，只能看前一步的误差、和前 0.5 秒（30 步）里最大的误差
    ERR_WIN = 30
    err_hist = torch.zeros(N, ERR_WIN, device=dev)
    ret_err, ret_err_max = z(), z()
    # 第 7 课加的：挂上了却没撤离成功的回合，卡在判据的哪一半？
    # 撤离成功要同一步里同时满足：(a) 指尖平均 > retract_dist，(b) 挂牌 <= 7.5 mm。
    # 记下撤离阶段里指尖最远到过多远；第一次 (a) 成立时挂牌偏了多少；回合最后一步手和挂牌的状态。
    prev_err = z()
    rp_max_ftd, rp_min_err = z(), z() + 9.0
    # 第 7 课加的：手明显离开挂牌（连杆原点到挂牌表面 > 4 cm）的时刻，挂牌自己停在哪？
    # 手离开了还偏 = 挂牌自己停偏了；手一离开就进 7.5 mm = 是手碰着它
    AWAY, TOUCH = 0.04, 0.02
    ever_away, away_min_err, touch_steps = zb(), z() + 9.0, z()
    away_err = z()
    away_rel = torch.zeros(N, 3, device=dev)   # 最后一次"手离开"时，挂牌原点 - 挂好位，挂钩坐标系（x 左右，y 沿挂钩，z 上下）
    away_rot = torch.zeros(N, 3, device=dev)   # 同一时刻的角度误差，拆到挂牌自己的三根轴上（度）
    ever_far, err_first_far = zb(), z()
    # 第 8 课加的：手往哪个方向撤？挂牌是不是还挂在钩上？
    # 方向都在挂钩坐标系里：x 左右，y 沿挂钩（+ = 离墙远，也就是"往后退"），z 上下（+ = 往上）
    from hang_tag_design import HookDesign, hook_slide_range

    s_lo, s_hi = hook_slide_range(tag_d, HookDesign())
    y_unit = torch.tensor([0.0, 1.0, 0.0], device=dev).expand(N, 3)

    def slide_err():  # 挂牌沿挂钩停在 [s_lo, s_hi] 里哪儿都不算误差，只量其余方向（和环境里第 8 课补丁的算法一样）
        axis = quat_apply(env.hole_quat_wxyz, y_unit)
        op, gp = env.object.data.root_pos_w, env.goal_viz.data.root_pos_w
        sl = ((op - gp) * axis).sum(-1).clamp(s_lo, s_hi)
        return kp_dist(op, env.object.data.root_quat_w, gp + sl.unsqueeze(-1) * axis, env.goal_viz.data.root_quat_w)

    ft_ids = env._fingertip_body_ids
    prev_ft_rel, prev_wvec = torch.zeros(N, 3, device=dev), torch.zeros(N, 3, device=dev)  # 指尖平均 - 挂牌原点；手腕挂好后的位移
    ret_ft_rel, ret_wvec = torch.zeros(N, 3, device=dev), torch.zeros(N, 3, device=dev)
    prev_serr = z()  # 上一步的"钩上哪儿都算"误差
    prev_cat_ret = torch.full((N,), -1, dtype=torch.long, device=dev)  # 撤离阶段最后一步挂牌相对挂钩的状态（classify_vs_peg）

    t0 = time.time()
    step = 0
    while step < args.steps and not bool(done.all()):
        action = player.get_action(obs, is_deterministic=True)
        obs, _rew, dones, _infos = player.env_step(wrapped, action)
        dones = dones.reshape(-1).to(dev).bool()
        live = ~done
        newly = dones & live
        if newly.any():  # 这一步结束的回合：从环境存下的"回合末"数据里读结果（环境已经自动重开了）
            ef = env.extras.get("episode_final", {})
            succ[newly] = env._prev_episode_successes[newly].float()
            if "retract_success" in ef:
                retract[newly] = ef["retract_success"][newly].to(dev) > 0.5
                rn = newly & retract
                ret_ftd[rn], ret_gap[rn] = prev_ftd[rn], prev_gap[rn]
                ret_move[rn] = (prev_wrist[rn] - wrist_at_hang[rn]).norm(dim=-1)
                ret_err[rn] = prev_err[rn]
                ret_err_max[rn] = err_hist[rn].max(dim=1).values
                ret_ft_rel[rn], ret_wvec[rn] = prev_ft_rel[rn], prev_wvec[rn]
            for k in reason:
                if f"done_{k}" in ef:
                    reason[k][newly] = ef[f"done_{k}"][newly].to(dev) > 0.5
            first_len[newly] = step + 1
            done |= newly
        cont = live & ~newly  # 还在第 1 个回合里的
        s = env._successes
        new_lift = cont & env._lifted_object & ~lifted
        t_lift[new_lift] = step
        lifted |= cont & env._lifted_object
        t_g0[cont & (s >= 1) & (t_g0 < 0)] = step
        new_hang = cont & (s >= 2) & (t_g1 < 0)
        t_g1[new_hang] = step
        wrist = env.robot.data.body_pos_w[:, wrist_id]
        wrist_at_hang[new_hang] = wrist[new_hang]
        prev_ftd = torch.where(cont, env._curr_fingertip_distances.mean(dim=-1), prev_ftd)
        gap_all = hand_tag_gap()
        prev_gap = torch.where(cont, gap_all, prev_gap)
        prev_wrist = torch.where(cont.unsqueeze(1), wrist, prev_wrist)
        hq_inv = quat_inv(env.hole_quat_wxyz)
        ft_mean = env.robot.data.body_pos_w[:, ft_ids].mean(dim=1)
        prev_ft_rel = torch.where(cont.unsqueeze(1), quat_apply(hq_inv, ft_mean - env.object.data.root_pos_w), prev_ft_rel)
        prev_wvec = torch.where(cont.unsqueeze(1), quat_apply(hq_inv, wrist - wrist_at_hang), prev_wvec)
        prev_serr = torch.where(cont, slide_err(), prev_serr)
        d = env._keypoints_max_dist
        prev_err = torch.where(cont, d, prev_err)
        err_hist[:, step % ERR_WIN] = torch.where(cont, d, err_hist[:, step % ERR_WIN])
        in_ret = cont & env.retract_phase
        ftd_now = env._curr_fingertip_distances.mean(dim=-1)
        rp_max_ftd = torch.where(in_ret, torch.maximum(rp_max_ftd, ftd_now), rp_max_ftd)
        rp_min_err = torch.where(in_ret, torch.minimum(rp_min_err, d), rp_min_err)
        if in_ret.any():
            prev_cat_ret = torch.where(in_ret, classify_vs_peg(*tag_in_hook_frame(), tag_d), prev_cat_ret)
            gap_now = gap_all
            touch_steps += (in_ret & (gap_now < TOUCH)).float()
            away = in_ret & (gap_now > AWAY)
            if away.any():
                ever_away |= away
                away_min_err = torch.where(away, torch.minimum(away_min_err, d), away_min_err)
                away_err = torch.where(away, d, away_err)
                gq = env.goal_viz.data.root_quat_w
                oq = env.object.data.root_quat_w
                rel_now = quat_apply(quat_inv(env.hole_quat_wxyz),
                                     env.object.data.root_pos_w - env.goal_viz.data.root_pos_w) * 1000
                rot_now = torch.rad2deg(axis_angle_from_quat(quat_mul(quat_inv(gq), oq))).abs()
                away_rel = torch.where(away.unsqueeze(1), rel_now, away_rel)
                away_rot = torch.where(away.unsqueeze(1), rot_now, away_rot)
        first_far = in_ret & (ftd_now > retract_dist) & ~ever_far
        err_first_far[first_far] = d[first_far]
        ever_far |= first_far
        rp = in_ret.float()
        rp_steps += rp
        rp_ret += rp * (d <= tol_ret).float()
        rp_ins += rp * (d <= tol_ins).float()
        rp_d += rp * d
        in1 = cont & (s == 1)
        if in1.any():
            cat = classify_vs_peg(*tag_in_hook_frame(), tag_d)
            last_cat[in1] = cat[in1]
            ever_under |= in1 & (cat == 0)
            under_steps += (in1 & (cat == 0)).float()
        for k in (0, 1):
            m = cont & (s == k) & (prev_s == k) & (d < min_d[k])
            if m.any():
                min_d[k][m] = d[m]
                snap[k]["op"][m] = env.object.data.root_pos_w[m] - o[m]
                snap[k]["oq"][m] = env.object.data.root_quat_w[m]
                snap[k]["gp"][m] = env.goal_viz.data.root_pos_w[m] - o[m]
                snap[k]["gq"][m] = env.goal_viz.data.root_quat_w[m]
        prev_s = s.clone()
        step += 1
        if step % 300 == 0:
            say(f"{step} 步（{time.time() - t0:.0f} s），已结束第 1 回合的环境 {int(done.sum())}/{N}")

    valid = done & (first_len >= args.min_episode_steps)
    V = int(valid.sum())

    def frac(m) -> float:
        return float((m & valid).sum()) / max(V, 1)

    def q(x, qs=(0.25, 0.5, 0.75)):
        return [round(float(v), 1) for v in torch.quantile(x, torch.tensor(qs, device=dev))] if x.numel() else []

    res = dict(variant=args.variant, problem=args.problem, checkpoint=str(args.checkpoint), num_envs=N, steps=step,
               unfinished=int((~done).sum()), bad_init=int((done & ~valid).sum()), valid=V)
    res["lifted"] = frac(lifted | (succ >= 1))
    res["reach_pre"] = frac(succ >= 1)
    res["reach_hang"] = frac(succ >= 2)
    res["retract"] = frac(retract)
    res["official_success"] = res["reach_hang"]
    res["official_goal_ratio"] = float((succ[valid] / 2).clamp(max=1).mean()) if V else 0.0
    res["reasons"] = {k: frac(m) for k, m in reason.items()}
    fps = 60.0
    for name, t, m in (("t_lift", t_lift, t_lift >= 0), ("t_pre", t_g0, t_g0 >= 0), ("t_hang", t_g1, t_g1 >= 0)):
        res[name] = q(t[m & valid] / fps, (0.5,))

    # ---- 卡在"预挂位"之前（举起来了但没到）：最接近时差在哪 ----
    stuck0 = valid & (lifted | (succ >= 1)) & (succ < 1)
    sp = snap[0]
    pos_err = (sp["op"] - sp["gp"]).norm(dim=-1) * 1000
    ang_err = torch.rad2deg(2 * torch.acos((sp["oq"] * sp["gq"]).sum(-1).abs().clamp(max=1.0)))
    d_flip = kp_dist(sp["op"], sp["oq"], sp["gp"], quat_mul(sp["gq"], flip_q))
    flipped = d_flip < min_d[0]
    res["stuck_pre"] = dict(
        frac=frac(stuck0), min_err_mm=q(min_d[0][stuck0] * 1000), pos_err_mm=q(pos_err[stuck0]),
        ang_err_deg=q(ang_err[stuck0]), flipped=float(flipped[stuck0].float().mean()) if stuck0.any() else 0.0,
        within_30mm=float((min_d[0][stuck0] < 0.03).float().mean()) if stuck0.any() else 0.0,
    )
    # ---- 到了预挂位、没到挂好位：最接近时挂牌在挂钩坐标系里偏在哪 ----
    stuck1 = valid & (succ >= 1) & (succ < 2)
    sp = snap[1]
    hq_inv = quat_inv(env.hole_quat_wxyz)
    rel = quat_apply(hq_inv, sp["op"] - sp["gp"]) * 1000  # 挂牌原点 - 挂好位，挂钩坐标系：x 左右，y 沿挂钩，z 上下
    ang1 = torch.rad2deg(2 * torch.acos((sp["oq"] * sp["gq"]).sum(-1).abs().clamp(max=1.0)))
    # 角度误差拆到挂牌自己的三根轴上（目标姿态下：x = 手柄，朝上；y = 沿墙水平；z = 孔的轴线，沿挂钩）
    rv = torch.rad2deg(axis_angle_from_quat(quat_mul(quat_inv(sp["gq"]), sp["oq"]))).abs()
    res["stuck_hang"] = dict(
        frac=frac(stuck1), min_err_mm=q(min_d[1][stuck1] * 1000), dx_mm=q(rel[stuck1, 0]), dy_mm=q(rel[stuck1, 1]),
        dz_mm=q(rel[stuck1, 2]), ang_err_deg=q(ang1[stuck1]),
        rot_x_deg=q(rv[stuck1, 0]), rot_y_deg=q(rv[stuck1, 1]), rot_z_deg=q(rv[stuck1, 2]),
    )
    # ---- 子目标 2 阶段：卡住的回合最后停在哪；中途钻到挂钩下面的，有多少自己退出来又挂上了（第 5 课加的）----
    pre = valid & (succ >= 1)
    eu = ever_under & pre
    n1 = max(int(stuck1.sum()), 1)
    res["hang_stage"] = dict(
        last={k: float((stuck1 & (last_cat == i)).sum()) / n1 for i, k in enumerate(PEG_STATES)},
        ever_under=float(eu.sum()) / max(int(pre.sum()), 1), n_ever_under=int(eu.sum()),
        recovered=float((eu & (succ >= 2)).sum()) / max(int(eu.sum()), 1),
        under_s=q(under_steps[stuck1 & (last_cat == 0)] / fps),
    )
    # ---- 撤离阶段：挂牌有多少时间待在"给撤离奖励"的范围里 ----
    in_rp = valid & (rp_steps > 0)
    res["retract_phase"] = dict(
        n=int(in_rp.sum()), steps=q(rp_steps[in_rp] / fps), mean_err_mm=q(rp_d[in_rp] / rp_steps.clamp(min=1)[in_rp] * 1000),
        frac_within_ret=q(rp_ret[in_rp] / rp_steps.clamp(min=1)[in_rp] * 100),
        frac_within_ins=q(rp_ins[in_rp] / rp_steps.clamp(min=1)[in_rp] * 100),
        # 注意：回合结束那一步环境已经重置，读不到。最后一步才落进 7.5 mm 就撤离成功的回合也会被算进来，所以偏高
        never_within_ret=float((rp_ret[in_rp] == 0).float().mean()) if in_rp.any() else 0.0,
    )
    # ---- 到了挂好位、没能松手撤离 ----
    res["hang_no_retract"] = frac((succ >= 2) & ~retract)
    res["retract_dist"] = retract_dist
    # ---- 第 7 课加的：这些回合卡在判据的哪一半？（看的是回合最后一步之前的那一步，已经超时或掉了）----
    hn = valid & (succ >= 2) & ~retract
    nh = max(int(hn.sum()), 1)
    res["no_retract_why"] = dict(
        n=int(hn.sum()),
        timeout=float((hn & reason["timeout"]).sum()) / nh, fall=float((hn & reason["fall"]).sum()) / nh,
        never_far=float((hn & ~ever_far).sum()) / nh,  # 指尖平均从没超过判据距离：手没撤够
        max_ftd_cm=q(rp_max_ftd[hn & ~ever_far] * 100),
        far_but_off=float((hn & ever_far).sum()) / nh,  # 手撤够过，但那一刻挂牌已经偏出 7.5 mm
        err_first_far_mm=q(err_first_far[hn & ever_far] * 1000),
        end_err_mm=q(prev_err[hn] * 1000), end_ftd_cm=q(prev_ftd[hn] * 100), end_gap_cm=q(prev_gap[hn] * 100),
        end_touch=float((prev_gap[hn] < 0.02).float().mean()) if hn.any() else 0.0,
        end_err_ok=float((prev_err[hn] <= tol_ret).float().mean()) if hn.any() else 0.0,
        # 撤离阶段里挂牌到过 7.5 mm 以内吗？到过 = 本来挂正了、后来被弄偏；没到过 = 从一开始就没挂正
        # （失败的回合是超时结束的，不受"最后一步读不到"的影响）
        ever_ok=float((rp_ret[hn] > 0).float().mean()) if hn.any() else 0.0,
        err_min_mm=q(rp_min_err[hn] * 1000),
        # 第 7 课加的：手离开（> 4 cm）的时刻
        touch_frac=q(touch_steps[hn] / rp_steps.clamp(min=1)[hn] * 100),  # 撤离阶段里手贴着（< 2 cm）的时间占比 %
        ever_away=float((hn & ever_away).sum()) / nh,
        away_min_err_mm=q(away_min_err[hn & ever_away] * 1000),
        away_ok=float((away_min_err[hn & ever_away] <= tol_ret).float().mean()) if (hn & ever_away).any() else 0.0,
        away_err_mm=q(away_err[hn & ever_away] * 1000),
        away_dx_mm=q(away_rel[hn & ever_away, 0]), away_dy_mm=q(away_rel[hn & ever_away, 1]),
        away_dz_mm=q(away_rel[hn & ever_away, 2]),
        away_rot_x_deg=q(away_rot[hn & ever_away, 0]), away_rot_y_deg=q(away_rot[hn & ever_away, 1]),
        away_rot_z_deg=q(away_rot[hn & ever_away, 2]),
        # 第 8 课加的：回合最后，挂牌还挂在钩上吗（孔套在挂钩上 = classify_vs_peg 的"已穿进"）？手在挂牌哪个方向？
        end_on_hook=float((prev_cat_ret[hn] == 1).float().mean()) if hn.any() else 0.0,
        end_serr_mm=q(prev_serr[hn] * 1000),
        end_serr_ok=float((prev_serr[hn] <= tol_ret).float().mean()) if hn.any() else 0.0,
        end_ft_back_cm=q(prev_ft_rel[hn, 1] * 100), end_ft_up_cm=q(prev_ft_rel[hn, 2] * 100),
        end_ft_side_cm=q(prev_ft_rel[hn, 0] * 100),
        end_wrist_back_cm=q(prev_wvec[hn, 1] * 100), end_wrist_up_cm=q(prev_wvec[hn, 2] * 100),
    )
    # ---- 撤离成功的那一刻：手离开了多远（第 5 课加的）----
    rs = valid & retract
    res["retract_how"] = dict(
        n=int(rs.sum()), ftd_cm=q(ret_ftd[rs] * 100), gap_cm=q(ret_gap[rs] * 100),
        touch=float((ret_gap[rs] < 0.02).float().mean()) if rs.any() else 0.0,
        wrist_move_cm=q(ret_move[rs] * 100), t_release_s=q((first_len[rs] - 1 - t_g1[rs]) / fps),
        # 第 7 课第二轮：成功前一步的误差；前一步已经 <= 7.5 mm 的比例；成功前 0.5 秒里最大的误差
        err_prev_mm=q(ret_err[rs] * 1000),
        prev_ok=float((ret_err[rs] <= tol_ret).float().mean()) if rs.any() else 0.0,
        err_max_05s_mm=q(ret_err_max[rs] * 1000),
        # 第 8 课加的：撤离成功那一刻，指尖平均在挂牌原点的哪个方向；挂好以后手腕往哪儿挪了（挂钩坐标系，cm）
        ft_back_cm=q(ret_ft_rel[rs, 1] * 100), ft_up_cm=q(ret_ft_rel[rs, 2] * 100), ft_side_cm=q(ret_ft_rel[rs, 0] * 100),
        wrist_back_cm=q(ret_wvec[rs, 1] * 100), wrist_up_cm=q(ret_wvec[rs, 2] * 100),
        wrist_side_cm=q(ret_wvec[rs, 0] * 100),
        # 手腕往下挪的比往后挪的多（"往下跑"）
        wrist_down_major=float((-ret_wvec[rs, 2] > ret_wvec[rs, 1]).float().mean()) if rs.any() else 0.0,
    )
    res["criterion"] = criterion_text(cfg)
    say(f"评估完成：{step} 步，用时 {time.time() - t0:.0f} s")
    print(PREFIX + json.dumps(res, ensure_ascii=False), flush=True)
    env.close()
    sys.stdout.flush()
    os._exit(0)


# =============================================================================
# Driver：每组实验开一个子进程（Isaac Sim 不能在一个进程里重建不同的场景），最后打印对比表
# =============================================================================
def pct(x: float) -> str:
    return f"{x * 100:5.1f}%"


def fmt_q(v: list, unit: str, nd: int = 0) -> str:
    if not v:
        return "-"
    return f"{v[1]:.{nd}f}{unit}（{v[0]:.{nd}f}~{v[2]:.{nd}f}）" if len(v) == 3 else f"{v[0]:.1f}{unit}"


def print_table(results: dict) -> None:
    cols = [v for v in VARIANTS if v in results]
    w = 22

    def row(label, f):
        print(f"  {label:26s}" + "".join(f"{f(results[c]):>{w}s}" for c in cols))

    print("\n" + "=" * 90)
    print(f"  {'':26s}" + "".join(f"{VARIANTS[c]:>{w - 2}s}" for c in cols))
    print("-" * 90)
    row("有效回合（开局不稳定剔除）", lambda r: f"{r['valid']}（剔除 {r['bad_init']}）")
    row("1. 把挂牌举起来", lambda r: pct(r["lifted"]))
    row("2. 到达预挂位（子目标 1）", lambda r: pct(r["reach_pre"]))
    row("3. 到达挂好位（子目标 2）", lambda r: pct(r["reach_hang"]))
    row("4. 松手撤离成功", lambda r: pct(r["retract"]))
    print("-" * 90)
    row("官方口径 success", lambda r: pct(r["official_success"]))
    row("官方口径 goal_ratio", lambda r: pct(r["official_goal_ratio"]))
    row("用时中位数：举起", lambda r: fmt_q(r["t_lift"], " s"))
    row("用时中位数：到预挂位", lambda r: fmt_q(r["t_pre"], " s"))
    row("用时中位数：到挂好位", lambda r: fmt_q(r["t_hang"], " s"))
    row("回合怎么结束的：超时", lambda r: pct(r["reasons"]["timeout"]))
    row("              ：掉地上", lambda r: pct(r["reasons"]["fall"]))
    row("              ：手离太远", lambda r: pct(r["reasons"]["hand_far"]))
    row("              ：完成（含撤离）", lambda r: pct(r["reasons"]["max_successes"]))
    print("-" * 90)
    print("  [卡在预挂位之前] 举起来了，但没到预挂位的回合，离预挂位最近的那一刻：")
    row("    占全部有效回合", lambda r: pct(r["stuck_pre"]["frac"]))
    row("    关键点误差 中位（四分位）", lambda r: fmt_q(r["stuck_pre"]["min_err_mm"], " mm"))
    row("    其中位置误差", lambda r: fmt_q(r["stuck_pre"]["pos_err_mm"], " mm"))
    row("    其中角度误差", lambda r: fmt_q(r["stuck_pre"]["ang_err_deg"], "°"))
    row("    最近时 < 30 mm 的比例", lambda r: pct(r["stuck_pre"]["within_30mm"]))
    row("    拿反了面（翻过来更近）", lambda r: pct(r["stuck_pre"]["flipped"]))
    print("  [卡在挂好位之前] 到了预挂位，但没到挂好位的回合，离挂好位最近的那一刻：")
    row("    占全部有效回合", lambda r: pct(r["stuck_hang"]["frac"]))
    row("    关键点误差 中位（四分位）", lambda r: fmt_q(r["stuck_hang"]["min_err_mm"], " mm"))
    row("    沿挂钩方向 dy（+ = 离墙远）", lambda r: fmt_q(r["stuck_hang"]["dy_mm"], " mm"))
    row("    上下 dz（+ = 偏高）", lambda r: fmt_q(r["stuck_hang"]["dz_mm"], " mm"))
    row("    左右 dx", lambda r: fmt_q(r["stuck_hang"]["dx_mm"], " mm"))
    row("    角度误差", lambda r: fmt_q(r["stuck_hang"]["ang_err_deg"], "°"))
    row("      绕挂钩轴摆（挂牌 z）", lambda r: fmt_q(r["stuck_hang"].get("rot_z_deg", []), "°"))
    row("      朝墙前后倾（挂牌 y）", lambda r: fmt_q(r["stuck_hang"].get("rot_y_deg", []), "°"))
    row("      绕手柄扭（挂牌 x）", lambda r: fmt_q(r["stuck_hang"].get("rot_x_deg", []), "°"))
    hs = lambda r: r.get("hang_stage")  # noqa: E731
    if any(hs(results[c]) for c in cols):
        print("  [子目标 2 阶段] 卡住的回合（到了预挂位、没挂上）最后停在哪：")
        for k, label in PEG_STATES.items():
            row(f"    {label}", lambda r, k=k: pct(hs(r)["last"][k]) if hs(r) else "-")
        row("    中途到过挂钩下面（占到了预挂位的）", lambda r: pct(hs(r)["ever_under"]) if hs(r) else "-")
        row("      其中后来自己退出来又挂上了", lambda r: pct(hs(r)["recovered"]) if hs(r) else "-")
    row("  [到了挂好位、没撤离成功]", lambda r: pct(r["hang_no_retract"]))
    nw = lambda r: r.get("no_retract_why") if r.get("no_retract_why", {}).get("n") else None  # noqa: E731
    if any(nw(results[c]) for c in cols):
        print("    这些回合卡在判据的哪一半？（撤离成功 = 同一步里 指尖够远 且 挂牌 <= 7.5 mm）")
        row("      回合数", lambda r: str(nw(r)["n"]) if nw(r) else "-")
        row("      以超时结束 / 以掉地上结束", lambda r: f"{pct(nw(r)['timeout'])} /{pct(nw(r)['fall'])}" if nw(r) else "-")
        row("      手一直没撤够（指尖从没够远）", lambda r: pct(nw(r)["never_far"]) if nw(r) else "-")
        row("        指尖最远到过", lambda r: fmt_q(nw(r)["max_ftd_cm"], " cm", 1) if nw(r) else "-")
        row("      手撤够过，但那一刻挂牌已偏", lambda r: pct(nw(r)["far_but_off"]) if nw(r) else "-")
        row("        第一次够远时挂牌误差", lambda r: fmt_q(nw(r)["err_first_far_mm"], " mm") if nw(r) else "-")
        row("      撤离阶段挂牌到过 7.5 mm 以内", lambda r: pct(nw(r)["ever_ok"]) if nw(r) and "ever_ok" in nw(r) else "-")
        row("        撤离阶段挂牌误差最小到", lambda r: fmt_q(nw(r).get("err_min_mm", []), " mm") if nw(r) else "-")
        if any("ever_away" in (nw(results[c]) or {}) for c in cols):
            row("      撤离阶段手贴着（< 2 cm）的时间占比", lambda r: fmt_q(nw(r)["touch_frac"], "%") if nw(r) else "-")
            row("      手离开过挂牌（> 4 cm）", lambda r: pct(nw(r)["ever_away"]) if nw(r) else "-")
            row("        手离开时挂牌误差最小到", lambda r: fmt_q(nw(r)["away_min_err_mm"], " mm") if nw(r) else "-")
            row("        其中手离开时进过 7.5 mm", lambda r: pct(nw(r)["away_ok"]) if nw(r) else "-")
            row("        最后一次手离开时：误差", lambda r: fmt_q(nw(r)["away_err_mm"], " mm") if nw(r) else "-")
            row("          左右 dx", lambda r: fmt_q(nw(r)["away_dx_mm"], " mm") if nw(r) else "-")
            row("          沿挂钩 dy（+ = 离墙远）", lambda r: fmt_q(nw(r)["away_dy_mm"], " mm") if nw(r) else "-")
            row("          上下 dz（+ = 偏高）", lambda r: fmt_q(nw(r)["away_dz_mm"], " mm") if nw(r) else "-")
            row("          绕手柄扭（挂牌 x）", lambda r: fmt_q(nw(r)["away_rot_x_deg"], "°") if nw(r) else "-")
            row("          朝墙前后倾（挂牌 y）", lambda r: fmt_q(nw(r)["away_rot_y_deg"], "°") if nw(r) else "-")
            row("          绕挂钩轴摆（挂牌 z）", lambda r: fmt_q(nw(r)["away_rot_z_deg"], "°") if nw(r) else "-")
        row("      回合最后：挂牌误差", lambda r: fmt_q(nw(r)["end_err_mm"], " mm") if nw(r) else "-")
        row("        其中挂牌还在 7.5 mm 以内", lambda r: pct(nw(r)["end_err_ok"]) if nw(r) else "-")
        row("      回合最后：指尖到挂牌原点", lambda r: fmt_q(nw(r)["end_ftd_cm"], " cm", 1) if nw(r) else "-")
        row("      回合最后：手离挂牌表面", lambda r: fmt_q(nw(r)["end_gap_cm"], " cm", 1) if nw(r) else "-")
        row("        其中 < 2 cm（手还贴着挂牌）", lambda r: pct(nw(r)["end_touch"]) if nw(r) else "-")
    print("  [撤离阶段] 两个子目标都到了以后，挂牌离挂好位的误差（撤离引导奖励只在 <= 7.5 mm 时才给）：")
    rp = lambda r: r.get("retract_phase", {})  # noqa: E731
    row("    撤离阶段的平均误差", lambda r: fmt_q(rp(r).get("mean_err_mm", []), " mm"))
    row("    <= 7.5 mm 的时间占比", lambda r: fmt_q(rp(r).get("frac_within_ret", []), "%"))
    row("    <= 15 mm 的时间占比", lambda r: fmt_q(rp(r).get("frac_within_ins", []), "%"))
    row("    一次都没进过 7.5 mm（偏高，见教程 6.7）", lambda r: pct(rp(r)["never_within_ret"]) if rp(r) else "-")
    rh = lambda r: r.get("retract_how") if r.get("retract_how", {}).get("n") else None  # noqa: E731
    if any(rh(results[c]) for c in cols):
        rd = next((results[c].get("retract_dist", 0.1) for c in cols), 0.1)
        print(f"  [撤离成功的那一刻] 环境的判据：指尖到挂牌原点（手柄中点）平均 > {rd * 100:.0f} cm，挂牌 <= 7.5 mm：")
        row("    指尖到挂牌原点的平均距离", lambda r: fmt_q(rh(r)["ftd_cm"], " cm", 1) if rh(r) else "-")
        row("    手离挂牌表面最近（连杆原点）", lambda r: fmt_q(rh(r)["gap_cm"], " cm", 1) if rh(r) else "-")
        row("    其中 < 2 cm（基本还贴着）", lambda r: pct(rh(r)["touch"]) if rh(r) else "-")
        row("    挂好后手腕移动了多远", lambda r: fmt_q(rh(r)["wrist_move_cm"], " cm", 1) if rh(r) else "-")
        row("    挂好到撤离成功用时", lambda r: fmt_q(rh(r)["t_release_s"], " s", 1) if rh(r) else "-")
        # 第 7 课第二轮加的（旧结果文件里没有，显示 -）
        row("    成功前一步的挂牌误差", lambda r: fmt_q(rh(r)["err_prev_mm"], " mm") if rh(r) and "err_prev_mm" in rh(r) else "-")
        row("      其中前一步已经 <= 7.5 mm", lambda r: pct(rh(r)["prev_ok"]) if rh(r) and "prev_ok" in rh(r) else "-")
        row("    成功前 0.5 秒里最大的挂牌误差", lambda r: fmt_q(rh(r)["err_max_05s_mm"], " mm") if rh(r) and "err_max_05s_mm" in rh(r) else "-")
        if any("ft_back_cm" in (rh(results[c]) or {}) for c in cols):  # 第 8 课加的
            print("    指尖平均在挂牌原点的哪儿（挂钩坐标系）：")
            row("      往后（沿挂钩朝外）", lambda r: fmt_q(rh(r)["ft_back_cm"], " cm", 1) if rh(r) else "-")
            row("      往上（负数 = 在下面）", lambda r: fmt_q(rh(r)["ft_up_cm"], " cm", 1) if rh(r) else "-")
            row("      左右", lambda r: fmt_q(rh(r)["ft_side_cm"], " cm", 1) if rh(r) else "-")
            print("    挂好以后手腕挪了多少：")
            row("      往后", lambda r: fmt_q(rh(r)["wrist_back_cm"], " cm", 1) if rh(r) else "-")
            row("      往上（负数 = 往下）", lambda r: fmt_q(rh(r)["wrist_up_cm"], " cm", 1) if rh(r) else "-")
            row("      左右", lambda r: fmt_q(rh(r)["wrist_side_cm"], " cm", 1) if rh(r) else "-")
            row("      往下挪的比往后挪的多", lambda r: pct(rh(r)["wrist_down_major"]) if rh(r) else "-")
    if any("end_on_hook" in (nw(results[c]) or {}) for c in cols):  # 第 8 课加的
        print("  [到了挂好位、没撤离成功] 回合最后：")
        row("    挂牌还套在挂钩上", lambda r: pct(nw(r)["end_on_hook"]) if nw(r) else "-")
        row("    钩上哪儿都算的误差", lambda r: fmt_q(nw(r)["end_serr_mm"], " mm") if nw(r) else "-")
        row("      其中 <= 7.5 mm", lambda r: pct(nw(r)["end_serr_ok"]) if nw(r) else "-")
        row("    指尖平均在挂牌原点往后", lambda r: fmt_q(nw(r)["end_ft_back_cm"], " cm", 1) if nw(r) else "-")
        row("    指尖平均在挂牌原点往上", lambda r: fmt_q(nw(r)["end_ft_up_cm"], " cm", 1) if nw(r) else "-")
        row("    手腕挂好后往后挪", lambda r: fmt_q(nw(r)["end_wrist_back_cm"], " cm", 1) if nw(r) else "-")
        row("    手腕挂好后往上挪", lambda r: fmt_q(nw(r)["end_wrist_up_cm"], " cm", 1) if nw(r) else "-")
    crit = next((results[c].get("criterion") for c in cols if results[c].get("criterion")), None)
    if crit:
        print(f"  撤离判据：{crit}")
    print("=" * 90)


def run_driver(args) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    say(f"策略：{args.checkpoint}")
    results = {}
    run_name = run_suffix(args.problem, args.tag)
    for v in args.variants:
        suffix = f"_{run_name}" if run_name else ""
        log = LOG_DIR / f"ht4_{v}{suffix}.log"
        say(f"===== {VARIANTS[v]}（{v}）：{args.num_envs} 个回合，日志 {log} =====")
        cmd = [sys.executable, "-X", "utf8", "-u", __file__, "--worker", "--variant", v, "--problem", args.problem,
               "--checkpoint", args.checkpoint, "--num_envs", str(args.num_envs), "--steps", str(args.steps),
               "--min_episode_steps", str(args.min_episode_steps)]
        if args.retract_dist is not None:
            cmd += ["--retract_dist", str(args.retract_dist)]
        cmd += (["--slide"] if args.slide else []) + (["--back"] if args.back else [])
        if args.hold > 0:
            cmd += ["--hold", str(args.hold)]
        with log.open("w", encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", cwd=str(REPO))
            for line in proc.stdout:
                f.write(line)
                if line.startswith("[ht4]"):
                    print("  " + line.rstrip(), flush=True)
                elif line.startswith(PREFIX):
                    results[v] = json.loads(line[len(PREFIX):])
            proc.wait()
        if v not in results:
            say(f"{v} 没有拿到结果，看日志 {log}")
    if results:
        print_table(results)
        name = f"ht4_results_{run_name}.json" if run_name else "ht4_results.json"
        (LOG_DIR / name).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


# =============================================================================
# --film：1 套桌子 + 渲染相机，拍下一次完整的"举起 -> 预挂位 -> 挂好位"，拼成一张 6 格图
# =============================================================================
def run_film(args) -> None:  # noqa: C901
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless, la.enable_cameras = True, True
    la.kit_args = "--/app/vulkan=false"  # 开了渲染就要换 D3D12（见第 3 课）
    app = AppLauncher(la).app

    import gymnasium as gym
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont

    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import _apply_env_overrides, _configure_agent, _load_env_cfg
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from rl_games.torch_runner import Runner, _load_checkpoint_weights

    cfg = _load_env_cfg(TASK_ID)
    film_extra = criterion_overrides(args)  # 第 7、8 课：按改过的撤离判据拍
    _apply_env_overrides(cfg, problem=args.problem, goal_mode="preInsertAndFinal", random_goal_fraction=0.0,
                         insertion_success_tolerance=None,
                         retract_success_tolerance=float(cfg.precise_assembly.retract_success_tolerance),
                         num_envs=1, sim_device="cuda:0", sdf=False, keep_dr=False, extra_overrides=film_extra)
    cfg.seed = int(args.seed or 0)
    cfg.viewer.resolution = (640, 480)
    cfg.sim.render.rendering_mode = "quality"
    cfg.sim.render.antialiasing_mode = "DLAA"
    mod, cls = gym.spec(TASK_ID).entry_point.split(":")
    env = getattr(__import__(mod, fromlist=[cls]), cls)(cfg=cfg, render_mode="rgb_array")
    agent_cfg = _configure_agent(TASK_ID, AGENT, rl_device="cuda:0", num_envs=1, deterministic=True,
                                 games=10**9, extra_overrides={})
    wrapped = register_rlgames_env(env, rl_device="cuda:0",
                                   clip_obs=float(agent_cfg["params"]["env"].get("clip_observations", math.inf)),
                                   clip_actions=float(agent_cfg["params"]["env"].get("clip_actions", math.inf)))
    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.set_weights(_load_checkpoint_weights(player, str(args.checkpoint)))
    player.has_batch_dimension = True
    player.reset()
    if args.seed is not None:  # runner.load() 会把随机种子重设成 agent 配置里的 42，所以要在开局前再设一次
        torch.manual_seed(int(args.seed))
        np.random.seed(int(args.seed))
    obs = player.env_reset(wrapped)

    def aim() -> None:  # 从侧面看墙板和挂钩：挂钩伸向画面右边，挂牌顺着挂钩套进去看得最清楚
        h = (env.scene.env_origins[0] + env.hole_pos[0]).tolist()
        env.sim.set_camera_view([h[0] + 0.75, h[1] + 0.15, h[2] + 0.40], [h[0], h[1] + 0.12, h[2] + 0.22])

    aim()
    env.render()
    frames, t_ep, after_hang, episodes, retracted = [], 0, None, 1, False
    for _ in range(args.steps):
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        t_ep += 1
        if bool(dones.reshape(-1)[0]):
            if after_hang is not None:
                ef = env.extras.get("episode_final", {})
                retracted = "retract_success" in ef and float(ef["retract_success"][0]) > 0.5
                break
            say(f"第 {episodes} 回合没挂上（到第 {int(env._prev_episode_successes[0])} 个子目标），换下一回合")
            frames, t_ep, episodes = [], 0, episodes + 1
            aim()
            continue
        s = int(env._successes[0])
        if s >= 2 and after_hang is None:
            after_hang = t_ep
        if t_ep % (2 if after_hang else 6) == 0 or (s >= 1 and frames and frames[-1]["s"] < s):
            frames.append(dict(t=t_ep / 60.0, s=s, lifted=bool(env._lifted_object[0]), img=env.render().copy(),
                               d=float(env._keypoints_max_dist[0])))
        if after_hang is not None and t_ep - after_hang >= 180:  # 挂好后再拍 3 秒：它会不会松手？
            break
    if after_hang is None:
        say("没拍到挂好的回合，换个 --seed 再试")
        env.close()
        os._exit(1)

    def first(pred):
        return next(f for f in frames if pred(f))

    f_lift = first(lambda f: f["lifted"])
    f_pre = first(lambda f: f["s"] >= 1)
    f_hang = first(lambda f: f["s"] >= 2)
    if retracted:  # 第 5 课微调后的策略会松手：后两格换成"松手中"和"撤离成功"
        rel = [f for f in frames if f["t"] > f_hang["t"]]
        picks = [(frames[0], "开局"), (f_lift, "举起来了"), (f_pre, "到达预挂位（子目标 1）"),
                 (f_hang, "套进挂钩，到达挂好位（子目标 2）"), (rel[len(rel) // 2] if rel else f_hang, "松手、把手撤开"),
                 (frames[-1], "撤离成功：挂牌留在挂钩上")]
    else:  # 挂上了但没撤离成功。可能一直攥着（Play 原版），也可能松了手但挂牌没落进 7.5 mm（第 6 课），所以只写误差
        rel = [f for f in frames if f["t"] > f_hang["t"]]
        picks = [(frames[0], "开局"), (f_lift, "举起来了"), (f_pre, "到达预挂位（子目标 1）"),
                 (f_hang, "套进挂钩，到达挂好位（子目标 2）"),
                 (rel[len(rel) // 2] if rel else f_hang, "挂好 1.5 秒后"),
                 (frames[-1], f"挂好 3 秒后：没算撤离成功（误差 {frames[-1]['d'] * 1000:.0f} mm）")]
    W, H, bar = 640, 480, 44
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 24)
    sheet = Image.new("RGB", (3 * W, 2 * (H + bar)), "white")
    for i, (f, cap) in enumerate(picks):
        x, y = (i % 3) * W, (i // 3) * (H + bar)
        sheet.paste(Image.fromarray(f["img"]), (x, y + bar))
        ImageDraw.Draw(sheet).text((x + 12, y + 8), f"{f['t']:.1f} s  {cap}", fill="black", font=font)
    run_name = run_suffix(args.problem, args.tag)
    out = HERE / "figures" / (f"ht5_rollout_{run_name}.png" if run_name else "ht4_zero_shot_rollout.png")
    sheet.save(out)
    say(f"第 {episodes} 回合挂上了（{'撤离成功' if retracted else '没算撤离成功'}）；已保存 {out}")
    say("各格时间 / 关键点误差：" + "，".join(f"{f['t']:.1f}s {f['d'] * 1000:.0f}mm" for f, _ in picks))
    env.close()
    os._exit(0)


if __name__ == "__main__":
    a = parse_args()
    if a.film:
        run_film(a)
    else:
        run_worker(a) if a.worker else run_driver(a)
