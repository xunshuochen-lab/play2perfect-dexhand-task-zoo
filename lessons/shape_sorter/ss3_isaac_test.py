"""方柱插墙 · 第 3 课（下）：在 Isaac Sim 里验证"最近等价目标"补丁，顺便重新量一次松手后的下垂。
（约 4 分钟；加 --images 还会拍 3 张图，多 2~3 分钟）

运行（Isaac Sim 环境，要显卡）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss3_isaac_test.py --images

检查：
  1. 配置读进来了：8 个对称变换、切换门槛 10°
  2. 开局时补丁挑了哪个等价目标；比起原来的单一目标，方柱少转多少度（和第 1 课的纯计算对比）
  3. 把方柱直接摆在 8 个等价目标上：原来的误差 0 / 43 / 61 / 215 mm，打补丁后应该全是 0；
     策略看到的 keypoints_rel_goal 也应该是 0
  4. 门槛：在环境里把方柱从 0° 拧到 90° 再拧回来，看在哪里换目标（门槛 10°：应该在 50° / 40° 换）
  5. 正常跑 env.step：手臂不动 1.5 秒 + 随机动作 2 秒。目标跳了几次；每一步都满足"当前目标最多比转角最小的那个多转 10°"；
     奖励没有 NaN
  6. 在 Isaac 里重新量第 2 课的"松手后下垂"：把方柱直接插进孔里，8 种深度 x 8 种等价姿态，2 秒后误差多少，和 MuJoCo 比
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

if not sys.flags.utf8_mode:
    import subprocess

    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\play2perfect")
FIG_DIR = HERE / "figures"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

TASK_ID = "Isaacsimenvs-ShapeSorter-Direct-v0"
N = 64
DEPTHS_CM = (5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.0)
# 第 2 课 ss2_retract_threshold.py（MuJoCo）：推到这个深度松手，2 秒后的判据误差（mm）；None = 掉出来了
MUJOCO_MM = {5.0: 9.2, 4.5: 12.2, 4.0: 16.8, 3.5: 22.2, 3.0: 28.3, 2.5: 35.1, 2.0: 43.9, 1.0: None}


def say(msg: str = "") -> None:
    print(f"[ss3] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", action="store_true", help="拍图（要开渲染，慢一些）")
    args = ap.parse_args()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    la.enable_cameras = bool(args.images)
    if args.images:  # 这台机器开渲染要用 D3D12，默认的 Vulkan 会崩（见挂牌第 3 课）
        la.kit_args = "--/app/vulkan=false"
    app = AppLauncher(la).app
    try:
        run(args)
    finally:
        app.close()


def run(args) -> None:  # noqa: C901  （按检查顺序一路写下来，方便对照教程阅读）
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_inv, quat_mul

    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import _load_env_cfg
    from isaacsimenvs.tasks.play.utils.obs_utils import _keypoints_world, compute_intermediate_values
    from ss_design import PegDesign, PlaqueDesign, insert_pose, mat_to_quat_wxyz, symmetries

    cfg = _load_env_cfg(TASK_ID)
    cfg.scene.num_envs = N
    cfg.scene.env_spacing = 2.0  # 拍近景时别把隔壁的墙拍进来；不影响物理
    cfg.seed = 0
    if args.images:
        cfg.viewer.resolution = (960, 720)
        cfg.sim.render.rendering_mode = "quality"
        cfg.sim.render.antialiasing_mode = "DLAA"
    pc = cfg.precise_assembly
    mod_name, cls_name = gym.spec(TASK_ID).entry_point.split(":")
    env_cls = getattr(__import__(mod_name, fromlist=[cls_name]), cls_name)
    t0 = time.time()
    env = env_cls(cfg=cfg, render_mode="rgb_array" if args.images else None)
    say(f"场景搭好了，用时 {time.time() - t0:.0f} s（{N} 套桌子）")
    dev, o = env.device, env.scene.env_origins
    SYM = env._goal_sym_quats
    S = SYM.shape[0]
    names = [n for n, _ in symmetries()]
    kp_fixed = env._keypoint_offsets_fixed
    margin = float(pc.goal_symmetry_switch_margin_deg)

    def ang_deg(a, b):
        return torch.rad2deg(2 * torch.acos((a * b).sum(-1).abs().clamp(max=1.0)))

    def member_errors(goal_pos, base_q, obj_pos, obj_q, rot_only=False):
        """方柱离 8 个等价目标各多远（关键点误差，m）：(N, S)。这里独立再算一遍来核对补丁。
        rot_only=True：只比姿态（把方柱和目标放在同一个点上再比关键点）。补丁不按这个挑，见 member_angles。"""
        if rot_only:
            goal_pos, obj_pos = torch.zeros_like(goal_pos), torch.zeros_like(obj_pos)
        cand = quat_mul(base_q.repeat_interleave(S, 0), SYM.repeat(N, 1))
        ck = _keypoints_world(goal_pos.repeat_interleave(S, 0), cand, kp_fixed.repeat_interleave(S, 0))
        ok = _keypoints_world(obj_pos, obj_q, kp_fixed)
        return (ck.view(N, S, -1, 3) - ok.unsqueeze(1)).norm(dim=-1).amax(dim=-1)

    def errs_now(rot_only=False):
        return member_errors(env.goal_viz.data.root_pos_w, env._goal_base_quat,
                             env.object.data.root_pos_w, env.object.data.root_quat_w, rot_only)

    def member_angles():
        """方柱转到 8 个等价目标各要转多少度：(N, S)。补丁就是按这个挑的，这里独立再算一遍来核对。"""
        cand = quat_mul(env._goal_base_quat.repeat_interleave(S, 0), SYM.repeat(N, 1)).view(N, S, 4)
        return ang_deg(cand, env.object.data.root_quat_w.unsqueeze(1))

    def angle_table(keep):
        """四种挑法要转的角度：单一目标 / 按关键点误差挑（含位置：第一版）/ 按关键点误差挑（只比姿态：第二版）
        / 按转角挑（补丁）。"""
        qo, qb = env.object.data.root_quat_w[keep], env._goal_base_quat[keep]
        out = [ang_deg(qo, qb)]
        for rot_only in (False, True):
            k = errs_now(rot_only).argmin(dim=1)[keep]
            out.append(ang_deg(qo, quat_mul(qb, SYM[k])))
        out.append(ang_deg(qo, env.goal_viz.data.root_quat_w[keep]))
        return out

    LABELS = ["单一目标（原来）              ", "按关键点误差挑，含位置（第一版）",
              "按关键点误差挑，只比姿态（第二版）", "按转角挑（补丁）              "]

    def stats(v, unit="", fmt=".1f"):
        v = v.float()
        return (f"平均 {v.mean():{fmt}}{unit}，中位数 {v.median():{fmt}}{unit}，最大 {v.max():{fmt}}{unit}")

    # ------------------------------------------------------------------ 1
    say(f"[检查 1] goal_symmetries：YAML 里 {len(pc.goal_symmetries)} 个，环境里 {S} 个；"
        f"切换门槛 {margin:.0f}°")
    for i, (n, q) in enumerate(zip(names, SYM.tolist())):
        say(f"    {i}  {n:14s} ({', '.join(f'{v:+.3f}' for v in q)})")

    # ------------------------------------------------------------------ 2
    say()
    say("[检查 2] 开局（重开 10 次，共 640 局）：补丁挑的等价目标，和原来的单一目标比")
    rows, ks, free_ok = [[], [], [], []], [], True
    everyone = torch.ones(N, dtype=torch.bool, device=dev)
    for _ in range(10):
        env.reset()
        k = env._goal_sym_idx.clone()
        free_ok &= bool((member_angles().argmin(dim=1) == k).all())
        for r, a in zip(rows, angle_table(everyone)):
            r.append(a)
        ks.append(k)
    rows, ks = [torch.cat(r) for r in rows], torch.cat(ks)
    say(f"    开局挑的都是转角最小的那个：{'是' if free_ok else '否!'}")
    say("    方柱要转的角度：")
    for lab, r in zip(LABELS, rows):
        say(f"        {lab}：{stats(r, '°')}")
    cnt = torch.bincount(ks, minlength=S).tolist()
    say("    挑中各个等价目标的次数：" + "，".join(f"{i}:{c}" for i, c in enumerate(cnt)))
    say("    （第 1 课纯计算：随便摆 127° -> 63°；平躺 130° -> 45°。开局时方柱还在半空、姿态随机，所以更接近'随便摆'）")

    # ------------------------------------------------------------------ 3
    say()
    say("[检查 3] 把方柱直接摆在当前目标（预插位）的 8 个等价姿态上（第 i 套桌子摆第 i % 8 个）：")
    env.reset()
    j = torch.arange(N, device=dev) % S
    gp, qb = env.goal_viz.data.root_pos_w.clone(), env._goal_base_quat.clone()
    tq = quat_mul(qb, SYM[j])
    env.object.write_root_pose_to_sim(torch.cat([gp, tq], dim=-1))
    env.object.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
    err_b = member_errors(gp, qb, gp, tq)[:, 0]
    kpo = env._keypoint_offsets * env._object_scale_multiplier.unsqueeze(1)  # 观测用的关键点
    obj_kpo = _keypoints_world(gp, tq, kpo)
    obs_b = (obj_kpo - _keypoints_world(gp, qb, kpo)).norm(dim=-1).amax(dim=-1)
    env._update_symmetric_goal(None, free=False)  # 补丁：和 env.step 里调用的是同一个函数
    compute_intermediate_values(env)  # 环境自己算奖励 / 判成功用的误差
    err_a = env._keypoints_max_dist.clone()
    obs_a = (obj_kpo - _keypoints_world(env.goal_viz.data.root_pos_w, env.goal_viz.data.root_quat_w, kpo)
             ).norm(dim=-1).amax(dim=-1)
    say(f"    {'摆法':16s} {'原来的误差':>9s} {'补丁后误差':>9s} {'观测 原来':>9s} {'观测 补丁后':>10s}  补丁挑中")
    for m in range(S):
        sel = j == m
        say(f"    {names[m]:14s} {err_b[sel].max() * 1000:8.1f}mm {err_a[sel].max() * 1000:8.2f}mm "
            f"{obs_b[sel].max() * 1000:8.1f}mm {obs_a[sel].max() * 1000:9.2f}mm   "
            f"{'都是第 %d 个' % m if bool((env._goal_sym_idx[sel] == m).all()) else '不对!'}")
    say("    （'观测'= 策略输入 keypoints_rel_goal 里最长的那个箭头，没加观测噪声）")

    # ------------------------------------------------------------------ 4
    say()
    say("[检查 4] 方柱停在目标位置上，绕长轴从 0° 拧到 90°、再拧回 0°（每次 0.3°），补丁在哪里换目标：")
    env.reset()
    gp, qb = env.goal_viz.data.root_pos_w.clone(), env._goal_base_quat.clone()
    env._goal_sym_idx[:] = 0
    env.goal_viz.write_root_pose_to_sim(torch.cat([gp, qb], dim=-1))
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(N, 3)
    up = np.arange(0.0, 90.01, 0.3)  # 0.3°：正好跳过 50.0° / 40.0° 这两个"压线"的角度，免得浮点误差让结果看运气
    sweep = list(up) + list(up[::-1])
    k_seq = []
    for a in sweep:
        q = quat_mul(qb, quat_from_angle_axis(torch.full((N,), math.radians(a), device=dev), x_axis))
        env.object.write_root_pose_to_sim(torch.cat([gp, q], dim=-1))
        env._update_symmetric_goal(None, free=False)
        k_seq.append(env._goal_sym_idx.clone())
    k_seq = torch.stack(k_seq)  # (步, N)
    same = bool((k_seq == k_seq[:, :1]).all())
    k0 = k_seq[:, 0].tolist()
    n_up = len(up)
    a_up = next(sweep[i] for i in range(n_up) if k0[i] != 0)
    a_dn = next(sweep[i] for i in range(n_up, len(sweep)) if k0[i] == 0)
    say(f"    拧过去：到 {a_up:.1f}° 换成第 {k0[n_up - 1]} 个（{names[k0[n_up - 1]]}）；拧回来：到 {a_dn:.1f}° 换回第 0 个")
    say(f"    {N} 套桌子结果一样：{'是' if same else '否!'}；门槛 10° 应该在刚过 50° / 刚过 40° 时换（这里每次拧 0.3°）")

    # ------------------------------------------------------------------ 5
    say()
    say("[检查 5] 正常跑 env.step：手臂不动 1.5 秒（方柱落到桌上躺平），再随机动作 2 秒")
    env.reset()
    gen = torch.Generator(device=dev).manual_seed(7)
    was_reset = torch.zeros(N, dtype=torch.bool, device=dev)
    switches, max_gap, max_dq, finite, steps_checked = 0, 0.0, 0.0, True, 0
    for t in range(90 + 120):
        if t < 90:
            act = torch.zeros(N, env.cfg.action_space, device=dev)
        else:
            act = (torch.randn(N, env.cfg.action_space, device=dev, generator=gen) * 0.5).clamp(-1, 1)
        _, rew, term, trunc, extras = env.step(act)
        done = term | trunc
        if t < 90:
            was_reset |= done
        switches += round(float(extras["goal_sym_switch_rate"]) * N)
        finite &= bool(torch.isfinite(rew).all())
        err = member_angles()  # 补丁按转角挑，门槛也是按转角算的
        k = env._goal_sym_idx
        ok = ~env._is_success  # 刚算到子目标、换了下一个目标的那一步，新目标还没重新挑，不算
        gap = (err.gather(1, k[:, None]).squeeze(1) - err.min(dim=1).values)[ok]
        dq = ang_deg(env.goal_viz.data.root_quat_w, quat_mul(env._goal_base_quat, SYM[k]))
        max_gap = max(max_gap, float(gap.max()) if gap.numel() else 0.0)
        max_dq = max(max_dq, float(dq.max()))
        steps_checked += 1
        if t == 89:
            keep = ~was_reset
            a = angle_table(keep)
            say(f"    1.5 秒后（没重开的 {int(keep.sum())} 套，方柱平躺在桌上），要转的角度：")
            for lab, r in zip(LABELS, a):
                say(f"        {lab}：{stats(r, '°')}")
            say("    （第 1 课纯计算，平躺：130° -> 45°，最多 180° -> 90°）")
            say(f"    这 1.5 秒里目标跳了 {switches} 次（{N} 套桌子合计；方柱落下、翻滚时会跳，躺平后就不动了）")
            sw_still = switches
    say(f"    随机动作 2 秒：目标又跳了 {switches - sw_still} 次（{N} 套合计，"
        f"平均每套每秒 {(switches - sw_still) / N / 2:.2f} 次）")
    say(f"    {steps_checked} 步里，'当前目标比转角最小的多转几度'最大 {max_gap:.2f}°（门槛 {margin:.0f}°）；"
        f"半透明目标和'基准 x 对称变换'最多差 {max_dq:.3f}°；奖励都是有限数：{'是' if finite else '否!'}")

    # ------------------------------------------------------------------ 6
    say()
    say("[检查 6] 在 Isaac 里重新量'松手后下垂'：方柱直接插进孔里（8 种深度 x 8 种等价姿态），只有重力，2 秒后：")
    env.reset()
    peg, plaque = PegDesign(), PlaqueDesign()
    p_ins, R_ins = insert_pose(peg, plaque)
    idx = torch.arange(N, device=dev)
    depth = torch.tensor(DEPTHS_CM, device=dev)[idx % 8] / 100
    member = (idx // 8) % S
    hp, hq = env.hole_pos.clone(), env.hole_quat_wxyz.clone()
    p_loc = torch.zeros(N, 3, device=dev)
    p_loc[:, 0] = float(p_ins[0]) + (plaque.hole_depth - depth)  # 插到底时中心在 0.07，浅一点就往外挪
    qb_loc = torch.tensor(mat_to_quat_wxyz(R_ins), dtype=torch.float32, device=dev).expand(N, 4)
    pos_w = o + hp + quat_apply(hq, p_loc)
    env.object.write_root_pose_to_sim(torch.cat([pos_w, quat_mul(hq, quat_mul(qb_loc, SYM[member]))], dim=-1))
    env.object.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
    zero = torch.zeros(N, 1, 3, device=dev)  # 关掉"随机推一把"：绕过 env.step 时没人清它（挂牌第 3 课的坑）
    env._object_forces, env._object_torques = zero.clone(), zero.clone()
    env.object.set_external_force_and_torque(forces=zero, torques=zero, is_global=True)
    # 目标 = 插好位（第 2 个子目标）的基准姿态，让补丁去挑等价的那个
    g_pos = o + hp + quat_apply(hq, torch.tensor(p_ins, dtype=torch.float32, device=dev).expand(N, 3))
    env._goal_base_quat[:] = quat_mul(hq, qb_loc)
    env._goal_sym_idx[:] = 0
    env.goal_viz.write_root_pose_to_sim(torch.cat([g_pos, env._goal_base_quat], dim=-1))
    env._update_symmetric_goal(None, free=True)
    compute_intermediate_values(env)
    err0 = env._keypoints_max_dist.clone()
    picked_ok = bool((env._goal_sym_idx == member).all())
    body = env.robot.data.body_pos_w
    hand_gap = (body - pos_w[:, None]).norm(dim=-1).min(dim=1).values
    q_hold = env.robot.data.joint_pos.clone()
    for _ in range(int(2.0 / env.physics_dt)):
        env.robot.set_joint_position_target(q_hold)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
    env._update_symmetric_goal(None, free=False)
    compute_intermediate_values(env)
    err = env._keypoints_max_dist.clone()
    # 在孔座坐标系里看方柱：中心、长轴方向、里面那一端
    qi = quat_inv(hq)
    c = quat_apply(qi, env.object.data.root_pos_w - o - hp)
    ax = quat_apply(qi, quat_apply(env.object.data.root_quat_w, torch.tensor([1.0, 0, 0], device=dev).expand(N, 3)))
    tilt = torch.rad2deg(torch.acos(ax[:, 0].abs().clamp(max=1.0)))
    e1, e2 = c + ax * peg.length / 2, c - ax * peg.length / 2
    inner = torch.where((e1[:, 0] < e2[:, 0])[:, None], e1, e2)
    depth_after = plaque.thickness - inner[:, 0]
    half = plaque.hole / 2
    in_hole = (depth_after > 0) & (inner[:, 1].abs() < half) & (inner[:, 2].abs() < half)
    ret_tol = pc.retract_success_tolerance * cfg.reward.keypoint_scale
    ins_tol = (pc.insertion_success_tolerance or 0.01) * cfg.reward.keypoint_scale
    say(f"    开始时补丁挑中的正是方柱插进去的那个等价姿态：{'是' if picked_ok else '否!'}；"
        f"机器人离方柱最近 {hand_gap.min() * 100:.0f} cm（手臂没动，碰不到）")
    say(f"    门槛：子目标 {ins_tol * 1000:.1f} mm、撤离 {ret_tol * 1000:.1f} mm")
    say(f"    {'插进去':>6s} {'开始误差':>8s} {'2 秒后误差（8 种姿态）':>20s} {'下垂':>6s} {'还插着':>6s} "
        f"{'还在孔里':>6s} {'MuJoCo':>7s}  结论")
    for d in DEPTHS_CM:
        sel = (depth - d / 100).abs() < 1e-6
        e = err[sel] * 1000
        mj = MUJOCO_MM[d]
        verdict = ("算撤离成功" if bool(in_hole[sel].all()) and e.max() <= ret_tol * 1000 else
                   "掉出来了" if not bool(in_hole[sel].any()) else "不算")
        say(f"    {d:5.1f}cm {err0[sel].mean() * 1000:7.1f}mm {e.min():8.1f} ~ {e.max():5.1f} mm      "
            f"{tilt[sel].mean():5.1f}° {depth_after[sel].mean() * 100:5.1f}cm "
            f"{int(in_hole[sel].sum()):3d}/{int(sel.sum())}   {(f'{mj:.1f}mm' if mj else '掉了'):>7s}  {verdict}")
    say("    （8 种等价姿态的结果几乎一样：几何上本来就是同一个插法——这正是要用'最近等价目标'的理由）")

    # ------------------------------------------------------------------ 7 拍图
    if args.images:
        say()
        say("[拍图]")
        snap_sag(env, o, hp, hq, depth, member, torch, quat_apply, FIG_DIR / "ss3_isaac_sag.png")
        snap_members(env, o, hp, hq, depth, member, names, torch, quat_apply, FIG_DIR / "ss3_isaac_equivalent.png")
        snap_goal_choice(env, o, torch, quat_apply, FIG_DIR / "ss3_isaac_goal_choice.png")
    env.close()
    say("\n完成。")


# ---------------------------------------------------------------------- 拍图
def snap(env, eye, target):
    """把视口相机摆到 eye、看向 target，多渲染几帧（抗锯齿、降噪要靠前后几帧累积），返回图像数组。"""
    env.sim.set_camera_view(eye.tolist(), target.tolist())
    env.render()  # 第一次调用只是创建"取图器"
    for _ in range(40):
        env.sim.render()
    img = env.render()
    for _ in range(20):
        if img.max() > 0:
            break
        env.sim.render()
        img = env.render()
    return img


def save_grid(tiles, captions, cols, path, scale=0.5, bottom=False):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 22)
    ims = [Image.fromarray(t).resize((int(t.shape[1] * scale), int(t.shape[0] * scale))) for t in tiles]
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    grid = Image.new("RGB", (w * cols, h * rows), "white")
    for i, (im, cap) in enumerate(zip(ims, captions)):
        x, y = (i % cols) * w, (i // cols) * h
        grid.paste(im, (x, y))
        d = ImageDraw.Draw(grid)
        ty = y + h - 40 if bottom else y + 6  # 字幕放在下面：上面有要看的东西时
        box = d.textbbox((x + 8, ty), cap, font=font)
        d.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill="white")
        d.text((x + 8, ty), cap, fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
    say(f"    已保存 {path}")


def plaque_frame(env, i, o, hp, hq, torch, quat_apply):
    """第 i 套桌子：孔口中心（世界坐标）、朝外的法向、水平的侧向（指向桌子中间，相机才不会跑到墙外面）。"""
    dev = env.device
    q = hq[i:i + 1]
    face = o[i] + hp[i] + quat_apply(q, torch.tensor([[0.06, 0.0, 0.0]], device=dev))[0]
    n = quat_apply(q, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0]
    side = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0], device=dev), n)
    tx, ty = (float(v) for v in env.cfg.reset.table_reset_xy)
    to_center = o[i] + torch.tensor([tx, ty, 0.0], device=dev) - face
    if float((to_center[:2] * side[:2]).sum()) < 0:
        side = -side
    return face, n, side


def hide_goal(env, torch):
    """半透明目标挪到地下，免得和插好的方柱重叠成一团。"""
    dev = env.device
    pose = torch.cat([env.scene.env_origins + torch.tensor([0.0, 0.0, -2.0], device=dev),
                      torch.tensor([[1.0, 0, 0, 0]], device=dev).expand(env.num_envs, 4)], dim=-1)
    env.goal_viz.write_root_pose_to_sim(pose)
    step_once(env)


def step_once(env):
    env.scene.write_data_to_sim()
    env.sim.step(render=False)
    env.scene.update(env.physics_dt)


def snap_sag(env, o, hp, hq, depth, member, torch, quat_apply, path):
    hide_goal(env, torch)
    tiles, caps = [], []
    for d in (5.0, 2.0):
        i = int(((depth - d / 100).abs() < 1e-6).logical_and(member == 0).nonzero()[0])
        face, n, side = plaque_frame(env, i, o, hp, hq, torch, quat_apply)
        tiles.append(snap(env, face + 0.18 * n + 0.28 * side, face + 0.05 * n))
        caps.append(f"插进 {d:.0f} cm 后松手 2 秒（侧面看）")
    save_grid(tiles, caps, 2, path)


def snap_members(env, o, hp, hq, depth, member, names, torch, quat_apply, path):
    tiles, caps = [], []
    for m in range(len(names)):
        i = int(((depth - 0.05).abs() < 1e-6).logical_and(member == m).nonzero()[0])
        face, n, side = plaque_frame(env, i, o, hp, hq, torch, quat_apply)
        tiles.append(snap(env, face + 0.26 * n + 0.13 * side + torch.tensor([0, 0, 0.10], device=env.device),
                          face + 0.05 * n))
        caps.append(f"{m}：{names[m]}")
    save_grid(tiles, caps, 4, path, scale=0.45)


def snap_goal_choice(env, o, torch, quat_apply, path):
    """重开一局、手臂不动 1.5 秒让方柱躺平；同一套桌子拍三张：桌上的方柱 / 目标 = 原来的单一目标 / 目标 = 补丁挑的最近等价目标。"""
    dev = env.device
    env.reset()
    for _ in range(90):
        env.step(torch.zeros(env.num_envs, env.cfg.action_space, device=dev))
    k = env._goal_sym_idx
    qo_all = env.object.data.root_quat_w
    a_base = torch.rad2deg(2 * torch.acos((qo_all * env._goal_base_quat).sum(-1).abs().clamp(max=1.0)))
    a_near = torch.rad2deg(2 * torch.acos((qo_all * env.goal_viz.data.root_quat_w).sum(-1).abs().clamp(max=1.0)))
    # 挑一套孔座在 x- 侧墙上的：相机从 x+ 那边低低地看过去，手在方柱正上方，画面里挡不住
    score = torch.where(env.hole_slot == 1, a_base - a_near, torch.full_like(a_base, -1e9))
    i = int(score.argmax())
    peg = env.object.data.root_pos_w[i]
    goal = env.goal_viz.data.root_pos_w[i]
    tx, ty = (float(v) for v in env.cfg.reset.table_reset_xy)
    top = float(env._table_z_per_env[i] + env._table_half_height)
    ey = torch.clamp(peg[1] - 0.30, min=float(o[i, 1]) + ty - 0.22)  # 别退到后墙外面去
    eye = torch.stack([o[i, 0] + tx + 0.31, ey, o[i, 2] + top + 0.22])
    near_q = env.goal_viz.data.root_quat_w.clone()
    qo = env.object.data.root_quat_w[i]
    angs = [float(torch.rad2deg(2 * torch.acos((qo * q[i]).sum().abs().clamp(max=1.0))))
            for q in (env._goal_base_quat, near_q)]
    # 方柱在桌上、目标在墙上，上下差得多，一张拍不全：相机站在同一个地方，先对着方柱拍一张，再对着目标拍两张
    # （同一个视角，条纹朝哪边可以直接比）
    tiles = [snap(env, eye, peg)]
    for q in (env._goal_base_quat, near_q):
        env.goal_viz.write_root_pose_to_sim(torch.cat([env.goal_viz.data.root_pos_w, q], dim=-1))
        step_once(env)
        tiles.append(snap(env, eye, goal))
    caps = ["桌上的方柱（看蓝色条纹朝哪边）",
            f"原来：一个目标，要转 {angs[0]:.0f}°",
            f"补丁：挑最近的（第 {int(k[i])} 个），要转 {angs[1]:.0f}°"]
    save_grid(tiles, caps, 3, path, scale=0.6, bottom=True)
    say(f"    （第 {i} 套桌子：要转 {angs[0]:.0f}° -> {angs[1]:.0f}°）")


if __name__ == "__main__":
    main()
