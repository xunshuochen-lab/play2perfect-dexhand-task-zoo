"""挂牌挂钩 · 第 3 课（下）：在 Isaac Sim 里把新任务跑起来，检查场景对不对（"冒烟测试"）。

"冒烟测试"（smoke test）：通电看会不会冒烟。不训练、不跑策略，只检查
    任务 id 能找到 -> 配置读对了 -> 场景能搭起来 -> 随机摆放和目标位姿对 -> 物理正常。
这些都对了，第 4 课才值得花时间去评估 Play 策略。

运行（Isaac Sim 环境，要显卡；1–2 分钟。加 --num_envs 1024 统计更准，多花半分钟）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht3_smoke_test.py
        -> 无界面运行，打印检查结果
    ... ht3_smoke_test.py --images
        -> 另外用渲染相机拍两张图，存到 hang_tag\\figures\\ht3_isaac_*.png
    ... ht3_smoke_test.py --gui
        -> 打开 Isaac Sim 窗口自己看：每轮先"开局"3 秒，再"挂到挂钩上"4 秒，循环；关窗口结束

先运行 ht3_make_task.py（生成任务配置和任务 id）。
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

if not sys.flags.utf8_mode:
    # 中文 Windows 默认按 GBK 读文件，而仓库的 YAML 是 UTF-8：用 UTF-8 模式把自己重新启动一次，
    # 效果和先设 $env:PYTHONUTF8 = "1" 一样，这样命令可以直接复制运行。
    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\play2perfect")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

TASK_ID = "Isaacsimenvs-HangTag-Direct-v0"
FIG_DIR = HERE / "figures"
PLAY_CKPT = REPO / "pretrained_policy" / "model.pth"
MUJOCO_RESULT_MM = {  # 第 2 课 ht2_poses.py 的 [4]：MuJoCo 里四种放手的关键点误差
    "hang_tag": {"hang": 0.1, "drop": 9.9, "slide": 7.9, "miss": None},  # 4 cm 孔
    "hang_tag_hole3": {"hang": 0.1, "drop": 4.9, "slide": 4.0, "miss": None},  # 3 cm 孔（第 6 课）
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num_envs", type=int, default=None,
                    help="同时仿真几套桌子（默认：无界面 64，有窗口 16）")
    ap.add_argument("--gui", action="store_true", help="打开 Isaac Sim 窗口")
    ap.add_argument("--images", action="store_true", help="无界面时用渲染相机拍图")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=0, help="窗口里循环演示几轮后自动退出（默认 0 = 直到关窗口）")
    ap.add_argument("--problem", default=None,
                    help="测哪个版本的任务（默认用 HangTag.yaml 里的 hang_tag；第 6 课的 3 cm 孔是 hang_tag_hole3）")
    return ap.parse_args()


def section(title: str) -> None:
    print(f"\n[{title}]", flush=True)


def main() -> None:
    args = parse_args()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    launcher_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(launcher_parser)
    la, _ = launcher_parser.parse_known_args([])
    la.headless = not args.gui
    la.enable_cameras = bool(args.images and not args.gui)
    if args.gui or la.enable_cameras:
        # 这台机器上，只要开了 RTX 渲染（有窗口，或无窗口但开了渲染相机），默认的 Vulkan 就会在
        # rtx.scenedb.plugin.dll 里崩溃；换成 D3D12 就好。纯无界面（不渲染）不受影响。
        la.kit_args = "--/app/vulkan=false"
    app = AppLauncher(la).app
    try:
        run(args, app)
    finally:
        app.close()


def run(args, app) -> None:  # noqa: C901  （按检查顺序一路写下来，方便对照教程阅读）
    import gymnasium as gym
    import numpy as np
    import torch
    import yaml
    from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_inv, quat_mul
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import isaacsimenvs  # noqa: F401  导入时执行各任务的 gym.register
    from isaacsimenvs.tasks.play.utils.obs_utils import compute_intermediate_values
    from hang_tag_design import RELEASE_CASES, HookDesign, release_poses, tag_for_problem
    from ht2_poses import mat_to_quat_wxyz

    hook = HookDesign()

    # ------------------------------------------------------------------ 1
    section("检查 1：任务 id 能找到吗？它指向哪个 YAML？")
    try:
        spec = gym.spec(TASK_ID)
    except gym.error.Error as e:
        raise SystemExit(f"找不到任务 {TASK_ID}：先运行 ht3_make_task.py（{e}）")
    yaml_path = Path(spec.kwargs["env_cfg_yaml_entry_point"])
    print(f"  {TASK_ID}\n    环境类   {spec.entry_point}\n    任务 YAML {yaml_path}")

    # 和 train.py / eval_isaacsim.py 一样：先取代码里的默认配置，再把 YAML 盖上去
    cfg = load_cfg_from_registry(TASK_ID, "env_cfg_entry_point")
    cfg.from_dict(yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {})
    pa, rs = cfg.precise_assembly, cfg.reset
    print(f"    读到 problem = {pa.problem}，墙板 x {tuple(pa.hole_x_range)} y {tuple(pa.hole_y_range)}，"
          f"挂牌出生噪声 x ±{rs.reset_position_noise_x} y ±{rs.reset_position_noise_y}")
    if args.problem:  # 和训练命令里的 env.precise_assembly.problem=... 一样，只换任务，其余配置照旧
        pa.problem = args.problem
        print(f"    命令行指定 problem = {pa.problem}")
    tag = tag_for_problem(pa.problem)
    print(f"    挂牌：孔 {tag.hole_len * 100:.0f} x {tag.hole_width * 100:.0f} cm")

    # 冒烟测试自己的设置（不写进 YAML）：少开几套桌子，间距拉大到 2 m，免得把机械臂转开时碰到隔壁
    cfg.scene.num_envs = int(args.num_envs or (16 if args.gui else 64))
    cfg.scene.env_spacing = 2.0
    cfg.seed = int(args.seed)
    if la_images(args):
        # 拍图时提高画质：默认的"性能"模式关了抗锯齿和降噪，地面会有很多噪点
        cfg.viewer.resolution = (960, 720)
        cfg.sim.render.rendering_mode = "quality"
        cfg.sim.render.antialiasing_mode = "DLAA"

    mod_name, cls_name = spec.entry_point.split(":")
    env_cls = getattr(__import__(mod_name, fromlist=[cls_name]), cls_name)
    t0 = time.time()
    env = env_cls(cfg=cfg, render_mode="rgb_array" if la_images(args) else None)
    print(f"  场景搭好了，用时 {time.time() - t0:.0f} s（{env.num_envs} 套桌子）")
    N, dev = env.num_envs, env.device
    origins = env.scene.env_origins
    alive = (lambda: app.is_running()) if args.gui else (lambda: True)

    # ------------------------------------------------------------------ 2
    section("检查 2：观测和动作的维度，和 Play 预训练策略对得上吗？（对不上的话第 4 课根本加载不了）")
    obs, _ = env.reset()
    obs_dim = int(obs["policy"].shape[-1])
    act_dim = int(env.cfg.action_space)
    ck = torch.load(PLAY_CKPT, map_location="cpu", weights_only=False)[0]["model"]
    ck_obs = int(ck["running_mean_std.running_mean"].shape[0])
    ck_act = int(ck["a2c_network.mu.bias"].shape[0])
    print(f"  环境：观测 {obs_dim} 维，动作 {act_dim} 维；Play 策略：输入 {ck_obs} 维，输出 {ck_act} 维 -> "
          f"{'一致' if (obs_dim, act_dim) == (ck_obs, ck_act) else '不一致!'}")
    assert (obs_dim, act_dim) == (ck_obs, ck_act)

    # ------------------------------------------------------------------ 3
    section("检查 3：每套桌子的墙板随机在哪？目标位姿算对了吗？")
    table_top = env._table_z_per_env + env._table_half_height  # (N,)
    hole = env.hole_pos.clone()  # 墙板原点（底面中心），相对每套桌子的原点
    tx, ty = (float(v) for v in rs.table_reset_xy)
    in_x = ((hole[:, 0] - tx >= pa.hole_x_range[0] - 1e-6) & (hole[:, 0] - tx <= pa.hole_x_range[1] + 1e-6)).all()
    in_y = ((hole[:, 1] - ty >= pa.hole_y_range[0] - 1e-6) & (hole[:, 1] - ty <= pa.hole_y_range[1] + 1e-6)).all()
    on_table = (hole[:, 2] - table_top).abs().max().item()
    print(f"  墙板 x 实际范围 [{hole[:, 0].min():+.3f}, {hole[:, 0].max():+.3f}]  {'在设定范围内' if in_x else '超出!'}")
    print(f"  墙板 y 实际范围 [{hole[:, 1].min():+.3f}, {hole[:, 1].max():+.3f}]  {'在设定范围内' if in_y else '超出!'}")
    print(f"  墙板底面离桌面的最大偏差 {on_table * 1000:.2f} mm（桌子高度本身每套随机 ±1 cm，墙板跟着桌面走）")

    hole_q = env.hole_quat_wxyz.clone()
    goal_pos = env.goal_viz.data.root_pos_w - origins
    goal_q = env.goal_viz.data.root_quat_w
    exp_pos = hole + quat_apply(hole_q, env._insert_pos_rel[0].expand(N, 3))
    exp_q = quat_mul(hole_q, env._insert_quat_wxyz[0].expand(N, 4))
    pos_err = (goal_pos - exp_pos).norm(dim=-1).max().item()
    ang_err = (2 * torch.acos((goal_q * exp_q).sum(-1).abs().clamp(max=1.0))).max().item()
    print(f"  第 1 个目标（预挂位）= 墙板位置 + 墙板姿态 x 登记的相对位姿：最大误差 位置 {pos_err * 1000:.3f} mm，"
          f"角度 {math.degrees(ang_err):.3f}°")
    hang_p, hang_R = release_poses(tag, hook)["hang"]
    d_reg = (env._insert_pos_rel[1].cpu().numpy() - hang_p).__abs__().max()
    print(f"  第 2 个目标（挂好位）和设计图 hang_tag_design.hang_pose 的差别 {d_reg * 1000:.3f} mm")
    # "抬起来了"（reward_utils.py 第 17–19 行）：0.05 + z - 出生高度 > lifting_bonus_threshold(0.15)
    lift_z = env._object_init_z + float(cfg.reward.lifting_bonus_threshold) - 0.05  # 每套桌子各自的门槛
    for k, name in enumerate(("预挂位", "挂好位")):
        gz = (hole + quat_apply(hole_q, env._insert_pos_rel[k].expand(N, 3)))[:, 2]
        print(f"  {name}比桌面高 {(gz - table_top).mean() * 100:.1f} cm，比'抬起来了'的门槛高 "
              f"{(gz - lift_z).min() * 100:+.1f}~{(gz - lift_z).max() * 100:+.1f} cm"
              f"{'（都在门槛之上）' if (gz - lift_z).min() >= 0 else '（有低于门槛的!）'}")
    print("  前 4 套桌子：")
    for i in range(min(4, N)):
        ob = env.object.data.root_pos_w[i] - origins[i]
        print(f"    #{i}  墙板 ({hole[i, 0]:+.3f}, {hole[i, 1]:+.3f})   挂牌出生 ({ob[0]:+.3f}, {ob[1]:+.3f}, {ob[2]:.3f})   "
              f"预挂目标 ({goal_pos[i, 0]:+.3f}, {goal_pos[i, 1]:+.3f}, {goal_pos[i, 2]:.3f})")

    # ------------------------------------------------------------------ 4
    def hold_action() -> torch.Tensor:
        """让机器人保持现在的姿势不动的动作。

        手臂动作是"速度"（加到上一步的目标上），给 0 就不动；
        手指动作是"绝对位置"（-1..1 对应关节下限..上限），要把当前目标换算回 -1..1。
        环境内部用 Isaac Lab 的关节顺序，策略用"规范顺序"，最后要换回规范顺序。
        """
        lab = torch.zeros(N, act_dim, device=dev)
        hand_t = env._prev_targets[:, 7:]
        lab[:, 7:] = (2 * (hand_t - env._hand_lower) / (env._hand_upper - env._hand_lower) - 1).clamp(-1, 1)
        canon = torch.empty_like(lab)
        canon[:, env._perm_canon_to_lab] = lab
        return canon

    wall_half_x = hook.wall_width / 2
    TABLE_HALF_XY = (0.2375, 0.2)  # table_narrow.urdf 的桌面 0.475 x 0.4 m
    hand_ids = [i for i, n in enumerate(env.robot.data.body_names) if n.startswith("left_")]  # 手上的连杆

    def rot_z(yaw: float) -> torch.Tensor:
        c, sn = math.cos(yaw), math.sin(yaw)
        return torch.tensor([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]], device=dev)

    tag_boxes = [(torch.tensor(b.center, device=dev), torch.tensor(b.size, device=dev) / 2, rot_z(b.yaw))
                 for b in tag.boxes()]
    hook_boxes = [(torch.tensor(f.center, device=dev), torch.tensor(f.size, device=dev) / 2) for f in hook.boxes()]

    def obb_overlap(ca, Ra, ha, cb, Rb, hb) -> torch.Tensor:
        """两个有朝向的长方体是否相交（分离轴定理，第 2 课 ht2_layout.py 里讲过，这里是 torch 版）。"""
        axes = [Ra[:, :, i] for i in range(3)] + [Rb[:, :, i] for i in range(3)]
        axes += [torch.cross(Ra[:, :, i], Rb[:, :, j], dim=-1) for i in range(3) for j in range(3)]
        d, sep = cb - ca, torch.zeros(len(ca), dtype=torch.bool, device=dev)
        for L in axes:
            n = L.norm(dim=1, keepdim=True)
            ok = n[:, 0] > 1e-9
            L = torch.where(ok[:, None], L / n.clamp(min=1e-12), torch.zeros_like(L))
            ra = (torch.einsum("nij,ni->nj", Ra, L).abs() * ha).sum(-1)
            rb = (torch.einsum("nij,ni->nj", Rb, L).abs() * hb).sum(-1)
            sep |= (torch.einsum("ni,ni->n", d, L).abs() > ra + rb) & ok
        return ~sep

    def spawn_overlaps() -> dict:
        """刚 reset 完、挂牌还在出生位置时：它插进桌面了吗？碰到墙板挂钩了吗？碰到手了吗？"""
        pos = env.object.data.root_pos_w - origins
        R = matrix_from_quat(env.object.data.root_quat_w)
        Rh = matrix_from_quat(env.hole_quat_wxyz)
        top = env._table_z_per_env + env._table_half_height
        hand_pts = env.robot.data.body_pos_w[:, hand_ids] - origins.unsqueeze(1)
        low = torch.full((N,), 9.0, device=dev)
        wall = torch.zeros(N, dtype=torch.bool, device=dev)
        hand = torch.zeros_like(wall)
        for c_loc, h, Rz in tag_boxes:
            Rb = R @ Rz
            c = pos + R @ c_loc
            low = torch.minimum(low, c[:, 2] - (Rb[:, 2, :].abs() * h).sum(-1))  # 这块的最低点
            for f_c, f_h in hook_boxes:
                wall |= obb_overlap(c, Rb, h, env.hole_pos + Rh @ f_c, Rh, f_h)
            rel = torch.einsum("nij,nhi->nhj", Rb, hand_pts - c.unsqueeze(1))  # 手的连杆原点，换到这块的坐标系
            hand |= (rel.abs() <= h + 0.015).all(-1).any(-1)  # 连杆原点落进这块（外扩 1.5 cm）
        return dict(table=low < top - 0.001, depth=(top - low).clamp(min=0), wall=wall, hand=hand)

    def episode_start(seconds: float, record: bool, do_reset: bool = True):
        """像训练一样开一局：reset，然后让机器人不动，看挂牌落到桌上、手会不会碰墙。"""
        if do_reset:
            env.reset()  # 每次 reset 都会重新随机墙板位置和桌子高度
        sp = spawn_overlaps() if record else None
        wall_front = env.hole_pos[:, 1] + hook.wall_front_y
        steps = int(seconds / env.step_dt)
        min_gap = torch.full((N,), 9.9, device=dev)
        min_body = torch.zeros(N, dtype=torch.long, device=dev)
        kick = torch.zeros(N, device=dev)
        reasons: dict[str, torch.Tensor] = {}
        rew_ok = True
        for k in range(steps):
            if not alive():
                return None
            t = time.time()
            _, rew, _, _, _ = env.step(hold_action())
            rew_ok &= bool(torch.isfinite(rew).all())
            for key, m in env._termination_reasons.items():  # 这一步有哪些桌子因为什么被重开
                reasons[key] = reasons.get(key, torch.zeros_like(m)) | m
            if k < 6:  # 前 0.1 秒挂牌还没落到桌上，这时的水平/向上速度只能来自"被弹开"
                v = env.object.data.root_lin_vel_w
                kick = torch.maximum(kick, torch.maximum(v[:, :2].norm(dim=-1), v[:, 2]))
            # 机器人所有连杆（含 5 个指尖）在墙板宽度范围内的，离墙板正面还有多远
            body = env.robot.data.body_pos_w - origins.unsqueeze(1)
            near_x = (body[..., 0] - env.hole_pos[:, 0:1]).abs() < wall_half_x + 0.03
            gap = torch.where(near_x, body[..., 1] - wall_front.unsqueeze(1), torch.full_like(body[..., 1], 9.9))
            g, b = gap.min(dim=1)
            min_body = torch.where(g < min_gap, b, min_body)
            min_gap = torch.minimum(min_gap, g)
            if args.gui:
                time.sleep(max(0.0, env.step_dt - (time.time() - t)))
        if not record:
            return None
        ob = env.object.data.root_pos_w - origins
        table_xy = torch.tensor(tuple(rs.table_reset_xy), device=dev, dtype=torch.float32)
        off = ((ob[:, :2] - table_xy).abs() > torch.tensor(TABLE_HALF_XY, device=dev)).any(-1)
        return dict(sp=sp, reasons=reasons, kicked=kick > 0.5, restarted=env.episode_length_buf < steps, off_table=off,
                    speed=env.object.data.root_lin_vel_w.norm(dim=-1), min_gap=min_gap, min_body=min_body,
                    rew_ok=rew_ok)

    section("检查 4：开局——挂牌出生时和什么重叠？2 秒后（机器人不动）落稳了吗？手离墙多远？")
    r = episode_start(2.0, record=True, do_reset=False)  # 接着检查 3 的那一局，不重新随机
    if r is not None:
        sp, kicked = r["sp"], r["kicked"]

        def pct(m: torch.Tensor) -> str:
            return f"{int(m.sum())} 套（{m.float().mean() * 100:.1f}%）"

        depth = sp["depth"][sp["table"]] * 1000
        extra = f"，插进去中位 {depth.median():.0f} mm、最深 {depth.max():.0f} mm" if depth.numel() else ""
        print(f"  出生时：插进桌面 {pct(sp['table'])}{extra}")
        print(f"          碰到墙板挂钩 {pct(sp['wall'])}；碰到手 {pct(sp['hand'])}")
        none = ~(sp["table"] | sp["wall"] | sp["hand"])
        print(f"  被弹开（前 0.1 秒水平或向上速度 > 0.5 m/s）{pct(kicked)}：其中插桌面的 "
              f"{int((kicked & sp['table']).sum())}、碰墙的 {int((kicked & sp['wall']).sum())}、"
              f"碰手的 {int((kicked & sp['hand']).sum())}、都没碰的 {int((kicked & none).sum())}")
        ok = ~r["restarted"]
        moving = (r["speed"] > 0.02) & ok & ~r["off_table"]
        why = "、".join(f"{k} {int(m.sum())}" for k, m in r["reasons"].items() if m.any())
        print(f"  2 秒后：中途被环境重开 {pct(r['restarted'])}（原因：{why or '无'}）；"
              f"其余的里，飞出桌面边缘 {int((r['off_table'] & ok).sum())} 套，还在动 {int(moving.sum())} 套，"
              f"其他都静止在桌上")
        print(f"  奖励都是有限数（没有 NaN/inf）：{'是' if r['rew_ok'] else '否!'}")
        gap_cm = r["min_gap"] * 100
        worst = int(gap_cm.argmin())
        body_name = env.robot.data.body_names[int(r["min_body"][worst])]
        print(f"  机器人连杆原点离墙板正面：最近 {gap_cm.min():.1f} cm（第 {worst} 套，{body_name}），"
              f"中位数 {gap_cm.median():.1f} cm；小于 3 cm 的 {pct(gap_cm < 3)}")
        print(f"  （只算连杆原点，手指本身还有 2–3 cm 厚。开局时机械臂 7 个关节各有 "
              f"±{rs.reset_dof_pos_random_interval_arm} rad 的随机扰动，手会前后晃十几厘米）")

    if la_images(args):
        o = origins[0]
        snap(env, o + torch.tensor([1.25, 0.25, 1.05], device=dev), o + torch.tensor([0.0, 0.05, 0.62], device=dev),
             FIG_DIR / "ht3_isaac_overview.png")

    # ------------------------------------------------------------------ 5
    case_names = [k for k, _ in RELEASE_CASES]
    poses = release_poses(tag, hook)
    case_of_env = [case_names[i % len(case_names)] for i in range(N)]
    p_loc = torch.tensor(np.array([poses[c][0] for c in case_of_env]), dtype=torch.float32, device=dev)
    q_loc = torch.tensor(np.array([mat_to_quat_wxyz(poses[c][1]) for c in case_of_env]), dtype=torch.float32,
                         device=dev)

    def release_test(seconds: float, record: bool):
        """把机械臂转开，再把挂牌直接"放"到挂钩上（第 1 课的 4 种放法），只让重力和接触起作用。"""
        hole_now, hq = env.hole_pos.clone(), env.hole_quat_wxyz.clone()
        top = env._table_z_per_env + env._table_half_height
        # 1) 机械臂第 1 个关节（底座转轴）转 90°，手转到机器人侧面，离桌子很远
        q = env.robot.data.joint_pos.clone()
        lo, hi = env.robot.data.joint_pos_limits[:, 0, 0], env.robot.data.joint_pos_limits[:, 0, 1]
        turn = torch.where(q[:, 0] + math.pi / 2 < hi - 0.05, q[:, 0] + math.pi / 2, q[:, 0] - math.pi / 2)
        q[:, 0] = turn.clamp(lo + 0.05, hi - 0.05)
        env.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        env.robot.set_joint_position_target(q)
        # 2) 挂牌放到起始位姿（挂钩坐标系 -> 世界坐标系），速度清零
        pos_w = origins + hole_now + quat_apply(hq, p_loc)
        quat_w = quat_mul(hq, q_loc)
        env.object.write_root_pose_to_sim(torch.cat([pos_w, quat_w], dim=-1))
        env.object.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
        # 环境的"随机推一把"（域随机化：挂牌被抬起后，随机给它加力和力矩）会存在物体上，每个物理步都生效。
        # 我们绕过了 env.step，没人负责把它更新/清零，所以这里手动清零，否则挂牌会被一直推着飞走。
        zero = torch.zeros(N, 1, 3, device=dev)
        env._object_forces, env._object_torques = zero.clone(), zero.clone()
        env.object.set_external_force_and_torque(forces=zero, torques=zero, is_global=True)
        # 3) 半透明目标换到"挂好位"（第 2 个子目标），这样环境自己的误差计算就是"离挂好位多远"
        g_pos = origins + hole_now + quat_apply(hq, env._insert_pos_rel[1].expand(N, 3))
        g_q = quat_mul(hq, env._insert_quat_wxyz[1].expand(N, 4))
        env.goal_viz.write_root_pose_to_sim(torch.cat([g_pos, g_q], dim=-1))
        compute_intermediate_values(env)
        err0 = env._keypoints_max_dist.clone()
        # 4) 直接推进物理（不经过 env.step：那样环境会判成功、换目标、甚至重开一局）
        for k in range(int(seconds / env.physics_dt)):
            if not alive():
                return None
            t = time.time()
            env.robot.set_joint_position_target(q)
            env.scene.write_data_to_sim()
            env.sim.step(render=bool(args.gui) and k % 2 == 0)
            env.scene.update(env.physics_dt)
            if args.gui and k % 2 == 0:
                time.sleep(max(0.0, 2 * env.physics_dt - (time.time() - t)))
        if not record:
            return None
        compute_intermediate_values(env)
        ob = env.object.data.root_pos_w - origins
        rel = quat_apply(quat_inv(hq), ob - hole_now)  # 挂牌原点在挂钩坐标系里的位置
        ft = env.robot.data.body_pos_w[:, env._fingertip_body_ids] - env.object.data.root_pos_w.unsqueeze(1)
        return dict(err0=err0, err=env._keypoints_max_dist.clone(), lateral=rel[:, 0] - float(hang_p[0]),
                    height=ob[:, 2] - top, speed=env.object.data.root_lin_vel_w.norm(dim=-1),
                    ft_min=ft.norm(dim=-1).min().item())

    section("检查 5：把挂牌直接放到挂钩上（第 1 课的 4 种放法），3 秒后停在哪？——和 MuJoCo 比一比")
    ins_tol = float(pa.insertion_success_tolerance or 0.01) * float(cfg.reward.keypoint_scale)
    ret_tol = float(pa.retract_success_tolerance) * float(cfg.reward.keypoint_scale)
    r = release_test(3.0, record=True)
    if r is not None:
        print(f"  （机械臂已转开：指尖离挂牌最近 {r['ft_min'] * 100:.0f} cm。误差 = 环境自己算的关键点误差，"
              f"门槛：插入 {ins_tol * 1000:.1f} mm、松手 {ret_tol * 1000:.1f} mm）")
        print(f"  {'放法':34s} {'套数':>4s} {'开始误差':>8s} {'3 秒后误差':>14s} {'左右偏':>14s} {'手柄离桌面':>9s}  "
              f"{'MuJoCo':>7s}  结论")
        for c, desc in RELEASE_CASES:
            m = torch.tensor([cc == c for cc in case_of_env], device=dev)
            if not m.any():
                continue
            e0, e = r["err0"][m] * 1000, r["err"][m] * 1000
            lat, hgt = r["lateral"][m] * 1000, r["height"][m] * 100
            mj = MUJOCO_RESULT_MM[pa.problem][c]
            verdict = ("过松手门槛" if e.max() <= ret_tol * 1000 else
                       "只过插入门槛" if e.max() <= ins_tol * 1000 else "没挂上")
            def rng(v, fmt):  # 几套桌子结果一样时只写一个数
                a, b = format(v.min().item(), fmt), format(v.max().item(), fmt)
                return a if a == b else f"{a}~{b}"
            print(f"  {desc:34s} {int(m.sum()):4d} {e0.mean():7.1f}mm {rng(e, '.1f'):>12s}mm "
                  f"{rng(lat, '+.1f'):>12s}mm {hgt.mean():7.1f}cm  "
                  f"{(f'{mj:.1f}mm' if mj is not None else '掉了'):>7s}  {verdict}")
        print(f"  最大速度 {r['speed'].max() * 1000:.1f} mm/s")

    if la_images(args):
        i = case_of_env.index("hang")
        h = origins[i] + env.hole_pos[i]
        snap(env, h + torch.tensor([0.30, 0.42, 0.36], device=dev), h + torch.tensor([0.0, 0.07, 0.24], device=dev),
             FIG_DIR / "ht3_isaac_hanging.png")

    # ------------------------------------------------------------------ GUI 循环
    if args.gui:
        print("\n[窗口] 循环演示：开局 3 秒 -> 挂到挂钩上 4 秒。关掉窗口结束。", flush=True)
        o = origins[0]
        env.sim.set_camera_view((o + torch.tensor([1.25, 0.25, 1.05], device=dev)).tolist(),
                                (o + torch.tensor([0.0, 0.05, 0.62], device=dev)).tolist())
        n = 0
        while app.is_running() and (args.cycles <= 0 or n < args.cycles):
            episode_start(3.0, record=False)
            release_test(4.0, record=False)
            n += 1
    env.close()
    print("\n冒烟测试结束。", flush=True)


def la_images(args) -> bool:
    return bool(args.images and not args.gui)


def snap(env, eye, target, path: Path) -> None:
    """把视口相机摆到 eye、看向 target，渲染几帧（让画面稳定）后存成 PNG。"""
    from PIL import Image

    env.sim.set_camera_view(eye.tolist(), target.tolist())
    env.render()  # 第一次调用只是创建"取图器"，拿到的可能是空图
    for _ in range(40):  # 多渲染几帧：抗锯齿和降噪要靠前后几帧累积
        env.sim.render()
    img = env.render()
    for _ in range(20):
        if img.max() > 0:
            break
        env.sim.render()
        img = env.render()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)
    print(f"  已保存 {path}", flush=True)


if __name__ == "__main__":
    main()
