"""方柱插墙 · 第 4 课起：评估一个策略（默认 Play 预训练原版），"一个目标"和"8 个等价目标"各评一次。

运行（Isaac Sim 环境，要显卡；每组约 3~5 分钟）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss4_eval.py
        -> 依次跑两组，每组 1024 个回合，最后打印对比表：
             sym1 = 一个目标（goal_symmetries 设成空：仓库原来的做法）
             sym8 = 8 个等价目标（第 3 课的补丁，ShapeSorter.yaml 默认）
    ... ss4_eval.py --checkpoint <某个 .pth> --tag ep1000
        -> 评一个微调后的策略（第 5 课起）。--tag 给结果起名，不覆盖第 4 课的基线
    ... ss4_eval.py --variants sym8
        -> 只评一组

两组用的是同一个随机种子，补丁不多抽随机数，所以 1024 个开局（方柱怎么摆、孔座贴哪面墙）完全一样，是"配对"比较。

评估规则和仓库的 evaluation\\eval_offline.py 一样（直接复用它的函数）：
    每个并行环境只算第 1 个回合，1024 个环境 = 1024 次独立试验；
    关掉训练时的各种随机扰动；动作取策略输出的均值（确定性）；
    子目标要"连续 10 步"在门槛内才算到（训练时是累计 10 步）；
    第 1 个回合不到 100 步就结束的算"开局不稳定"，不计入。
在此之上还记录：
    方柱物理上插进去没有（和用哪个目标判无关：插进孔里多深、偏没偏出孔）；
    每面墙分别的成功率；卡住的回合差在哪（位置？角度？）。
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

TASK_ID = "Isaacsimenvs-ShapeSorter-Direct-v0"
AGENT = "rl_games_sapg_cfg_entry_point"
DEFAULT_CKPT = REPO / "pretrained_policy" / "model.pth"
LOG_DIR = HERE / "logs"
PREFIX = "RESULT_JSON "
VARIANTS = {"sym1": "一个目标", "sym8": "8 个等价目标"}
WALLS = ["后墙", "x- 侧墙", "x+ 侧墙"]
DEPTH_OK = 0.035  # 物理上"插进去了"：插进 3.5 cm 以上（第 2 课：子目标 2 的门槛对应的深度）


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=2500, help="最多跑多少控制步（60 步 = 1 秒）")
    ap.add_argument("--min_episode_steps", type=int, default=100)
    ap.add_argument("--tag", default="base", help="给这次评估起名：结果存成 logs\\ss4_results_<组>_<tag>.json")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="额外改环境配置，例如 precise_assembly.retract_distance_threshold=0.15（和训练时一致）")
    ap.add_argument("--variant", default=None, help=argparse.SUPPRESS)  # 子进程内部用
    return ap.parse_args()


def say(msg: str) -> None:
    print(f"[ss4] {msg}", flush=True)


def parse_sets(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        out[k[4:] if k.startswith("env.") else k] = v  # 和训练命令一样写 env.xxx 也行
    return out


# =============================================================================
# Worker：在一个 Isaac Sim 进程里跑一组
# =============================================================================
def run_worker(args) -> None:  # noqa: C901
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    app = AppLauncher(la).app  # noqa: F841

    import torch
    from isaaclab.utils.math import quat_apply, quat_inv

    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import _apply_env_overrides, _configure_agent, _instantiate_env, _load_env_cfg
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from rl_games.torch_runner import Runner, _load_checkpoint_weights
    from ss_design import PegDesign, PlaqueDesign

    cfg = _load_env_cfg(TASK_ID)
    pc = cfg.precise_assembly
    extra = parse_sets(args.set)
    if args.variant == "sym1":
        extra["precise_assembly.goal_symmetries"] = ()
    _apply_env_overrides(cfg, problem=pc.problem, goal_mode=pc.goal_mode, random_goal_fraction=0.0,
                         insertion_success_tolerance=None, retract_success_tolerance=float(pc.retract_success_tolerance),
                         num_envs=args.num_envs, sim_device="cuda:0", sdf=False, keep_dr=False, extra_overrides=extra)
    say(f"{VARIANTS[args.variant]}：goal_symmetries {len(cfg.precise_assembly.goal_symmetries)} 个；"
        f"撤离：指尖平均离方柱 > {cfg.precise_assembly.retract_distance_threshold * 100:.0f} cm、"
        f"误差 <= {cfg.precise_assembly.retract_success_tolerance * cfg.reward.keypoint_scale * 1000:.1f} mm、"
        f"连续 {cfg.precise_assembly.retract_hold_steps} 步；额外设置 {extra}")
    env = _instantiate_env(TASK_ID, cfg)
    # agent.* 的设置（比如 agent.params.seed=1）要交给 rl_games：它在建好环境以后会用自己的 params.seed
    # 重新设一遍随机种子，所以光改环境的 seed 没用（第 6 课踩的坑）
    agent_cfg = _configure_agent(TASK_ID, AGENT, rl_device="cuda:0", num_envs=args.num_envs,
                                 deterministic=True, games=10**9,
                                 extra_overrides={k: v for k, v in extra.items() if k.startswith("agent.")})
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
    peg, plaque = PegDesign(), PlaqueDesign()
    half = plaque.hole / 2
    x_unit = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(N, 3)
    slot = env.hole_slot.clone()  # 第 1 个回合的孔座贴在哪面墙（回合结束、重开以后会变，所以开局先存下）
    # 第 6 课加的：开局时孔座在哪（相对桌面中心、桌面高度），按位置看成功率
    _tx, _ty = (float(v) for v in env.cfg.reset.table_reset_xy)
    hole_rel0 = env.hole_pos.clone()
    hole_rel0[:, 0] -= _tx
    hole_rel0[:, 1] -= _ty
    hole_rel0[:, 2] -= env._table_z_per_env + env._table_half_height

    def ang_deg(a, b):
        return torch.rad2deg(2 * torch.acos((a * b).sum(-1).abs().clamp(max=1.0)))

    # 开局要转多少度：方柱 -> 原来的单一目标 / -> 环境用的目标（sym1 时两者一样）
    a0_base = ang_deg(env.object.data.root_quat_w, base_goal_quat(env))
    a0_goal = ang_deg(env.object.data.root_quat_w, env.goal_viz.data.root_quat_w)

    def peg_in_plaque():
        """方柱在孔座坐标系里：里面那一端的位置、插进去多深、长轴偏了多少度。"""
        qi = quat_inv(env.hole_quat_wxyz)
        c = quat_apply(qi, env.object.data.root_pos_w - o - env.hole_pos)
        ax = quat_apply(qi, quat_apply(env.object.data.root_quat_w, x_unit))
        e1, e2 = c + ax * peg.length / 2, c - ax * peg.length / 2
        inner = torch.where((e1[:, 0] < e2[:, 0])[:, None], e1, e2)
        depth = plaque.thickness - inner[:, 0]
        in_hole = (depth > 0) & (inner[:, 1].abs() < half) & (inner[:, 2].abs() < half)
        tilt = torch.rad2deg(torch.acos(ax[:, 0].abs().clamp(max=1.0)))
        return c, depth, in_hole, tilt, inner

    z = lambda: torch.zeros(N, device=dev)  # noqa: E731
    zb = lambda: torch.zeros(N, dtype=torch.bool, device=dev)  # noqa: E731
    done, first_len, succ, retract = zb(), torch.zeros(N, dtype=torch.long, device=dev), z(), zb()
    reason = {k: zb() for k in ("timeout", "fall", "hand_far", "max_successes", "dropped")}
    lifted, t_lift, t_g0, t_g1 = zb(), z() - 1, z() - 1, z() - 1
    max_depth, ins_ever, ever_mouth = z(), zb(), zb()
    end_depth, end_in = z(), zb()
    min_d = [z() + 9.0, z() + 9.0]  # 离子目标 1（预插位）/ 2（插好位）最近的关键点误差
    # 最接近子目标时的快照。孔座的朝向也要存：回合结束、环境重开后孔座会换到别的墙上
    snap = [dict(op=torch.zeros(N, 3, device=dev), oq=torch.zeros(N, 4, device=dev),
                 gp=torch.zeros(N, 3, device=dev), gq=torch.zeros(N, 4, device=dev),
                 hq=torch.zeros(N, 4, device=dev), tip=torch.zeros(N, 3, device=dev),
                 tilt=torch.zeros(N, device=dev)) for _ in range(2)]
    k_at_pre = torch.full((N,), -1, dtype=torch.long, device=dev)  # 到预插位时用的是第几个等价目标
    prev_s = env._successes.clone()
    sym_on = env._goal_sym_quats is not None

    t0 = time.time()
    step = 0
    while step < args.steps and not bool(done.all()):
        action = player.get_action(obs, is_deterministic=True)
        obs, _rew, dones, _infos = player.env_step(wrapped, action)
        dones = dones.reshape(-1).to(dev).bool()
        live = ~done
        newly = dones & live
        if newly.any():  # 回合结束的那一步，环境已经自动重开了：从"回合末"数据里读结果
            ef = env.extras.get("episode_final", {})
            succ[newly] = env._prev_episode_successes[newly].float()
            if "retract_success" in ef:
                retract[newly] = ef["retract_success"][newly].to(dev) > 0.5
            for k in reason:
                if f"done_{k}" in ef:
                    reason[k][newly] = ef[f"done_{k}"][newly].to(dev) > 0.5
            first_len[newly] = step + 1
            done |= newly
        cont = live & ~newly  # 还在第 1 个回合里
        s = env._successes
        lifted |= cont & env._lifted_object
        t_lift[cont & env._lifted_object & (t_lift < 0)] = step
        t_g0[cont & (s >= 1) & (t_g0 < 0)] = step
        t_g1[cont & (s >= 2) & (t_g1 < 0)] = step
        if sym_on:
            k_at_pre[cont & (s >= 1) & (k_at_pre < 0)] = env._goal_sym_idx[cont & (s >= 1) & (k_at_pre < 0)]
        _, depth, in_hole, tilt_now, inner_now = peg_in_plaque()
        ok_depth = torch.where(in_hole, depth, torch.zeros_like(depth))
        max_depth = torch.where(cont, torch.maximum(max_depth, ok_depth), max_depth)
        ins_ever |= cont & in_hole & (depth >= DEPTH_OK)
        ever_mouth |= cont & in_hole
        end_depth = torch.where(cont, ok_depth, end_depth)
        end_in = torch.where(cont, in_hole, end_in)
        d = env._keypoints_max_dist
        for k in (0, 1):
            m = cont & (s == k) & (prev_s == k) & (d < min_d[k])
            if m.any():
                min_d[k][m] = d[m]
                snap[k]["op"][m] = env.object.data.root_pos_w[m] - o[m]
                snap[k]["oq"][m] = env.object.data.root_quat_w[m]
                snap[k]["gp"][m] = env.goal_viz.data.root_pos_w[m] - o[m]
                snap[k]["gq"][m] = env.goal_viz.data.root_quat_w[m]
                snap[k]["hq"][m] = env.hole_quat_wxyz[m]
                snap[k]["tip"][m] = inner_now[m]
                snap[k]["tilt"][m] = tilt_now[m]
        prev_s = s.clone()
        step += 1
        if step % 300 == 0:
            say(f"{step} 步（{time.time() - t0:.0f} s），已结束第 1 回合的环境 {int(done.sum())}/{N}")

    valid = done & (first_len >= args.min_episode_steps)
    V = int(valid.sum())

    def frac(m) -> float:
        return float((m & valid).sum()) / max(V, 1)

    def q(x, qs=(0.25, 0.5, 0.75)):
        return [round(float(v), 1) for v in torch.quantile(x.float(), torch.tensor(qs, device=dev))] if x.numel() else []

    res = dict(variant=args.variant, checkpoint=str(args.checkpoint), num_envs=N, steps=step, set=args.set,
               unfinished=int((~done).sum()), bad_init=int((done & ~valid).sum()), valid=V)
    res["lifted"] = frac(lifted | (succ >= 1))
    res["reach_pre"] = frac(succ >= 1)
    res["reach_ins"] = frac(succ >= 2)
    res["retract"] = frac(retract)
    res["phys_mouth"] = frac(ever_mouth)      # 方柱的一端进过孔口
    res["phys_inserted"] = frac(ins_ever)     # 物理上插进 3.5 cm 以上过
    res["phys_end_in"] = frac(end_in & (end_depth >= DEPTH_OK))  # 回合最后还插在孔里（3.5 cm 以上）
    res["max_depth_cm"] = q(max_depth[valid & ever_mouth] * 100)
    res["reasons"] = {k: frac(m) for k, m in reason.items()}
    fps = 60.0
    for name, t in (("t_lift", t_lift), ("t_pre", t_g0), ("t_ins", t_g1)):
        res[name] = q(t[(t >= 0) & valid] / fps, (0.5,))
    res["start_angle_base"] = q(a0_base[valid])
    res["start_angle_goal"] = q(a0_goal[valid])
    res["by_wall"] = {}
    for i, w in enumerate(WALLS):
        m = valid & (slot == i)
        n = max(int(m.sum()), 1)
        res["by_wall"][w] = dict(n=int(m.sum()), reach_pre=float((m & (succ >= 1)).sum()) / n,
                                 reach_ins=float((m & (succ >= 2)).sum()) / n,
                                 retract=float((m & retract).sum()) / n,
                                 phys_inserted=float((m & ins_ever).sum()) / n)
    # 每面墙卡在插好前的回合：端头离孔口多远（负 = 已经进去了）、偏离孔轴多少、最深插进多少（第 6 课加的）
    stuck1_w = valid & (succ >= 1) & (succ < 2)
    for i, w in enumerate(WALLS):
        m = stuck1_w & (slot == i)
        res["by_wall"][w]["stuck_ins"] = float(m.sum()) / max(int((valid & (slot == i)).sum()), 1)
        res["by_wall"][w]["stuck_tip_out_mm"] = q((snap[1]["tip"][m, 0] - plaque.thickness) * 1000)
        res["by_wall"][w]["stuck_tip_off_mm"] = q(snap[1]["tip"][m, 1:].norm(dim=-1) * 1000)
        res["by_wall"][w]["stuck_max_depth_cm"] = q(max_depth[m] * 100)
        res["by_wall"][w]["fall"] = float((valid & (slot == i) & reason["fall"]).sum()) / max(int((valid & (slot == i)).sum()), 1)
    if sym_on:
        kk = k_at_pre[valid & (k_at_pre >= 0)]
        res["k_at_pre"] = torch.bincount(kk, minlength=8).tolist() if kk.numel() else []
    # ---- 举起来了、没到预插位：最接近时差在哪 ----
    stuck0 = valid & (lifted | (succ >= 1)) & (succ < 1)
    sp = snap[0]
    pos0 = (sp["op"] - sp["gp"]).norm(dim=-1) * 1000
    ang0 = ang_deg(sp["oq"], sp["gq"])
    res["stuck_pre"] = dict(frac=frac(stuck0), min_err_mm=q(min_d[0][stuck0] * 1000), pos_err_mm=q(pos0[stuck0]),
                            ang_err_deg=q(ang0[stuck0]))
    # ---- 到了预插位、没插好：最接近时方柱在孔座坐标系里偏在哪（x = 沿孔轴，正 = 还在外面）----
    stuck1 = valid & (succ >= 1) & (succ < 2)
    sp = snap[1]
    rel = quat_apply(quat_inv(sp["hq"]), sp["op"] - sp["gp"]) * 1000
    ang1 = ang_deg(sp["oq"], sp["gq"])
    res["stuck_ins"] = dict(frac=frac(stuck1), min_err_mm=q(min_d[1][stuck1] * 1000), dx_mm=q(rel[stuck1, 0]),
                            dy_mm=q(rel[stuck1, 1]), dz_mm=q(rel[stuck1, 2]), ang_err_deg=q(ang1[stuck1]),
                            mouth=float((stuck1 & ever_mouth).sum()) / max(int(stuck1.sum()), 1),
                            # 方柱里面那一端（孔座坐标系，mm）：x - 孔口 = 离孔口多远（正 = 还在外面），y/z = 偏离孔轴多少
                            tip_out_mm=q((sp["tip"][stuck1, 0] - plaque.thickness) * 1000),
                            tip_off_mm=q(sp["tip"][stuck1, 1:].norm(dim=-1) * 1000),
                            tip_off_ok=float((sp["tip"][stuck1, 1:].abs().amax(dim=-1) < (plaque.hole - peg.width) / 2)
                                             .float().mean()) if stuck1.any() else 0.0,
                            tilt_deg=q(sp["tilt"][stuck1]),
                            max_depth_cm=q(max_depth[stuck1 & ever_mouth] * 100))
    # ---- 第 6 课加的：到预插位之前，最对得准的那一刻误差多大？按"后来插没插进去"分开看 ----
    # （到预插位那一刻，目标就是预插位，关键点误差量的正好是"对得准不准"，没有沿孔轴的 5 cm 掺在里面）
    went_in = valid & (succ >= 2)
    stuck_at_mouth = valid & (succ == 1)
    res["pre_err_by_outcome"] = dict(inserted_mm=q(min_d[0][went_in] * 1000, (0.1, 0.25, 0.5, 0.75, 0.9)),
                                     stuck_mm=q(min_d[0][stuck_at_mouth] * 1000, (0.1, 0.25, 0.5, 0.75, 0.9)))
    # ---- 第 6 课加的：每一局的原始记录（开局孔座位置、哪面墙、结果、卡住时端头偏多少），留给离线分析 ----
    res["per_env"] = dict(valid=valid.tolist(), slot=slot.tolist(),
                          hole=[[round(float(v), 4) for v in row] for row in hole_rel0.tolist()],
                          succ=succ.tolist(), retract=retract.tolist(),
                          stuck_tip_off_mm=[round(float(v), 2) for v in (snap[1]["tip"][:, 1:].norm(dim=-1) * 1000).tolist()])
    # ---- 插好了、没撤离成功 ----
    hn = valid & (succ >= 2) & ~retract
    nh = max(int(hn.sum()), 1)
    res["ins_no_retract"] = dict(n=int(hn.sum()), frac=frac(hn), end_in=float((hn & end_in).sum()) / nh,
                                 end_depth_cm=q(end_depth[hn] * 100),
                                 timeout=float((hn & reason["timeout"]).sum()) / nh)
    say(f"评估完成：{step} 步，用时 {time.time() - t0:.0f} s")
    print(PREFIX + json.dumps(res, ensure_ascii=False), flush=True)
    env.close()
    sys.stdout.flush()
    os._exit(0)


def base_goal_quat(env):
    """开局时'原来的单一目标'的姿态（补丁关着时就是环境的目标）。"""
    if getattr(env, "_goal_sym_quats", None) is not None:
        return env._goal_base_quat
    return env.goal_viz.data.root_quat_w


# =============================================================================
# Driver：每组一个子进程（Isaac Sim 不能在一个进程里重建场景），最后打印对比表
# =============================================================================
def pct(x: float) -> str:
    return f"{x * 100:5.1f}%"


def fmt_q(v: list, unit: str = "", nd: int = 0) -> str:
    if not v:
        return "-"
    return f"{v[1]:.{nd}f}{unit}（{v[0]:.{nd}f}~{v[2]:.{nd}f}）" if len(v) == 3 else f"{v[0]:.1f}{unit}"


def print_table(results: dict) -> None:
    keys = list(results)
    w = 26

    def row(label, f):
        print(f"  {label:30s}" + "".join(f"{f(results[k]):>{w}s}" for k in keys), flush=True)

    print("\n" + "=" * (32 + w * len(keys)))
    row("", lambda r: VARIANTS[r["variant"]])
    row("有效回合（开局不稳定的不算）", lambda r: f"{r['valid']}（去掉 {r['bad_init']}）")
    row("开局要转（中位数，四分位）", lambda r: fmt_q(r["start_angle_goal"], "°"))
    row("举起来", lambda r: pct(r["lifted"]))
    row("到预插位（子目标 1）", lambda r: pct(r["reach_pre"]))
    row("插好（子目标 2）", lambda r: pct(r["reach_ins"]))
    row("松手撤离成功（整个任务）", lambda r: pct(r["retract"]))
    row("物理：一端进过孔口", lambda r: pct(r["phys_mouth"]))
    row("物理：插进过 3.5 cm 以上", lambda r: pct(r["phys_inserted"]))
    row("物理：回合最后还插着", lambda r: pct(r["phys_end_in"]))
    row("最深插进（进过孔口的）", lambda r: fmt_q(r["max_depth_cm"], " cm", 1))
    for wname in WALLS:
        row(f"  {wname}：预插位 / 插好 / 撤离", lambda r, wn=wname: (
            f"{r['by_wall'][wn]['reach_pre'] * 100:.0f} / {r['by_wall'][wn]['reach_ins'] * 100:.0f} / "
            f"{r['by_wall'][wn]['retract'] * 100:.0f}%（{r['by_wall'][wn]['n']}）"))
    row("用时：举起 / 预插位 / 插好（中位）", lambda r: "/".join(
        (f"{r[k][0]:.1f}" if r[k] else "-") for k in ("t_lift", "t_pre", "t_ins")) + " s")
    row("卡在预插位前：占比", lambda r: pct(r["stuck_pre"]["frac"]))
    row("  最接近时误差", lambda r: fmt_q(r["stuck_pre"]["min_err_mm"], " mm"))
    row("  位置差 / 角度差", lambda r: f"{fmt_q(r['stuck_pre']['pos_err_mm'][1:2] or [], ' mm')} / "
        f"{fmt_q(r['stuck_pre']['ang_err_deg'][1:2] or [], '°')}")
    row("卡在插好前：占比", lambda r: pct(r["stuck_ins"]["frac"]))
    row("  最接近时误差", lambda r: fmt_q(r["stuck_ins"]["min_err_mm"], " mm"))
    row("  沿孔轴还差（正 = 在外面）", lambda r: fmt_q(r["stuck_ins"]["dx_mm"], " mm"))
    row("  左右 / 上下偏（中位）", lambda r: f"{fmt_q(r['stuck_ins']['dy_mm'][1:2] or [], ' mm')} / "
        f"{fmt_q(r['stuck_ins']['dz_mm'][1:2] or [], ' mm')}")
    row("  角度差（中位）", lambda r: fmt_q(r["stuck_ins"]["ang_err_deg"][1:2] or [], "°"))
    row("  进过孔口的占比", lambda r: pct(r["stuck_ins"]["mouth"]))
    row("  方柱端头离孔口（正 = 在外面）", lambda r: fmt_q(r["stuck_ins"]["tip_out_mm"], " mm"))
    row("  端头偏离孔轴", lambda r: fmt_q(r["stuck_ins"]["tip_off_mm"], " mm", 1))
    row("  端头偏离 < 1.5 mm（对得上孔）", lambda r: pct(r["stuck_ins"]["tip_off_ok"]))
    row("  长轴歪了", lambda r: fmt_q(r["stuck_ins"]["tilt_deg"], "°", 1))
    row("插好了没撤离成功", lambda r: pct(r["ins_no_retract"]["frac"]))
    row("回合怎么结束：超时/掉落/手太远/成功", lambda r: "/".join(
        f"{r['reasons'][k] * 100:.0f}" for k in ("timeout", "fall", "hand_far", "max_successes")) + "%")
    print("=" * (32 + w * len(keys)), flush=True)


def run_driver(args) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    results = {}
    for v in args.variants:
        out = LOG_DIR / f"ss4_results_{v}_{args.tag}.json"
        log = LOG_DIR / f"ss4_{v}_{args.tag}.log"
        cmd = [sys.executable, "-X", "utf8", str(Path(__file__)), "--variant", v, "--checkpoint", args.checkpoint,
               "--num_envs", str(args.num_envs), "--steps", str(args.steps),
               "--min_episode_steps", str(args.min_episode_steps), "--tag", args.tag]
        if args.set:
            cmd += ["--set", *args.set]
        say(f"开始 {VARIANTS[v]}（日志 {log}）")
        t0 = time.time()
        res = None
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                 errors="replace", env={**os.environ, "PYTHONUTF8": "1"})
            for line in p.stdout:
                f.write(line)
                if line.startswith(PREFIX):
                    res = json.loads(line[len(PREFIX):])
                elif line.startswith("[ss4]"):
                    print("    " + line.rstrip(), flush=True)
            p.wait()
        if res is None:
            raise SystemExit(f"{v} 没有得到结果，看日志 {log}")
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        say(f"{VARIANTS[v]} 完成，用时 {time.time() - t0:.0f} s，结果存到 {out}")
        results[v] = res
    print_table(results)


if __name__ == "__main__":
    a = parse_args()
    if a.variant:
        run_worker(a)
    else:
        run_driver(a)
