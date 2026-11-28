"""挂牌挂钩 · 第 2 课（中）：墙板放在哪？随机范围多大？

运行（viewer 环境，不需要显卡）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht2_layout.py

墙板的位置每个回合随机（precise_assembly_env.py 第 333–344 行）：
    x = 桌子中心 + U(hole_x_range)，y = 桌子中心 + U(hole_y_range)，z = 桌面 + hole_z_offset
挂牌的出生位置也随机（reset_utils.py 第 286–297 行）：
    x、y = 桌子中心 ± reset_position_noise_x/y，z = 桌面 + 10 cm ± 2 cm，姿态完全随机
代码不检查两者会不会重叠。重叠了，物理引擎会在第一步把挂牌猛地"弹"出去。

本脚本对几种候选布置做三项检查：
  1. 回合开始时，机械臂默认姿态的手会不会已经碰到墙板/挂钩
  2. 随机出生时，挂牌和墙板重叠的概率（蒙特卡洛：抽 2 万次，逐对做长方体相交测试）
  3. 机械臂够不够得着：用逆运动学（IK）看手掌能不能到达两个目标附近
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from hang_tag_design import Box, HookDesign, TagDesign, hang_pose, prehang_pose  # noqa: E402

REPO = Path(r"D:\play2perfect")
CFG = yaml.safe_load((REPO / "isaacsimenvs/cfg/task/PreciseAssembly.yaml").read_text(encoding="utf-8"))
TABLE_TOP = CFG["reset"]["table_reset_z"] + 0.15
SPAWN_Z = CFG["reset"]["table_reset_z"] + CFG["reset"]["table_object_z_offset"]
ROBOT_BASE = np.array([0.0, 0.8, 0.0])

# 候选布置：(名字, hole_x_range, hole_y_range, 挂牌出生的 noise_x, noise_y)
CANDIDATES = [
    ("A 仓库默认", (-0.1875, 0.1875), (-0.10, 0.10), 0.10, 0.10),
    ("B 墙放后边", (-0.10, 0.10), (-0.15, -0.12), 0.10, 0.10),
    ("C 墙放后边 + 挂牌出生 y 收窄", (-0.10, 0.10), (-0.15, -0.12), 0.10, 0.05),
    ("D 墙贴桌边 + 挂牌出生 y 收窄", (-0.10, 0.10), (-0.18, -0.16), 0.10, 0.05),
]


# ---------------------------------------------------------------------------
# 长方体相交测试（分离轴定理 SAT）
# ---------------------------------------------------------------------------
def obb_overlap(ca, Ra, ha, cb, Rb, hb) -> np.ndarray:
    """两组"有朝向的长方体"是否相交，一次判 N 对。

    分离轴定理：两个凸体不相交 <=> 能找到一根轴，把两者投影上去后两段不重叠。
    对长方体只需试 15 根轴：A 的 3 根边、B 的 3 根边、两两叉乘的 9 根。
    ca, cb: (N,3) 中心；Ra, Rb: (N,3,3) 旋转（列 = 边的方向）；ha, hb: (3,) 半边长。
    """
    axes = [Ra[:, :, i] for i in range(3)] + [Rb[:, :, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            axes.append(np.cross(Ra[:, :, i], Rb[:, :, j]))
    d = cb - ca
    separated = np.zeros(len(ca), dtype=bool)
    for L in axes:
        n = np.linalg.norm(L, axis=1, keepdims=True)
        ok = n[:, 0] > 1e-9  # 两边平行时叉乘为 0，这根轴不用试
        L = np.where(ok[:, None], L / np.maximum(n, 1e-12), 0.0)
        ra = np.abs(np.einsum("nij,ni->nj", Ra, L)) @ ha
        rb = np.abs(np.einsum("nij,ni->nj", Rb, L)) @ hb
        sep = np.abs(np.einsum("ni,ni->n", d, L)) > ra + rb
        separated |= sep & ok
    return ~separated


def random_rotations(n: int, rng: np.random.Generator) -> np.ndarray:
    """均匀随机姿态：随机单位四元数（4 维高斯归一化）-> 旋转矩阵。"""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], axis=1)


def spawn_overlap_rate(tag: TagDesign, hook: HookDesign, cand, n=20000, seed=0) -> float:
    _, xr, yr, nx, ny = cand
    rng = np.random.default_rng(seed)
    obj_p = np.stack([rng.uniform(-nx, nx, n), rng.uniform(-ny, ny, n),
                      SPAWN_Z + rng.uniform(-0.02, 0.02, n)], axis=1)
    obj_R = random_rotations(n, rng)
    hole_p = np.stack([rng.uniform(*xr, n), rng.uniform(*yr, n), np.full(n, TABLE_TOP)], axis=1)
    eye = np.broadcast_to(np.eye(3), (n, 3, 3))
    hit = np.zeros(n, dtype=bool)
    for tb in tag.boxes():
        c_a = obj_p + np.einsum("nij,j->ni", obj_R, np.array(tb.center))
        for fb in hook.boxes():
            c_b = hole_p + np.array(fb.center)
            hit |= obb_overlap(c_a, obj_R, np.array(tb.size) / 2, c_b, eye, np.array(fb.size) / 2)
    return float(hit.mean())


# ---------------------------------------------------------------------------
# 机器人：默认姿态的手在哪；逆运动学
# ---------------------------------------------------------------------------
def load_robot():
    from _p2p_import import load_module

    robots = load_module("isaacsimenvs/tasks/play/robots.py", "p2p_robots")
    spec = robots.KUKA_SHARPA
    m = mujoco.MjModel.from_xml_path(str(HERE.parent / "kuka_sharpa_mujoco.xml"))
    d = mujoco.MjData(m)
    for name, a in spec.arm_default_joint_pos.items():
        d.qpos[m.joint(name).qposadr[0]] = a
    mujoco.mj_forward(m, d)
    return m, d, spec


def hand_world_aabb(m, d) -> tuple[np.ndarray, np.ndarray]:
    """手（sharpa_mount 之后的所有零件）在世界坐标里的包围盒（偏保守）。"""
    first = m.body("sharpa_mount").id
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] < first:
            continue
        c_local, h_local = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g] + R @ c_local + ROBOT_BASE
        h = np.abs(R) @ h_local
        lo, hi = np.minimum(lo, c - h), np.maximum(hi, c + h)
    return lo, hi


def palm_center(m, d, spec) -> np.ndarray:
    b = m.body(spec.palm_body_name).id
    return d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array(spec.palm_center_offset) + ROBOT_BASE


def ik_palm(m, d0, spec, target: np.ndarray, iters=300) -> tuple[float, bool]:
    """只管位置的阻尼最小二乘 IK：调 7 个手臂关节，让手掌中心到 target。返回(剩余距离, 是否在关节限位内)。"""
    d = mujoco.MjData(m)
    d.qpos[:] = d0.qpos
    b = m.body(spec.palm_body_name).id
    off = np.array(spec.palm_center_offset)
    jac = np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        p = palm_center(m, d, spec)
        err = target - p
        if np.linalg.norm(err) < 1e-4:
            break
        point = p - ROBOT_BASE
        mujoco.mj_jac(m, d, jac, None, point, b)
        J = jac[:, :7]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), err)
        d.qpos[:7] = np.clip(d.qpos[:7] + 0.5 * dq, m.jnt_range[:7, 0], m.jnt_range[:7, 1])
    mujoco.mj_forward(m, d)
    resid = float(np.linalg.norm(target - palm_center(m, d, spec)))
    in_limits = bool(np.all(np.abs(d.qpos[:7]) < np.abs(m.jnt_range[:7, 1]) - 1e-3))
    return resid, in_limits


def main() -> None:
    tag, hook = TagDesign(), HookDesign()
    m, d, spec = load_robot()

    # ---------------- 1. 默认姿态的手 ----------------
    lo, hi = hand_world_aabb(m, d)
    print("[1] 回合开始时（机械臂默认姿态），手的包围盒（世界坐标，m）：")
    print(f"    x [{lo[0]:.3f}, {hi[0]:.3f}]  y [{lo[1]:.3f}, {hi[1]:.3f}]  z [{lo[2]:.3f}, {hi[2]:.3f}]")
    print(f"    手掌中心 {np.round(palm_center(m, d, spec), 3)}")
    peg_bottom = TABLE_TOP + hook.peg_center_z - hook.peg_size / 2
    print(f"    挂钩下表面高 {peg_bottom:.3f} m，比手的最高点还高 {(peg_bottom - hi[2]) * 100:.1f} cm -> 手碰不到挂钩")
    for name, xr, yr, _, _ in CANDIDATES:
        wall_front = yr[1] + hook.wall_front_y  # 墙越靠前（y 越大），越靠近机器人
        print(f"    {name:26s} 墙板正面最靠前到 y = {wall_front:+.3f}，手最远到 y = {lo[1]:+.3f} "
              f"-> 间隔 {(lo[1] - wall_front) * 100:+.1f} cm")
    print("    （开始时手臂关节还有 ±0.1 rad 的随机扰动，手会前后晃几厘米，所以间隔越大越安全）")

    # ---------------- 2. 出生重叠 ----------------
    print("\n[2] 挂牌出生时和墙板重叠的概率（各抽 20000 次）")
    for cand in CANDIDATES:
        rate = spawn_overlap_rate(tag, hook, cand)
        print(f"    {cand[0]:26s} 墙 x {cand[1]}, y {cand[2]}；挂牌出生 ±{cand[3]} / ±{cand[4]} -> 重叠 {rate * 100:5.2f}%")

    # ---------------- 3. 够不够得着 ----------------
    print("\n[3] 逆运动学：手掌中心能不能到达目标附近？")
    print("    手掌不可能和手柄中心重合（手柄在手里），所以目标点取'手柄中心往机器人方向 6 cm'。")
    pre_p, _ = prehang_pose(tag, hook)
    hang_p, _ = hang_pose(tag, hook)
    for name, xr, yr, _, _ in CANDIDATES[1:]:
        worst = 0.0
        all_ok = True
        for hx in xr:
            for hy in yr:
                for gp in (pre_p, hang_p):
                    goal = np.array([hx, hy, TABLE_TOP]) + gp
                    target = goal + np.array([0.0, 0.06, 0.0])
                    resid, ok = ik_palm(m, d, spec, target)
                    worst = max(worst, resid)
                    all_ok &= ok
        print(f"    {name:26s} 墙的 4 个极端位置 x 两个目标：最大剩余距离 {worst * 1000:.1f} mm，"
              f"{'都在关节限位内' if all_ok else '有关节顶到限位'}")
    far = np.array([0.35, -0.2, 0.95])
    resid, ok = ik_palm(m, d, spec, far)
    print(f"    对照：Play 目标范围最远的角 {far} -> 剩余 {resid * 1000:.1f} mm")

    make_layout_figure(tag, hook, CANDIDATES[3])


def make_layout_figure(tag: TagDesign, hook: HookDesign, cand) -> None:
    """俯视图：墙板随机范围的 4 个极端位置（半透明）、挂牌出生区域（黄色薄片）、机器人默认姿态。"""
    import ht1_preview_mujoco as h1

    name, xr, yr, nx, ny = cand
    geoms = []
    for i, (hx, hy) in enumerate([(x, y) for x in xr for y in yr]):
        for b in hook.boxes():
            c = np.array(b.center) + [hx, hy, TABLE_TOP]
            hs = " ".join(f"{v / 2:.4f}" for v in b.size)
            geoms.append(f'<geom type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" size="{hs}" '
                         f'rgba="{b.rgba[0]} {b.rgba[1]} {b.rgba[2]} 0.45" contype="0" conaffinity="0"/>')
    geoms.append(f'<geom type="box" pos="0 0 {SPAWN_Z:.3f}" size="{nx} {ny} 0.002" '
                 f'rgba="1 0.8 0.1 0.6" contype="0" conaffinity="0"/>')
    xml = f"""<mujoco>
  <visual><global offwidth="1280" offheight="960"/><headlight ambient="0.4 0.4 0.4"/></visual>
  <asset><texture name="g" type="2d" builtin="checker" rgb1="0.82 0.84 0.86" rgb2="0.74 0.76 0.78" width="300" height="300"/>
  <material name="g" texture="g" texrepeat="8 8"/></asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom type="plane" size="2 2 0.1" material="g"/>
    <geom type="box" pos="0 0 {TABLE_TOP - 0.15}" size="0.2375 0.2 0.15" rgba="0.36 0.30 0.25 1"/>
    {"".join(geoms)}
  </worldbody>
</mujoco>"""
    model, data = h1.add_robot(xml)
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    h1.render(model, data, out / "ht2_layout_top.png", [0, 0.3, 0.6], 1.5, -90, -89.9)
    h1.render(model, data, out / "ht2_layout_side.png", [0, 0.2, 0.65], 1.6, 180, -15)


if __name__ == "__main__":
    main()
