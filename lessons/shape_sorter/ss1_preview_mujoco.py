"""方柱插墙 · 第 1 课（下）：在 MuJoCo 里检查——惯量对不对、推进孔里会不会卡、松手后会不会下垂、各种插法判据怎么看。

为什么先用 MuJoCo？启动快、不占显卡。接触模型和 Isaac Sim（PhysX）不完全一样，所以这里只做定性检查，
第 3 课还会在 Isaac Sim 里再看一次。

运行（viewer 环境里有 MuJoCo）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss1_preview_mujoco.py
        -> 打印检查结果，图片存到 shape_sorter\\figures\\
    ... ss1_preview_mujoco.py --view
        -> 打开交互窗口看场景（方柱插在后墙的孔座里，空格开始仿真，看它松手后怎么下垂）

推入测试怎么做：没有真的手，用一个"硬手"代替——一个按设定轨迹移动的物体（MuJoCo 叫 mocap），
方柱用一根很硬的"焊接"约束连在它上面，姿态不会自己变（真的手指也会挡住方柱自己转正）。
硬手从孔口外 1 cm 开始，2 秒内沿孔的轴线往里走 6.2 cm（比插到底多 2 mm，把方柱轻轻压在孔底）；
然后断开焊接（松手），再看 2 秒，方柱在重力下怎么停。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from ss_design import (  # noqa: E402
    Box, PegDesign, PlaqueDesign, WallsDesign, composite_inertia, insert_pose, keypoint_error, max_tilt_deg,
    max_twist_deg, nearest_equivalent, plaque_pose, pre_insert_pose, reward_keypoints, rot, symmetries,
)

FIG_DIR = HERE / "figures"
ROBOT_XML = HERE.parent / "kuka_sharpa_mujoco.xml"
TABLE_CENTER = np.array([0.0, 0.0, 0.38])  # 仓库：桌板中心 z = table_reset_z 0.38
TABLE_TOP = 0.53
ROBOT_POS = (0.0, 0.8, 0.0)
FRICTION = 0.5  # 和 Isaac 一样（play_env_cfg.py 的 object_friction）
SLOT = ("back", 0.0, 0.32)  # 演示用：孔座贴在后墙正中，孔中心离桌面 32 cm

# 推入测试：方柱在目标姿态的基础上，在它自己的坐标系里多转 g、再往旁边挪 offset（孔座坐标系的 y）
PUSH_CASES = [
    ("aligned", "对准", rot("x", 0), 0.0),
    ("twist90", "绕长轴转 90°", rot("x", 90), 0.0),
    ("flipped", "掉个头", rot("z", 180), 0.0),
    ("twist5", "绕长轴歪 5°", rot("x", 5), 0.0),
    ("twist10", "绕长轴歪 10°", rot("x", 10), 0.0),
    ("offset1", "往旁边偏 1 mm", rot("x", 0), 0.001),
    ("offset3", "往旁边偏 3 mm", rot("x", 0), 0.003),
    ("tilt2", "轴线偏 2°", rot("z", 2), 0.0),
    ("tilt5", "轴线偏 5°", rot("z", 5), 0.0),
]


def quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).flatten())
    return q


def fmt(v) -> str:
    return " ".join(f"{x:.6f}" for x in v)


def geoms_xml(boxes: list[Box], prefix: str, solid: bool, alpha: float | None = None, group: int = 0) -> str:
    out = []
    for b in boxes:
        rgba = list(b.rgba)
        if alpha is not None:
            rgba[3] = alpha
        attrs = (f'name="{prefix}{b.name}" type="box" size="{fmt(np.array(b.size) / 2)}" pos="{fmt(b.center)}" '
                 f'rgba="{fmt(rgba)}" group="{group}"')
        if any(getattr(b, "rpy", (0.0, 0.0, 0.0))):  # 第 6 课倒角的斜块：只绕一根轴转，欧拉角顺序无所谓
            attrs += f' euler="{fmt(b.rpy)}"'
        # 方柱和孔座的接触调硬一点（solref 时间常数 2 ms），不然"硬手"一压，方柱会压进孔底几毫米
        stiff = ' solref="0.002 1"' if prefix in ("peg_", "plaque_") else ""
        attrs += f'{stiff} friction="{FRICTION} 0.005 0.0001"' if solid else ' contype="0" conaffinity="0" mass="0"'
        out.append(f"      <geom {attrs}/>")
    return "\n".join(out)


def plaque_world(walls: WallsDesign) -> tuple[np.ndarray, np.ndarray]:
    p, R = plaque_pose(walls, *SLOT)
    return p + np.array([0.0, 0.0, TABLE_TOP]), R


def build_scene_xml(peg: PegDesign, plaque: PlaqueDesign, walls: WallsDesign,
                    peg_pose: tuple[np.ndarray, np.ndarray], with_hand: bool) -> str:
    m, com, I = composite_inertia(peg.boxes())
    full = f"{I[0, 0]:.4e} {I[1, 1]:.4e} {I[2, 2]:.4e} {I[0, 1]:.4e} {I[0, 2]:.4e} {I[1, 2]:.4e}"
    pw, Rw = plaque_world(walls)
    p_ins, R_ins = insert_pose(peg, plaque)
    p_pre, R_pre = pre_insert_pose(peg, plaque)

    def ghost(name, p, R, tint):
        boxes = [Box(b.name, b.size, b.center, 0.0, (*tint, 1.0)) for b in peg.boxes()]
        return (f'    <body name="{name}" mocap="true" pos="{fmt(pw + Rw @ p)}" quat="{fmt(quat_wxyz(Rw @ R))}">\n'
                f'{geoms_xml(boxes, name + "_", solid=False, alpha=0.28, group=3)}\n    </body>')

    pp, Rp = peg_pose
    hand = (f'    <body name="hand" mocap="true" pos="{fmt(pp)}" quat="{fmt(quat_wxyz(Rp))}"/>\n' if with_hand else "")
    weld = ('  <equality><weld name="grip" body1="peg" body2="hand" solref="0.004 1"/></equality>\n'
            if with_hand else "")
    return f"""<mujoco model="peg_wall_preview">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.0005" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.86" rgb2="0.74 0.76 0.78" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0.6 1.2 2.0" dir="-0.3 -0.6 -1" directional="true" diffuse="0.6 0.6 0.6"/>
    <geom name="floor" type="plane" size="2 2 0.1" material="grid"/>
    <body name="table" pos="{fmt(TABLE_CENTER)}">
{geoms_xml(walls.boxes(), "table_", solid=True)}
    </body>
    <body name="plaque" pos="{fmt(pw)}" quat="{fmt(quat_wxyz(Rw))}">
{geoms_xml(plaque.boxes(), "plaque_", solid=True)}
    </body>
    <body name="peg" pos="{fmt(pp)}" quat="{fmt(quat_wxyz(Rp))}">
      <freejoint name="peg_free"/>
      <inertial pos="{fmt(com)}" mass="{m:.6f}" fullinertia="{full}"/>
{geoms_xml(peg.boxes(), "peg_", solid=True)}
{geoms_xml(peg.marker_boxes(), "peg_", solid=False)}
    </body>
{hand}{ghost("ghost_pre", p_pre, R_pre, (1.0, 0.75, 0.1))}
{ghost("ghost_insert", p_ins, R_ins, (0.2, 0.85, 0.3))}
  </worldbody>
{weld}</mujoco>
"""


def check_inertia(peg: PegDesign) -> None:
    m, com, I = composite_inertia(peg.boxes())
    xml = f"""<mujoco><worldbody><body name="t"><freejoint/>
      <geom type="box" size="{fmt(np.array(peg.boxes()[0].size) / 2)}" mass="{m}"/>
    </body></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    ours, mj = np.sort(np.linalg.eigvalsh(I)), np.sort(model.body_inertia[1])
    rel = np.max(np.abs(ours - mj) / mj)
    print(f"[检查 1] 主惯量 手算 {ours}  MuJoCo {mj}  最大相对误差 {rel:.1e} -> {'一致' if rel < 1e-6 else '不一致!'}")


def peg_in_plaque(model, data, walls) -> tuple[np.ndarray, np.ndarray]:
    """方柱的位姿，换到孔座坐标系里。"""
    pw, Rw = plaque_world(walls)
    b = model.body("peg").id
    return Rw.T @ (data.xpos[b] - pw), Rw.T @ data.xmat[b].reshape(3, 3)


def run_push(peg, plaque, walls, g, offset, render_cb=None, push_to: float | None = None) -> dict:
    """硬手推入 2 秒，松手再看 2 秒。返回推到多深、松手后下垂多少、判据误差。
    push_to：只推到内端进孔口这么深（m）就停手（第 2 课定撤离门槛用）；不给 = 推到底再多压 2 mm。"""
    pw, Rw = plaque_world(walls)
    p_ins, R_ins = insert_pose(peg, plaque)
    R_local = R_ins @ g
    # 朝孔里的那一端（转了 g 以后 x 更小的那端）的中心，放在孔的轴线上、孔口外 1 cm（再往旁边挪 offset）。
    # 绕这一端转，而不是绕方柱中心转：不然轴线偏 2° 时，端头就往旁边甩出 6 cm x sin 2° ≈ 2 mm，比间隙还大。
    ends = [np.array([s * peg.length / 2, 0.0, 0.0]) for s in (-1, 1)]
    tip = min(ends, key=lambda e: (R_local @ e)[0])
    start_local = np.array([plaque.thickness + 0.01, offset, 0.0]) - R_local @ tip
    p0, R0 = pw + Rw @ start_local, Rw @ R_local
    model = mujoco.MjModel.from_xml_string(build_scene_xml(peg, plaque, walls, (p0, R0), with_hand=True))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    inward = Rw @ np.array([-1.0, 0.0, 0.0])
    steps = int(2.0 / model.opt.timestep)
    travel = 0.01 + (plaque.hole_depth + 0.002 if push_to is None else push_to)
    for i in range(steps):
        # 默认走到"插到底再多 2 mm"，把方柱轻轻压在孔底
        data.mocap_pos[0] = p0 + inward * travel * min(1.0, (i + 1) / (0.8 * steps))
        mujoco.mj_step(model, data)
    p, R = peg_in_plaque(model, data, walls)
    ends = [p + R @ np.array([s * peg.length / 2, 0.0, 0.0]) for s in (-1, 1)]
    inner = min(ends, key=lambda e: e[0])
    pushed_depth = plaque.thickness - inner[0]  # 内端进了孔口多深
    out = dict(depth=pushed_depth, full=inner[0] < plaque.back + 0.002)
    i, out["held_e8"] = nearest_equivalent(reward_keypoints(), p, R, p_ins, R_ins)  # 还拿在手里时的误差
    if render_cb:
        render_cb("pushed", model, data)
    data.eq_active[0] = 0  # 松手
    for _ in range(steps):
        mujoco.mj_step(model, data)
    p, R = peg_in_plaque(model, data, walls)
    axis = R[:, 0]
    kp = reward_keypoints()
    out["sag_deg"] = float(np.degrees(np.arccos(min(1.0, abs(axis[0])))))
    ends = [p + R @ np.array([s * peg.length / 2, 0.0, 0.0]) for s in (-1, 1)]
    inner = min(ends, key=lambda e: e[0])
    out["depth_after"] = plaque.thickness - inner[0]  # 松手后内端还在孔口里多深（负数 = 掉出来了）
    out["still_in"] = bool(out["depth_after"] > 0.005 and abs(inner[1]) < plaque.hole / 2 and abs(inner[2]) < plaque.hole)
    out["e1"] = keypoint_error(kp, p, R, p_ins, R_ins)
    i, out["e8"] = nearest_equivalent(kp, p, R, p_ins, R_ins)
    out["eq"] = symmetries()[i][0]
    if render_cb:
        render_cb("released", model, data)
    return out


def sag_vs_depth(peg: PegDesign, walls: WallsDesign) -> None:
    """孔深选多少？方柱插到底、直接松手（不用手推），3 秒后在重力下垂多少、判据误差多大。"""
    kp = reward_keypoints()
    print("\n[检查 3] 孔深和下垂：方柱插到底直接松手，3 秒后（间隙每边 1.5 mm）")
    for depth in (0.04, 0.05, 0.06):
        plaque = PlaqueDesign(hole_depth=depth)
        pw, Rw = plaque_world(walls)
        p_ins, R_ins = insert_pose(peg, plaque)
        model = mujoco.MjModel.from_xml_string(
            build_scene_xml(peg, plaque, walls, (pw + Rw @ p_ins, Rw @ R_ins), with_hand=False))
        data = mujoco.MjData(model)
        for _ in range(int(3.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        p, R = peg_in_plaque(model, data, walls)
        sag = float(np.degrees(np.arccos(min(1.0, abs(R[0, 0])))))
        e1 = keypoint_error(kp, p, R, p_ins, R_ins)
        print(f"  孔深 {depth * 100:.0f} cm（露在外面 {(peg.length - depth) * 100:.0f} cm）：下垂 {sag:.1f}°，"
              f"判据误差 {e1 * 1000:.1f} mm" + ("   <- 采用" if np.isclose(depth, PlaqueDesign().hole_depth) else ""))


def render(model, data, lookat, distance, azimuth, elevation, size=(640, 480), ghosts=False) -> np.ndarray:
    mujoco.mj_forward(model, data)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 1 if ghosts else 0
    with mujoco.Renderer(model, height=size[1], width=size[0]) as r:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        r.update_scene(data, camera=cam, scene_option=opt)
        return r.render().copy()


def sheet(panels: list[tuple[np.ndarray, str]], path: Path, cols: int) -> None:
    from PIL import Image, ImageDraw, ImageFont

    h, w = panels[0][0].shape[:2]
    bar = 44
    rows = (len(panels) + cols - 1) // cols
    img = Image.new("RGB", (cols * w, rows * (h + bar)), "white")
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 21)
    for i, (px, cap) in enumerate(panels):
        x, y = (i % cols) * w, (i // cols) * (h + bar)
        img.paste(Image.fromarray(px), (x, y + bar))
        ImageDraw.Draw(img).text((x + 10, y + 9), cap, fill="black", font=font)
    img.save(path)
    print(f"  已保存 {path.name}")


def add_robot(xml: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    from _p2p_import import load_module

    arm_home = load_module("isaacsimenvs/tasks/play/robots.py", "p2p_robots").KUKA_SHARPA.arm_default_joint_pos
    spec = mujoco.MjSpec.from_string(xml)
    frame = spec.worldbody.add_frame(pos=list(ROBOT_POS))
    spec.attach(mujoco.MjSpec.from_file(str(ROBOT_XML)), prefix="robot/", frame=frame)
    model = spec.compile()
    data = mujoco.MjData(model)
    for name, angle in arm_home.items():
        data.qpos[model.joint("robot/" + name).qposadr[0]] = angle
    return model, data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()
    peg, plaque, walls = PegDesign(), PlaqueDesign(), WallsDesign()
    pw, Rw = plaque_world(walls)
    p_ins, R_ins = insert_pose(peg, plaque)
    mouth = pw + Rw @ np.array([plaque.thickness, 0.0, 0.0])

    if args.view:
        from mujoco import viewer

        xml = build_scene_xml(peg, plaque, walls, (pw + Rw @ p_ins, Rw @ R_ins), with_hand=False)
        (HERE / "ss1_scene.xml").write_text(xml, encoding="utf-8")
        model = mujoco.MjModel.from_xml_string(xml)
        model.geom_group[model.geom_group == 3] = 2
        viewer.launch(model, mujoco.MjData(model))
        return

    check_inertia(peg)
    print(f"\n[检查 2] 推入测试（孔座贴在后墙，孔每边 {plaque.clearance * 1000:.1f} mm 间隙、深 {plaque.hole_depth * 100:.0f} cm；"
          f"几何上绕长轴最多歪 ±{max_twist_deg(peg, plaque):.1f}°，插到底轴线最多偏 {max_tilt_deg(peg, plaque):.1f}°）")
    print("  硬手拿着方柱推 2 秒，再松手看 2 秒：")
    print(f"  {'起始姿态':14s} {'推进去':>8s} {'到底?':>6s} {'松手后下垂':>10s} {'判据误差(1 个目标)':>18s} {'最近的等价目标':>22s}")
    FIG_DIR.mkdir(exist_ok=True)
    shots = {}
    res = {}
    for key, desc, g, off in PUSH_CASES:
        def cb(stage, model, data, key=key):
            if key in ("aligned", "twist90", "flipped") and stage == "released":
                shots[key] = render(model, data, mouth + Rw @ np.array([0.06, 0, 0]), 0.42, -125, -22)
            if key in ("twist10", "tilt5", "offset1", "offset3") and stage == "pushed":
                shots[key] = render(model, data, mouth + Rw @ np.array([0.03, 0, 0]), 0.30, -90, -88)
            if key == "aligned" and stage == "released":
                shots["sag"] = render(model, data, mouth + Rw @ np.array([0.03, 0, 0]), 0.30, 0, 0)
        r = run_push(peg, plaque, walls, g, off, cb)
        res[key] = dict(desc=desc, **r)
        print(f"  {desc:14s} {r['depth'] * 1000:6.1f} mm {'是' if r['full'] else '否':>5s} {r['sag_deg']:8.1f}°"
              f" {r['e1'] * 1000:14.1f} mm   {r['e8'] * 1000:6.1f} mm（{r['eq']}）")

    sag_vs_depth(peg, walls)
    print("\n[出图] shape_sorter\\figures\\ 下：")
    sheet([(shots[k], f"{res[k]['desc']}：插到底、松手后判据误差 {res[k]['e1'] * 1000:.0f} mm")
           for k in ("aligned", "twist90", "flipped")], FIG_DIR / "ss1_equivalent_insertions.png", 3)
    sheet([(shots[k], f"{res[k]['desc']}：" + ("插到底了" if res[k]["full"] else f"卡住，只进去 {res[k]['depth'] * 1000:.0f} mm"))
           for k in ("twist10", "tilt5", "offset1", "offset3")], FIG_DIR / "ss1_push_limits.png", 2)
    sheet([(shots["sag"], f"侧面看：插到底、松手 2 秒后下垂 {res['aligned']['sag_deg']:.1f}°，"
                          f"判据误差 {res['aligned']['e1'] * 1000:.0f} mm")], FIG_DIR / "ss1_sag.png", 1)

    # 任务全貌 + 机器人比例：方柱平躺在桌上，橙色 = 预插位，绿色 = 插好位
    lying = (np.array([0.05, 0.02, TABLE_TOP + peg.width / 2]), rot("z", 70))
    xml = build_scene_xml(peg, plaque, walls, lying, with_hand=False)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    goals = render(model, data, np.array([0.0, -0.08, TABLE_TOP + 0.16]), 1.15, -100, -28, size=(960, 720),
                   ghosts=True)
    rmodel, rdata = add_robot(xml)
    rdata.qpos[:7] = data.qpos[:7]
    robot = render(rmodel, rdata, np.array([0.0, 0.25, 0.70]), 2.0, -35, -26, size=(960, 720))
    sheet([(goals, "三面墙，孔座这回合贴在后墙上（橙色影子 = 预插位，绿色 = 插好位）"),
           (robot, "和机器人放在一起看比例（机械臂是每回合开始的默认姿态）")], FIG_DIR / "ss1_task_overview.png", 2)


if __name__ == "__main__":
    main()
