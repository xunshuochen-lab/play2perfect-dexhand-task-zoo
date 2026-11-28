"""挂牌挂钩 · 第 1 课（下）：在 MuJoCo 里检查零件——惯量对不对、挂上去会不会掉、看起来怎么样。

为什么先用 MuJoCo，不直接上 Isaac Sim？
    MuJoCo 几秒钟就能启动、算几千步物理，不占显卡（训练还在跑），适合"先粗查一遍"。
    它的接触模型和 Isaac Sim（PhysX）不完全一样，所以这里只做定性检查；
    第 3 课还会在 Isaac Sim 里再看一次。

运行（viewer 环境里有 MuJoCo）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht1_preview_mujoco.py
        -> 打印检查结果，并把图片存到 hang_tag\\figures\\
    ... ht1_preview_mujoco.py --view [--key hang|drop|slide|miss]
        -> 打开交互窗口，从选定的起始状态开始仿真（默认 drop = 歪着放手），看挂牌怎么摆正、挂稳。
           四种起始状态：hang = 正好挂好；drop = 歪着放手；slide = 往旁边偏 8 mm 放手；
                         miss = 在钩尖前面放手（没挂上，会掉）
           窗口里按空格暂停/继续，按 Backspace 回到 --key 选的起始状态。
           也可以不重开窗口切换：左侧 Simulation 面板里，先把 "Key" 滑块拖到 0–3
           （0 hang、1 drop、2 slide、3 miss），再点 "Load key"。滑块在 -1 时点 Load key 不会切换。
           半透明的橙色/绿色"影子"是两个目标：预挂位 / 挂好位。

先运行 ht1_make_parts.py 没有关系——本脚本直接读设计图 hang_tag_design.py，不读 URDF。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hang_tag_design import (  # noqa: E402
    RELEASE_CASES, Box, HookDesign, TagDesign, composite_inertia, hang_pose, prehang_pose, release_poses,
)

FIG_DIR = HERE / "figures"
ROBOT_XML = HERE.parent / "kuka_sharpa_mujoco.xml"  # 之前看机器人时保存的 MuJoCo 模型

# 场景布置（第 2 课会决定真正训练时墙板放在哪、随机范围多大；这里先摆一个看得清楚的位置）
TABLE_TOP = 0.53  # 仓库里桌面高度：桌子中心 0.38 + 半高 0.15
TABLE_HALF = (0.2375, 0.2, 0.15)  # table_narrow.urdf 的长方体 0.475 x 0.4 x 0.3
HOOK_XY = (0.0, -0.15)  # 墙板放在桌子远离机器人的一侧
ROBOT_POS = (0.0, 0.8, 0.0)  # 和 Isaac Sim 里一样：scene_utils.py 里 init_state.pos
FRICTION = 0.5  # 和 Isaac 里一样：play_env_cfg.py 的 object_friction = 0.5（MuJoCo 默认是 1.0）


def quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def geoms_xml(boxes: list[Box], solid: bool, alpha: float | None = None, with_mass: bool = False) -> str:
    out = []
    for b in boxes:
        half = " ".join(f"{v / 2:.5f}" for v in b.size)  # MuJoCo 的 box 写半边长，URDF 写全长
        pos = " ".join(f"{v:.5f}" for v in b.center)
        rgba = list(b.rgba)
        if alpha is not None:
            rgba[3] = alpha
        attrs = (f'name="{{prefix}}{b.name}" type="box" size="{half}" pos="{pos}" euler="0 0 {b.yaw:.6f}" '
                 f'rgba="{" ".join(f"{c:.3f}" for c in rgba)}"')
        if not solid:
            attrs += ' contype="0" conaffinity="0"'
        if with_mass:
            attrs += f' mass="{b.mass:.6f}"'
        if solid:
            attrs += f' friction="{FRICTION} 0.005 0.0001"'
        out.append(f"      <geom {attrs}/>")
    return "\n".join(out)


def world_pose(local_pos: np.ndarray, local_R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """挂钩坐标系 -> 世界坐标系（墙板没有转，只是平移到桌面上）。"""
    offset = np.array([HOOK_XY[0], HOOK_XY[1], TABLE_TOP])
    return local_pos + offset, local_R


def build_scene_xml(tag: TagDesign, hook: HookDesign) -> tuple[str, dict]:
    m, com, I = composite_inertia(tag.boxes())
    hang_p, hang_R = world_pose(*hang_pose(tag, hook))
    pre_p, pre_R = world_pose(*prehang_pose(tag, hook))

    # 四种放手起始位姿（hang / drop / slide / miss）写在 hang_tag_design.release_poses 里，
    # 第 3 课的 Isaac Sim 测试用的是同一组，两个物理引擎的结果才能直接对比。
    starts = {k: world_pose(p, R) for k, (p, R) in release_poses(tag, hook).items()}

    def free_qpos(p, R):
        return " ".join(f"{v:.6f}" for v in [*p, *quat_wxyz(R)])

    keys = "\n".join(f'    <key name="{k}" qpos="{free_qpos(*v)}"/>' for k, v in starts.items())
    hook_pos = f"{HOOK_XY[0]} {HOOK_XY[1]} {TABLE_TOP}"
    full = f"{I[0, 0]:.4e} {I[1, 1]:.4e} {I[2, 2]:.4e} {I[0, 1]:.4e} {I[0, 2]:.4e} {I[1, 2]:.4e}"

    def ghost(name, p, R, alpha, tint):
        boxes = [Box(b.name, b.size, b.center, b.density, (*tint, 1.0), b.yaw) for b in tag.boxes()]
        g = geoms_xml(boxes, solid=False, alpha=alpha).replace("{prefix}", f"{name}_")
        g = g.replace("<geom ", '<geom group="3" ')  # 第 3 组：近景图里可以把"影子"关掉
        return (f'    <body name="{name}" mocap="true" pos="{" ".join(f"{v:.5f}" for v in p)}" '
                f'quat="{" ".join(f"{v:.6f}" for v in quat_wxyz(R))}">\n{g}\n    </body>')

    xml = f"""<mujoco model="hang_tag_preview">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.86" rgb2="0.74 0.76 0.78" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0.6 0.6 2.0" dir="-0.3 -0.3 -1" directional="true" diffuse="0.6 0.6 0.6"/>
    <geom name="floor" type="plane" size="2 2 0.1" material="grid"/>
    <geom name="table" type="box" pos="0 0 {TABLE_TOP - TABLE_HALF[2]}" size="{TABLE_HALF[0]} {TABLE_HALF[1]} {TABLE_HALF[2]}" rgba="0.36 0.30 0.25 1"/>
    <body name="hook_wall" pos="{hook_pos}">
{geoms_xml(hook.boxes(), solid=True).replace("{prefix}", "hook_")}
    </body>
    <body name="tag" pos="{" ".join(f"{v:.5f}" for v in starts["drop"][0])}" quat="{" ".join(f"{v:.6f}" for v in quat_wxyz(starts["drop"][1]))}">
      <freejoint name="tag_free"/>
      <inertial pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" mass="{m:.6f}" fullinertia="{full}"/>
{geoms_xml(tag.boxes(), solid=True).replace("{prefix}", "tag_")}
    </body>
{ghost("ghost_prehang", pre_p, pre_R, 0.30, (1.0, 0.75, 0.1))}
{ghost("ghost_hang", hang_p, hang_R, 0.30, (0.2, 0.85, 0.3))}
  </worldbody>
  <keyframe>
{keys}
  </keyframe>
</mujoco>
"""
    return xml, {"starts": starts, "hang": (hang_p, hang_R), "prehang": (pre_p, pre_R)}


# ---------------------------------------------------------------------------
# 检查 1：我们手算的质量/质心/惯量，和 MuJoCo 自己从形状算出来的一致吗？
# ---------------------------------------------------------------------------
def check_inertia(tag: TagDesign) -> None:
    m, com, I = composite_inertia(tag.boxes())
    # 只给每个长方体一个质量，不写 <inertial>，让 MuJoCo 自己按形状算整个刚体的惯量
    xml = f"""<mujoco><worldbody><body name="t"><freejoint/>
{geoms_xml(tag.boxes(), solid=True, with_mass=True).replace("{prefix}", "")}
    </body></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    mj_mass = model.body_mass[1]
    mj_com = model.body_ipos[1]
    mj_principal = np.sort(model.body_inertia[1])
    ours_principal = np.sort(np.linalg.eigvalsh(I))
    print("[检查 1] 手算 vs MuJoCo 自动计算")
    print(f"  质量   手算 {m * 1000:.2f} g      MuJoCo {mj_mass * 1000:.2f} g")
    print(f"  质心 x 手算 {com[0] * 100:.3f} cm   MuJoCo {mj_com[0] * 100:.3f} cm")
    print(f"  主惯量 手算 {ours_principal}\n         MuJoCo {mj_principal}")
    rel = np.max(np.abs(ours_principal - mj_principal) / mj_principal)
    print(f"  最大相对误差 {rel:.2e} -> {'一致' if rel < 1e-6 else '不一致，检查公式!'}")


# ---------------------------------------------------------------------------
# 检查 2：物理测试——从三种状态放手，看最后停在哪
# ---------------------------------------------------------------------------
def corners(tag: TagDesign) -> np.ndarray:
    x0, x1 = -tag.handle_len / 2, tag.handle_len / 2 + tag.head_len
    hy, hz = tag.head_width / 2, tag.thickness / 2
    return np.array([[x, y, z] for x in (x0, x1) for y in (-hy, hy) for z in (-hz, hz)])


def pose_error(tag, p, R, p_ref, R_ref) -> float:
    """包围盒 8 个角点，实际位置和目标位置差得最远的那个，有多远（米）。"""
    c = corners(tag)
    return float(np.max(np.linalg.norm((c @ R.T + p) - (c @ R_ref.T + p_ref), axis=1)))


def tag_pose(model, data) -> tuple[np.ndarray, np.ndarray]:
    bid = model.body("tag").id
    return data.xpos[bid].copy(), data.xmat[bid].reshape(3, 3).copy()


def run_case(model, data, key: str, seconds: float = 3.0):
    mujoco.mj_resetDataKeyframe(model, data, model.key(key).id)
    mujoco.mj_forward(model, data)
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


CASES = RELEASE_CASES  # 定义在 hang_tag_design.py 里，第 3 课的 Isaac 测试共用


def physics_tests(hook: HookDesign) -> None:
    print("\n[检查 2] 放手 3 秒后，挂牌停在哪？（误差 = 包围盒角点离'挂好位'最远的距离）")
    print(f"  对比两种孔：普通方孔（notch_leg=0，采用）和顶部带 V 形槽的孔（notch_leg=9 mm，对照）；摩擦系数 {FRICTION}")
    for tag in (TagDesign(notch_leg=0.0), TagDesign(notch_leg=0.009)):
        xml, info = build_scene_xml(tag, hook)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        hang_p, hang_R = info["hang"]
        print(f"  --- notch_leg = {tag.notch_leg * 1000:.0f} mm ---")
        for key, desc in CASES:
            p0, R0 = info["starts"][key]
            err0 = pose_error(tag, p0, R0, hang_p, hang_R)
            run_case(model, data, key)
            p, R = tag_pose(model, data)
            err = pose_error(tag, p, R, hang_p, hang_R)
            speed = np.linalg.norm(data.qvel[:3])
            print(f"    {desc:28s} 开始误差 {err0 * 1000:6.1f} mm -> 3 秒后 {err * 1000:6.1f} mm，"
                  f"左右偏 {(p[0] - hang_p[0]) * 1000:+5.1f} mm，手柄中心离桌面 {(p[2] - TABLE_TOP) * 100:5.1f} cm，"
                  f"速度 {speed * 1000:.1f} mm/s")


# ---------------------------------------------------------------------------
# 出图
# ---------------------------------------------------------------------------
def add_robot(xml: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """把之前保存的机器人模型接进场景，摆成训练时每回合开始的默认姿态。只用来看比例，不做物理。"""
    sys.path.insert(0, str(HERE.parent))
    from _p2p_import import load_module

    # 默认姿态直接读仓库的机器人参数表（训练时每回合开始就是这个姿态；手指关节全是 0）
    robots = load_module("isaacsimenvs/tasks/play/robots.py", "p2p_robots")
    arm_home = robots.KUKA_SHARPA.arm_default_joint_pos

    spec = mujoco.MjSpec.from_string(xml)
    robot = mujoco.MjSpec.from_file(str(ROBOT_XML))
    frame = spec.worldbody.add_frame(pos=list(ROBOT_POS))
    spec.attach(robot, prefix="robot/", frame=frame)
    model = spec.compile()
    data = mujoco.MjData(model)
    for name, angle in arm_home.items():
        data.qpos[model.joint("robot/" + name).qposadr[0]] = angle
    return model, data


def render(model, data, path: Path, lookat, distance, azimuth, elevation, size=(960, 720),
           ghosts: bool = True) -> None:
    """azimuth：相机绕竖直轴的方位角。-90 = 站在 +y（机器人这一侧）往 -y 看；0 = 站在 -x 往 +x 看。"""
    mujoco.mj_forward(model, data)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 1 if ghosts else 0
    with mujoco.Renderer(model, height=size[1], width=size[0]) as r:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        r.update_scene(data, camera=cam, scene_option=opt)
        img = r.render()
    from PIL import Image

    Image.fromarray(img).save(path)
    print(f"  已保存 {path.name}")


def make_figures(xml: str, model, data, info: dict) -> None:
    FIG_DIR.mkdir(exist_ok=True)
    print("\n[出图] figures\\ 下：")
    hook_tip = np.array([HOOK_XY[0], HOOK_XY[1] + 0.13, TABLE_TOP + 0.335])

    # 1) 正对挂钩看（站在机器人这一侧）：孔四周的间隙。用"正好挂好"的状态
    run_case(model, data, "hang")
    render(model, data, FIG_DIR / "ht1_front_hanging.png", hook_tip + [0, 0, -0.04], 0.40, -90, -5,
           ghosts=False)
    # 2) 侧面看：方框上梁压在挂钩上，手柄垂在下面
    render(model, data, FIG_DIR / "ht1_side_hanging.png", hook_tip + [0, -0.04, -0.06], 0.50, 0, -5,
           ghosts=False)
    # 3) 斜着看任务全貌：橙色半透明 = 预挂位（第 1 个子目标），绿色半透明 = 挂好位（第 2 个子目标）
    run_case(model, data, "miss")  # 实物：在预挂位放手，没挂上，掉到桌面
    render(model, data, FIG_DIR / "ht1_task_goals.png", [0, -0.05, TABLE_TOP + 0.15], 0.85, -55, -20)

    # 4) 加上机器人看比例（机器人摆在训练时每回合开始的默认姿态）
    rmodel, rdata = add_robot(xml)
    rdata.qpos[:7] = data.qpos[:7]  # 挂牌放在刚才掉到桌面的位置
    render(rmodel, rdata, FIG_DIR / "ht1_overview_robot.png", [0, 0.3, 0.62], 1.75, -35, -26)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true", help="打开 MuJoCo 交互窗口")
    ap.add_argument("--key", default="drop", choices=[k for k, _ in CASES],
                    help="交互窗口的起始状态（默认 drop）")
    args = ap.parse_args()

    tag, hook = TagDesign(), HookDesign()
    xml, info = build_scene_xml(tag, hook)
    (HERE / "ht1_scene.xml").write_text(xml, encoding="utf-8")  # 存一份，方便打开看

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    if args.view:
        from mujoco import viewer  # 写成 import mujoco.viewer 会让函数里的 mujoco 变成局部变量而报错

        key_id = model.key(args.key).id
        # Backspace（重置）会回到 model.qpos0。把它改成选定的起始状态，重置后就还是这个状态
        model.qpos0[:] = model.key_qpos[key_id]
        # 目标"影子"放在第 3 组，交互窗口默认不显示第 3 组；这里挪到第 2 组让它显示出来
        model.geom_group[model.geom_group == 3] = 2
        mujoco.mj_resetDataKeyframe(model, data, key_id)
        print(f"起始状态：{args.key}（{dict(CASES)[args.key]}）")
        viewer.launch(model, data)
        return

    check_inertia(tag)
    physics_tests(hook)
    make_figures(xml, model, data, info)


if __name__ == "__main__":
    main()
