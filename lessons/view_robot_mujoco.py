"""用 MuJoCo 可视化 KUKA iiwa14 + Sharpa 灵巧手，并用滑块逐个转动 29 个关节。

运行（用轻量的 viewer 环境，里面装了 MuJoCo；不需要 Isaac Sim，也不需要先运行 p2p_env.ps1）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\view_robot_mujoco.py

打开后：
  - 鼠标左键拖动 = 旋转视角，右键拖动 = 平移，滚轮 = 缩放，双击某个零件 = 选中它
  - 右侧面板 "Control"：29 个滑块，每个对应一个关节的"目标角度"。拖动它，
    关节上的 PD 控制器就会把关节转过去（和第 1 课讲的 PD 控制是同一回事）
  - 左侧面板 "Rendering" 里勾上 "Joint"，可以看到每个关节的转轴
  - 左侧 "Simulation" 里的 "Load key"：回到默认姿态（就是训练时每个回合开始的姿态）
  - 注意 "Reset" 和右侧的 "Clear all" 会把 29 个目标全部清零，机械臂会转到竖直伸直的零位

其他用法：
    ... view_robot_mujoco.py --check     # 不开窗口，只检查模型能不能编译，打印关节表
    ... view_robot_mujoco.py --save      # 另存为 MuJoCo 原生格式 kuka_sharpa_mujoco.xml
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import mujoco

from _p2p_import import load_module

URDF = Path(r"D:\play2perfect\assets\urdf\kuka_sharpa_description\iiwa14_left_sharpa_adjusted_restricted.urdf")
HERE = Path(__file__).resolve().parent

# 第 1 课用过的机器人参数表（刚度、阻尼、电机惯量、默认姿态）
robots = load_module("isaacsimenvs/tasks/play/robots.py", "p2p_robots")
SPEC = robots.KUKA_SHARPA
STIFFNESS = {**SPEC.arm_stiffness, **SPEC.hand_stiffness}
DAMPING = {**SPEC.arm_damping, **SPEC.hand_damping}
ARMATURE = dict(SPEC.hand_armature)


CACHE = HERE / "mujoco_mesh_cache"


def _is_ascii_stl(path: Path) -> bool:
    head = path.read_bytes()[:1000]
    return head[:5].lower() == b"solid" and b"facet" in head


def _binary_copy(path: Path) -> Path:
    """MuJoCo 只认二进制 STL。把 ASCII STL 转成二进制，存进缓存目录（原文件不动）。"""
    import trimesh

    CACHE.mkdir(exist_ok=True)
    out = CACHE / path.name
    if not out.exists():
        trimesh.load(path, force="mesh").export(out, file_type="stl")
        print(f"[转换] ASCII STL -> 二进制: {path.name}")
    return out


def build_spec() -> mujoco.MjSpec:
    xml = URDF.read_text(encoding="utf-8")
    # MuJoCo 读 URDF 时默认会：①去掉网格文件的目录（找不到 new_iiwa14_meshes/visual/xxx.stl）
    # ②丢掉 visual 外观模型，只留 collision。插入一段 <mujoco><compiler> 把这两点关掉。
    compiler = (
        f'<mujoco><compiler meshdir="{URDF.parent.as_posix()}/" strippath="false" '
        f'discardvisual="false" balanceinertia="true" fusestatic="false"/></mujoco>'
    )
    xml = re.sub(r"(<robot[^>]*>)", lambda m: m.group(1) + compiler, xml, count=1)
    spec = mujoco.MjSpec.from_string(xml)

    # 这个 URDF 里手掌的外观模型 left_hand_C_MC_visual.STL 是 ASCII 格式，MuJoCo 读不了
    for mesh in spec.meshes:
        src = URDF.parent / mesh.file
        if src.suffix.lower() == ".stl" and src.exists() and _is_ascii_stl(src):
            mesh.file = _binary_copy(src).as_posix()

    # 只用来"看"和"摆姿势"：关掉重力和所有碰撞，积分器用更稳定的 implicitfast
    spec.option.gravity = [0.0, 0.0, 0.0]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for g in spec.geoms:
        g.contype = 0
        g.conaffinity = 0

    # 地面和灯光（URDF 里没有）
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.05],
                            rgba=[0.85, 0.87, 0.9, 1], contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0.5, -0.5, 2.5], dir=[-0.2, 0.2, -1], diffuse=[0.8, 0.8, 0.8])

    # 每个转动关节：设置阻尼/电机惯量，并加一个位置控制器（= PD 控制器）
    home_ctrl = []
    for name in SPEC.joint_names_canonical:
        j = spec.joint(name)
        # MuJoCo 4 里 damping 是 [线性阻尼, 二次项, 三次项]，我们只用线性阻尼（就是 PD 里的 Kd）
        j.damping = [DAMPING[name], 0.0, 0.0]
        j.armature = ARMATURE.get(name, 0.0)
        act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=STIFFNESS[name])  # 位置控制器：力矩 = Kp × (目标 − 当前)
        act.ctrlrange = list(j.range)
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        home_ctrl.append(SPEC.arm_default_joint_pos.get(name, 0.0))
    spec.add_key(name="home", ctrl=home_ctrl)
    return spec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只编译并打印关节表，不开窗口")
    ap.add_argument("--save", action="store_true", help="另存为 MuJoCo XML")
    args = ap.parse_args()

    spec = build_spec()
    model = spec.compile()
    data = mujoco.MjData(model)

    # 回到训练时的默认姿态：关节角度和控制目标都设成 home
    key = model.key("home").id
    mujoco.mj_resetDataKeyframe(model, data, key)
    for i in range(model.nu):
        jid = model.actuator_trnid[i, 0]
        data.qpos[model.jnt_qposadr[jid]] = data.ctrl[i]
    model.key_qpos[key] = data.qpos  # 让界面上的 Reset 也回到这个姿态
    mujoco.mj_forward(model, data)

    print(f"模型编译成功：{model.nbody} 个刚体，{model.njnt} 个关节，{model.nu} 个控制器，{model.nmesh} 个网格")
    if args.check:
        # 跑 2 秒仿真，确认 PD 控制器能稳住姿态（不发散）
        for _ in range(int(2.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        err = max(abs(data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]] - data.ctrl[i])
                  for i in range(model.nu))
        print(f"仿真 2 秒后，关节角度与目标的最大偏差 = {math.degrees(err):.3f}°（接近 0 说明稳定）")
        print(f"{'#':>2s} {'关节':24s} {'下限°':>7s} {'上限°':>7s} {'Kp':>7s}")
        for i in range(model.nu):
            jid = model.actuator_trnid[i, 0]
            lo, hi = (math.degrees(v) for v in model.jnt_range[jid])
            print(f"{i:2d} {model.joint(jid).name:24s} {lo:7.1f} {hi:7.1f} {model.actuator_gainprm[i, 0]:7.2f}")
    if args.save:
        out = HERE / "kuka_sharpa_mujoco.xml"
        out.write_text(spec.to_xml(), encoding="utf-8")
        print(f"已保存: {out}")
    if not (args.check or args.save):
        from mujoco import viewer as mj_viewer

        mj_viewer.launch(model, data)


if __name__ == "__main__":
    main()
