"""挂牌挂钩 · 第 2 课（上）：两个目标位姿、四元数，以及环境真正用来判"成功"的误差算法。

运行（viewer 环境，不需要显卡）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht2_poses.py

做 5 件事：
  1. 把"挂好时的旋转矩阵"换成四元数（两种写法：wxyz 和 xyzw），并检验换得对不对
  2. 按环境的公式，把墙板坐标系里的目标换到世界坐标系
  3. 用环境真正的"关键点"算法，看平移、旋转各差多少会被判成功/失败
  4. 用这个算法重新评估第 1 课的放手测试
  5. 检查目标高度有没有过"抬起"门槛
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hang_tag_design import HookDesign, TagDesign, hang_pose, prehang_pose  # noqa: E402

REPO = Path(r"D:\play2perfect")
TASK_YAML = REPO / "isaacsimenvs" / "cfg" / "task" / "PreciseAssembly.yaml"
CFG = yaml.safe_load(TASK_YAML.read_text(encoding="utf-8"))

# 环境里 4 个关键点在物体坐标系里的方向（isaacsimenvs/tasks/play/utils/obs_utils.py 的 KEYPOINT_CORNERS）
KEYPOINT_CORNERS = np.array([(1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1)], dtype=float)


# ---------------------------------------------------------------------------
# 1. 旋转矩阵 <-> 四元数
# ---------------------------------------------------------------------------
def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> 单位四元数 (w, x, y, z)。

    四元数 = (cos(θ/2), sin(θ/2) * 转轴)：绕"转轴"转 θ 角。
    从矩阵反推：迹 trace(R) = 1 + 2cosθ，所以 w = cos(θ/2) = sqrt(1 + trace) / 2；
    转轴藏在 R 的反对称部分里：x = (R[2,1] - R[1,2]) / (4w)，y、z 同理。
    （w 很小、也就是转了接近 180° 时这个公式不稳定，要换别的分支；我们的情况 w = 0.5，没问题。）
    """
    w = np.sqrt(max(0.0, 1.0 + np.trace(R))) / 2
    assert w > 0.1, "转角接近 180°，需要用别的分支，本课用不到"
    x = (R[2, 1] - R[1, 2]) / (4 * w)
    y = (R[0, 2] - R[2, 0]) / (4 * w)
    z = (R[1, 0] - R[0, 1]) / (4 * w)
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rot_z(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def axis_angle(axis: np.ndarray, deg: float) -> np.ndarray:
    """绕任意单位轴转 deg 度的旋转矩阵（罗德里格斯公式）。"""
    a = np.deg2rad(deg)
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


# ---------------------------------------------------------------------------
# 3. 环境的关键点误差
# ---------------------------------------------------------------------------
def keypoint_offsets() -> np.ndarray:
    """判成功用的 4 个关键点（物体坐标系）：corner * fixed_size * keypoint_scale / 2。

    对应 reset_utils.py 第 83–86 行。fixed_size_keypoint_reward = true，所以不管物体多大，
    都用同一个固定尺寸的"虚拟盒子"——它原本是按 tight_insertion 的 L 形插销定的。
    """
    rew = CFG["reward"]
    assert rew["fixed_size_keypoint_reward"] is True
    half = 0.5 * rew["keypoint_scale"] * np.array(rew["fixed_size"])
    return KEYPOINT_CORNERS * half


def kp_max_dist(p, R, p_goal, R_goal) -> float:
    """obs_utils.py 第 191–194 行：4 个关键点里，实际和目标差得最远的那个，有多远。"""
    off = keypoint_offsets()
    return float(np.max(np.linalg.norm((off @ R.T + p) - (off @ R_goal.T + p_goal), axis=1)))


def main() -> None:
    tag, hook = TagDesign(), HookDesign()
    pre_p, R = prehang_pose(tag, hook)
    hang_p, _ = hang_pose(tag, hook)

    # ---------------- 1. 四元数 ----------------
    print("[1] 挂好时的姿态：旋转矩阵的三列 = 挂牌三根轴在墙板坐标系里的方向")
    for name, col in zip("xyz", R.T):
        print(f"    挂牌 {name} 轴 -> 墙板坐标系 {col.astype(int)}")
    q = mat_to_quat_wxyz(R)
    angle = 2 * np.degrees(np.arccos(q[0]))
    axis = q[1:] / np.linalg.norm(q[1:])
    print(f"  四元数 wxyz = {np.round(q, 6)}")
    print(f"  也就是：绕轴 {np.round(axis, 3)} 转 {angle:.0f}°")
    q_xyzw = np.array([q[1], q[2], q[3], q[0]])
    print(f"  任务登记要的 xyzw 顺序 = {np.round(q_xyzw, 6)}   （w 放最后！）")
    back = quat_wxyz_to_mat(q)
    print(f"  检验：四元数变回矩阵，和原矩阵最大差 {np.abs(back - R).max():.1e}")
    print(f"  检验：-q 表示同一个旋转，变回矩阵最大差 {np.abs(quat_wxyz_to_mat(-q) - R).max():.1e}")

    print("\n  两个目标（墙板坐标系，原点在墙板底面中心，单位 m）：")
    print(f"    预挂位 pre-hang : 位置 {np.round(pre_p, 4)}")
    print(f"    挂好位 hang     : 位置 {np.round(hang_p, 4)}")
    print(f"    两者都用同一个姿态（四元数 xyzw {np.round(q_xyzw, 4)}）")
    d = hang_p - pre_p
    print(f"    从预挂位到挂好位：沿挂钩往里 {-d[1] * 100:.0f} cm，往下 {-d[2] * 100:.0f} cm")

    # ---------------- 2. 换到世界坐标系 ----------------
    print("\n[2] 环境怎么把目标放到世界里（precise_assembly_env.py 第 463–466 行）：")
    print("    目标位置 = 墙板位置 + 墙板旋转 × 目标在墙板坐标系里的位置")
    print("    目标姿态 = 墙板旋转 × 目标在墙板坐标系里的姿态")
    table_top = CFG["reset"]["table_reset_z"] + 0.15  # 桌子中心高 + 半高
    for yaw in (0.0, 20.0):
        hole_p = np.array([0.0, -0.13, table_top])  # 举例：墙板放在桌子中线、y = -0.13
        R_hole = rot_z(yaw)
        goal_world = hole_p + R_hole @ hang_p
        x_axis_world = (R_hole @ R)[:, 0]
        print(f"    墙板转 {yaw:4.0f}°：挂好位在世界坐标 {np.round(goal_world, 3)}，"
              f"挂牌 x 轴（手柄->方框）指向 {np.round(x_axis_world, 3)}")
    print("    墙板转多少度，目标就跟着转多少度——所以只要在墙板坐标系里写一次。")

    # ---------------- 3. 关键点误差 ----------------
    off = keypoint_offsets()
    rew = CFG["reward"]
    pa = CFG["precise_assembly"]
    sys.path.insert(0, str(REPO))  # 仓库的 evaluation 包是纯 Python，不启动 Isaac 也能导入
    from evaluation.problems import DEFAULT_INSERTION_SUCCESS_TOLERANCE

    ins_tol = DEFAULT_INSERTION_SUCCESS_TOLERANCE  # 配置里是 null，就用这个默认值 0.01
    print("\n[3] 环境判'到没到目标'用的是 4 个关键点（不是物体的真实形状）")
    print(f"    fixed_size = {rew['fixed_size']}，keypoint_scale = {rew['keypoint_scale']}")
    print(f"    -> 关键点在物体坐标系里的位置（cm）：")
    for o in off:
        print(f"       {np.round(o * 100, 2)}")
    tol_ins = ins_tol * rew["keypoint_scale"]
    tol_ret = pa["retract_success_tolerance"] * rew["keypoint_scale"]
    print(f"    插入成功门槛 = insertion_success_tolerance {ins_tol} × {rew['keypoint_scale']} = {tol_ins * 1000:.1f} mm")
    print(f"    松手成功门槛 = retract_success_tolerance {pa['retract_success_tolerance']} × "
          f"{rew['keypoint_scale']} = {tol_ret * 1000:.1f} mm")

    print("\n    单独差一种误差，多大会碰到门槛？")
    print(f"    {'误差类型':22s} {'到 {:.1f} mm'.format(tol_ins * 1000):>10s} {'到 {:.1f} mm'.format(tol_ret * 1000):>10s}")
    for label, axis in (("平移（任何方向）", None), ("绕挂牌 x 轴（手柄方向）", np.array([1.0, 0, 0])),
                        ("绕挂牌 y 轴", np.array([0, 1.0, 0])), ("绕挂牌 z 轴（孔的轴线）", np.array([0, 0, 1.0]))):
        if axis is None:
            print(f"    {label:22s} {tol_ins * 1000:8.1f} mm {tol_ret * 1000:8.1f} mm")
            continue
        res = []
        for tol in (tol_ins, tol_ret):
            lo, hi = 0.0, 90.0
            for _ in range(60):  # 二分法找刚好碰到门槛的角度
                mid = (lo + hi) / 2
                Rg = np.eye(3)
                if kp_max_dist(np.zeros(3), Rg @ axis_angle(axis, mid), np.zeros(3), Rg) > tol:
                    hi = mid
                else:
                    lo = mid
            res.append(lo)
        print(f"    {label:22s} {res[0]:8.1f} °  {res[1]:8.1f} ° ")
    print("    关键点盒子沿 x 很长（±10.6 cm）、沿 y/z 很短（±2 cm），所以绕 x 轴转最'宽松'。")

    flip = R @ axis_angle(np.array([1.0, 0, 0]), 180.0)
    print(f"\n    挂牌绕手柄转 180°（物理上一模一样，因为它前后对称）：关键点误差 "
          f"{kp_max_dist(hang_p, flip, hang_p, R) * 1000:.0f} mm -> 环境会判'没到'。")
    print("    所以策略必须按目标给的那一面朝外挂，不能翻面。")

    # ---------------- 4. 重新评估第 1 课的放手测试 ----------------
    print("\n[4] 用真正的关键点误差，重新评估第 1 课的放手测试（MuJoCo，摩擦 0.5）")
    import mujoco
    import ht1_preview_mujoco as h1

    for t in (TagDesign(), TagDesign(hole_len=0.03, hole_width=0.03)):
        xml, info = h1.build_scene_xml(t, hook)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        hp, hR = info["hang"]
        print(f"  --- 孔 {t.hole_len * 100:.0f} x {t.hole_width * 100:.0f} cm ---")
        for key, desc in h1.CASES[:3]:
            h1.run_case(model, data, key)
            p, Rt = h1.tag_pose(model, data)
            e = kp_max_dist(p, Rt, hp, hR)
            verdict = "过松手门槛" if e <= tol_ret else ("只过插入门槛" if e <= tol_ins else "都不过")
            print(f"    {desc:28s} 关键点误差 {e * 1000:5.1f} mm  -> {verdict}")

    # ---------------- 5. 抬起门槛 ----------------
    reset = CFG["reset"]
    spawn = table_top - 0.15 + reset["table_object_z_offset"]  # 桌子中心 + 0.25
    need = spawn + (rew["lifting_bonus_threshold"] - 0.05)  # reward_utils.py：z_lift = 0.05 + z - z_init
    print("\n[5] 抬起门槛（reward_utils.py 第 17–19 行：0.05 + z - z_init > 0.15）")
    print(f"    挂牌出生高度 z_init ≈ {spawn:.2f} m（桌面 {table_top:.2f} + {spawn - table_top:.2f}，另有 ±2 cm 随机）")
    print(f"    要被判'抬起'：z > {need:.2f} m（离桌面 {(need - table_top) * 100:.0f} cm）")
    for name, p in (("预挂位", pre_p), ("挂好位", hang_p)):
        z = table_top + p[2]
        print(f"    {name} z = {z:.3f} m（离桌面 {p[2] * 100:.1f} cm）-> 比门槛高 {(z - need) * 100:+.1f} cm")
    print("    '抬起'一旦成立就一直保持（锁存），所以只要中途举过一次门槛就行；")
    print("    目标本身就在门槛之上，策略走向预挂位时自然会跨过去。")


if __name__ == "__main__":
    main()
