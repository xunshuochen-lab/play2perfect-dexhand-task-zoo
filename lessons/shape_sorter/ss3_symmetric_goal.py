"""方柱插墙 · 第 3 课（上）："最近的等价目标"怎么选才不出毛病？——只用 numpy 算，不用仿真。（十几秒）

运行（用 Isaac 那个环境的 python，因为要画图；不会启动 Isaac Sim）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss3_symmetric_goal.py

补丁的做法：每一步算方柱转到 8 个等价目标各要转多少度，把半透明目标换成转角最小的那个。
这里回答三个问题：
  1. "最近"为什么按转角量，而不按奖励用的关键点误差量？（Play 的 4 个关键点在同一个平面上）
  2. 两个等价目标一样近的时候（比如绕长轴转了 45°），手稍微抖一下，目标就会来回跳。切换门槛设多大？
  3. 目标换了以后，要不要把"历史最近距离"（关键点奖励的记录）清零？
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ss_design import (  # noqa: E402
    KEYPOINT_CORNERS, R_GOAL, keypoint_error, reward_keypoints, rot, symmetries, symmetry_quats,
)

FIG = HERE / "figures" / "ss3_symmetric_goal.png"
KP = reward_keypoints()
MEMBERS = [g for _, g in symmetries()]
NAMES = [n for n, _ in symmetries()]
KP_REW_SCALE = 200.0  # ShapeSorter.yaml: reward.keypoint_rew_scale
REACH_BONUS = 1000.0  # reward.reach_goal_bonus：每个子目标算到给一次
DT = 1 / 60  # 策略每秒 60 步
MARGINS_DEG = (0.0, 5.0, 10.0, 20.0)
MARGIN = 10.0  # 补丁用的门槛（ShapeSorter.yaml: goal_symmetry_switch_margin_deg）


def angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """两个姿态之间差多少度（从 Ra 转到 Rb 最少要转的角度）。"""
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def axis_rot(axis, deg: float) -> np.ndarray:
    """绕任意单位轴转 deg 度（罗德里格斯公式）。"""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.radians(deg)
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def kp_err(R: np.ndarray, Rg: np.ndarray) -> float:
    """只比姿态的关键点误差（两个放在同一个点上）。"""
    return keypoint_error(KP, np.zeros(3), R, np.zeros(3), Rg)


def angles(R: np.ndarray) -> np.ndarray:
    return np.array([angle_deg(R, R_GOAL @ g) for g in MEMBERS])


def kp_errors(R: np.ndarray) -> np.ndarray:
    return np.array([kp_err(R, R_GOAL @ g) for g in MEMBERS])


def twist(deg: float) -> np.ndarray:
    """在目标姿态上，再绕方柱自己的长轴（x）拧 deg 度。"""
    return R_GOAL @ rot("x", deg)


def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def simulate(angles_deg, margin: float, use_sym: bool, clear_on_switch: bool):
    """按环境的顺序一步步算：按转角挑目标 -> 算关键点误差 -> 关键点奖励 = 200 x 比"历史最近"又近了多少。"""
    k, closest, switches = 0, -1.0, 0
    rew = []
    for a in angles_deg:
        R = twist(a)
        if use_sym:
            ang = angles(R)
            best = int(np.argmin(ang))
            if ang[k] - ang[best] > margin:
                k, switches = best, switches + 1
                if clear_on_switch:
                    closest = -1.0  # _clear_goal_trackers：记录作废，下一步从当前误差重新记
        d = kp_err(R, R_GOAL @ MEMBERS[k])
        if closest < 0:
            closest = d
        rew.append(KP_REW_SCALE * max(0.0, closest - d))
        closest = min(closest, d)
    return np.array(rew), switches


def main() -> None:  # noqa: C901
    print("[1] 8 个对称变换写成四元数 (w, x, y, z)——填进 ShapeSorter.yaml 的 goal_symmetries：")
    for name, q in zip(NAMES, symmetry_quats()):
        print(f"    {name:14s} {q}")

    # ------------------------------------------------------------------ 2
    print("\n[2] '最近'为什么按转角量？先看 Play 的 4 个关键点（物体坐标系，单位 mm）：")
    for c, p in zip(KEYPOINT_CORNERS, KP):
        print(f"    角 {tuple(int(v) for v in c)} -> ({p[0] * 1000:+6.1f}, {p[1] * 1000:+6.1f}, {p[2] * 1000:+6.1f})")
    a_, b_, c_ = KP[0]
    normal = np.cross(KP[0] - KP[1], KP[0] - KP[2])
    off = np.abs((KP - KP[0]) @ normal / np.linalg.norm(normal)).max()
    print(f"    4 个点离同一个平面最远 {off * 1000:.3f} mm：它们在同一个平面上（平面里有长轴附近的对角线 u 和 z 轴）")
    u = np.array([a_, b_, 0.0])
    tilt = np.degrees(np.arctan2(b_, a_))
    R_blind = R_GOAL @ axis_rot(u, 180.0)
    ang_b, err_b = angles(R_blind), kp_errors(R_blind)
    print(f"    绕平面里的对角线 u（离长轴 {tilt:.1f}°）转 180°：每个关键点正好换到另一个关键点的'镜像'上，")
    print(f"    关键点误差只有 2 x {c_ * 1000:.1f} = {err_b[0] * 1000:.1f} mm，比绕长轴转 90°（{kp_err(twist(90), R_GOAL) * 1000:.1f} mm，"
          "一个真正等价的姿态）还小。")
    print(f"    {'等价目标':16s} {'要转':>7s} {'关键点误差':>9s}")
    for i in range(len(MEMBERS)):
        print(f"    {NAMES[i]:14s} {ang_b[i]:6.1f}° {err_b[i] * 1000:8.1f}mm"
              + ("   <- 按关键点误差挑这个" if i == int(np.argmin(err_b)) else "")
              + ("   <- 按转角挑这个" if i == int(np.argmin(ang_b)) else ""))
    print("    -> 按关键点误差挑，会挑一个要转 180° 的；按转角挑，只要转 24°。")

    rng = np.random.default_rng(0)
    n = 4000
    pick_kp, pick_ang, diff = [], [], 0
    for _ in range(n):
        R = random_rotation(rng)
        ang = angles(R)
        i_kp = int(np.argmin(kp_errors(R)))
        pick_kp.append(ang[i_kp])
        pick_ang.append(ang.min())
        diff += i_kp != int(np.argmin(ang))
    pick_kp, pick_ang = np.array(pick_kp), np.array(pick_ang)
    print(f"\n    随便摆 {n} 个姿态，挑中的那个要转多少度：")
    print(f"      按关键点误差挑：平均 {pick_kp.mean():5.1f}°，最大 {pick_kp.max():5.1f}°")
    print(f"      按转角挑      ：平均 {pick_ang.mean():5.1f}°，最大 {pick_ang.max():5.1f}°（两种挑法不一样的占 {diff / n:.0%}）")
    print("    奖励仍然是'离挑中的那个'的关键点误差，挑法只决定'往哪个目标去'。快到目标时两种挑法总是一致（见 3.2 节）。")

    # ------------------------------------------------------------------ 3
    print("\n[3] 打平在哪里？方柱就在目标位置上，只绕长轴拧一个角度：")
    print(f"    {'拧了':>6s} {'离原目标':>9s} {'离转90°那个':>11s}   按转角最近的")
    for a in (0, 15, 30, 40, 45, 50, 60, 75, 90):
        ang = angles(twist(a))
        print(f"    {a:5d}° {ang[0]:8.1f}° {ang[1]:10.1f}°   {NAMES[int(np.argmin(ang))]}")
    print("    -> 45° 时离两个目标一样远：再多拧 1°，最近的就换成另一个。")

    print("\n    设切换门槛 m：别的目标要比当前的少转 m 度才换。从 0° 慢慢拧到 90° 再拧回来，在哪里换？")
    fine = np.linspace(0, 90, 1801)
    ang_all = np.array([angles(twist(a))[:2] for a in fine])
    gap = ang_all[:, 0] - ang_all[:, 1]  # >0：转 90° 那个更近
    rows = []
    for m in MARGINS_DEG:
        up = fine[np.argmax(gap > m)]
        down = fine[len(fine) - 1 - np.argmax((-gap > m)[::-1])]
        rows.append((m, up, down))
        print(f"    m = {m:4.1f}°：拧过去时在 {up:4.1f}° 换，拧回来时在 {down:4.1f}° 换回（来回差 {up - down:4.1f}°）")

    T = 600  # 10 秒
    hold = 45 + np.cumsum(rng.normal(0, 0.6, T))  # 手在 45° 附近抖：随机游走
    hold = 45 + np.clip(hold - 45, -4, 4)
    print(f"\n    手正好停在 45° 附近抖（10 秒，角度在 {hold.min():.1f}° ~ {hold.max():.1f}° 之间随机晃）：目标跳了几次？")
    flick = {}
    for m in MARGINS_DEG:
        _, k = simulate(hold, m, True, False)
        flick[m] = k
        print(f"    门槛 {m:4.1f}°：{k:4d} 次（平均每秒 {k / (T * DT):5.1f} 次）")
    print("    目标每跳一次，策略看到的 keypoints_rel_goal 就突变一次（方柱没动，输入却变了）。")

    # ------------------------------------------------------------------ 4
    print(f"\n[4] 换目标后要不要把'历史最近距离'清零？（门槛 {MARGIN:.0f}°）"
          "让手拿着方柱在空中来回拧 0° <-> 90°（每秒一个来回），10 秒：")
    t = np.arange(T) * DT
    rock = 45 - 45 * np.cos(2 * np.pi * t)  # 0 -> 90 -> 0 ...
    cases = [
        ("只有一个目标（原来）", False, False),
        ("最近等价目标，不清零（补丁的做法）", True, False),
        ("最近等价目标，换目标就清零", True, True),
    ]
    curves = {}
    for name, sym, clear in cases:
        r, k = simulate(rock, MARGIN, sym, clear)
        curves[name] = np.cumsum(r)
        print(f"    {name:20s}：关键点奖励累计 {r.sum():7.1f}（目标换了 {k} 次）")
    honest = KP_REW_SCALE * kp_err(twist(45.0), R_GOAL)
    print(f"    对照：老老实实把方柱从'差 45°'转到正好对上，关键点奖励一共只有 {honest:.1f}；"
          f"算到一个子目标的奖励是 {REACH_BONUS:.0f}。")
    print("    -> 清零的话，来回拧就能一直领奖励（拧多久领多久），这是一个可以被策略钻的空子。")
    print("       不清零：'历史最近'只会越来越小，整局的关键点奖励加起来不会超过 200 x 开局时的误差。")

    # ------------------------------------------------------------------ 图
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    ax = axes[0, 0]
    sweep = np.linspace(0, 180, 181)
    for name, axis in (("绕长轴 x", [1, 0, 0]), (f"绕对角线 u（离长轴 {tilt:.0f}°）", u), ("绕 z 轴（掉头的方向）", [0, 0, 1])):
        ax.plot(sweep, [kp_err(R_GOAL @ axis_rot(axis, s), R_GOAL) * 1000 for s in sweep], label=name)
    ax.axhline(kp_err(twist(90), R_GOAL) * 1000, color="grey", ls=":", lw=1, label="绕长轴 90°（真正等价）：43.1 mm")
    ax.set_xlabel("从目标姿态转了多少度")
    ax.set_ylabel("关键点误差 (mm)")
    ax.set_title("4 个关键点在一个平面上：绕 u 转 180° 误差也只有 41 mm")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    ax.plot(fine, ang_all[:, 0], label="转到原目标")
    ax.plot(fine, ang_all[:, 1], label="转到'绕长轴转 90°'的目标")
    m10 = [r for r in rows if r[0] == MARGIN][0]
    ax.axvspan(m10[2], m10[1], color="orange", alpha=0.2, label=f"门槛 {MARGIN:.0f}° 的'不换区' {m10[2]:.0f}°~{m10[1]:.0f}°")
    ax.set_xlabel("绕长轴拧了多少度")
    ax.set_ylabel("要转的角度 (°)")
    ax.set_title("45° 处打平：离两个等价目标一样远")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    ms = list(flick)
    ax.bar([f"{m:g}°" for m in ms], [flick[m] for m in ms], color="#4C72B0")
    for i, m in enumerate(ms):
        ax.text(i, flick[m], str(flick[m]), ha="center", va="bottom")
    ax.set_xlabel("切换门槛")
    ax.set_ylabel("10 秒内目标跳了几次")
    ax.set_title("手在 45° 附近抖：门槛越大跳得越少")
    ax = axes[1, 1]
    for name, c in curves.items():
        ax.plot(t, c, label=name)
    ax.axhline(honest, color="grey", ls=":", lw=1, label=f"老实转 45° 能拿的 {honest:.0f}")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("关键点奖励累计")
    ax.set_title("来回拧 0° 和 90°：换目标就清零会被刷分（蓝线和橙线都是 0）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=120)
    print(f"\n图：{FIG}")


if __name__ == "__main__":
    main()
