"""方柱插墙 · 第 1 课（中）：三面墙上的孔，机械臂够不够得着？（MuJoCo 逆运动学，不用显卡，约 5 分钟）

运行：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss1_reach.py
        -> 打印每面墙、每个位置、每个高度能不能够到，用哪种握法；存 figures\\ss1_reach_topview.png

挂牌任务第 2 课只检查了"手掌中心能不能到某个点"。这次要水平插进墙里，方柱的轴线必须对准孔的轴线，
所以要连方向一起求：手掌中心到某个点，同时方柱的轴线（取决于怎么握）对准插入方向。

两种握法（方柱在手里的方向，都在手掌 link_7 的坐标系里，手指关节全为 0 时算）：
    F  "捏笔式"：方柱沿手指方向伸出去，手掌中心离孔座正面 = 方柱露在外面那段的一半多 + 手掌到指尖的长度
    S  "握锤式"：方柱横在手掌里，从手掌侧面伸出去（+S 从食指那边、-S 从小指那边），手掌中心离孔座正面 5 cm
够得着 = 位置差 < 1 cm、方向差 < 10°、7 个关节都没到限位、手臂第 4–7 节和手掌没穿过孔座正面所在的平面（留 2 cm）。
这只是"目标姿态能不能摆出来"，不检查一路过去会不会撞墙，也不知道策略最后会学哪种握法。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from ss_design import WALL_SLOTS, PegDesign, PlaqueDesign, WallsDesign  # noqa: E402
from _p2p_import import load_module  # noqa: E402

ROBOT_BASE = np.array([0.0, 0.8, 0.0])  # 仓库 scene_utils.py 里机器人的 init_state.pos
TABLE_TOP = 0.53  # 桌板中心 0.38 + 半高 0.15
FIG = HERE / "figures" / "ss1_reach_topview.png"
OUT_JSON = HERE / "ss1_reach_result.json"

spec = load_module("isaacsimenvs/tasks/play/robots.py", "p2p_robots").KUKA_SHARPA
m = mujoco.MjModel.from_xml_path(str(HERE.parent / "kuka_sharpa_mujoco.xml"))
home = mujoco.MjData(m)
for name, a in spec.arm_default_joint_pos.items():
    home.qpos[m.joint(name).qposadr[0]] = a
mujoco.mj_forward(m, home)
PALM = m.body(spec.palm_body_name).id
OFF = np.array(spec.palm_center_offset)
ARM = [m.body(n).id for n in ("iiwa14_link_4", "iiwa14_link_5", "iiwa14_link_6", "iiwa14_link_7", "sharpa_mount",
                              "left_hand_C_MC")]


def palm(d) -> tuple[np.ndarray, np.ndarray]:
    R = d.xmat[PALM].reshape(3, 3)
    return d.xpos[PALM] + R @ OFF, R


# 握法的轴（link_7 坐标系）
_p0, _R0 = palm(home)
_tips = np.mean([home.xpos[m.body(f"left_{f}_DP").id] for f in ("index", "middle", "ring", "pinky")], axis=0)
PALM_TO_TIPS = float(np.linalg.norm(_tips - _p0))
F_AXIS = _R0.T @ (_tips - _p0) / PALM_TO_TIPS
_side = _R0.T @ (home.xpos[m.body("left_index_MCP_VL").id] - home.xpos[m.body("left_pinky_MCP_VL").id])
_side -= F_AXIS * (_side @ F_AXIS)
S_AXIS = _side / np.linalg.norm(_side)
GRIPS = {"F": F_AXIS, "+S": S_AXIS, "-S": -S_AXIS}

_rng = np.random.default_rng(0)
_lo, _hi = m.jnt_range[:7, 0], m.jnt_range[:7, 1]
SEEDS = [home.qpos[:7].copy()] + [np.clip(home.qpos[:7] + _rng.normal(0, 0.5, 7), _lo, _hi) for _ in range(5)]


def ik(target_w: np.ndarray, direction: np.ndarray, axis_local: np.ndarray):
    """阻尼最小二乘 IK（位置 3 维 + 方向 2 维）：调 7 个手臂关节。几个起点里取最好的。
    返回 (位置差 m, 方向差 度, 关节都没到限位, 各连杆世界坐标)。"""
    target = target_w - ROBOT_BASE
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    best = None
    for q0 in SEEDS:
        d = mujoco.MjData(m)
        d.qpos[:] = home.qpos
        d.qpos[:7] = q0
        for _ in range(500):
            mujoco.mj_forward(m, d)
            p, R = palm(d)
            e = np.concatenate([target - p, 0.3 * np.cross(R @ axis_local, direction)])
            if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 3e-3:
                break
            mujoco.mj_jac(m, d, jacp, jacr, p, PALM)
            J = np.vstack([jacp[:, :7], 0.3 * jacr[:, :7]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
            d.qpos[:7] = np.clip(d.qpos[:7] + 0.5 * dq, _lo, _hi)
        mujoco.mj_forward(m, d)
        p, R = palm(d)
        pos_err = float(np.linalg.norm(target - p))
        ang = float(np.degrees(np.arccos(np.clip((R @ axis_local) @ direction, -1, 1))))
        in_lim = bool(np.all((d.qpos[:7] > _lo + 1e-3) & (d.qpos[:7] < _hi - 1e-3)))
        score = pos_err * 100 + ang / 10 + (0 if in_lim else 5)
        if best is None or score < best[0]:
            best = (score, pos_err, ang, in_lim, d.xpos.copy() + ROBOT_BASE)
    return best[1:]


def main() -> None:
    peg, plaque, walls = PegDesign(), PlaqueDesign(), WallsDesign()
    exposed = peg.length - plaque.hole_depth
    stand = {"F": exposed - 0.015 + PALM_TO_TIPS, "+S": 0.05, "-S": 0.05}
    face_off = plaque.thickness
    faces = {  # 孔座正面所在的平面：n·x = c，机器人这一侧 n·x > c；插入方向 = -n
        "back": (np.array([0.0, 1.0, 0.0]), walls.back_y + face_off),
        "xm": (np.array([1.0, 0.0, 0.0]), -(walls.side_x - face_off)),
        "xp": (np.array([-1.0, 0.0, 0.0]), -(walls.side_x - face_off)),
    }
    print(f"手掌中心到四指指尖 {PALM_TO_TIPS * 100:.1f} cm；方柱露在孔座外 {exposed * 100:.0f} cm")
    print(f"手掌中心离孔座正面：F {stand['F'] * 100:.1f} cm，S {stand['+S'] * 100:.0f} cm")
    heights = (0.12, 0.22, 0.32, 0.42)  # 孔中心离桌面
    samples = {"back": np.round(np.arange(-0.20, 0.201, 0.05), 3),
               "xm": np.round(np.arange(-0.15, 0.201, 0.05), 3), "xp": np.round(np.arange(-0.15, 0.201, 0.05), 3)}
    results = []
    for key, (n, c) in faces.items():
        ins = -n
        for a in samples[key]:
            for h in heights:
                if key == "back":
                    face_pt = np.array([a, c, TABLE_TOP + h])
                else:  # n·x = c，n = (±1, 0, 0)，所以墙面在 x = c / n[0] = c * n[0]
                    face_pt = np.array([c * n[0], a, TABLE_TOP + h])
                ok = ""
                for g, ax in GRIPS.items():
                    pe, ang, lim, xp = ik(face_pt - ins * stand[g], ins, ax)
                    clear = all(np.all(xp[ARM] @ nn > cc + 0.02) for nn, cc in faces.values())
                    if pe < 0.01 and ang < 10 and lim and clear:
                        ok += g
                results.append(dict(wall=key, along=float(a), height=h, grips=ok))
        print(f"  {WALL_SLOTS[key][0]} 算完")
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=0), encoding="utf-8")

    for key, (name, _, along, hrange) in WALL_SLOTS.items():
        rows = [r for r in results if r["wall"] == key]
        print(f"\n[{name}] 能用的握法（'-' = 够不着）。沿墙位置 = {'x' if key == 'back' else 'y'}（m）；"
              f"孔座设定范围 {along[0]:+.2f} ~ {along[1]:+.2f}，高度 {hrange[0] * 100:.0f}–{hrange[1] * 100:.0f} cm")
        print("  离桌面 " + "".join(f"{a:>7.2f}" for a in samples[key]))
        for h in heights:
            print(f"  {h * 100:4.0f} cm " + "".join(f"{(r['grips'] or '-'):>7s}" for r in rows if r["height"] == h))
        inside = [r for r in rows if along[0] - 1e-9 <= r["along"] <= along[1] + 1e-9
                  and hrange[0] - 1e-9 <= r["height"] <= hrange[1] + 1e-9]
        print(f"  设定范围内够得着 {sum(bool(r['grips']) for r in inside)}/{len(inside)}")
    draw(results, walls, plaque, samples)


def draw(results, walls: WallsDesign, plaque: PlaqueDesign, samples) -> None:
    """俯视图：桌子、三面墙、孔座可以出现的范围、每个采样点在 22–42 cm 高度里能够到几个。"""
    from PIL import Image, ImageDraw, ImageFont

    W, H, S, X0, Y0 = 1000, 1260, 1000, 500, 390

    def P(x, y):
        return (X0 + x * S, Y0 + y * S)

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 24)
    small = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 19)

    def rect(x0, y0, x1, y1, **kw):
        a, b = P(x0, y0), P(x1, y1)
        d.rectangle([min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])], **kw)

    tx, ty, _ = walls.table
    rect(-tx / 2, -ty / 2, tx / 2, ty / 2, fill=(200, 180, 160), outline=(120, 100, 80), width=2)
    d.text(P(-0.07, 0.165), f"桌子 {tx * 100:.1f} × {ty * 100:.0f} cm", fill=(90, 70, 50), font=small)
    rect(-0.1, -0.1, 0.1, 0.1, outline=(230, 150, 40), width=3)
    d.text(P(-0.095, -0.095), "方柱出生区", fill=(200, 110, 20), font=small)
    t, X, Yb, Yf = walls.thick, walls.side_x, walls.back_y, walls.front_y
    for box in walls.boxes()[1:]:
        (cx, cy, _), (lx, ly, _) = box.center, box.size
        rect(cx - lx / 2, cy - ly / 2, cx + lx / 2, cy + ly / 2, fill=(150, 150, 150))
    T = plaque.thickness
    slot_col = (190, 225, 190)
    _, _, ab, _ = WALL_SLOTS["back"]
    rect(ab[0] - plaque.face / 2, Yb, ab[1] + plaque.face / 2, Yb + T, fill=slot_col, outline=(60, 140, 60))
    for key, sign in (("xm", -1), ("xp", 1)):
        _, _, al, _ = WALL_SLOTS[key]
        rect(sign * X, al[0] - plaque.face / 2, sign * (X - T), al[1] + plaque.face / 2, fill=slot_col,
             outline=(60, 140, 60))
    cols = {3: (40, 160, 60), 2: (230, 160, 40), 1: (230, 160, 40), 0: (210, 50, 50)}
    for key in ("back", "xm", "xp"):
        for a in samples[key]:
            n_ok = sum(bool(r["grips"]) for r in results
                       if r["wall"] == key and abs(r["along"] - a) < 1e-6 and r["height"] > 0.2)
            if key == "back":
                cx, cy = P(a, Yb + T + 0.012)
            else:
                cx, cy = P((-1 if key == "xm" else 1) * (X - T - 0.012), a)
            d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=cols[n_ok], outline="black")
    bx, by = P(0.0, 0.8)
    d.ellipse([bx - 40, by - 40, bx + 40, by + 40], fill=(240, 130, 30), outline="black")
    d.text((bx + 50, by - 15), "机器人底座 (0, 0.8)，面朝 -y", fill="black", font=font)
    d.text(P(-0.2, Yb - t - 0.05), "后墙：往 -y 插（离开机器人的方向）", fill="black", font=font)
    d.text(P(-0.47, 0.28), "x- 侧墙", fill="black", font=font)
    d.text(P(0.30, 0.28), "x+ 侧墙", fill="black", font=font)
    y0 = 760
    for text, col in (("浅绿色框：孔座可以出现的范围（第 2 课的补丁每回合在里面抽一个位置）", (60, 140, 60)),
                      ("圆点：这个位置在离桌面 22 / 32 / 42 cm 三个高度里，能够到几个", "black"),
                      ("  绿 = 3 个都够得着，橙 = 1–2 个，红 = 一个都够不着", "black"),
                      ("灰色：三面不动的墙；孔座贴在墙内侧，厚 6 cm", (90, 90, 90))):
        d.text((30, y0), text, fill=col, font=font)
        y0 += 40
    d.text((30, H - 40), "俯视图，1 m = 1000 像素（ss1_reach.py 生成）", fill=(120, 120, 120), font=small)
    FIG.parent.mkdir(exist_ok=True)
    img.save(FIG)
    print(f"\n已保存 {FIG}")


if __name__ == "__main__":
    main()
