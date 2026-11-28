"""挂牌挂钩 · 第 1 课：按设计图生成两个零件的 URDF，并做数值检查。

运行（用 viewer 环境，它有 numpy；不需要 Isaac Sim，也不需要显卡）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht1_make_parts.py

输出（直接写进仓库的 assets 目录，因为第 2 课登记任务时，接收件的路径必须相对于仓库的 assets\\）：
    D:\\play2perfect\\assets\\urdf\\hang_tag\\hang_tag\\hang_tag.urdf     挂牌（会被灵巧手抓起来的物体）
    D:\\play2perfect\\assets\\urdf\\hang_tag\\hang_tag_hole3\\hang_tag_hole3.urdf   第 6 课：3 cm 孔版本
    D:\\play2perfect\\assets\\urdf\\hang_tag\\hook_wall\\hook_wall.urdf   墙板 + 挂钩（固定在桌上的"接收件"）
并打印一份检查报告：质量、质心、惯量、间隙、和 Play 物体分布的对比。

改尺寸只改 hang_tag_design.py，然后重新运行本脚本。
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # 找到 hang_tag_design.py
sys.path.insert(0, str(HERE.parent))  # 找到 _p2p_import.py

from hang_tag_design import TAG_VARIANTS, Box, HookDesign, TagDesign, composite_inertia, hang_pose  # noqa: E402,F401

# 第 1 课最早写在课程目录的 hang_tag\urdf\ 里；第 2 课起改成直接写进仓库，避免两份文件不同步
OUT_DIR = Path(r"D:\play2perfect\assets\urdf\hang_tag")


def _f(x: float) -> str:
    return f"{x:.6f}"


def _box_xml(tag: str, b: Box, with_material: bool) -> str:
    cx, cy, cz = b.center
    lx, ly, lz = b.size
    mat = f'\n      <material name="{b.name}_mat"/>' if with_material else ""
    return (
        f"    <{tag}>  <!-- {b.name} -->\n"
        f'      <origin xyz="{_f(cx)} {_f(cy)} {_f(cz)}" rpy="0 0 {_f(b.yaw)}"/>\n'
        f'      <geometry><box size="{_f(lx)} {_f(ly)} {_f(lz)}"/></geometry>{mat}\n'
        f"    </{tag}>\n"
    )


def write_urdf(path: Path, robot_name: str, boxes: list[Box], mass: float,
               com: np.ndarray, inertia: np.ndarray, comment: str,
               collision_boxes: list[Box] | None = None) -> None:
    """一个 link，每个长方体各写一个 <visual> 和一个 <collision>。

    为什么用很多个 <collision> 长方体，而不是导入一个带孔的网格？
    Isaac Sim 导入 URDF 时，会把每个网格碰撞体变成它的"凸包"（能把它整个包住的最小凸形状），
    带孔的网格会被填成实心块，孔就没了。长方体本身是凸的，拼起来孔就保留下来了。
    仓库里 0.5 mm 的孔座（hole_tol0p5mm.urdf）也是用 5 个长方体拼的。

    collision_boxes：不给就和外观一样；给了就用它们当碰撞体（第 4 课的"隐形墙"对照实验用）。
    """
    materials = "".join(
        f'  <material name="{b.name}_mat"><color rgba="{" ".join(f"{c:.3f}" for c in b.rgba)}"/></material>\n'
        for b in boxes
    )
    visuals = "".join(_box_xml("visual", b, True) for b in boxes)
    collisions = "".join(_box_xml("collision", b, False) for b in (boxes if collision_boxes is None else collision_boxes))
    i = inertia
    text = (
        '<?xml version="1.0"?>\n'
        f"<!--\n{comment}\n  由 play2perfect_lessons/hang_tag/ht1_make_parts.py 生成，不要手改；改尺寸请改 hang_tag_design.py。\n-->\n"
        f'<robot name="{robot_name}">\n'
        f"{materials}"
        f'  <link name="{robot_name}">\n'
        f"{visuals}{collisions}"
        "    <inertial>\n"
        f'      <origin xyz="{_f(com[0])} {_f(com[1])} {_f(com[2])}" rpy="0 0 0"/>\n'
        f'      <mass value="{mass:.6f}"/>\n'
        f'      <inertia ixx="{i[0, 0]:.4e}" ixy="{i[0, 1]:.4e}" ixz="{i[0, 2]:.4e}" '
        f'iyy="{i[1, 1]:.4e}" iyz="{i[1, 2]:.4e}" izz="{i[2, 2]:.4e}"/>\n'
        "    </inertial>\n"
        "  </link>\n"
        "</robot>\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def check_against_play(tag: TagDesign) -> None:
    """拿仓库里 Play 的"锤子"尺寸分布来对比：我们的挂牌是不是 Play 见过的那类东西？"""
    from _p2p_import import load_module

    dists = load_module("isaacsimenvs/tasks/play/utils/object_size_distributions.py", "p2p_sizes")
    hammer = next(d for d in dists.OBJECT_SIZE_DISTRIBUTIONS if d.type == "hammer" and d.shape == "cuboid")
    rows = [
        ("手柄 长x", tag.handle_len, hammer.handle_min_lengths[0], hammer.handle_max_lengths[0]),
        ("手柄 宽y", tag.handle_width, hammer.handle_min_lengths[1], hammer.handle_max_lengths[1]),
        ("手柄 厚z", tag.thickness, hammer.handle_min_lengths[2], hammer.handle_max_lengths[2]),
        ("头 长x", tag.head_len, hammer.head_min_lengths[0], hammer.head_max_lengths[0]),
        ("头 宽y", tag.head_width, hammer.head_min_lengths[1], hammer.head_max_lengths[1]),
        ("头 厚z", tag.thickness, hammer.head_min_lengths[2], hammer.head_max_lengths[2]),
        ("手柄密度", tag.handle_density, hammer.handle_min_density, hammer.handle_max_density),
        ("头密度", tag.head_density, hammer.head_min_density, hammer.head_max_density),
    ]
    print("\n[和 Play 的'锤子（长方体手柄）'分布对比]")
    for name, v, lo, hi in rows:
        ok = lo - 1e-9 <= v <= hi + 1e-9
        print(f"  {name:6s} {v:8.3f}   Play 范围 [{lo:.3f}, {hi:.3f}]   {'在范围内' if ok else '超出范围!'}")
    print("  注意：Play 的锤头是实心块，我们的头中间挖了孔——这是它唯一没见过的地方。")


def report_part(title: str, boxes: list[Box], mass: float, com: np.ndarray, inertia: np.ndarray) -> None:
    print(f"\n===== {title} =====")
    print(f"  {'积木':10s} {'尺寸 (cm)':>22s} {'中心 (cm)':>22s} {'密度':>6s} {'质量 (g)':>8s}")
    for b in boxes:
        size = " x ".join(f"{v * 100:.1f}" for v in b.size)
        ctr = ", ".join(f"{v * 100:.1f}" for v in b.center)
        print(f"  {b.name:10s} {size:>22s} {ctr:>22s} {b.density:6.0f} {b.mass * 1000:8.1f}")
    print(f"  总质量 {mass * 1000:.1f} g，质心 ({', '.join(f'{v * 100:.2f}' for v in com)}) cm")
    print("  绕质心的惯量矩阵 (kg*m^2)：")
    for row in inertia:
        print("    [" + "  ".join(f"{v: .3e}" for v in row) + "]")


def sanity_parse(path: Path) -> None:
    """把刚写的 URDF 重新读一遍：XML 合法吗？积木数对吗？"""
    root = ET.parse(path).getroot()
    link = root.find("link")
    n_vis, n_col = len(link.findall("visual")), len(link.findall("collision"))
    print(f"  重新读取 {path.name}：{n_vis} 个 visual，{n_col} 个 collision，XML 合法")


def main() -> None:
    hook = HookDesign()

    # ---- 挂牌：每个版本一个 URDF（第 6 课起有两个版本，见 hang_tag_design.TAG_VARIANTS）----
    coms = {}
    for name, tag in TAG_VARIANTS.items():
        tag_boxes = tag.boxes()
        m, com, inertia = composite_inertia(tag_boxes)
        coms[name] = com
        report_part(f"挂牌 {name}（孔 {tag.hole_len * 100:.0f} x {tag.hole_width * 100:.0f} cm）",
                    tag_boxes, m, com, inertia)
        tag_path = OUT_DIR / name / f"{name}.urdf"
        note = "" if name == "hang_tag" else f"\n  第 6 课的版本：孔 {tag.hole_len * 100:.0f} x {tag.hole_width * 100:.0f} cm，其余和 hang_tag 一样。"
        write_urdf(tag_path, name, tag_boxes, m, com, inertia,
                   "  挂牌：长方体手柄（沿 +x）+ 带方孔的方框头。原点在手柄中心，孔的轴线是 z。" + note)
        sanity_parse(tag_path)

    # ---- 墙板 + 挂钩 ----
    hook_boxes = hook.boxes()
    _, hook_com, _ = composite_inertia(hook_boxes)
    hook_inertia = np.eye(3) * 0.1  # 运动学物体，惯量不参与计算，沿用孔座的写法
    report_part("墙板挂钩 hook_wall（质量按 10 kg 写入）", hook_boxes, hook.mass, hook_com, hook_inertia)
    hook_path = OUT_DIR / "hook_wall" / "hook_wall.urdf"
    write_urdf(hook_path, "hook_wall", hook_boxes, hook.mass, hook_com, hook_inertia,
               "  墙板 + 方形挂钩。原点在墙板底面中心（放在桌面上），挂钩沿 +y 伸出（朝向机器人）。")
    sanity_parse(hook_path)

    for name, tag in TAG_VARIANTS.items():
        print(f"\n---------- {name} ----------")
        # ---- 检查 1：间隙 ----
        gap_v = (tag.hole_len - hook.peg_size) / 2
        gap_h = (tag.hole_width - hook.peg_size) / 2
        print("[间隙] 孔 {:.1f} x {:.1f} cm，挂钩 {:.1f} x {:.1f} cm".format(
            tag.hole_len * 100, tag.hole_width * 100, hook.peg_size * 100, hook.peg_size * 100))
        print(f"  孔和挂钩对中时，每边留 竖直 {gap_v * 1000:.0f} mm / 水平 {gap_h * 1000:.0f} mm")
        print(f"  对比 tight_insertion：每边 0.5 mm -> 宽松 {gap_v / 0.0005:.0f} 倍")

        # ---- 检查 2：挂上以后稳不稳 ----
        pos, R = hang_pose(tag, hook)
        com_hook = pos + R @ coms[name]  # 质心在挂钩坐标系里的位置
        pivot_z = hook.peg_top_height
        print("[挂上以后稳不稳]")
        print(f"  挂好时手柄中心（物体原点）离桌面 {pos[2] * 100:.1f} cm，挂钩上表面离桌面 {pivot_z * 100:.1f} cm")
        print(f"  质心离桌面 {com_hook[2] * 100:.1f} cm，在支点下方 {(pivot_z - com_hook[2]) * 100:.1f} cm")
        print("  质心在支点正下方 = 像钟摆一样，被推一下会自己摆回来，所以是稳定的。")
        print(f"  手柄最低点离桌面 {(pos[2] - tag.handle_len / 2) * 100:.1f} cm，不会碰到桌面")

    # ---- 检查 3：和 Play 的分布对比（两个版本外形一样，只差孔，比一次就够）----
    tag = TAG_VARIANTS["hang_tag"]
    check_against_play(tag)

    # ---- 检查 4：给策略看的尺寸观测（第 2 课注册物体时要用）----
    print("\n[尺寸观测] 仓库约定：scale = 尺寸 x 25（也就是除以 4 cm）")
    print(f"  整个包围盒 {tuple(round(v, 3) for v in tag.bbox)} -> {tuple(round(v * 25, 3) for v in tag.bbox)}")
    print(f"  只算手柄  {(tag.handle_len, tag.handle_width, tag.thickness)} -> "
          f"{tuple(round(v * 25, 3) for v in (tag.handle_len, tag.handle_width, tag.thickness))}")
    print("  Play 训练时给的是'只算手柄'这一种（第 2 课再决定用哪个）")

    print(f"\n完成。URDF 在 {OUT_DIR}")


if __name__ == "__main__":
    main()
