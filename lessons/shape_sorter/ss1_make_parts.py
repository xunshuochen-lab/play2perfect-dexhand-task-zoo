"""方柱插墙 · 第 1 课：按设计图生成方柱、孔座、桌子 + 三面墙的 URDF，并做数值检查。

运行（用 viewer 环境，只要 numpy；不需要 Isaac Sim，也不需要显卡）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss1_make_parts.py

输出（直接写进仓库的 assets 目录，第 2 课登记任务时要用相对 assets\\ 的路径）：
    D:\\play2perfect\\assets\\urdf\\shape_sorter\\square_peg\\square_peg.urdf               方柱
    D:\\play2perfect\\assets\\urdf\\shape_sorter\\hole_plaque\\hole_plaque.urdf             孔座（带盲孔，贴墙用）
    D:\\play2perfect\\assets\\urdf\\shape_sorter\\table_three_walls\\table_three_walls.urdf 桌子 + 三面墙
并打印：质量、惯量、间隙能容忍多少偏差、和 Play 物体分布的对比。

改尺寸只改 ss_design.py，然后重新运行本脚本。
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # _p2p_import.py

from ss_design import (  # noqa: E402
    WALL_SLOTS, Box, PegDesign, PlaqueDesign, WallsDesign, composite_inertia, insert_pose, max_tilt_deg,
    max_twist_deg,
)

OUT_DIR = Path(r"D:\play2perfect\assets\urdf\shape_sorter")


def _f(x: float) -> str:
    return f"{x:.6f}"


def _rpy(b: Box) -> tuple[float, float, float]:
    """长方体的转角：普通的只绕 z 转（yaw），第 6 课倒角的斜块（RBox）可以绕任意轴转。"""
    return tuple(getattr(b, "rpy", (0.0, 0.0, b.yaw)))


def _box_xml(tag: str, b: Box, with_material: bool) -> str:
    cx, cy, cz = b.center
    lx, ly, lz = b.size
    r, p, y = _rpy(b)
    rpy = f"{_f(r)} {_f(p)} {_f(y)}" if hasattr(b, "rpy") else f"0 0 {_f(y)}"  # 普通长方体写法和以前一字不差
    mat = f'\n      <material name="{b.name}_mat"/>' if with_material else ""
    return (
        f"    <{tag}>  <!-- {b.name} -->\n"
        f'      <origin xyz="{_f(cx)} {_f(cy)} {_f(cz)}" rpy="{rpy}"/>\n'
        f'      <geometry><box size="{_f(lx)} {_f(ly)} {_f(lz)}"/></geometry>{mat}\n'
        f"    </{tag}>\n"
    )


def write_urdf(path: Path, name: str, visual_boxes: list[Box], collision_boxes: list[Box], mass: float,
               com: np.ndarray, inertia: np.ndarray, comment: str) -> None:
    """一个 link：每个外观长方体一个 <visual>，每个碰撞长方体一个 <collision>。
    方柱的红色端帽、蓝色竖条只有 <visual>，没有 <collision>，所以不影响物理。"""
    materials = "".join(
        f'  <material name="{b.name}_mat"><color rgba="{" ".join(f"{c:.3f}" for c in b.rgba)}"/></material>\n'
        for b in visual_boxes
    )
    i = inertia
    text = (
        '<?xml version="1.0"?>\n'
        f"<!--\n{comment}\n  由 play2perfect_lessons/shape_sorter/ss1_make_parts.py 生成，不要手改；改尺寸请改 ss_design.py。\n-->\n"
        f'<robot name="{name}">\n{materials}  <link name="{name}">\n'
        + "".join(_box_xml("visual", b, True) for b in visual_boxes)
        + "".join(_box_xml("collision", b, False) for b in collision_boxes)
        + "    <inertial>\n"
        f'      <origin xyz="{_f(com[0])} {_f(com[1])} {_f(com[2])}" rpy="0 0 0"/>\n'
        f'      <mass value="{mass:.6f}"/>\n'
        f'      <inertia ixx="{i[0, 0]:.4e}" ixy="{i[0, 1]:.4e}" ixz="{i[0, 2]:.4e}" '
        f'iyy="{i[1, 1]:.4e}" iyz="{i[1, 2]:.4e}" izz="{i[2, 2]:.4e}"/>\n'
        "    </inertial>\n  </link>\n</robot>\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    link = ET.parse(path).getroot().find("link")  # 重新读一遍：XML 合法吗？
    print(f"  已写入 {path}（{len(link.findall('visual'))} 个 visual，{len(link.findall('collision'))} 个 collision）")


def check_against_play(peg: PegDesign) -> None:
    """和 Play 训练用的"橡皮擦"（长方体，没有头）尺寸分布对比。"""
    from _p2p_import import load_module

    dists = load_module("isaacsimenvs/tasks/play/utils/object_size_distributions.py", "p2p_sizes")
    eraser = next(d for d in dists.OBJECT_SIZE_DISTRIBUTIONS if d.type == "eraser")
    rows = [
        ("长 x", peg.length, eraser.handle_min_lengths[0], eraser.handle_max_lengths[0]),
        ("宽 y", peg.width, eraser.handle_min_lengths[1], eraser.handle_max_lengths[1]),
        ("厚 z", peg.width, eraser.handle_min_lengths[2], eraser.handle_max_lengths[2]),
        ("密度", peg.density, eraser.handle_min_density, eraser.handle_max_density),
    ]
    print("\n[和 Play 的'橡皮擦'分布对比]")
    for name, v, lo, hi in rows:
        ok = lo - 1e-9 <= v <= hi + 1e-9
        print(f"  {name:4s} {v:8.3f}   Play 范围 [{lo:.3f}, {hi:.3f}]   {'在范围内' if ok else '超出范围!'}")


def main() -> None:
    peg, plaque, walls = PegDesign(), PlaqueDesign(), WallsDesign()

    m, com, inertia = composite_inertia(peg.boxes())
    print("===== 方柱 square_peg =====")
    print(f"  {peg.length * 100:.0f} x {peg.width * 100:.0f} x {peg.width * 100:.0f} cm，密度 {peg.density:.0f}，"
          f"质量 {m * 1000:.1f} g；尺寸观测 scale = 尺寸 / 4 cm = {tuple(round(v, 3) for v in peg.scale)}")
    write_urdf(OUT_DIR / "square_peg" / "square_peg.urdf", "square_peg", peg.boxes() + peg.marker_boxes(),
               peg.boxes(), m, com, inertia,
               "  方柱：长边沿 +x，截面是正方形。+x 端的红色端帽和 +y 面的蓝色竖条只是外观（没有碰撞体、没有质量），\n"
               "  用来分辨方柱转了多少。")

    print("\n===== 孔座 hole_plaque =====")
    print(f"  正面 {plaque.face * 100:.0f} x {plaque.face * 100:.0f} cm，总厚 {plaque.thickness * 100:.0f} cm"
          f"（背板 {plaque.back * 100:.0f} cm + 孔深 {plaque.hole_depth * 100:.0f} cm），盲孔，孔的轴线沿 +x")
    print(f"  方孔 {plaque.hole * 1000:.0f} x {plaque.hole * 1000:.0f} mm，方柱 {peg.width * 1000:.0f} mm，"
          f"每边间隙 {plaque.clearance * 1000:.1f} mm（tight_insertion 是 0.5 mm）")
    pb = plaque.boxes()
    write_urdf(OUT_DIR / "hole_plaque" / "hole_plaque.urdf", "hole_plaque", pb, pb, plaque.mass,
               np.array([plaque.thickness / 2, 0.0, 0.0]), np.eye(3) * 0.1,
               "  孔座：背板 + 围着方孔的 4 块。原点在背面（贴墙那面）中心，+x 从墙里指出来，孔口在 x = 总厚。")

    print("\n===== 桌子 + 三面墙 table_three_walls =====")
    print(f"  桌板 {walls.table[0] * 100:.1f} x {walls.table[1] * 100:.0f} x {walls.table[2] * 100:.0f} cm"
          "（和仓库 table_narrow.urdf 一样），原点在桌板中心")
    print(f"  后墙内侧面 y = {walls.back_y:+.2f}，侧墙内侧面 x = ±{walls.side_x:.2f}（间距 {2 * walls.side_x * 100:.0f} cm），"
          f"墙厚 {walls.thick * 100:.0f} cm，墙顶离桌面 {walls.height * 100:.0f} cm")
    wb = walls.boxes()
    write_urdf(OUT_DIR / "table_three_walls" / "table_three_walls.urdf", "table_three_walls", wb, wb, 500.0,
               np.zeros(3), np.eye(3) * 1000.0,
               "  桌子 + 三面墙（后面、左右两侧），开口朝机器人（+y）。第一块是桌板，后面三块是墙。\n"
               "  注意：仓库读桌子高度时要求桌子 URDF 只有一个碰撞长方体（scene_utils.py 的 _urdf_box_size），第 2 课处理。")

    print("\n[对得多准才插得进去]（每边间隙 -> 绕长轴最多歪 / 插到底最多偏斜）")
    for c in (0.0005, 0.001, 0.0015, 0.002, 0.003):
        p2 = PlaqueDesign(clearance=c)
        print(f"  {c * 1000:.1f} mm -> ±{max_twist_deg(peg, p2):4.1f}° / {max_tilt_deg(peg, p2):4.1f}°"
              + ("   <- 采用" if np.isclose(c, plaque.clearance) else ""))
    print(f"  孔深 {plaque.hole_depth * 100:.0f} cm；插到一半（{plaque.hole_depth * 50:.1f} cm）时最多偏斜 "
          f"{max_tilt_deg(peg, plaque, plaque.hole_depth / 2):.1f}°")

    p, _ = insert_pose(peg, plaque)
    print("\n[插好位]（孔座坐标系）")
    print(f"  方柱中心在孔座背面外 {p[0] * 100:.1f} cm；一端顶在背板上，露在孔座外 "
          f"{(peg.length - plaque.hole_depth) * 100:.0f} cm 给手拿")

    print("\n[孔座可以出现的地方]（桌面中心坐标系；第 2 课的补丁每回合从这里抽）")
    face_off = plaque.thickness
    for key, (name, yaw, along, height) in WALL_SLOTS.items():
        face = (f"孔座正面 y = {walls.back_y + face_off:+.2f}" if key == "back"
                else f"孔座正面 x = {(-1 if key == 'xm' else 1) * (walls.side_x - face_off):+.2f}")
        axis = "x" if key == "back" else "y"
        print(f"  {name}：{face}，沿墙 {axis} ∈ [{along[0]:+.2f}, {along[1]:+.2f}] m，孔中心离桌面 "
              f"{height[0] * 100:.0f}–{height[1] * 100:.0f} cm，孔座 yaw {yaw:.0f}°")

    check_against_play(peg)
    print(f"\n完成。URDF 在 {OUT_DIR}")


if __name__ == "__main__":
    main()
