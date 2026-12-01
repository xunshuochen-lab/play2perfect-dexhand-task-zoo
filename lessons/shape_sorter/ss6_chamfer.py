"""方柱插墙 · 第 6 课：给孔口加一个"漏斗"（45° 倒角），做课程学习的台阶。（不需要显卡，约 2 分钟）

运行（viewer 环境）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss6_chamfer.py

第 4、5 课发现：Play 能把方柱送到孔口，但横向偏 6 mm 左右，孔只给 1.5 mm，插不进去；
直接在 1.5 mm 的孔上微调，"对准"几乎拿不到奖励，学不会。
办法：孔口先加一个漏斗，偏几毫米也能被斜面导进去；学会以后，漏斗一级一级变小，最后去掉，回到原来的孔。
漏斗只在孔口，漏斗底下还是 1.5 mm 间隙、5 cm 深的方孔，所以下垂、撤离门槛这些都不用改。

它做四件事：
  1. 生成倒角 8 / 4 / 2 mm 的孔座 URDF（D:\\play2perfect\\assets\\urdf\\shape_sorter\\hole_plaque_ch<毫米>\\）
  2. 检查用长方体拼出来的形状对不对：随机撒 20 万个点，和"理想的方漏斗"逐点比
  3. 在 MuJoCo 里用第 1 课的"硬手"，把方柱偏开不同距离往里推：多大的漏斗能接住多大的偏差
  4. 把这几个孔座登记成新任务 shape_sorter_square_ch8 / _ch4 / _ch2（调用 ss2_register.py）
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ss1_make_parts import OUT_DIR, write_urdf  # noqa: E402
from ss_design import PegDesign, PlaqueDesign, WallsDesign, rot  # noqa: E402

CHAMFERS_MM = (8, 4, 2)
OFFSETS_MM = (0, 1, 2, 3, 4, 5, 6, 8, 10)


def plaque_for(mm: int) -> PlaqueDesign:
    return PlaqueDesign(chamfer=mm / 1000)


def urdf_rel(mm: int) -> str:
    return f"urdf/shape_sorter/hole_plaque_ch{mm}/hole_plaque_ch{mm}.urdf"


def box_rot(b) -> np.ndarray:
    r, p, y = getattr(b, "rpy", (0.0, 0.0, b.yaw))
    return rot("z", np.degrees(y)) @ rot("y", np.degrees(p)) @ rot("x", np.degrees(r))  # URDF：先 x 再 y 再 z


def inside_union(boxes, pts: np.ndarray) -> np.ndarray:
    hit = np.zeros(len(pts), dtype=bool)
    for b in boxes:
        local = (pts - np.array(b.center)) @ box_rot(b)  # 世界 -> 长方体自己的坐标系
        hit |= np.all(np.abs(local) <= np.array(b.size) / 2 + 1e-9, axis=1)
    return hit


def ideal_material(pl: PlaqueDesign, pts: np.ndarray) -> np.ndarray:
    x, y, z = pts.T
    X = pl.back + pl.hole_depth
    u = X - x  # 离孔口多深
    half = pl.hole / 2 + np.clip(pl.chamfer - u, 0.0, None)
    in_hole = (x >= pl.back) & (np.maximum(np.abs(y), np.abs(z)) < half)
    return (x >= 0) & (x <= X) & (np.abs(y) <= pl.face / 2) & (np.abs(z) <= pl.face / 2) & ~in_hole


def check_shape(pl: PlaqueDesign, rng) -> tuple[float, float]:
    """在孔口附近（最容易拼错的地方）和整个孔座里各撒 10 万个点。返回两处的不一致比例。"""
    X = pl.back + pl.hole_depth
    out = []
    for lo, hi in ((np.array([X - 2 * pl.chamfer, -pl.hole, -pl.hole]), np.array([X + 0.002, pl.hole, pl.hole])),
                   (np.array([-0.002, -pl.face / 2 - 0.002, -pl.face / 2 - 0.002]),
                    np.array([X + 0.002, pl.face / 2 + 0.002, pl.face / 2 + 0.002]))):
        pts = lo + (hi - lo) * rng.random((100_000, 3))
        out.append(float(np.mean(inside_union(pl.boxes(), pts) != ideal_material(pl, pts))))
    return out[0], out[1]


def figure() -> None:
    """4 个孔座（倒角 0 / 2 / 4 / 8 mm），从前方偏右斜着看孔口。"""
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from ss1_preview_mujoco import FIG_DIR, build_scene_xml, plaque_world, render
    from ss_design import insert_pose

    peg, walls = PegDesign(), WallsDesign()
    tiles = []
    for mm in (0, 2, 4, 8):
        pl = plaque_for(mm)
        pw, Rw = plaque_world(walls)
        p_ins, R_ins = insert_pose(peg, pl)
        tip = np.array([pl.thickness + 0.40, 0.30, 0.30])  # 方柱挪到画面外，只看孔口
        start = tip - R_ins @ np.array([-peg.length / 2, 0.0, 0.0])
        model = mujoco.MjModel.from_xml_string(build_scene_xml(peg, pl, walls, (pw + Rw @ start, Rw @ R_ins), False))
        data = mujoco.MjData(model)
        face = pw + Rw @ np.array([pl.thickness, 0.0, 0.0])
        img = render(model, data, face, 0.20, -68.0, -18.0, size=(560, 420))  # 从孔座前方偏右、略高处看孔口
        tiles.append((img, f"倒角 {mm} mm" + ("（原来的孔）" if mm == 0 else f"：偏 {mm + 1.5:g} mm 以内都能导进去")))
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)
    W, H = 560, 420
    grid = Image.new("RGB", (W * 4, H), "white")
    for i, (img, cap) in enumerate(tiles):
        grid.paste(Image.fromarray(img), (i * W, 0))
        d = ImageDraw.Draw(grid)
        box = d.textbbox((i * W + 8, 6), cap, font=font)
        d.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill="white")
        d.text((i * W + 8, 6), cap, fill="black", font=font)
    out = FIG_DIR / "ss6_chamfer_plaques.png"
    grid.save(out)
    print(f"图：{out}")


def main() -> None:
    if "--figure" in sys.argv:  # 只画图
        figure()
        return
    rng = np.random.default_rng(0)
    peg = PegDesign()
    print("[1] 生成孔座 URDF（倒角 = 孔口每边多出来的宽度，45°；漏斗底下还是原来的方孔）：")
    for mm in CHAMFERS_MM:
        pl = plaque_for(mm)
        bx = pl.boxes()
        write_urdf(OUT_DIR / f"hole_plaque_ch{mm}" / f"hole_plaque_ch{mm}.urdf", f"hole_plaque_ch{mm}", bx, bx, pl.mass,
                   np.array([pl.thickness / 2, 0.0, 0.0]), np.eye(3) * 0.1,
                   f"  孔座，孔口带 {mm} mm 宽的 45° 倒角（漏斗）。孔口 {(pl.hole + 2 * pl.chamfer) * 1000:.0f} mm 见方，"
                   f"往里 {mm} mm 收到 {pl.hole * 1000:.0f} mm。原点、朝向和原来的孔座一样。")
        print(f"    倒角 {mm} mm：孔口 {(pl.hole + 2 * pl.chamfer) * 1000:.0f} mm -> {mm} mm 深处收到 {pl.hole * 1000:.0f} mm，"
              f"{len(bx)} 个长方体")

    print("\n[2] 长方体拼得对不对：随机撒点，和理想的方漏斗逐点比（不一致的点只该落在边界上）")
    for mm in (0, *CHAMFERS_MM):
        near, whole = check_shape(plaque_for(mm), rng)
        print(f"    倒角 {mm} mm：孔口附近不一致 {near * 100:.3f}%，整个孔座不一致 {whole * 100:.3f}%")

    print("\n[3] MuJoCo：硬手拿着方柱，端头在孔口外 1 cm、横向偏开 d，沿孔轴往里推 2 秒（推到底再多压 2 mm），松手再看 2 秒")
    from ss1_preview_mujoco import run_push

    walls = WallsDesign()
    g = np.eye(3)
    header = "    横向偏开 " + "".join(f"{d:>6d}" for d in OFFSETS_MM) + "  mm"
    print(header)
    table = {}
    for mm in (0, *CHAMFERS_MM):
        pl = plaque_for(mm)
        row = []
        for d in OFFSETS_MM:
            r = run_push(peg, pl, walls, g, d / 1000)
            row.append(r["depth"])
            table[(mm, d)] = r
        print(f"    倒角 {mm:2d} mm " + "".join(f"{v * 100:6.1f}" for v in row) + "  cm（推进去多深）")
    print("    （5 cm = 插到底；0 左右 = 卡在孔口）")
    for mm in (0, *CHAMFERS_MM):
        ok = [d for d in OFFSETS_MM if table[(mm, d)]["depth"] > 0.045]
        print(f"    倒角 {mm:2d} mm：能插到底的最大偏差 {max(ok) if ok else '-'} mm；"
              f"插到底的松手后误差 {np.mean([table[(mm, d)]['e8'] for d in ok]) * 1000:.1f} mm" if ok else
              f"    倒角 {mm:2d} mm：都没插进去")

    print("\n[4] 登记新任务（ss2_register.py）：")
    out = subprocess.run([sys.executable, str(HERE / "ss2_register.py")], capture_output=True, text=True,
                         encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    print("\n".join("    " + ln for ln in out.stdout.rstrip().splitlines()))
    if out.returncode != 0:
        print(out.stderr)
        raise SystemExit("登记失败")


if __name__ == "__main__":
    main()
