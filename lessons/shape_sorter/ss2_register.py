"""方柱插墙 · 第 2 课（中）：把方柱和任务"登记"进仓库，让环境能按名字 "shape_sorter_square" 找到它。

运行（viewer 环境，不需要显卡）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss2_register.py

它会：
  1. 按设计图算出所有数字，生成仓库里的 3 个新文件：
       D:\\play2perfect\\evaluation\\problems\\shape_sorter\\__init__.py
       D:\\play2perfect\\evaluation\\problems\\shape_sorter\\objects.py    （登记物体：URDF + 尺寸观测）
       D:\\play2perfect\\evaluation\\problems\\shape_sorter\\problems.py   （登记任务：接收件 = 孔座 + 两个目标位姿）
  2. 在 evaluation\\problems\\__init__.py 的最后加一行 import（已经加过就不重复加）
  3. 开一个新的 Python 进程导入仓库的任务表，检查真的登记上了、数字对不对

和挂牌第 2 课的 ht2_register.py 是同一个套路。改了设计图以后，先运行 ss1_make_parts.py，再运行本脚本。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))



from ss_design import (  # noqa: E402
    PRE_INSERT_OUT, PegDesign, PlaqueDesign, insert_pose, mat_to_quat_wxyz, pre_insert_pose,
)

REPO = Path(r"D:\play2perfect")
PKG = REPO / "evaluation" / "problems" / "shape_sorter"
PROBLEMS_INIT = REPO / "evaluation" / "problems" / "__init__.py"
IMPORT_LINE = "from . import shape_sorter  # noqa: E402, F401"

PROBLEM_NAME = "shape_sorter_square"
OBJECT_NAME = "square_peg"
OBJECT_URDF = "urdf/shape_sorter/square_peg/square_peg.urdf"  # 相对仓库的 assets/
RECEPTIVE_URDF = "urdf/shape_sorter/hole_plaque/hole_plaque.urdf"
# 第 6 课：孔口带倒角（漏斗）的孔座，做课程学习的台阶。只登记 URDF 已经生成了的（ss6_chamfer.py 生成）
CHAMFERS_MM = (8, 4, 2)


def variants() -> dict[str, tuple[str, str]]:
    """任务名 -> (接收件 URDF, 说明)。"""
    out = {PROBLEM_NAME: (RECEPTIVE_URDF, "原来的孔座（第 1 课）")}
    for mm in CHAMFERS_MM:
        rel = f"urdf/shape_sorter/hole_plaque_ch{mm}/hole_plaque_ch{mm}.urdf"
        if (REPO / "assets" / rel).exists():
            out[f"{PROBLEM_NAME}_ch{mm}"] = (rel, f"第 6 课：孔口 {mm} mm 倒角（漏斗），其余和原来一样")
    return out


def fmt(v) -> str:
    return "(" + ", ".join(f"{float(x):.6f}" for x in v) + ")"


def build_files(peg: PegDesign, plaque: PlaqueDesign) -> dict[str, str]:
    p_pre, R = pre_insert_pose(peg, plaque)
    p_ins, R2 = insert_pose(peg, plaque)
    assert np.allclose(R, R2)
    q = mat_to_quat_wxyz(R)
    q_xyzw = (q[1], q[2], q[3], q[0])
    receptives = "\n".join(f'    "{n}": "{u}",  # {why}' for n, (u, why) in variants().items())
    header = ('"""由 D:/robot_twin/play2perfect_lessons/shape_sorter/ss2_register.py 生成，不要手改。\n'
              "改尺寸请改 ss_design.py，然后依次运行 ss1_make_parts.py、ss2_register.py。\n")
    init = header + '"""\n\nfrom . import objects   # noqa: F401  (登记方柱)\nfrom . import problems  # noqa: F401  (登记方柱插墙任务)\n'
    objects = header + f'''
方柱：{peg.length * 100:.0f} x {peg.width * 100:.0f} x {peg.width * 100:.0f} cm 的实心长方体，长边沿 +x。
scale 是"给策略看的尺寸观测"（尺寸 / 4 cm），不是网格缩放。
"""

from evaluation.objects import NAME_TO_OBJECT, Object, get_repo_root_dir, rescale_by_factor

NAME_TO_OBJECT["{OBJECT_NAME}"] = Object(
    urdf_path=get_repo_root_dir() / "assets" / "{OBJECT_URDF}",
    scale=rescale_by_factor({fmt((peg.length, peg.width, peg.width))}, factor=25),
    need_vhacd=False,  # 长方体，不需要凸分解
)
'''
    problems = header + f'''
接收件是孔座：原点在背面（贴墙那面）中心，+x 从墙里指出来，孔的轴线是 x 轴，
孔口在 x = {plaque.thickness:.3f}，孔底在 x = {plaque.back:.3f}（盲孔，深 {plaque.hole_depth * 100:.0f} cm）。
孔座贴在哪面墙、多高，由任务配置里的 hole_slots 每回合随机决定（第 2 课的环境补丁），
所以这里的 hole_z_offset 用不上，写 0。目标位姿都写在孔座坐标系里，四元数是 xyzw 顺序。

  第 1 个子目标 pre-insert：方柱对准孔的轴线，内端在孔口外 {PRE_INSERT_OUT * 100:.0f} cm
  第 2 个子目标 insert    ：插到底，内端顶在孔底
姿态：方柱长边（x）沿 -x 朝孔里，z 朝 -z（绕 y 转 180°）。方柱是对称的，第 3 课会让环境在 8 个等价姿态里挑最近的。
"""

from evaluation.problems import PROBLEM_REGISTRY, Problem

_QUAT_XYZW = {fmt(q_xyzw)}
_PRE_INSERT_POS = {fmt(p_pre)}
_INSERT_POS = {fmt(p_ins)}

# 第 6 课起有几个版本：孔座的孔口带不带倒角（漏斗），其余（孔、目标位姿）完全一样
_RECEPTIVES = {{
{receptives}
}}

for _name, _urdf in _RECEPTIVES.items():
    PROBLEM_REGISTRY[_name] = Problem(
        name=_name,
        insertion_object_name="{OBJECT_NAME}",
        receptive_urdf=_urdf,
        insert_pose_rel_receptive=(
            (*_PRE_INSERT_POS, *_QUAT_XYZW),
            (*_INSERT_POS, *_QUAT_XYZW),
        ),
        hole_z_offset=0.0,
        insertion_direction=(-1.0, 0.0, 0.0),  # 只是说明（沿孔座 -x 往墙里推），环境不读这个字段
        insertion_success_tolerance=None,      # None = 默认 0.01（关键点 15 mm）
    )
'''
    return {"__init__.py": init, "objects.py": objects, "problems.py": problems}


def patch_problems_init() -> str:
    text = PROBLEMS_INIT.read_text(encoding="utf-8")
    if IMPORT_LINE in text:
        return "已经有了，不重复加"
    addition = (
        "\n# [shape_sorter 课程] 用户自定义的方柱插墙任务。和 hang_tag 一样，必须放在上面\"只保留发布任务\"的过滤之后。\n"
        f"{IMPORT_LINE}\n"
    )
    PROBLEMS_INIT.write_text(text.rstrip("\n") + "\n" + addition, encoding="utf-8")
    return "已追加"


VERIFY = r'''
import sys
sys.path.insert(0, r"D:\play2perfect")
from pathlib import Path
from evaluation.problems import PROBLEM_REGISTRY
from evaluation.objects import NAME_TO_OBJECT
name = sys.argv[1]
p = PROBLEM_REGISTRY[name]
o = NAME_TO_OBJECT[p.insertion_object_name]
print(f"任务表里有 {name}：子目标数 {len(p.insert_pose_rel_receptive)}")
for i, pose in enumerate(p.insert_pose_rel_receptive):
    print(f"  子目标 {i}: 位置 {tuple(round(v, 4) for v in pose[:3])}  四元数 xyzw {tuple(round(v, 4) for v in pose[3:])}")
print("  接收件 URDF：", p.receptive_urdf, "存在" if (Path(r"D:\play2perfect\assets") / p.receptive_urdf).exists() else "不存在!")
print("  物体 URDF：", o.urdf_path, "存在" if o.urdf_path.exists() else "不存在!")
print("  尺寸观测 scale：", tuple(round(v, 4) for v in o.scale))
print("  挂牌任务还在：", "hang_tag" in PROBLEM_REGISTRY and "hang_tag_hole3" in PROBLEM_REGISTRY)
for n in sorted(k for k in PROBLEM_REGISTRY if k.startswith(name)):
    u = PROBLEM_REGISTRY[n].receptive_urdf
    print(f"  {n:28s} 接收件 {u}", "存在" if (Path(r"D:\play2perfect\assets") / u).exists() else "不存在!")
'''


def main() -> None:
    peg, plaque = PegDesign(), PlaqueDesign()
    for rel in (OBJECT_URDF, RECEPTIVE_URDF):
        assert (REPO / "assets" / rel).exists(), f"先运行 ss1_make_parts.py 生成 {rel}"
    PKG.mkdir(parents=True, exist_ok=True)
    for name, text in build_files(peg, plaque).items():
        (PKG / name).write_text(text, encoding="utf-8")
        print(f"[写入] {PKG / name}")
    print(f"[修改] {PROBLEMS_INIT}：{patch_problems_init()}")
    print("\n[验证] 新开一个 Python 进程，像环境一样导入任务表：")
    out = subprocess.run([sys.executable, "-c", VERIFY, PROBLEM_NAME], capture_output=True, text=True,
                         encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    print(out.stdout.rstrip())
    if out.returncode != 0:
        print(out.stderr)
        raise SystemExit("验证失败")


if __name__ == "__main__":
    main()
