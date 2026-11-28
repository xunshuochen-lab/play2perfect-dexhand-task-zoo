"""挂牌挂钩 · 第 2 课（下）：把挂牌和任务"登记"进仓库，让环境能按名字 "hang_tag" 找到它。

运行（viewer 环境，不需要显卡）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht2_register.py

它会：
  1. 按设计图算出所有数字，生成仓库里的 3 个新文件：
       D:\\play2perfect\\evaluation\\problems\\hang_tag\\__init__.py
       D:\\play2perfect\\evaluation\\problems\\hang_tag\\objects.py    （登记物体：URDF + 尺寸观测）
       D:\\play2perfect\\evaluation\\problems\\hang_tag\\problems.py   （登记任务：接收件 + 两个目标位姿）
  2. 在 evaluation\\problems\\__init__.py 的最后加一行 import（已经加过就不重复加）
  3. 开一个新的 Python 进程导入仓库的任务表，检查 "hang_tag" 真的登记上了、数字对不对

改了设计图以后，先运行 ht1_make_parts.py，再运行本脚本，仓库里的数字就会同步更新。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hang_tag_design import TAG_VARIANTS, HookDesign, TagDesign, hang_pose, prehang_pose  # noqa: E402
from ht2_poses import mat_to_quat_wxyz  # noqa: E402

REPO = Path(r"D:\play2perfect")
PKG = REPO / "evaluation" / "problems" / "hang_tag"
PROBLEMS_INIT = REPO / "evaluation" / "problems" / "__init__.py"
IMPORT_LINE = "from . import hang_tag  # noqa: E402, F401"
OBJECT_BASE_SIZE = 0.04  # 仓库约定：scale = 尺寸 / 0.04 = 尺寸 x 25

PROBLEM_NAME = "hang_tag"
OBJECT_NAME = "hang_tag"
RECEPTIVE_URDF = "urdf/hang_tag/hook_wall/hook_wall.urdf"  # 相对仓库的 assets/
OBJECT_URDF = "urdf/hang_tag/hang_tag/hang_tag.urdf"


def fmt(v) -> str:
    return "(" + ", ".join(f"{float(x):.6f}" for x in v) + ")"


def build_files(hook: HookDesign) -> dict[str, str]:
    tag = TAG_VARIANTS[PROBLEM_NAME]
    pre_p, R = prehang_pose(tag, hook)
    q = mat_to_quat_wxyz(R)
    q_xyzw = (q[1], q[2], q[3], q[0])
    handle = (tag.handle_len, tag.handle_width, tag.thickness)
    hang = {name: hang_pose(t, hook)[0] for name, t in TAG_VARIANTS.items()}
    for name, t in TAG_VARIANTS.items():  # 各版本只差孔：手柄（尺寸观测）和预挂位必须一样
        assert (t.handle_len, t.handle_width, t.thickness) == handle, name
        assert np.allclose(prehang_pose(t, hook)[0], pre_p), name
    holes = "、".join(f"{n}（孔 {t.hole_len * 100:.0f} x {t.hole_width * 100:.0f} cm）" for n, t in TAG_VARIANTS.items())

    header = ('"""由 D:/robot_twin/play2perfect_lessons/hang_tag/ht2_register.py 生成，不要手改。\n'
              "改尺寸请改 hang_tag_design.py，然后依次运行 ht1_make_parts.py、ht2_register.py。\n")

    init = header + '"""\n\nfrom . import objects   # noqa: F401  (登记挂牌)\nfrom . import problems  # noqa: F401  (登记挂牌挂钩任务)\n'

    obj_lines = "".join(
        f'''
NAME_TO_OBJECT["{name}"] = Object(  # 孔 {t.hole_len * 100:.0f} x {t.hole_width * 100:.0f} cm
    urdf_path=get_repo_root_dir() / "assets" / "urdf/hang_tag/{name}/{name}.urdf",
    scale=_SCALE,
    need_vhacd=False,  # 全是长方体，不需要凸分解
)
''' for name, t in TAG_VARIANTS.items())
    objects = header + f'''
挂牌：长方体手柄 {tag.handle_len * 100:.1f} x {tag.handle_width * 100:.1f} x {tag.thickness * 100:.1f} cm（沿 +x），
+x 一端是 {tag.head_len * 100:.0f} x {tag.head_width * 100:.0f} cm 的方框，中间开方孔。登记了 {len(TAG_VARIANTS)} 个版本，只差孔的大小：
{holes}。

scale 是"给策略看的尺寸观测"，不是网格缩放。这里只算手柄（和 Play 生成锤子时的做法一样），
不算整个包围盒：包围盒的宽 {tag.head_width:.2f} m 换算成 {tag.head_width / OBJECT_BASE_SIZE:.2f}，
超出了 Play 见过的手柄宽度范围（0.5–1.0）。所以各版本的尺寸观测完全一样。
"""

from evaluation.objects import NAME_TO_OBJECT, Object, get_repo_root_dir, rescale_by_factor

_SCALE = rescale_by_factor({fmt(handle)}, factor=25)
{obj_lines}'''

    hang_lines = "".join(f'    "{name}": {fmt(p)},\n' for name, p in hang.items())
    problems = header + f'''
接收件是墙板 + 方形挂钩：原点在墙板底面中心（放在桌面上，所以 hole_z_offset = 0），
挂钩沿 +y 伸出，墙板不转时正对机器人。目标位姿都写在这个坐标系里，四元数是 xyzw 顺序。

  第 1 个子目标 pre-hang：方孔和挂钩轴线对齐，挂牌停在钩尖前方 {(pre_p[1] - hook.peg_tip_y) * 100:.0f} cm（各版本一样）
  第 2 个子目标 hang    ：沿挂钩往里 {(pre_p[1] - hang[PROBLEM_NAME][1]) * 100:.0f} cm，方框上梁压在挂钩上（重力下的自然挂姿）。
                          孔越小，上梁的内边离孔中心越近，挂好时整块牌子就越高，所以每个版本的高度不同。
姿态：挂牌 x 轴朝上（手柄在下）、z 轴沿挂钩，四元数 = 绕 (-1,-1,-1)/sqrt3 转 120°。
"""

from evaluation.problems import PROBLEM_REGISTRY, Problem

_HANG_QUAT_XYZW = {fmt(q_xyzw)}
_PREHANG_POS = {fmt(pre_p)}
_HANG_POS = {{  # 任务名（也是物体名） -> 挂好位
{hang_lines}}}

for _name, _hang_pos in _HANG_POS.items():
    PROBLEM_REGISTRY[_name] = Problem(
        name=_name,
        insertion_object_name=_name,
        receptive_urdf="{RECEPTIVE_URDF}",
        insert_pose_rel_receptive=(
            (*_PREHANG_POS, *_HANG_QUAT_XYZW),
            (*_hang_pos, *_HANG_QUAT_XYZW),
        ),
        hole_z_offset=0.0,
        insertion_direction=(0.0, -1.0, 0.0),  # 只是说明（沿挂钩往墙里推），环境不读这个字段
        insertion_success_tolerance=None,      # None = 默认 0.01（关键点 15 mm）
    )
'''
    return {"__init__.py": init, "objects.py": objects, "problems.py": problems}


def patch_problems_init() -> str:
    text = PROBLEMS_INIT.read_text(encoding="utf-8")
    if IMPORT_LINE in text:
        return "已经有了，不重复加"
    addition = (
        "\n\n# [hang_tag 课程] 用户自定义的挂牌挂钩任务。必须放在上面\"只保留发布任务\"的过滤之后，\n"
        "# 否则 PROBLEM_REGISTRY.clear() 会把它清掉。\n"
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
print("任务表里现在有：", sorted(PROBLEM_REGISTRY))
for name in sys.argv[1:]:
    p = PROBLEM_REGISTRY[name]
    o = NAME_TO_OBJECT[p.insertion_object_name]
    print(f"--- {name}：子目标数 {len(p.insert_pose_rel_receptive)}")
    for i, pose in enumerate(p.insert_pose_rel_receptive):
        print(f"  子目标 {i}: 位置 {tuple(round(v, 4) for v in pose[:3])}  四元数 xyzw {tuple(round(v, 4) for v in pose[3:])}")
    print("  接收件 URDF：", p.receptive_urdf, "存在" if (Path(r"D:\play2perfect\assets") / p.receptive_urdf).exists() else "不存在!")
    print("  物体 URDF：", o.urdf_path, "存在" if o.urdf_path.exists() else "不存在!")
    print("  尺寸观测 scale：", tuple(round(v, 4) for v in o.scale))
'''


def main() -> None:
    tag, hook = TAG_VARIANTS[PROBLEM_NAME], HookDesign()
    for rel in (RECEPTIVE_URDF, *(f"urdf/hang_tag/{n}/{n}.urdf" for n in TAG_VARIANTS)):
        assert (REPO / "assets" / rel).exists(), f"先运行 ht1_make_parts.py 生成 {rel}"

    # 为什么尺寸观测只算手柄：比较三种"盒子"
    print("[尺寸观测] 策略观测里的关键点盒子半边长 = scale x 0.04 x 1.5 / 2（obs_utils.py 第 289 行 + reset_utils.py 第 77–80 行）")
    handle = np.array([tag.handle_len, tag.handle_width, tag.thickness])
    bbox = np.array(tag.bbox)
    fixed = np.array([0.141, 0.03025, 0.0271])
    for label, size in (("只算手柄（采用）", handle), ("整个包围盒", bbox)):
        scale = size / OBJECT_BASE_SIZE
        print(f"  {label:10s} scale {np.round(scale, 3)} -> 观测盒子半边长 {np.round(size * 1.5 / 2 * 100, 2)} cm")
    print(f"  对照：判成功用的固定盒子半边长 {np.round(fixed * 1.5 / 2 * 100, 2)} cm")
    print("  Play 锤子的手柄 scale 范围：x 3.75–7.5，y 0.5–1.0，z 0.375–0.75")

    PKG.mkdir(parents=True, exist_ok=True)
    for name, text in build_files(hook).items():
        (PKG / name).write_text(text, encoding="utf-8")
        print(f"\n[写入] {PKG / name}")
    print(f"[修改] {PROBLEMS_INIT}：{patch_problems_init()}")

    print("\n[验证] 新开一个 Python 进程，像环境一样导入任务表：")
    out = subprocess.run([sys.executable, "-c", VERIFY, *TAG_VARIANTS], capture_output=True, text=True, encoding="utf-8",
                         env={**__import__("os").environ, "PYTHONUTF8": "1"})
    print(out.stdout.rstrip())
    if out.returncode != 0:
        print(out.stderr)
        raise SystemExit("验证失败")


if __name__ == "__main__":
    main()
