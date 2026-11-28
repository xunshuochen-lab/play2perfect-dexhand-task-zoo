"""由 D:/robot_twin/play2perfect_lessons/hang_tag/ht2_register.py 生成，不要手改。
改尺寸请改 hang_tag_design.py，然后依次运行 ht1_make_parts.py、ht2_register.py。

接收件是墙板 + 方形挂钩：原点在墙板底面中心（放在桌面上，所以 hole_z_offset = 0），
挂钩沿 +y 伸出，墙板不转时正对机器人。目标位姿都写在这个坐标系里，四元数是 xyzw 顺序。

  第 1 个子目标 pre-hang：方孔和挂钩轴线对齐，挂牌停在钩尖前方 6 cm（各版本一样）
  第 2 个子目标 hang    ：沿挂钩往里 11 cm，方框上梁压在挂钩上（重力下的自然挂姿）。
                          孔越小，上梁的内边离孔中心越近，挂好时整块牌子就越高，所以每个版本的高度不同。
姿态：挂牌 x 轴朝上（手柄在下）、z 轴沿挂钩，四元数 = 绕 (-1,-1,-1)/sqrt3 转 120°。
"""

from evaluation.problems import PROBLEM_REGISTRY, Problem

_HANG_QUAT_XYZW = (-0.500000, -0.500000, -0.500000, 0.500000)
_PREHANG_POS = (0.000000, 0.190000, 0.230000)
_HANG_POS = {  # 任务名（也是物体名） -> 挂好位
    "hang_tag": (0.000000, 0.080000, 0.220000),
    "hang_tag_hole3": (0.000000, 0.080000, 0.225000),
}

for _name, _hang_pos in _HANG_POS.items():
    PROBLEM_REGISTRY[_name] = Problem(
        name=_name,
        insertion_object_name=_name,
        receptive_urdf="urdf/hang_tag/hook_wall/hook_wall.urdf",
        insert_pose_rel_receptive=(
            (*_PREHANG_POS, *_HANG_QUAT_XYZW),
            (*_hang_pos, *_HANG_QUAT_XYZW),
        ),
        hole_z_offset=0.0,
        insertion_direction=(0.0, -1.0, 0.0),  # 只是说明（沿挂钩往墙里推），环境不读这个字段
        insertion_success_tolerance=None,      # None = 默认 0.01（关键点 15 mm）
    )
