"""由 D:/robot_twin/play2perfect_lessons/shape_sorter/ss2_register.py 生成，不要手改。
改尺寸请改 ss_design.py，然后依次运行 ss1_make_parts.py、ss2_register.py。

接收件是孔座：原点在背面（贴墙那面）中心，+x 从墙里指出来，孔的轴线是 x 轴，
孔口在 x = 0.060，孔底在 x = 0.010（盲孔，深 5 cm）。
孔座贴在哪面墙、多高，由任务配置里的 hole_slots 每回合随机决定（第 2 课的环境补丁），
所以这里的 hole_z_offset 用不上，写 0。目标位姿都写在孔座坐标系里，四元数是 xyzw 顺序。

  第 1 个子目标 pre-insert：方柱对准孔的轴线，内端在孔口外 5 cm
  第 2 个子目标 insert    ：插到底，内端顶在孔底
姿态：方柱长边（x）沿 -x 朝孔里，z 朝 -z（绕 y 转 180°）。方柱是对称的，第 3 课会让环境在 8 个等价姿态里挑最近的。
"""

from evaluation.problems import PROBLEM_REGISTRY, Problem

_QUAT_XYZW = (0.000000, 1.000000, 0.000000, 0.000000)
_PRE_INSERT_POS = (0.120000, 0.000000, 0.000000)
_INSERT_POS = (0.070000, 0.000000, 0.000000)

# 第 6 课起有几个版本：孔座的孔口带不带倒角（漏斗），其余（孔、目标位姿）完全一样
_RECEPTIVES = {
    "shape_sorter_square": "urdf/shape_sorter/hole_plaque/hole_plaque.urdf",  # 原来的孔座（第 1 课）
    "shape_sorter_square_ch8": "urdf/shape_sorter/hole_plaque_ch8/hole_plaque_ch8.urdf",  # 第 6 课：孔口 8 mm 倒角（漏斗），其余和原来一样
    "shape_sorter_square_ch4": "urdf/shape_sorter/hole_plaque_ch4/hole_plaque_ch4.urdf",  # 第 6 课：孔口 4 mm 倒角（漏斗），其余和原来一样
    "shape_sorter_square_ch2": "urdf/shape_sorter/hole_plaque_ch2/hole_plaque_ch2.urdf",  # 第 6 课：孔口 2 mm 倒角（漏斗），其余和原来一样
}

for _name, _urdf in _RECEPTIVES.items():
    PROBLEM_REGISTRY[_name] = Problem(
        name=_name,
        insertion_object_name="square_peg",
        receptive_urdf=_urdf,
        insert_pose_rel_receptive=(
            (*_PRE_INSERT_POS, *_QUAT_XYZW),
            (*_INSERT_POS, *_QUAT_XYZW),
        ),
        hole_z_offset=0.0,
        insertion_direction=(-1.0, 0.0, 0.0),  # 只是说明（沿孔座 -x 往墙里推），环境不读这个字段
        insertion_success_tolerance=None,      # None = 默认 0.01（关键点 15 mm）
    )
