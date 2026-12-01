"""由 D:/robot_twin/play2perfect_lessons/shape_sorter/ss2_register.py 生成，不要手改。
改尺寸请改 ss_design.py，然后依次运行 ss1_make_parts.py、ss2_register.py。

方柱：12 x 3 x 3 cm 的实心长方体，长边沿 +x。
scale 是"给策略看的尺寸观测"（尺寸 / 4 cm），不是网格缩放。
"""

from evaluation.objects import NAME_TO_OBJECT, Object, get_repo_root_dir, rescale_by_factor

NAME_TO_OBJECT["square_peg"] = Object(
    urdf_path=get_repo_root_dir() / "assets" / "urdf/shape_sorter/square_peg/square_peg.urdf",
    scale=rescale_by_factor((0.120000, 0.030000, 0.030000), factor=25),
    need_vhacd=False,  # 长方体，不需要凸分解
)
