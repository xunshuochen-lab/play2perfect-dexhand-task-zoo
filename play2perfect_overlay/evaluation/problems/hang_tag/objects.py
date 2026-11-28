"""由 D:/robot_twin/play2perfect_lessons/hang_tag/ht2_register.py 生成，不要手改。
改尺寸请改 hang_tag_design.py，然后依次运行 ht1_make_parts.py、ht2_register.py。

挂牌：长方体手柄 15.0 x 2.5 x 2.0 cm（沿 +x），
+x 一端是 6 x 8 cm 的方框，中间开方孔。登记了 2 个版本，只差孔的大小：
hang_tag（孔 4 x 4 cm）、hang_tag_hole3（孔 3 x 3 cm）。

scale 是"给策略看的尺寸观测"，不是网格缩放。这里只算手柄（和 Play 生成锤子时的做法一样），
不算整个包围盒：包围盒的宽 0.08 m 换算成 2.00，
超出了 Play 见过的手柄宽度范围（0.5–1.0）。所以各版本的尺寸观测完全一样。
"""

from evaluation.objects import NAME_TO_OBJECT, Object, get_repo_root_dir, rescale_by_factor

_SCALE = rescale_by_factor((0.150000, 0.025000, 0.020000), factor=25)

NAME_TO_OBJECT["hang_tag"] = Object(  # 孔 4 x 4 cm
    urdf_path=get_repo_root_dir() / "assets" / "urdf/hang_tag/hang_tag/hang_tag.urdf",
    scale=_SCALE,
    need_vhacd=False,  # 全是长方体，不需要凸分解
)

NAME_TO_OBJECT["hang_tag_hole3"] = Object(  # 孔 3 x 3 cm
    urdf_path=get_repo_root_dir() / "assets" / "urdf/hang_tag/hang_tag_hole3/hang_tag_hole3.urdf",
    scale=_SCALE,
    need_vhacd=False,  # 全是长方体，不需要凸分解
)
