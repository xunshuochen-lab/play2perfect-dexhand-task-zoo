"""挂牌挂钩任务的"设计图"：所有尺寸都写在这里，其他脚本都从这里读取。

为什么单独放一个文件？
    尺寸会在好几处用到：生成 URDF（第 1 课）、算目标位姿（第 2 课）、
    在 MuJoCo 里预览（第 1 课）、写任务配置（第 3 课）。
    如果每个脚本各写一份数字，改一处忘一处，就会出现"孔改大了、目标位姿还按旧孔算"的 bug。
    所以只在这里改尺寸，然后重新运行 ht1_make_parts.py。

坐标约定（和 Play 生成的"锤子"保持一致，这样 Play 策略看到的物体最像它见过的东西）：
    挂牌 tag：原点在手柄中心；手柄沿 +x，方框头在 +x 那一端；
              整块牌子是 2 cm 厚的平板，孔的轴线是 z 轴（垂直穿过平板）。
    挂钩 hook：原点在墙板底面中心，正好放在桌面上；
              挂钩从墙板正面沿 +y 伸出。机器人底座在世界坐标 y = +0.8，
              所以墙板不转的时候（yaw = 0），挂钩正对着机器人。
单位：米、千克、千克/立方米。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# 基本积木：一个长方体
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Box:
    name: str
    size: tuple[float, float, float]  # 完整边长 (lx, ly, lz)，不是半边长
    center: tuple[float, float, float]  # 长方体中心在零件坐标系里的位置
    density: float  # 写 0 表示"只管碰撞和外观，不算质量"
    rgba: tuple[float, float, float, float]
    yaw: float = 0.0  # 绕零件 z 轴转的角度（弧度），斜块用

    @property
    def volume(self) -> float:
        lx, ly, lz = self.size
        return lx * ly * lz

    @property
    def mass(self) -> float:
        return self.volume * self.density

    def inertia_about_own_center(self) -> np.ndarray:
        """实心长方体绕自己中心的转动惯量（3x3 矩阵，零件坐标系下）。

        公式：I_xx = m/12 * (ly^2 + lz^2)，另两个同理。
        直觉：绕 x 轴转时，"甩得远"的是 y、z 方向的尺寸，所以 I_xx 只和 ly、lz 有关。
        如果长方体转了 yaw 角，就用 R I R^T 把它转到零件坐标系。
        """
        lx, ly, lz = self.size
        m = self.mass
        local = np.diag([
            m / 12 * (ly**2 + lz**2),
            m / 12 * (lx**2 + lz**2),
            m / 12 * (lx**2 + ly**2),
        ])
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return R @ local @ R.T


def composite_inertia(boxes: list[Box]) -> tuple[float, np.ndarray, np.ndarray]:
    """把几个长方体拼成一个刚体，求总质量、质心、绕质心的转动惯量。

    第 1 步，质心 = 各块质心按质量加权平均：com = sum(m_i * c_i) / sum(m_i)
    第 2 步，平行轴定理：一块绕"整体质心"的惯量 = 绕自己中心的惯量 + m_i * (|d|^2 * I - d d^T)，
            d 是这块的中心相对整体质心的偏移。离质心越远的块，贡献越大（和 d 的平方成正比）。
    第 3 步，把所有块加起来。
    """
    masses = np.array([b.mass for b in boxes])
    centers = np.array([b.center for b in boxes], dtype=float)
    total = float(masses.sum())
    com = (masses[:, None] * centers).sum(axis=0) / total
    inertia = np.zeros((3, 3))
    for b, m, c in zip(boxes, masses, centers):
        d = c - com
        inertia += b.inertia_about_own_center() + m * (d @ d * np.eye(3) - np.outer(d, d))
    return total, com, inertia


# ---------------------------------------------------------------------------
# 零件 1：挂牌（手柄 + 带方孔的方框头）
# ---------------------------------------------------------------------------
WOOD = (0.55, 0.27, 0.07, 1.0)  # 和 Play 里锤子手柄一样的棕色
STEEL = (0.50, 0.50, 0.55, 1.0)


@dataclass(frozen=True)
class TagDesign:
    handle_len: float = 0.15  # 手柄长（x）。Play 锤子手柄 0.15–0.30
    handle_width: float = 0.025  # 手柄宽（y）。Play 锤子 0.02–0.04
    thickness: float = 0.02  # 整块牌子的厚度（z），手柄和方框一样厚
    head_len: float = 0.06  # 方框外尺寸，沿 x。Play 锤头 0.02–0.06
    head_width: float = 0.08  # 方框外尺寸，沿 y。Play 锤头 0.05–0.12
    hole_len: float = 0.04  # 方孔沿 x 的尺寸（挂上后是竖直方向）
    hole_width: float = 0.04  # 方孔沿 y 的尺寸（挂上后是水平方向）
    handle_density: float = 400.0  # Play 手柄 300–600（3D 打印件）
    head_density: float = 800.0  # Play 锤头 800–2000
    # V 形槽（对照实验用，默认关闭）：方孔顶部两个角各填一块 45° 斜块，直角边长 notch_leg。
    # 本来想让挂钩顺着斜面滑到正中间（自动对中），但 MuJoCo 测试发现：
    # 斜面像楔子一样把压力放大，摩擦也跟着变大，挂牌会歪着卡住，反而更不准。
    # 所以默认 0 = 普通方孔。ht1_preview_mujoco.py 里会把两种都测一遍给你看。
    notch_leg: float = 0.0

    # ---- 由上面几个数推出来的量 ----
    @property
    def head_center_x(self) -> float:
        return self.handle_len / 2 + self.head_len / 2

    @property
    def bar_len(self) -> float:
        """方框上、下两根横梁沿 x 的宽度。"""
        return (self.head_len - self.hole_len) / 2

    @property
    def side_width(self) -> float:
        """方框左、右两根竖梁沿 y 的宽度。"""
        return (self.head_width - self.hole_width) / 2

    @property
    def hole_top_x(self) -> float:
        """方孔最远端（离手柄最远的那条内边）的 x 坐标。

        挂上以后手柄朝下，这条内边就是压在挂钩上表面的那条边。
        """
        return self.head_center_x + self.hole_len / 2

    @property
    def bbox(self) -> tuple[float, float, float]:
        return (self.handle_len + self.head_len, max(self.handle_width, self.head_width), self.thickness)

    def boxes(self) -> list[Box]:
        t, hx = self.thickness, self.head_center_x
        bar, side = self.bar_len, self.side_width
        near_x = self.handle_len / 2 + bar / 2  # 靠手柄的横梁
        far_x = self.handle_len / 2 + self.head_len - bar / 2  # 远端横梁（挂上后在最上面）
        side_y = self.hole_width / 2 + side / 2
        d = self.head_density
        boxes = [
            Box("handle", (self.handle_len, self.handle_width, t), (0.0, 0.0, 0.0), self.handle_density, WOOD),
            Box("bar_near", (bar, self.head_width, t), (near_x, 0.0, 0.0), d, STEEL),
            Box("bar_far", (bar, self.head_width, t), (far_x, 0.0, 0.0), d, STEEL),
            Box("side_left", (self.hole_len, side, t), (hx, side_y, 0.0), d, STEEL),
            Box("side_right", (self.hole_len, side, t), (hx, -side_y, 0.0), d, STEEL),
        ]
        if self.notch_leg > 0:
            # 用一个转了 45° 的正方形（菱形），中心放在孔的角上：
            # 它落在孔里的那 1/4 正好是一个直角边 = notch_leg 的等腰直角三角形（斜块），
            # 另外 3/4 埋在横梁和竖梁里面，看不见，也不影响碰撞。
            # 菱形的半对角线 = notch_leg，所以正方形边长 = notch_leg * sqrt(2)。
            # 它不能伸出方框外面：notch_leg 要 <= 横梁宽 bar_len。
            assert self.notch_leg <= bar + 1e-9, "斜块太大，会从方框外面露出来"
            a = self.notch_leg * np.sqrt(2)
            for name, sy in (("notch_left", 1), ("notch_right", -1)):
                # 质量写 0：斜块真正露出来的只有两个小三角，共约 1.3 g（总质量的 1.6%），
                # 如果按整块算，埋在梁里的 3/4 会被重复计算，反而更不准。
                boxes.append(Box(name, (a, a, t), (self.hole_top_x, sy * self.hole_width / 2, 0.0),
                                 0.0, STEEL, yaw=np.pi / 4))
        return boxes


# ---------------------------------------------------------------------------
# 零件 2：墙板 + 方形挂钩
# ---------------------------------------------------------------------------
WALL = (0.85, 0.82, 0.75, 1.0)
PEG = (0.20, 0.45, 0.80, 1.0)


@dataclass(frozen=True)
class HookDesign:
    wall_width: float = 0.12  # 墙板宽（x）
    wall_thickness: float = 0.02  # 墙板厚（y）
    wall_height: float = 0.40  # 墙板高（z），从桌面算起
    peg_size: float = 0.02  # 挂钩是方柱，截面 2 cm x 2 cm
    peg_len: float = 0.12  # 挂钩从墙板正面伸出的长度（+y）
    peg_top_height: float = 0.345  # 挂钩上表面离桌面的高度
    mass: float = 10.0  # 墙板在仿真里是"运动学"物体（不受力、不会倒），质量随便给，沿用孔座的 10 kg

    @property
    def wall_front_y(self) -> float:
        return self.wall_thickness / 2

    @property
    def peg_center_z(self) -> float:
        return self.peg_top_height - self.peg_size / 2

    @property
    def peg_tip_y(self) -> float:
        return self.wall_front_y + self.peg_len

    def boxes(self) -> list[Box]:
        # 密度只用来画图和算个大概，真正写进 URDF 的质量是上面的 mass
        return [
            Box("wall", (self.wall_width, self.wall_thickness, self.wall_height),
                (0.0, 0.0, self.wall_height / 2), 1000.0, WALL),
            Box("peg", (self.peg_size, self.peg_len, self.peg_size),
                (0.0, self.wall_front_y + self.peg_len / 2, self.peg_center_z), 1000.0, PEG),
        ]


# ---------------------------------------------------------------------------
# 挂好时的姿态（第 2 课会细讲怎么推出来、怎么换成四元数）
# ---------------------------------------------------------------------------
# 挂好时：挂牌的 x 轴朝上（手柄在下、方框在上），z 轴（孔的轴线）沿挂钩方向 +y，
# 于是 y 轴 = z × x 指向 +x。旋转矩阵的三列就是挂牌三根轴在挂钩坐标系里的方向。
R_HANG = np.array([
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
])

INSERT_DEPTH = 0.07  # 挂好时，挂牌中面离墙板正面 7 cm（挂钩长 12 cm，离钩尖还有 5 cm）
PREHANG_GAP = 0.06  # "预挂位"：挂牌中面在钩尖前方 6 cm，孔和挂钩对准


def hang_pose(tag: TagDesign, hook: HookDesign) -> tuple[np.ndarray, np.ndarray]:
    """挂牌靠重力挂在挂钩上的位姿（挂钩坐标系）：返回 (位置, 旋转矩阵)。

    条件 1：方孔最远端的内边（tag x = hole_top_x）压在挂钩上表面，
            它在挂钩坐标系的高度是 pos_z + hole_top_x，要等于 peg_top_height。
    条件 2：孔在左右方向居中：pos_x = 0。
    条件 3：沿挂钩方向，中面离墙板正面 INSERT_DEPTH。
    """
    pos = np.array([
        0.0,
        hook.wall_front_y + INSERT_DEPTH,
        hook.peg_top_height - tag.hole_top_x,
    ])
    return pos, R_HANG.copy()


TIP_MARGIN = 0.01  # 第 8 课：挂牌外侧面离钩尖至少还剩 1 cm，才算"稳稳挂在钩上"


def hook_slide_range(tag: TagDesign, hook: HookDesign) -> tuple[float, float]:
    """第 8 课：挂牌沿挂钩（+y，离墙远为正）可以停在哪一段，都算挂好。相对挂好位，单位 m。

    最里：挂牌靠墙那面贴到墙板正面，  dy = thickness/2 - INSERT_DEPTH          （3 cm 孔：-6 cm）
    最外：挂牌外侧面离钩尖还剩 TIP_MARGIN，dy = peg_len - INSERT_DEPTH - thickness/2 - TIP_MARGIN（+3 cm）
    """
    return (tag.thickness / 2 - INSERT_DEPTH,
            hook.peg_len - INSERT_DEPTH - tag.thickness / 2 - TIP_MARGIN)


def prehang_pose(tag: TagDesign, hook: HookDesign) -> tuple[np.ndarray, np.ndarray]:
    """预挂位：孔的中心正好在挂钩轴线上（四周都留 1 cm），挂牌停在钩尖前方。"""
    hole_center_x = tag.head_center_x  # 孔中心在挂牌坐标系里的 x
    pos = np.array([
        0.0,
        hook.peg_tip_y + PREHANG_GAP,
        hook.peg_center_z - hole_center_x,
    ])
    return pos, R_HANG.copy()


# ---------------------------------------------------------------------------
# "放手测试"的四种起始位姿（第 1 课在 MuJoCo 里用，第 3 课在 Isaac Sim 里用同一组）
# ---------------------------------------------------------------------------
def rot(axis: str, deg: float) -> np.ndarray:
    """绕 x / y / z 轴转 deg 度的旋转矩阵。"""
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


RELEASE_CASES = [
    ("hang", "正好放在挂好位"),
    ("drop", "歪着放手（抬高、偏移、转 8°、倾 5°）"),
    ("slide", "往旁边偏 0.8 倍间隙放手"),
    ("miss", "在钩尖前 6 cm 放手（没挂上）"),
]


def release_poses(tag: TagDesign, hook: HookDesign) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """四种放手起始位姿（挂钩坐标系）：{名字: (位置, 旋转矩阵)}。

    扰动的大小按"间隙"成比例取，这样改了孔的尺寸，开始时也不会穿模。
    默认孔 4 cm、挂钩 2 cm：play = 每边 10 mm。
    """
    hang_p, hang_R = hang_pose(tag, hook)
    pre_p, pre_R = prehang_pose(tag, hook)
    play = (min(tag.hole_len, tag.hole_width) - hook.peg_size) / 2

    # "歪着放手"：在挂好位基础上，抬高 0.8*play、往旁边偏 0.4*play、绕挂钩方向转 8°、前后倾 5°。
    # 旋转绕"孔中心"做，这样孔不会一下子撞到挂钩上（不然一开始就穿模了）。
    hole_center = hang_p + hang_R @ np.array([tag.head_center_x, 0, 0])
    R_pert = rot("y", 8.0) @ rot("x", 5.0)
    drop_R = R_pert @ hang_R
    drop_p = hole_center + R_pert @ (hang_p - hole_center) + np.array([0.4 * play, 0.0, 0.8 * play])

    # "往旁边偏"：只沿方框横梁方向偏 0.8*play，再抬高 0.9*play（免得一开始就压进 V 形槽的斜块里）。
    slide_p = hang_p + np.array([0.8 * play, 0.0, 0.9 * play])

    # "没挂上"：在预挂位放手。歪 10°，不然它会笔直掉下去、竖着立在桌面上（试过 3° 还是立着）
    miss_R = rot("x", 10.0) @ pre_R

    return {"hang": (hang_p, hang_R), "drop": (drop_p, drop_R), "slide": (slide_p, hang_R.copy()),
            "miss": (pre_p, miss_R)}


# ---------------------------------------------------------------------------
# 第 6 课：同一块挂牌的两个版本，只差孔的大小
# ---------------------------------------------------------------------------
# 名字同时用作仓库里的物体名和任务名（problem）。第 1–5 课的 "hang_tag" 一个数都不改，
# 这样第 5 课的结果随时能复现，第 6 课和它比，差别就只来自孔。
TAG_VARIANTS = {
    "hang_tag": TagDesign(),  # 第 1–5 课：4 x 4 cm 孔，每边间隙 1 cm
    "hang_tag_hole3": TagDesign(hole_len=0.03, hole_width=0.03),  # 第 6 课：3 x 3 cm 孔，每边间隙 5 mm
}


def tag_for_problem(problem: str) -> TagDesign:
    """任务名 -> 挂牌设计。第 4 课的"隐形墙"对照任务名后面多一个 _nowall，挂牌是同一块。"""
    return TAG_VARIANTS[problem.removesuffix("_nowall")]
