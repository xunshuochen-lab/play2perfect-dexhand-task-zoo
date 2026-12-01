"""方柱插墙任务的"设计图"：所有尺寸、目标位姿、对称变换都写在这里，其他脚本都从这里读。

和挂牌任务一样，尺寸只在这一个文件里改，改完重新运行 ss1_make_parts.py。

任务：桌子三面（后面、左右两侧）立着墙。每个回合，一块带方孔的"孔座"贴在其中一面墙的内侧，
     位置和高度随机；灵巧手把桌上的方柱拿起来，水平插进孔里，再松手撤开。

坐标约定：
    方柱 peg：原点在方柱中心；长边沿 +x；截面是 y-z 平面里的正方形。
              一端（+x）画了红色端帽，一个侧面（+y）画了蓝色竖条。它们只是外观，没有质量、不参与碰撞，
              用来在图里分辨"柱子转了多少"——方柱本身转 90° 或掉个头，看起来一模一样。
    孔座 plaque：原点在孔座背面（贴墙那面）的中心；+x 从墙里指出来（朝向桌子中间）；孔的轴线就是 x 轴，
              孔口在 x = 孔座厚度，孔底在 x = 背板厚。孔是"盲孔"：不穿透，后面的墙挡不住它。
    桌子 + 三面墙 table：原点在桌板中心（和仓库的 table_narrow.urdf 一样），桌面在 z = +0.15。
              后墙在 -y 那边，两面侧墙在 ±x；机器人在 +y 那边（世界坐标 y = 0.8），墙的开口朝向机器人。
单位：米、千克、千克/立方米。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hang_tag"))  # 复用挂牌任务第 1 课写好的积木工具

from hang_tag_design import Box, composite_inertia  # noqa: E402,F401


@dataclass(frozen=True)
class RBox(Box):
    """可以绕任意轴转的长方体（第 6 课孔口倒角的斜块用）。rpy = 绕 x、y、z 轴的转角（弧度），URDF 的约定。"""
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)

WOOD = (0.80, 0.62, 0.35, 1.0)  # 方柱：浅木色
RED = (0.85, 0.15, 0.12, 1.0)
BLUE = (0.15, 0.35, 0.85, 1.0)
GREY = (0.47, 0.47, 0.47, 1.0)  # 孔座：和仓库的孔座一样的灰色
WALL = (0.85, 0.82, 0.75, 1.0)  # 墙：米色（和挂牌任务的墙板一样）
TABLE = (0.82, 0.56, 0.35, 1.0)  # 桌子：和仓库 table_narrow.urdf 一样
CATCH = (0.62, 0.42, 0.26, 1.0)  # 第 7 课的托板：比桌子深一点的木色，图里一眼能分出来


# ---------------------------------------------------------------------------
# 零件 1：方柱（会被灵巧手抓起来的物体）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PegDesign:
    length: float = 0.12  # 长边（x）。Play 的"橡皮擦"长 0.07–0.15
    width: float = 0.03  # 正方形截面边长（y 和 z）。Play 的橡皮擦截面 0.02–0.07
    density: float = 400.0  # Play 的低密度物体 300–600
    marker: float = 0.002  # 端帽、竖条的厚度（只是外观）

    @property
    def scale(self) -> tuple[float, float, float]:
        """仓库约定的"物体尺寸观测"：尺寸 / 4 cm（evaluation/objects.py 里 rescale_by_factor(..., 25)）。"""
        return (self.length * 25, self.width * 25, self.width * 25)

    def boxes(self) -> list[Box]:
        """有质量、有碰撞的部分：就一个长方体。"""
        return [Box("body", (self.length, self.width, self.width), (0.0, 0.0, 0.0), self.density, WOOD)]

    def marker_boxes(self) -> list[Box]:
        """只用来看的标记：+x 端的红色端帽，+y 面上的蓝色竖条。密度 0，不写碰撞体。"""
        t, L, w = self.marker, self.length, self.width
        return [
            Box("cap_red", (t, w * 0.9, w * 0.9), (L / 2 + t / 2 - 0.0005, 0.0, 0.0), 0.0, RED),
            Box("stripe_blue", (L * 0.8, t, w * 0.3), (0.0, w / 2 + t / 2 - 0.0005, 0.0), 0.0, BLUE),
        ]


# ---------------------------------------------------------------------------
# 零件 2：孔座（贴在墙上的"接收件"，每回合换位置）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PlaqueDesign:
    face: float = 0.10  # 孔座正面边长（y 和 z），10 x 10 cm
    back: float = 0.01  # 背板厚
    hole_depth: float = 0.05  # 孔深 = 插进去的深度（第 1 课用"松手后会不会下垂"选的，见 1.8 节）
    clearance: float = 0.0015  # 方孔每边比方柱宽多少：1.5 mm（tight_insertion 是 0.5 mm）
    chamfer: float = 0.0  # 第 6 课：孔口 45° 倒角（"漏斗"）的宽度，0 = 没有倒角（原来的孔座）
    peg_width: float = PegDesign.width
    mass: float = 10.0  # 运动学物体（不会被推动），质量随便给，沿用仓库孔座的 10 kg

    @property
    def hole(self) -> float:
        return self.peg_width + 2 * self.clearance

    @property
    def thickness(self) -> float:
        """孔座总厚 = 背板 + 孔深。孔口在 x = thickness。"""
        return self.back + self.hole_depth

    def boxes(self) -> list[Box]:
        """背板 + 围着方孔的 4 块。用长方体拼，Isaac Sim 导入时孔才不会被"凸包"填实（挂牌第 1 课讲过）。"""
        F, s, D, b = self.face, self.hole, self.hole_depth, self.back
        t = (F - s) / 2  # 孔四周的"墙"厚
        xc = b + D / 2
        if self.chamfer <= 0:
            return [
                Box("back", (b, F, F), (b / 2, 0.0, 0.0), 1000.0, GREY),
                Box("top", (D, F, t), (xc, 0.0, s / 2 + t / 2), 1000.0, GREY),
                Box("bottom", (D, F, t), (xc, 0.0, -(s / 2 + t / 2)), 1000.0, GREY),
                Box("left", (D, t, s), (xc, s / 2 + t / 2, 0.0), 1000.0, GREY),
                Box("right", (D, t, s), (xc, -(s / 2 + t / 2), 0.0), 1000.0, GREY),
            ]
        return self._chamfered_boxes()

    def _chamfered_boxes(self) -> list[Box]:
        """孔口带 45° 倒角的孔座（第 6 课）。离孔口 u 深处，孔的半宽 = h + max(0, c - u)：一个方形的漏斗，
        漏斗底下还是原来 1.5 mm 间隙的方孔。

        每条边的料拆成：外圈整块（全深）+ 里圈（只从孔底到倒角底下）+ 一块斜放 45° 的长方体，
        斜块的正面就是倒角面，身子整个埋在料里（不会伸进孔里、也不会凸出孔座正面）。
        上下两条边的斜块一直伸到角上，和左右两条边的斜块在角上叠起来，正好拼出方漏斗的四个角。
        上下两块还要补两小块"孔口外圈"，不然倒角两侧会多出两道槽。"""
        F, s, D, b, c = self.face, self.hole, self.hole_depth, self.back, self.chamfer
        h, X = s / 2, self.back + self.hole_depth  # 孔半宽、孔口所在的 x
        t = (F - s) / 2
        assert 0 < c < min(t, D), "倒角要比孔四周的墙薄、比孔浅"
        q = np.pi / 4
        out: list[Box] = [Box("back", (b, F, F), (b / 2, 0.0, 0.0), 1000.0, GREY)]
        for sgn, nm in ((1, "top"), (-1, "bottom")):
            out += [
                Box(f"{nm}_outer", (D, F, t - c), (b + D / 2, 0.0, sgn * (h + c + (t - c) / 2)), 1000.0, GREY),
                Box(f"{nm}_deep", (D - c, F, c), (b + (D - c) / 2, 0.0, sgn * (h + c / 2)), 1000.0, GREY),
                Box(f"{nm}_mouth_l", (c, F / 2 - h - c, c), (X - c / 2, (F / 2 + h + c) / 2, sgn * (h + c / 2)),
                    1000.0, GREY),
                Box(f"{nm}_mouth_r", (c, F / 2 - h - c, c), (X - c / 2, -(F / 2 + h + c) / 2, sgn * (h + c / 2)),
                    1000.0, GREY),
                RBox(f"{nm}_chamfer", (c * np.sqrt(2), 2 * (h + c), c / np.sqrt(2)),
                     (X - 0.75 * c, 0.0, sgn * (h + 0.75 * c)), 1000.0, GREY, rpy=(0.0, -sgn * q, 0.0)),
            ]
        for sgn, nm in ((1, "left"), (-1, "right")):
            out += [
                Box(f"{nm}_outer", (D, t - c, s), (b + D / 2, sgn * (h + c + (t - c) / 2), 0.0), 1000.0, GREY),
                Box(f"{nm}_deep", (D - c, c, s), (b + (D - c) / 2, sgn * (h + c / 2), 0.0), 1000.0, GREY),
                RBox(f"{nm}_chamfer", (c * np.sqrt(2), c / np.sqrt(2), 2 * (h + c)),
                     (X - 0.75 * c, sgn * (h + 0.75 * c), 0.0), 1000.0, GREY, rpy=(0.0, 0.0, sgn * q)),
            ]
        return out

    def opening(self, u: float) -> float:
        """离孔口 u 深处，孔的半宽（倒角里比 1.5 mm 间隙的方孔宽）。"""
        return self.hole / 2 + max(0.0, self.chamfer - u)


# ---------------------------------------------------------------------------
# 零件 3：桌子 + 三面墙（不动）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WallsDesign:
    table: tuple[float, float, float] = (0.475, 0.4, 0.3)  # 仓库 table_narrow.urdf 的桌板，原点在桌板中心
    back_y: float = -0.25  # 后墙内侧面的 y（桌子远边在 -0.20）
    side_x: float = 0.35  # 两面侧墙内侧面的 |x|（桌子左右边在 ±0.2375），墙间距 70 cm
    front_y: float = 0.25  # 侧墙朝机器人那一端的 y
    thick: float = 0.03  # 墙厚
    height: float = 0.60  # 墙顶离桌面多高
    # 第 7 课：x- 侧墙和桌子之间 11 cm 的空当里放一块和桌面一样高的托板，方柱掉下来落在托板上，
    # 回合不结束，手可以再拿起来重试。False = 原来的场地（第 1–6 课）。
    catch_xm: bool = False

    @property
    def top(self) -> float:
        """桌面在桌子坐标系里的 z。"""
        return self.table[2] / 2

    def boxes(self) -> list[Box]:
        """第一块必须是桌板：仓库读桌子高度时只认一个碰撞长方体（第 2 课要处理）。墙从桌板底一直到桌面以上 height。"""
        tx, ty, tz = self.table
        z0, z1 = -tz / 2, self.top + self.height
        zc, hz = (z0 + z1) / 2, z1 - z0
        t, X, Yb, Yf = self.thick, self.side_x, self.back_y, self.front_y
        side_len = Yf - (Yb - t)
        out = [
            Box("table", (tx, ty, tz), (0.0, 0.0, 0.0), 0.0, TABLE),
            Box("wall_back", (2 * (X + t), t, hz), (0.0, Yb - t / 2, zc), 0.0, WALL),
            Box("wall_xm", (t, side_len, hz), (-(X + t / 2), (Yf + Yb - t) / 2, zc), 0.0, WALL),
            Box("wall_xp", (t, side_len, hz), (X + t / 2, (Yf + Yb - t) / 2, zc), 0.0, WALL),
        ]
        if self.catch_xm:
            out.append(self.catch_xm_box())
        return out

    def catch_xm_box(self) -> Box:
        """x- 托板：x 从侧墙内侧面到桌子左边（-side_x 到 -桌宽/2），y 从后墙内侧面到侧墙前端，
        上表面和桌面齐平（厚度、上下位置都和桌板一样）。三面都贴着桌子和墙，方柱没有缝可以掉。"""
        tx, _, tz = self.table
        X, Yb, Yf = self.side_x, self.back_y, self.front_y
        return Box("catch_xm", (X - tx / 2, Yf - Yb, tz), (-(X + tx / 2) / 2, (Yf + Yb) / 2, 0.0), 0.0, CATCH)


# 孔座可以出现的地方（第 1 课用 IK 检查选的，见 1.5 节；第 2 课的补丁每回合从这里抽）。
# 都在"桌面中心"坐标系里：x、y 相对桌子中心，z = 孔中心离桌面的高度。
# yaw：孔座 +x（从墙里指出来）转到哪个方向。
WALL_SLOTS = {
    # 名字: (墙, yaw 度, 沿墙方向的范围 (m), 高度范围 (m))
    "back": ("后墙", 90.0, (-0.15, 0.15), (0.22, 0.42)),
    "xm": ("x- 侧墙", 0.0, (-0.05, 0.15), (0.22, 0.42)),
    "xp": ("x+ 侧墙", 180.0, (-0.05, 0.15), (0.22, 0.42)),
}


def plaque_pose(walls: WallsDesign, slot: str, along: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """孔座的位姿（桌面中心坐标系）：背面贴在墙内侧面上。"""
    _, yaw, _, _ = WALL_SLOTS[slot]
    if slot == "back":
        p = np.array([along, walls.back_y, height])
    else:
        sign = -1.0 if slot == "xm" else 1.0
        p = np.array([sign * walls.side_x, along, height])
    return p, rot("z", yaw)


def max_twist_deg(peg: PegDesign, plaque: PlaqueDesign) -> float:
    """方柱绕自己的长轴最多能歪多少度，还能塞进方孔。

    边长 w 的正方形转 θ 角，占的宽度是 w (cos θ + sin θ)，要 <= 孔宽 s：
        cos θ + sin θ = √2 sin(θ + 45°) <= s / w  ->  θ <= arcsin(s / (√2 w)) - 45°
    """
    r = plaque.hole / (np.sqrt(2) * peg.width)
    return 45.0 if r >= 1 else float(np.degrees(np.arcsin(r)) - 45.0)


def max_tilt_deg(peg: PegDesign, plaque: PlaqueDesign, depth: float | None = None) -> float:
    """方柱偏离孔的轴线多少度，还能插到 depth 深（默认插到底 = 孔深）。

    偏 φ 的方柱插进 d 深，在孔里占的宽度约是 w cos φ + d sin φ（截面宽 + 斜着那一段的投影），
    要 <= 孔宽 s。插得越深，允许的偏斜越小——这就是插销入孔里有名的"卡死"（jamming）。
    """
    d = plaque.hole_depth if depth is None else depth
    w, s = peg.width, plaque.hole
    lo, hi = 0.0, 45.0
    for _ in range(60):  # 二分法解 w cos φ + d sin φ = s
        mid = (lo + hi) / 2
        a = np.radians(mid)
        lo, hi = (mid, hi) if w * np.cos(a) + d * np.sin(a) <= s else (lo, mid)
    return lo


# ---------------------------------------------------------------------------
# 目标位姿（孔座坐标系）
# ---------------------------------------------------------------------------
# 插好时：方柱长边沿孔的轴线、朝孔里（孔座 -x），y 不变，z 朝 -z（绕 y 转 180°）。三列是方柱三根轴的方向。
R_GOAL = np.array([
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0],
])
PRE_INSERT_OUT = 0.05  # 预插位：插好位沿孔轴往外 5 cm（仓库 make_pre_insert_sequence 的默认值）


def insert_pose(peg: PegDesign, plaque: PlaqueDesign) -> tuple[np.ndarray, np.ndarray]:
    """插到底：方柱一端顶在背板上。"""
    return np.array([plaque.back + peg.length / 2, 0.0, 0.0]), R_GOAL.copy()


def pre_insert_pose(peg: PegDesign, plaque: PlaqueDesign) -> tuple[np.ndarray, np.ndarray]:
    p, R = insert_pose(peg, plaque)
    return p + np.array([PRE_INSERT_OUT, 0.0, 0.0]), R


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> 四元数 (w, x, y, z)，任何转角都能用（Shepperd 方法）。

    挂牌第 2 课的版本只用了 w = sqrt(1 + 迹) / 2 这一个分支，转角接近 180° 时 w 接近 0，除以 w 会炸。
    我们的目标姿态正好是绕 y 转 180°（w = 0），所以要按"迹、R00、R11、R22 哪个最大"选分支：
    总是先算最大的那个分量，再用它去除，数值永远稳定。
    """
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > max(R[0, 0], R[1, 1], R[2, 2]):
        w = np.sqrt(1.0 + t) / 2
        q = [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        x = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) / 2
        q = [(R[2, 1] - R[1, 2]) / (4 * x), x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x)]
    elif R[1, 1] >= R[2, 2]:
        y = np.sqrt(1.0 - R[0, 0] + R[1, 1] - R[2, 2]) / 2
        q = [(R[0, 2] - R[2, 0]) / (4 * y), (R[0, 1] + R[1, 0]) / (4 * y), y, (R[1, 2] + R[2, 1]) / (4 * y)]
    else:
        z = np.sqrt(1.0 - R[0, 0] - R[1, 1] + R[2, 2]) / 2
        q = [(R[1, 0] - R[0, 1]) / (4 * z), (R[0, 2] + R[2, 0]) / (4 * z), (R[1, 2] + R[2, 1]) / (4 * z), z]
    q = np.array(q)
    return q if q[0] >= 0 else -q  # q 和 -q 是同一个转动，统一取 w >= 0


# ---------------------------------------------------------------------------
# 对称性：方柱有 8 个"看起来一模一样"的姿态
# ---------------------------------------------------------------------------
def rot(axis: str, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def symmetries() -> list[tuple[str, np.ndarray]]:
    """方柱自己坐标系里的 8 个对称变换 g：把方柱转 g 以后，它占的空间和原来完全一样。

    绕长轴（x）转 0 / 90 / 180 / 270°，各自再乘上"掉个头"（绕 z 转 180°，两端对调）。
    等价的目标姿态就是 R_goal @ g：在方柱自己的坐标系里先转 g，再摆到目标上。
    """
    out = []
    for flip in (False, True):
        for k in range(4):
            g = rot("x", 90.0 * k)
            if flip:
                g = rot("z", 180.0) @ g
            out.append((f"绕长轴 {90 * k:3d}°" + ("，掉头" if flip else ""), g))
    return out


def symmetry_quats() -> list[list[float]]:
    """symmetries() 的 8 个 g 写成四元数 (w, x, y, z)，填进环境补丁的 goal_symmetries（第 3 课）。
    第 1 个是"不转"（单位四元数）；环境要求它在里面，没写会自动补上。"""
    return [[round(float(v), 6) + 0.0 for v in mat_to_quat_wxyz(g)] for _, g in symmetries()]  # +0.0 去掉 -0.0


# ---------------------------------------------------------------------------
# Play 的关键点（数字直接来自仓库，ss1_symmetry.py 里会再从仓库读一遍核对）
# ---------------------------------------------------------------------------
KEYPOINT_CORNERS = np.array([(1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1)], dtype=float)
KEYPOINT_SCALE = 1.5  # play_env_cfg.py: keypoint_scale
FIXED_SIZE = (0.141, 0.03025, 0.0271)  # play_env_cfg.py: fixed_size（判成功、算关键点奖励用，所有物体都一样）
OBJECT_BASE_SIZE = 0.04  # play_env_cfg.py: object_base_size（观测用的关键点 = 物体尺寸 x 这个 x scale）


def reward_keypoints() -> np.ndarray:
    """判成功、算奖励用的关键点（物体坐标系）：固定大小，和物体长什么样无关。"""
    return KEYPOINT_CORNERS * (0.5 * KEYPOINT_SCALE * np.array(FIXED_SIZE))


def obs_keypoints(peg: PegDesign) -> np.ndarray:
    """给策略看的关键点（物体坐标系）：按物体尺寸缩放。"""
    return KEYPOINT_CORNERS * (0.5 * KEYPOINT_SCALE * OBJECT_BASE_SIZE * np.array(peg.scale))


def keypoint_error(kp: np.ndarray, p1, R1, p2, R2) -> float:
    """仓库的误差：4 个关键点一一对应，差得最远的那一对有多远（米）。"""
    return float(np.max(np.linalg.norm((kp @ R1.T + p1) - (kp @ R2.T + p2), axis=1)))


def nearest_equivalent(kp: np.ndarray, p, R, p_goal, R_goal) -> tuple[int, float]:
    """8 个等价目标里，离当前姿态最近的那个：返回 (编号, 误差)。"""
    errs = [keypoint_error(kp, p, R, p_goal, R_goal @ g) for _, g in symmetries()]
    i = int(np.argmin(errs))
    return i, errs[i]
