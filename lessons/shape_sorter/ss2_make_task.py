"""方柱插墙 · 第 2 课（下）：建一个自己的"任务"——任务 id + 任务配置 YAML。

运行（viewer 环境，不需要显卡）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss2_make_task.py

和挂牌第 3 课的 ht3_make_task.py 是同一个套路：复制 PreciseAssembly.yaml，只改几行，其余一个字都不动。
它会写入 / 修改仓库里的 3 个地方：
  D:\\play2perfect\\isaacsimenvs\\cfg\\task\\ShapeSorter.yaml            （新文件：任务配置）
  D:\\play2perfect\\isaacsimenvs\\tasks\\shape_sorter\\__init__.py       （新文件：登记任务 id）
  D:\\play2perfect\\isaacsimenvs\\tasks\\__init__.py                     （加 1 行 import，已加过就不重复）
然后检查：新 YAML 和原来的比，恰好只差我们改的那几行；problem / 物体 / 路径都对得上。

想改配置：改下面 build_edits() 里的条目，再运行一次本脚本（不要手改 ShapeSorter.yaml，会被覆盖）。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ss2_register import OBJECT_NAME, OBJECT_URDF, PROBLEM_NAME, RECEPTIVE_URDF  # noqa: E402
from ss_design import WALL_SLOTS, PegDesign, WallsDesign, symmetry_quats  # noqa: E402

REPO = Path(r"D:\play2perfect")
TASK_ID = "Isaacsimenvs-ShapeSorter-Direct-v0"
YAML_SRC = REPO / "isaacsimenvs" / "cfg" / "task" / "PreciseAssembly.yaml"
YAML_DST = REPO / "isaacsimenvs" / "cfg" / "task" / "ShapeSorter.yaml"
TASK_PKG_INIT = REPO / "isaacsimenvs" / "tasks" / "shape_sorter" / "__init__.py"
TASKS_INIT = REPO / "isaacsimenvs" / "tasks" / "__init__.py"
IMPORT_LINE = f'from . import shape_sorter      # [shape_sorter 课程] gym.register("{TASK_ID}", ...)'
ANCHOR = "from . import precise_assembly"
TABLE_URDF = "assets/urdf/shape_sorter/table_three_walls/table_three_walls.urdf"
RETRACT_TOL = 0.016  # x 1.5 = 24 mm。第 2 课 MuJoCo 定的是 0.015（22.5 mm），第 3 课 Isaac 里插 3.5 cm 的正好压线，放到 3.5 cm 和 3.0 cm 中间
RETRACT_HOLD = 60  # 撤离成功要连续保持 60 步 = 1 秒（挂牌第 8 课的补丁）
GOAL_SYM_MARGIN_DEG = 10.0  # 第 3 课：换等价目标的门槛，按转角算（度）


def hole_slots(walls: WallsDesign) -> list[list[float]]:
    """把 ss_design.WALL_SLOTS 换成环境补丁认的格式：(x_min, x_max, y_min, y_max, z_min, z_max, yaw_deg)。
    孔座原点在背面中心，背面贴在墙的内侧面上，所以垂直于墙的那个坐标是定值。"""
    out = []
    for key, (_, yaw, along, height) in WALL_SLOTS.items():
        if key == "back":
            x, y = list(along), [walls.back_y, walls.back_y]
        else:
            sx = -walls.side_x if key == "xm" else walls.side_x
            x, y = [sx, sx], list(along)
        out.append([*x, *y, *height, yaw])
    return out


def build_edits() -> list[tuple[str, str, object, str]]:
    """(段名, 键名, 新值, 为什么改)。数字都从 ss_design.py / ss2_register.py 里取，不在这里重新手写。"""
    peg = PegDesign()
    overwritten = "环境启动时会按 problem 的登记信息覆盖这一项；写成一致只是为了读起来不糊涂"
    return [
        ("assets", "table_urdf", TABLE_URDF, "桌子 + 三面墙（第 1 课生成；第 2 课补丁让仓库只读第一块当桌板）"),
        ("assets", "object_name", OBJECT_NAME, overwritten),
        ("assets", "object_urdf", f"assets/{OBJECT_URDF}", overwritten),
        ("assets", "receptive_urdf", f"assets/{RECEPTIVE_URDF}", overwritten),
        ("assets", "object_scale", [round(v, 6) for v in peg.scale], overwritten),
        ("precise_assembly", "problem", PROBLEM_NAME, "第 2 课登记的方柱插墙任务"),
        ("precise_assembly", "hole_slots", hole_slots(WallsDesign()),
         "孔座每回合随机贴到一面墙上（第 2 课补丁）：后墙 / x- 侧墙 / x+ 侧墙"),
        ("precise_assembly", "retract_success_tolerance", RETRACT_TOL,
         "撤离门槛 24 mm：插进 3.5 cm 以上、松手后还在孔里就算（第 2 课 MuJoCo 定 22.5 mm，第 3 课 Isaac 重量后放到 24 mm）"),
        ("precise_assembly", "retract_hold_steps", RETRACT_HOLD, "撤离成功要连续保持 1 秒，不算一瞬间（挂牌第 8 课的补丁）"),
        # ---- 第 3 课加的两项（补丁见 precise_assembly_env.py 的 _update_symmetric_goal）----
        ("precise_assembly", "goal_symmetries", symmetry_quats(),
         "第 3 课补丁：方柱的 8 个对称变换 (w,x,y,z)，每步把目标换成转角最小的等价姿态；写 [] 就是原来的单一目标"),
        ("precise_assembly", "goal_symmetry_switch_margin_deg", GOAL_SYM_MARGIN_DEG,
         "第 3 课：别的等价姿态要少转 10° 才换过去，免得在打平处每步来回跳（ss3_symmetric_goal.py 算的）"),
    ]


def yaml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(yaml_value(x) for x in v) + "]"
    if isinstance(v, int):
        return str(v)
    s = f"{float(v):g}"
    return s if any(c in s for c in ".e") else s + ".0"  # 写成 "90.0"，免得读回来变成整数


HEADER = f"""\
# [shape_sorter 课程] 方柱插墙任务的配置（任务 id：{TASK_ID}）。
# 由 D:/robot_twin/play2perfect_lessons/shape_sorter/ss2_make_task.py 从 PreciseAssembly.yaml 复制生成，不要手改。
# 行尾带 "[shape_sorter]" 注释的是改过的行，其余和 PreciseAssembly.yaml 一字不差。
# 为什么其余都不改：Play 预训练的 actor 只认识这一套观测、动作和控制频率，改了它就接不上了。
"""


def apply_edits(text: str, edits):
    """逐行改：先找到段（顶格写的 'assets:'），再在段里找 '  键: 值'。
    找到 1 处就改那一行；没有（YAML 里没写，环境用代码里的默认值）就加在这一段的末尾。"""
    lines = text.splitlines()
    changed = []
    for section, key, new, why in edits:
        cur, hits, sec_last = None, [], None
        for i, line in enumerate(lines):
            m = re.match(r"^(\w+):\s*$", line)
            if m:
                cur = m.group(1)
                continue
            if line and not line.startswith(" "):
                cur = None
            if cur == section and line.strip():
                sec_last = i
            if cur == section and re.match(rf"^  {re.escape(key)}:", line):
                hits.append(i)
        assert sec_last is not None, f"{YAML_SRC.name} 里没有 '{section}:' 这一段"
        assert len(hits) <= 1, f"{section}.{key} 在 {YAML_SRC.name} 里找到 {len(hits)} 处"
        new_s = yaml_value(new)
        if not hits:
            lines.insert(sec_last + 1, f"  {key}: {new_s}  # [shape_sorter] 新增（原来没写，用代码里的默认值）。{why}")
            changed.append((f"{section}.{key}", "（没写）", new_s, why))
            continue
        i = hits[0]
        old = re.sub(r"\s+#.*$", "", lines[i].split(":", 1)[1]).strip()
        if old == new_s:
            continue
        lines[i] = f"  {key}: {new_s}  # [shape_sorter] 原来是 {old}。{why}"
        changed.append((f"{section}.{key}", old, new_s, why))
    return HEADER + "\n" + "\n".join(lines) + "\n", changed


TASK_PKG_TEXT = f'''"""[shape_sorter 课程] 方柱插墙任务的 gym 登记。
由 D:/robot_twin/play2perfect_lessons/shape_sorter/ss2_make_task.py 生成，不要手改。

和 Isaacsimenvs-PreciseAssembly-Direct-v0 用同一个环境类、同一个配置类、同一套训练超参数，
区别只在任务 YAML 换成了 cfg/task/ShapeSorter.yaml（problem = shape_sorter_square、桌子带三面墙、孔座随机贴墙）。
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym

_CFG_DIR = Path(__file__).resolve().parents[2] / "cfg"

gym.register(
    id="{TASK_ID}",
    entry_point="isaacsimenvs.tasks.precise_assembly.precise_assembly_env:PreciseAssemblyEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={{
        "env_cfg_entry_point": "isaacsimenvs.tasks.precise_assembly.precise_assembly_env_cfg:PreciseAssemblyEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "ShapeSorter.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PreciseAssemblyPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PreciseAssemblySAPG.yaml"),
    }},
)
'''


def patch_tasks_init() -> str:
    text = TASKS_INIT.read_text(encoding="utf-8")
    if re.search(r"^from \. import shape_sorter\b", text, flags=re.M):
        return "已经有了，不重复加"
    lines = text.splitlines(keepends=True)
    idx = next((i for i, ln in enumerate(lines) if ln.startswith(ANCHOR)), None)
    if idx is None:
        TASKS_INIT.write_text(text.rstrip("\n") + "\n\n" + IMPORT_LINE + "\n", encoding="utf-8")
        return "已追加到文件末尾"
    lines.insert(idx + 1, IMPORT_LINE + "\n")
    TASKS_INIT.write_text("".join(lines), encoding="utf-8")
    return f"已插在第 {idx + 2} 行（{ANCHOR} 的下一行）"


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


VERIFY = r'''
import sys, json
sys.path.insert(0, r"D:\play2perfect")
from evaluation.problems import PROBLEM_REGISTRY
from evaluation.objects import NAME_TO_OBJECT
p = PROBLEM_REGISTRY[sys.argv[1]]
o = NAME_TO_OBJECT[p.insertion_object_name]
print(json.dumps({"object": p.insertion_object_name, "receptive": p.receptive_urdf,
                  "object_urdf": str(o.urdf_path), "scale": [float(v) for v in o.scale]}))
'''


def check(changed) -> None:
    src = flatten(yaml.safe_load(YAML_SRC.read_text(encoding="utf-8")))
    dst = flatten(yaml.safe_load(YAML_DST.read_text(encoding="utf-8")))
    diff = sorted(k for k in src.keys() | dst.keys() if src.get(k) != dst.get(k))
    want = sorted(k for k, *_ in changed)
    print(f"\n[检查 1] 逐项比较两个 YAML（共 {len(src)} 个参数）：不同的有 {len(diff)} 个")
    for k in diff:
        print(f"    {k:44s} {src.get(k)!s:44s} -> {dst.get(k)}")
    assert diff == want, f"差异和预期不一致：{diff} vs {want}"
    print("  -> 恰好就是我们改的那几行，其余参数和 PreciseAssembly 完全一样")

    out = subprocess.run([sys.executable, "-c", VERIFY, PROBLEM_NAME], capture_output=True, text=True,
                         encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    if out.returncode != 0:
        print(out.stderr)
        raise SystemExit("导入任务表失败：先运行 ss2_register.py")
    reg = json.loads(out.stdout.strip().splitlines()[-1])
    print("\n[检查 2] YAML 里写的物体信息，和登记的 problem 是否一致（环境实际用的是后者）")
    rows = [
        ("物体名", dst["assets.object_name"], reg["object"]),
        ("接收件 URDF", dst["assets.receptive_urdf"], "assets/" + reg["receptive"]),
        ("物体 URDF", str(REPO / dst["assets.object_urdf"]), reg["object_urdf"]),
        ("尺寸观测 scale", [round(v, 4) for v in dst["assets.object_scale"]], [round(v, 4) for v in reg["scale"]]),
    ]
    for name, a, b in rows:
        same = Path(a) == Path(b) if "URDF" in name else a == b
        print(f"    {name:14s} YAML {a!s:56s} 登记 {b!s:56s} {'一致' if same else '不一致!'}")
        assert same
    t = REPO / dst["assets.table_urdf"]
    print(f"    桌子 URDF     {t} {'存在' if t.exists() else '不存在!'}")
    assert t.exists()
    print("  （gym 能不能真的按 id 找到它、补丁管不管用，要在 Isaac Sim 里才能验证：见 ss2_smoke_test.py）")


def main() -> None:
    text, changed = apply_edits(YAML_SRC.read_text(encoding="utf-8"), build_edits())
    YAML_DST.write_text(text, encoding="utf-8")
    print(f"[写入] {YAML_DST}")
    for key, old, new, why in changed:
        print(f"    {key:42s} {old:36s} -> {new}\n{'':46s}{why}")
    TASK_PKG_INIT.parent.mkdir(parents=True, exist_ok=True)
    TASK_PKG_INIT.write_text(TASK_PKG_TEXT, encoding="utf-8")
    print(f"[写入] {TASK_PKG_INIT}")
    print(f"[修改] {TASKS_INIT}：{patch_tasks_init()}")
    check(changed)
    print(f"\n完成。任务 id = {TASK_ID}")


if __name__ == "__main__":
    main()
