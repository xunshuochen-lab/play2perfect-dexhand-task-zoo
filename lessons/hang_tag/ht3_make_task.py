"""挂牌挂钩 · 第 3 课（上）：给挂牌挂钩建一个自己的"任务"——任务 id + 任务配置 YAML。

运行（viewer 环境，不需要显卡）：
    & D:\\play2perfect\\.venv_viewer\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht3_make_task.py

第 2 课只是"登记了一个 problem"（物体 + 墙板 + 两个目标位姿）。要真正训练/评估，还缺两样：
  1. 任务配置 YAML：桌上的东西怎么随机摆放、奖励系数、回合多长……
     我们复制 PreciseAssembly.yaml，只改几行（第 2 课决定的布置 D 等），其余一个字都不动。
  2. 任务 id（gym.register）：训练脚本 train.py 和评估脚本 eval_isaacsim.py 都是用
     "--task <id>" 找到"用哪个环境类 + 读哪个 YAML"的。

它会写入 / 修改仓库里的 3 个地方：
  D:\\play2perfect\\isaacsimenvs\\cfg\\task\\HangTag.yaml            （新文件：任务配置）
  D:\\play2perfect\\isaacsimenvs\\tasks\\hang_tag\\__init__.py       （新文件：登记任务 id）
  D:\\play2perfect\\isaacsimenvs\\tasks\\__init__.py                 （加 1 行 import，已加过就不重复）
然后检查：新 YAML 和原来的比，恰好只差我们改的那几行；problem / 物体 / 路径都对得上。

想改配置：改下面 build_edits() 里的条目，再运行一次本脚本（不要手改 HangTag.yaml，会被覆盖）。
这样"我们和官方配置差在哪"永远一目了然。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hang_tag_design import TagDesign  # noqa: E402
from ht2_layout import CANDIDATES  # noqa: E402  第 2 课比较过的 4 种布置
from ht2_register import OBJECT_BASE_SIZE, OBJECT_NAME, OBJECT_URDF, PROBLEM_NAME, RECEPTIVE_URDF  # noqa: E402

REPO = Path(r"D:\play2perfect")
TASK_ID = "Isaacsimenvs-HangTag-Direct-v0"
YAML_SRC = REPO / "isaacsimenvs" / "cfg" / "task" / "PreciseAssembly.yaml"
YAML_DST = REPO / "isaacsimenvs" / "cfg" / "task" / "HangTag.yaml"
TASK_PKG_INIT = REPO / "isaacsimenvs" / "tasks" / "hang_tag" / "__init__.py"
TASKS_INIT = REPO / "isaacsimenvs" / "tasks" / "__init__.py"
IMPORT_LINE = f'from . import hang_tag          # [hang_tag 课程] gym.register("{TASK_ID}", ...)'
ANCHOR = "from . import precise_assembly"


# ---------------------------------------------------------------------------
# 1. 要改哪几行（其余全部照抄 PreciseAssembly.yaml）
# ---------------------------------------------------------------------------
def build_edits() -> list[tuple[str, str, object, str]]:
    """(段名, 键名, 新值, 为什么改)。数字都从前两课的文件里取，不在这里重新手写。"""
    tag = TagDesign()
    layout = next(c for c in CANDIDATES if c[0].startswith("D"))  # 第 2 课选定的布置 D
    _, hole_x, hole_y, noise_x, noise_y = layout
    scale = [round(v / OBJECT_BASE_SIZE, 6) for v in (tag.handle_len, tag.handle_width, tag.thickness)]
    overwritten = "环境启动时会按 problem 的登记信息覆盖这一项；写成一致只是为了读起来不糊涂"
    return [
        ("assets", "object_name", OBJECT_NAME, overwritten),
        ("assets", "object_urdf", f"assets/{OBJECT_URDF}", overwritten),
        ("assets", "receptive_urdf", f"assets/{RECEPTIVE_URDF}", overwritten),
        ("assets", "object_scale", scale, overwritten),
        ("precise_assembly", "problem", PROBLEM_NAME, "第 2 课登记的挂牌挂钩任务"),
        ("precise_assembly", "hole_x_range", list(hole_x), "第 2 课布置 D：墙板左右随机 ±10 cm"),
        ("precise_assembly", "hole_y_range", list(hole_y), "第 2 课布置 D：墙板贴桌子远端，开始时手离墙约 7 cm"),
        ("reset", "reset_position_noise_x", noise_x, "第 2 课布置 D"),
        ("reset", "reset_position_noise_y", noise_y, "第 2 课布置 D：挂牌出生 y 收窄，和墙板重叠的概率 30% -> 2%"),
    ]


def yaml_value(v) -> str:
    if isinstance(v, bool):  # 要放在 int 前面：Python 里 True 也是 int
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(yaml_value(x) for x in v) + "]"
    if isinstance(v, int):
        return str(v)
    s = f"{float(v):g}"
    return s if any(c in s for c in ".e") else s + ".0"  # 15.0 写成 "15.0"，免得读回来变成整数


HEADER = f"""\
# [hang_tag 课程] 挂牌挂钩任务的配置（任务 id：{TASK_ID}）。
# 由 D:/robot_twin/play2perfect_lessons/hang_tag/ht3_make_task.py 从 PreciseAssembly.yaml 复制生成，不要手改。
# 行尾带 "[hang_tag]" 注释的是改过的行，其余和 PreciseAssembly.yaml 一字不差。
# 为什么其余都不改：Play 预训练的 actor 只认识这一套观测、动作和控制频率，改了它就接不上了；
# 奖励等其他参数，等第 4 课看过"不训练直接用"的表现之后再决定要不要动。
"""


def apply_edits(text: str, edits) -> tuple[str, list[tuple[str, str, str, str]]]:
    """逐行改：先找到段（顶格写的 'assets:'），再在段里找 '  键: 值'。

    找到 1 处就改那一行；1 处都没有（YAML 里没写，环境用的是代码里的默认值），就加在这一段的末尾。
    """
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
                sec_last = i  # 这一段最后一个非空行
            if cur == section and re.match(rf"^  {re.escape(key)}:", line):
                hits.append(i)
        assert sec_last is not None, f"{YAML_SRC.name} 里没有 '{section}:' 这一段"
        assert len(hits) <= 1, f"{section}.{key} 在 {YAML_SRC.name} 里找到 {len(hits)} 处"
        if not hits:
            new_s = yaml_value(new)
            lines.insert(sec_last + 1, f"  {key}: {new_s}  # [hang_tag] 新增（原来没写，用代码里的默认值）。{why}")
            changed.append((f"{section}.{key}", "（没写）", new_s, why))
            continue
        i = hits[0]
        old = re.sub(r"\s+#.*$", "", lines[i].split(":", 1)[1]).strip()
        new_s = yaml_value(new)
        if old == new_s:
            continue  # 和原来一样就不改，免得留下没意义的注释
        lines[i] = f"  {key}: {new_s}  # [hang_tag] 原来是 {old}。{why}"
        changed.append((f"{section}.{key}", old, new_s, why))
    return HEADER + "\n" + "\n".join(lines) + "\n", changed


# ---------------------------------------------------------------------------
# 2. 任务 id：一个新的小包 isaacsimenvs/tasks/hang_tag/
# ---------------------------------------------------------------------------
TASK_PKG_TEXT = f'''"""[hang_tag 课程] 挂牌挂钩任务的 gym 登记。

由 D:/robot_twin/play2perfect_lessons/hang_tag/ht3_make_task.py 生成，不要手改。

和 Isaacsimenvs-PreciseAssembly-Direct-v0 用同一个环境类、同一个配置类、同一套训练超参数，
唯一的区别是任务 YAML 换成了 cfg/task/HangTag.yaml（problem = hang_tag + 第 2 课的布置 D）。
所以"挂牌挂钩"在代码层面只是精密装配任务的一个新配置，环境代码一行都没改。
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
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "HangTag.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PreciseAssemblyPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PreciseAssemblySAPG.yaml"),
    }},
)
'''


def patch_tasks_init() -> str:
    text = TASKS_INIT.read_text(encoding="utf-8")
    if re.search(r"^from \. import hang_tag\b", text, flags=re.M):
        return "已经有了，不重复加"
    lines = text.splitlines(keepends=True)
    idx = next((i for i, ln in enumerate(lines) if ln.startswith(ANCHOR)), None)
    if idx is None:  # 万一上游改了这个文件，就加在最后
        TASKS_INIT.write_text(text.rstrip("\n") + "\n\n" + IMPORT_LINE + "\n", encoding="utf-8")
        return "已追加到文件末尾"
    lines.insert(idx + 1, IMPORT_LINE + "\n")
    TASKS_INIT.write_text("".join(lines), encoding="utf-8")
    return f"已插在第 {idx + 2} 行（{ANCHOR} 的下一行）"


# ---------------------------------------------------------------------------
# 3. 检查
# ---------------------------------------------------------------------------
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
p = PROBLEM_REGISTRY["hang_tag"]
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
        print(f"    {k:42s} {src.get(k)!s:28s} -> {dst.get(k)}")
    assert diff == want, f"差异和预期不一致：{diff} vs {want}"
    print("  -> 恰好就是我们改的那几行，其余参数和 PreciseAssembly 完全一样")

    out = subprocess.run([sys.executable, "-c", VERIFY], capture_output=True, text=True, encoding="utf-8",
                         env={**os.environ, "PYTHONUTF8": "1"})
    if out.returncode != 0:
        print(out.stderr)
        raise SystemExit("导入任务表失败：先运行 ht2_register.py")
    import json
    reg = json.loads(out.stdout.strip().splitlines()[-1])
    print("\n[检查 2] YAML 里写的物体信息，和第 2 课登记的 problem 是否一致（环境实际用的是后者）")
    rows = [
        ("物体名", dst["assets.object_name"], reg["object"]),
        ("接收件 URDF", dst["assets.receptive_urdf"], "assets/" + reg["receptive"]),
        ("物体 URDF", str(REPO / dst["assets.object_urdf"]), reg["object_urdf"]),
        ("尺寸观测 scale", [round(v, 4) for v in dst["assets.object_scale"]], [round(v, 4) for v in reg["scale"]]),
    ]
    for name, a, b in rows:
        same = Path(a) == Path(b) if "URDF" in name else a == b
        print(f"    {name:14s} YAML {a!s:52s} 登记 {b!s:52s} {'一致' if same else '不一致!'}")
        assert same

    print("\n[检查 3] 任务 id 指向的文件都存在吗")
    text = TASK_PKG_INIT.read_text(encoding="utf-8")
    for mod in re.findall(r'"(isaacsimenvs\.[\w.]+):\w+"', text):
        f = REPO / (mod.replace(".", "/") + ".py")
        print(f"    {f.relative_to(REPO)!s:70s} {'存在' if f.exists() else '不存在!'}")
        assert f.exists()
    for name in re.findall(r'"task" / "(\w+\.yaml)"|"train" / "(\w+\.yaml)"', text):
        sub, fname = ("task", name[0]) if name[0] else ("train", name[1])
        f = REPO / "isaacsimenvs" / "cfg" / sub / fname
        print(f"    {f.relative_to(REPO)!s:70s} {'存在' if f.exists() else '不存在!'}")
        assert f.exists()
    print("  （gym 能不能真的按 id 找到它，要在 Isaac Sim 环境里才能验证：见 ht3_smoke_test.py）")


def main() -> None:
    text, changed = apply_edits(YAML_SRC.read_text(encoding="utf-8"), build_edits())
    YAML_DST.write_text(text, encoding="utf-8")
    print(f"[写入] {YAML_DST}")
    for key, old, new, why in changed:
        print(f"    {key:38s} {old:32s} -> {new:44s} {why}")

    TASK_PKG_INIT.parent.mkdir(parents=True, exist_ok=True)
    TASK_PKG_INIT.write_text(TASK_PKG_TEXT, encoding="utf-8")
    print(f"[写入] {TASK_PKG_INIT}")
    print(f"[修改] {TASKS_INIT}：{patch_tasks_init()}")

    check(changed)
    print(f"\n完成。下一步：在 Isaac Sim 里跑起来看看（ht3_smoke_test.py），任务 id = {TASK_ID}")


if __name__ == "__main__":
    main()
