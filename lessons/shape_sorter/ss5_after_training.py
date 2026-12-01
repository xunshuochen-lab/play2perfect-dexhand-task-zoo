"""方柱插墙 · 第 5 课起：训练完以后，把一次训练存下的几个存档都评一遍，打印成一张表。

运行（Isaac Sim 环境，要显卡；每个存档两组 x 约 1.5 分钟）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss5_after_training.py --run D:\\play2perfect\\outputs\\<日期>\\<时间> --prefix B

它会：
  1. 在 <run>\\<名字>\\nn 里找周期存档（第 125 / 500 / 1125 / 2000 ... 轮）、最后一轮、"最好"的存档；
  2. 每个都用 ss4_eval.py 评（默认 sym8 和 sym1 两组），结果存成 logs\\ss4_results_<组>_<prefix>_ep<轮>.json；
     已经评过、存档路径也一样的，直接读文件不重评；
  3. 打印一张表，最前面一列是第 4 课的 Play 原版（base）。
    --variants sym8      只评 8 个等价目标那一组
    --extra 名字=存档路径  再多评几个别的存档（比如上一轮的结果），一起放进表里
    --set KEY=VALUE      评估时额外改环境配置（和训练时改过的一致），会原样传给 ss4_eval.py
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

if not sys.flags.utf8_mode:
    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
EVAL = HERE / "ss4_eval.py"
VARIANTS = {"sym1": "一个目标", "sym8": "8 个等价目标"}
WALLS = ["后墙", "x- 侧墙", "x+ 侧墙"]


def find_checkpoints(run: Path) -> list[tuple[str, Path]]:
    nn = next(run.rglob("nn"))
    out = {}
    for p in nn.glob("*.pth"):
        m = re.search(r"_ep_(\d+)_rew_", p.name)
        if m:
            out[f"ep{int(m.group(1))}"] = p
        else:
            out["best"] = p  # 名字里没有 _ep_ 的是"奖励最高"的那个
    return sorted(out.items(), key=lambda kv: (kv[0] == "best", int(kv[0][2:]) if kv[0] != "best" else 0))


def evaluate(tag: str, ckpt: str, variants: list[str], sets: list[str]) -> dict:
    res = {}
    todo = []
    for v in variants:
        f = LOGS / f"ss4_results_{v}_{tag}.json"
        if f.exists():
            r = json.loads(f.read_text(encoding="utf-8"))
            if Path(r["checkpoint"]) == Path(ckpt) and r.get("set", []) == sets and "stuck_ins" in r \
                    and "tip_off_ok" in r["stuck_ins"]:
                res[v] = r
                continue
        todo.append(v)
    if todo:
        print(f"[ss5] 评估 {tag}：{ckpt}（{', '.join(todo)}）", flush=True)
        cmd = [sys.executable, "-X", "utf8", str(EVAL), "--checkpoint", ckpt, "--tag", tag, "--variants", *todo]
        if sets:
            cmd += ["--set", *sets]
        subprocess.run(cmd, check=True)
        for v in todo:
            res[v] = json.loads((LOGS / f"ss4_results_{v}_{tag}.json").read_text(encoding="utf-8"))
    else:
        print(f"[ss5] {tag}：已经评过，直接读结果", flush=True)
    return res


def table(cols: dict[str, dict], variant: str) -> None:
    names = list(cols)
    w = 11
    print(f"\n==== {VARIANTS[variant]}（{variant}）====")

    def row(label, f):
        cells = []
        for n in names:
            r = cols[n].get(variant)
            cells.append(f(r) if r else "-")
        print(f"  {label:26s}" + "".join(f"{c:>{w}s}" for c in cells), flush=True)

    def pct(x):
        return f"{x * 100:.1f}%"

    row("", lambda r: "")
    print(f"  {'存档':26s}" + "".join(f"{n:>{w}s}" for n in names))
    row("到预插位", lambda r: pct(r["reach_pre"]))
    row("插好（子目标 2）", lambda r: pct(r["reach_ins"]))
    row("松手撤离成功（整个任务）", lambda r: pct(r["retract"]))
    row("物理：插进过 3.5 cm", lambda r: pct(r["phys_inserted"]))
    row("物理：回合最后还插着", lambda r: pct(r["phys_end_in"]))
    for wn in WALLS:
        row(f"  {wn}：撤离成功", lambda r, wn=wn: pct(r["by_wall"][wn]["retract"]))
    row("卡在插好前", lambda r: pct(r["stuck_ins"]["frac"]))
    row("  端头偏离孔轴（中位）", lambda r: f"{r['stuck_ins']['tip_off_mm'][1]:.1f}mm" if r["stuck_ins"]["tip_off_mm"] else "-")
    row("插好了没撤离", lambda r: pct(r["ins_no_retract"]["frac"]))
    row("用时：插好（中位）", lambda r: f"{r['t_ins'][0]:.1f}s" if r["t_ins"] else "-")
    row("掉落结束", lambda r: pct(r["reasons"]["fall"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="训练输出目录，例如 D:\\play2perfect\\outputs\\2026-11-28\\20-25-00")
    ap.add_argument("--prefix", required=True, help="给这次训练起个短名字，结果文件名里用")
    ap.add_argument("--variants", nargs="+", default=["sym8", "sym1"], choices=list(VARIANTS))
    ap.add_argument("--extra", nargs="*", default=[], metavar="名字=存档路径")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--no_base", action="store_true", help="表里不放 Play 原版那一列")
    args = ap.parse_args()

    cols: dict[str, dict] = {}
    if not args.no_base:
        cols["base"] = evaluate("base", str(Path(r"D:\play2perfect\pretrained_policy\model.pth")), args.variants, [])
    for item in args.extra:
        name, path = item.split("=", 1)
        cols[name] = evaluate(name, path, args.variants, args.set)
    for name, ckpt in find_checkpoints(Path(args.run)):
        cols[f"{args.prefix}_{name}"] = evaluate(f"{args.prefix}_{name}", str(ckpt), args.variants, args.set)
    for v in args.variants:
        table(cols, v)


if __name__ == "__main__":
    main()
