"""挂牌挂钩 · 第 5 课（下）：训练结束后，一条命令画曲线 + 评估几个存档 + 和第 4 课的基线对比。

运行（Isaac Sim 环境；每评估一个存档约 2 分钟）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht5_after_training.py
        -> 自动找 D:\\play2perfect\\outputs 下最新的一次 0_finetune_hangtag 训练：
           1. 用 play2perfect_lessons\\plot_training.py 画训练曲线（存到 play2perfect_lessons\\figures\\）
           2. 用第 4 课的 ht4_zero_shot.py（真墙，1024 个回合）评估：每个定期存档 + "最佳"存档
           3. 打印对比表：第 4 课基线（不微调） vs 各个存档
    ... ht5_after_training.py --run D:\\play2perfect\\outputs\\<日期>\\<时间>
        -> 指定某次训练
    ... ht5_after_training.py --only final
        -> 只评最后一个存档（省时间）
    ... ht5_after_training.py --problem hang_tag_hole3 --name 0_finetune_hangtag_hole3 --extra l5_ep2000=<.pth>
        -> 第 6 课：评 3 cm 孔版本的训练；--extra 再加几列别的存档（比如第 5 课的策略直接拿来用）
    ... ht5_after_training.py --problem hang_tag_hole3 --name 0_finetune_hangtag_r15 --retract_dist 0.15 --extra l6_ep2000=<.pth>
        -> 第 7 课：所有列都用更严的撤离判据（15 cm）评，结果文件名后面带 _r15
    ... ht5_after_training.py ... --tag_prefix l7r2_
        -> 第 7 课第二轮：存档名前面加 l7r2_，不盖掉第一轮的 ep2000_r20、best_r20
    ... ht5_after_training.py ... --retract_dist 0.12 --slide --back --hold 1
        -> 第 8 课：按"挂在钩上 + 往后退 12 cm + 保持 1 秒"评，结果文件名后面带 _r12_slide_back_hold1

评估结果存在 hang_tag\\logs\\ht4_results_<存档名>.json，再运行时已经评过的存档直接读结果、不重评。
基线（Play 原版，不微调）也用同一个脚本重评一次（存成 ht4_results_base.json），这样第 5 课新加的
"子目标 2 阶段挂牌停在哪 / 钻到挂钩下面后有没有自己退出来"两列，基线和微调后都有数可比。
评 3 cm 孔版本（--problem hang_tag_hole3）时，文件名里会带上任务名，不会和 4 cm 的结果混在一起。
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
OUTPUTS = Path(r"D:\play2perfect\outputs")
LOG_DIR = HERE / "logs"
PLOT = HERE.parent / "plot_training.py"
PLAY_CKPT = Path(r"D:\play2perfect\pretrained_policy\model.pth")


def find_run(name: str) -> Path:
    """outputs\\<日期>\\<时间>\\<name>\\ 里最新的一个（按文件夹修改时间）。"""
    runs = [p for p in OUTPUTS.glob(f"*/*/{name}") if (p / "nn").is_dir()]
    if not runs:
        raise SystemExit(f"在 {OUTPUTS} 下没找到名为 {name} 的训练（训练命令里的 agent.params.config.name）")
    return max(runs, key=lambda p: p.stat().st_mtime).parent


def checkpoints(exp_dir: Path, name: str) -> dict[str, Path]:
    """定期存档 ep_<轮数>，以及"最佳"存档 best。"""
    out = {}
    for f in sorted((exp_dir / "nn").glob("*.pth")):
        m = re.search(r"_ep_(\d+)_", f.name)
        if m:
            out[f"ep{int(m.group(1))}"] = f
        elif f.stem == name:
            out["best"] = f
    return dict(sorted(out.items(), key=lambda kv: (kv[0] == "best", int(kv[0][2:]) if kv[0] != "best" else 0)))


def evaluate(tag: str, ckpt: Path, problem: str, retract_dist: float | None = None, l8: list[str] | None = None) -> dict:
    # 第 7 课：换了撤离判据的距离，文件名后面加 _r15 这样的后缀，不和 10 cm 的结果混在一起
    if retract_dist is not None:
        tag = f"{tag}_r{round(retract_dist * 100)}"
    # 第 8 课：--slide / --back / --hold 也写进文件名，比如 _r12_slide_back_hold1
    l8 = l8 or []
    for a in l8:
        if a.startswith("--"):
            tag += "_" + a[2:]
        else:
            tag += a.rstrip("0").rstrip(".") if "." in a else a
    # 文件名规则和 ht4_zero_shot.run_suffix 一样：默认任务 hang_tag 不带任务名
    res_file = LOG_DIR / f"ht4_results_{'_'.join(x for x in ('' if problem == 'hang_tag' else problem, tag) if x)}.json"
    old = json.loads(res_file.read_text(encoding="utf-8")).get("wall", {}) if res_file.exists() else {}
    if old.get("checkpoint") == str(ckpt) and "end_on_hook" in old.get("no_retract_why", {}):  # 同一个存档、而且有第 8 课新加的统计
        print(f"[ht5] {tag}：之前评过了，直接读 {res_file.name}", flush=True)
    else:
        print(f"[ht5] 评估 {tag}：{ckpt}", flush=True)
        cmd = [sys.executable, "-X", "utf8", str(HERE / "ht4_zero_shot.py"), "--variants", "wall",
               "--problem", problem, "--checkpoint", str(ckpt), "--tag", tag]
        if retract_dist is not None:
            cmd += ["--retract_dist", str(retract_dist)]
        cmd += l8
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace")
        for line in proc.stdout:
            if "[ht4]" in line and "步（" not in line:
                print("   " + line.strip(), flush=True)
        proc.wait()
    return json.loads(res_file.read_text(encoding="utf-8"))["wall"]


def pct(x) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="训练输出目录 outputs\\<日期>\\<时间>（默认：最新的一次）")
    ap.add_argument("--name", default="0_finetune_hangtag", help="训练命令里的 agent.params.config.name")
    ap.add_argument("--only", choices=["all", "final"], default="all")
    ap.add_argument("--no_plot", action="store_true")
    ap.add_argument("--problem", default="hang_tag", help="评哪个版本的任务：hang_tag（4 cm 孔）或 hang_tag_hole3（3 cm 孔）")
    ap.add_argument("--extra", nargs="*", default=[], metavar="名字=存档路径",
                    help="再加几列别的存档一起评，比如 l5_ep2000=<第 5 课第 2000 轮的 .pth>")
    ap.add_argument("--tag_prefix", default="",
                    help="第 7 课第二轮：存档名前面加个前缀（比如 l7r2_），评估结果文件不会盖掉上一轮同名的 ep2000、best")
    ap.add_argument("--retract_dist", type=float, default=None,
                    help="第 7 课：用更严的撤离判据评估（指尖到挂牌原点平均要超过多少米；不给 = 0.1）")
    ap.add_argument("--slide", action="store_true", help="第 8 课：挂牌沿挂钩停在哪都算挂好（传给 ht4）")
    ap.add_argument("--back", action="store_true", help="第 8 课：撤离距离 = 指尖往后（沿挂钩朝外）退了多远（传给 ht4）")
    ap.add_argument("--hold", type=float, default=0.0, help="第 8 课：撤离成功要连续保持几秒（传给 ht4）")
    args = ap.parse_args()
    rd = args.retract_dist
    l8 = (["--slide"] if args.slide else []) + (["--back"] if args.back else []) \
        + (["--hold", f"{args.hold:g}"] if args.hold > 0 else [])

    run = Path(args.run) if args.run else find_run(args.name)
    exp = run / args.name
    print(f"[ht5] 训练目录：{run}；任务 {args.problem}", flush=True)
    if not args.no_plot:
        subprocess.run([sys.executable, "-X", "utf8", str(PLOT), str(run)], check=False)

    cks = checkpoints(exp, args.name)
    if not cks:
        raise SystemExit(f"{exp / 'nn'} 里没有存档")
    if args.only == "final":
        last = [k for k in cks if k != "best"][-1:]
        cks = {k: cks[k] for k in last}
    print("[ht5] 要评估的存档：" + "，".join(cks), flush=True)

    if rd is not None:
        print(f"[ht5] 撤离判据：指尖到挂牌原点平均 > {rd * 100:.0f} cm（所有列都用这个判据评）", flush=True)
    if l8:
        print("[ht5] 第 8 课判据：" + " ".join(l8), flush=True)
    rows = {"基线（不微调）": evaluate("base", PLAY_CKPT, args.problem, rd, l8)}
    for item in args.extra:
        tag, path = item.split("=", 1)
        rows[tag] = evaluate(tag, Path(path), args.problem, rd, l8)
    for tag, ck in cks.items():
        rows[args.tag_prefix + tag] = evaluate(args.tag_prefix + tag, ck, args.problem, rd, l8)

    def rp(r, key):
        v = r.get("retract_phase", {}).get(key)
        return f"{v[1]:.0f}" if v else "-"

    def how(r, key):  # 撤离成功那一刻（第 5 课加的）：中位数
        v = r.get("retract_how", {}).get(key)
        return f"{v[1]:.1f}" if v else "-"

    def stuck_at(r, where):  # 卡在子目标 2、而且最后停在 where 的回合，占全部有效回合
        return pct(r["stuck_hang"]["frac"] * r["hang_stage"]["last"][where])

    def why(r, key):  # 挂上了没撤离成功、而且卡在 key 这一半的回合，占全部有效回合（第 7 课加的）
        w = r.get("no_retract_why")
        return pct(r["hang_no_retract"] * w[key]) if w and w.get("n") else "-"

    cols = list(rows)
    w = 14
    lines = [
        ("有效回合", lambda r: str(r["valid"])),
        ("1. 举起来", lambda r: pct(r["lifted"])),
        ("2. 到预挂位", lambda r: pct(r["reach_pre"])),
        ("3. 到挂好位", lambda r: pct(r["reach_hang"])),
        ("4. 松手撤离", lambda r: pct(r["retract"])),
        ("挂上了、没撤离成功", lambda r: pct(r["hang_no_retract"])),
        ("  其中手一直没撤够", lambda r: why(r, "never_far")),
        ("  其中手撤够了、挂牌已偏", lambda r: why(r, "far_but_off")),
        ("没挂上，最后停在挂钩下面", lambda r: stuck_at(r, "under")),
        ("没挂上，已穿进但差一点", lambda r: stuck_at(r, "threaded")),
        ("钻到挂钩下面后又挂上了", lambda r: pct(r["hang_stage"]["recovered"])),
        ("用时：到挂好位 (s)", lambda r: f"{r['t_hang'][0]:.1f}" if r["t_hang"] else "-"),
        ("撤离阶段平均误差 (mm)", lambda r: rp(r, "mean_err_mm")),
        ("  <= 7.5 mm 时间占比 (%)", lambda r: rp(r, "frac_within_ret")),
        ("掉地上结束", lambda r: pct(r["reasons"]["fall"])),
        ("撤离时指尖到挂牌原点 (cm)", lambda r: how(r, "ftd_cm")),
        ("撤离时手离挂牌 (cm，连杆原点)", lambda r: how(r, "gap_cm")),
        ("撤离时手腕挪开 (cm)", lambda r: how(r, "wrist_move_cm")),
        ("撤离成功前一步挂牌误差 (mm)", lambda r: how(r, "err_prev_mm")),  # 第 7 课第二轮加的，旧结果显示 -
        # 第 8 课加的
        ("撤离时指尖在挂牌往后 (cm)", lambda r: how(r, "ft_back_cm")),
        ("撤离时指尖在挂牌往上 (cm)", lambda r: how(r, "ft_up_cm")),
        ("撤离时手腕往下挪比往后多", lambda r: pct(r["retract_how"]["wrist_down_major"])
         if r.get("retract_how", {}).get("n") and "wrist_down_major" in r["retract_how"] else "-"),
        ("没成功的：最后还挂在钩上", lambda r: pct(r["hang_no_retract"] * r["no_retract_why"]["end_on_hook"])
         if "end_on_hook" in r.get("no_retract_why", {}) else "-"),
    ]
    print("\n" + "=" * (30 + w * len(cols)))
    print(f"{'':30s}" + "".join(f"{c:>{w}s}" for c in cols))
    print("-" * (30 + w * len(cols)))
    for label, f in lines:
        print(f"{label:30s}" + "".join(f"{f(rows[c]):>{w}s}" for c in cols))
    print("=" * (30 + w * len(cols)))
    print("提醒：1024 个回合的评估，两次成功率相差不到约 4.5 个百分点，可能只是运气（第 4 课练习 1）。")


if __name__ == "__main__":
    main()
