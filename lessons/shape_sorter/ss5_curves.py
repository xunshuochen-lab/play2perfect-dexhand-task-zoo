"""方柱插墙 · 第 5 课起：把几次微调的训练曲线叠在一张图上（只读 TensorBoard 日志，不启动 Isaac Sim）。

用法：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss5_curves.py --run "B 8 个目标=D:\\play2perfect\\outputs\\2026-11-28\\20-25-00" --run "A 一个目标=D:\\..." --out ss5_ab_curves.png

横轴是"轮"（epoch）：每轮 3072 个环境 x 16 步 = 49,152 步。--offset 名字=轮数 可以把接着训的那次往后挪。
曲线做了和 TensorBoard 一样的指数平滑（0.9），淡色细线是原始值。终端里打印各曲线在几个轮数附近的值。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

HERE = Path(__file__).resolve().parent
FRAMES_PER_EPOCH = 3072 * 16
PANELS = [
    ("episode_final/success_ratio", "子目标完成比例（0.5 = 到预插位，1 = 插好）"),
    ("episode_final/all_goals_hit", "插好（两个子目标都到）"),
    ("episode_final/retract_success", "松手撤离成功（整个任务）"),
    ("episode_lengths/step", "回合长度（步，60 步 = 1 秒）"),
    ("episode_final/done_fall", "方柱掉了（回合因此结束）"),
    ("goal_sym_nonbase_frac", "用的不是原来那个目标（只有 8 个目标的有）"),
]
CHECK = [100, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load(run_dir: Path) -> dict[str, list[tuple[float, float]]]:
    data: dict[str, list[tuple[float, float]]] = {}
    for ev in sorted(run_dir.rglob("events.out.tfevents.*")):
        acc = EventAccumulator(str(ev), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            data.setdefault(tag, []).extend((e.step, e.value) for e in acc.Scalars(tag))
    return {k: sorted(v) for k, v in data.items()}


def ema(ys: list[float], w: float = 0.9) -> list[float]:
    out, m = [], None
    for y in ys:
        m = y if m is None else w * m + (1 - w) * y
        out.append(m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="名字=训练输出目录")
    ap.add_argument("--offset", action="append", default=[], metavar="名字=轮数")
    ap.add_argument("--out", default="ss5_curves.png")
    ap.add_argument("--title", default="方柱插墙：训练曲线")
    ap.add_argument("--skip", type=float, default=0.0,
                    help="每条曲线去掉开头这么多轮（开局那几十轮从 0 爬上来，会把纵轴撑大，看不清后面的小差别）")
    args = ap.parse_args()
    offsets = {k: float(v) for k, v in (o.split("=", 1) for o in args.offset)}
    runs = [(n, Path(d)) for n, d in (r.split("=", 1) for r in args.run)]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))
    for (name, d), color in zip(runs, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        data = load(d)
        off = offsets.get(name, 0.0)
        print(f"\n{name}（{d}）")
        for ax, (tag, title) in zip(axes.flat, PANELS):
            pts = data.get(tag)
            ax.set_title(title, fontsize=10)
            if pts and args.skip > 0:
                pts = [(s, v) for s, v in pts if s >= pts[0][0] + args.skip * FRAMES_PER_EPOCH]
            if not pts:
                continue
            xs = [s / FRAMES_PER_EPOCH + off for s, _ in pts]
            ys = [v for _, v in pts]
            sm = ema(ys)
            ax.plot(xs, ys, color=color, alpha=0.15, lw=0.8)
            ax.plot(xs, sm, color=color, lw=1.8, label=name)
            vals = []
            for c in CHECK:
                if xs[0] <= c <= xs[-1] + 1:
                    i = min(range(len(xs)), key=lambda j: abs(xs[j] - c))
                    vals.append(f"{c}:{sm[i]:.3f}")
            print(f"  {title[:14]:14s} " + "  ".join(vals) + f"  （最后 {sm[-1]:.3f}，第 {xs[-1]:.0f} 轮）")
    for ax in axes.flat:
        ax.set_xlabel("轮（epoch）")
        ax.grid(alpha=0.3)
    axes.flat[1].legend(fontsize=9)
    fig.suptitle(args.title, fontsize=13)
    fig.tight_layout()
    out = HERE / "figures" / args.out
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"\n图：{out}")


if __name__ == "__main__":
    main()
