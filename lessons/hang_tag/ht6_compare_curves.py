"""第 6 课：把第 5 课（4 cm 孔）和第 6 课（3 cm 孔）两次微调的训练曲线叠在一张图上。

不需要启动 Isaac Sim，只读 TensorBoard 日志（events.out.tfevents.*）。

用法：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht6_compare_curves.py
    （默认比较 outputs\\2026-11-27\\15-08-41 和 outputs\\2026-11-27\\17-10-16；
      也可以用 --run 名字=训练输出目录 自己指定，可以给多个）

输出：
    hang_tag\\figures\\ht6_compare_curves.png
    终端里打印每条曲线在第 100 / 250 / 500 / 1000 / 2000 轮附近的值（平滑后）。

横轴换算成"轮"（epoch）：每轮 3072 个环境 × 16 步 = 49,152 步。
曲线做了和 TensorBoard 一样的指数平滑（0.9），淡色细线是原始值。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures" / "ht6_compare_curves.png"
FRAMES_PER_EPOCH = 3072 * 16
DEFAULT_RUNS = [
    r"第5课 4cm孔=D:\play2perfect\outputs\2026-11-27\15-08-41",
    r"第6课 3cm孔=D:\play2perfect\outputs\2026-11-27\17-10-16",
]
PANELS = [
    ("episode_final/all_goals_hit", "到挂好位（两个子目标都到）"),
    ("episode_final/retract_success", "松手撤离成功"),
    ("episode_lengths/step", "回合长度（步，60 步 = 1 秒）"),
    ("episode_final/done_fall", "掉地上结束"),
    ("rewards/step", "每回合总奖励"),
    ("info/kl", "KL 散度（策略每轮变了多少）"),
]
CHECK_EPOCHS = [100, 250, 500, 1000, 2000]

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
    out, s = [], ys[0]
    for y in ys:
        s = w * s + (1 - w) * y
        out.append(s)
    return out


def value_near(xs: list[float], ys: list[float], epoch: float) -> float | None:
    if not xs or epoch > xs[-1] + 5:
        return None
    i = min(range(len(xs)), key=lambda k: abs(xs[k] - epoch))
    return ys[i]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="*", default=DEFAULT_RUNS, metavar="名字=目录")
    ap.add_argument("--out", default=str(FIG), help="图存到哪（默认 figures\\ht6_compare_curves.png，第 6 课教程用的那张）")
    ap.add_argument("--title", default="第 5 课（4 cm 孔）vs 第 6 课（3 cm 孔）：同样从 Play 出发、同样训 2000 轮")
    ap.add_argument("--epochs", type=int, nargs="*", default=CHECK_EPOCHS, help="终端表格打印哪几轮附近的值")
    args = ap.parse_args()
    check = args.epochs
    out = Path(args.out)

    runs = []
    for item in args.run:
        name, path = item.split("=", 1)
        runs.append((name, Path(path)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), squeeze=False)
    table: dict[str, dict[str, list[float | None]]] = {}
    for ri, (name, run_dir) in enumerate(runs):
        data = load(run_dir)
        color = f"C{ri}"
        for ax, (tag, title) in zip(axes.flat, PANELS):
            if tag not in data:
                continue
            pts = data[tag]
            # 有的指标横轴是步数（frame），有的是轮数；统一换成轮
            raw_x = [p[0] for p in pts]
            xs = [x / FRAMES_PER_EPOCH for x in raw_x] if raw_x[-1] > 1e5 else raw_x
            ys = [p[1] for p in pts]
            sm = ema(ys)
            if tag != "info/kl":  # KL 的原始值每轮跳得太厉害，只画平滑后的
                ax.plot(xs, ys, color=color, lw=0.5, alpha=0.25)
            ax.plot(xs, sm, color=color, lw=1.8, label=name)
            ax.set_title(f"{title}\n{tag}", fontsize=9.5)
            ax.set_xlabel("轮（epoch）")
            ax.grid(alpha=0.3)
            table.setdefault(tag, {})[name] = [value_near(xs, sm, e) for e in check]
    axes.flat[0].legend(fontsize=9, loc="lower right")
    fig.suptitle(args.title, fontsize=12)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)

    head = "".join(f"{f'第{e}轮':>10s}" for e in check)
    print(f"{'指标（平滑后）':40s}{'':16s}{head}")
    for tag, _ in PANELS:
        for name, vals in table.get(tag, {}).items():
            cells = "".join(f"{('—' if v is None else f'{v:.3g}'):>12s}" for v in vals)
            print(f"{tag:40s}{name:16s}{cells}")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
