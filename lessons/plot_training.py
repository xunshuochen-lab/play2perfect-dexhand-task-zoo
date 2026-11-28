"""把一次训练的 TensorBoard 日志画成曲线图（不需要启动 Isaac Sim）。

用法：
    & $P2P_PY plot_training.py                      # 自动找 D:\\play2perfect\\outputs 下最新的一次训练
    & $P2P_PY plot_training.py <训练输出目录>        # 指定某次训练
    & $P2P_PY plot_training.py <目录> --list         # 只列出日志里有哪些指标

图片保存在 D:\\robot_twin\\play2perfect_lessons\\figures\\ 下。

怎么读这些曲线：
  rewards/step                   每回合总奖励（平均）。上升 = 策略在变好。
  episode_lengths/step           回合长度（步，60 步 = 1 秒）。
  episode_final/success_ratio    回合结束时完成了百分之几的子目标（插孔：预插入=50%，插到底=100%）。
  episode_final/all_goals_hit    回合结束时全部子目标都完成的比例 ≈ 插孔成功率。
  episode_final/retract_success  插到底后成功松手撤离的比例。
  episode_final/done_*           回合因为什么结束：fall=零件掉落，timeout=超时，max_successes=全部完成。
  episode_cumulative/*           每一项奖励在一个回合里的累计值（对照第 3 课）。
  info/kl                        新旧策略的差异（KL 散度）。太大说明更新太猛，学习率会被自动调小。
  注：SAPG 训练时，episode_final/* 只统计"领导者"那一组环境。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

OUTPUTS = Path(r"D:\play2perfect\outputs")
FIG_DIR = Path(__file__).resolve().parent / "figures"

# 想画的指标（按顺序找，找到哪个画哪个）
WANTED = [
    "rewards/step",
    "episode_lengths/step",
    "episode_final/success_ratio",      # 装配：领导者子策略，回合结束时完成的子目标比例
    "episode_final/all_goals_hit",      # 装配：领导者子策略，全部子目标完成（= 插到底）的比例
    "episode_final/retract_success",    # 装配：插到底后成功松手撤离的比例
    "successes",                        # Play：上一回合完成的目标个数
    "episode_final/done_fall",
    "episode_final/done_timeout",
    "episode_cumulative/keypoint_rew",
    "episode_cumulative/bonus_rew",
    "episode_cumulative/retract_rew",
    "episode_cumulative/fingertip_delta_rew",
    "info/kl",
]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def latest_run() -> Path:
    events = sorted(OUTPUTS.rglob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    if not events:
        sys.exit(f"在 {OUTPUTS} 下没找到任何 TensorBoard 日志（events.out.tfevents.*）")
    # 训练输出目录 = outputs/<日期>/<时间>
    p = events[-1]
    while p.parent != OUTPUTS and p.parent.parent != OUTPUTS:
        p = p.parent
    return p


def load_scalars(run_dir: Path) -> dict[str, list[tuple[float, float]]]:
    data: dict[str, list[tuple[float, float]]] = {}
    for ev in sorted(run_dir.rglob("events.out.tfevents.*")):
        acc = EventAccumulator(str(ev), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            data.setdefault(tag, []).extend((e.step, e.value) for e in acc.Scalars(tag))
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default=None)
    ap.add_argument("--list", action="store_true", help="只列出指标名")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else latest_run()
    data = load_scalars(run_dir)
    print(f"训练目录: {run_dir}")
    print(f"共 {len(data)} 个指标")
    if args.list:
        for tag in sorted(data):
            pts = data[tag]
            print(f"  {tag:55s} {len(pts):5d} 点  最新值 {pts[-1][1]:.4g}")
        return

    tags = [t for t in WANTED if t in data]
    if not tags:
        sys.exit("一个想画的指标都没有，先用 --list 看看有哪些。")
    cols = 3
    rows = (len(tags) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows), squeeze=False)
    for ax, tag in zip(axes.flat, tags):
        pts = sorted(data[tag])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, lw=1.5)
        ax.set_title(tag, fontsize=10)
        ax.set_xlabel("step / frame")
        ax.grid(alpha=0.3)
        print(f"  {tag:45s} 起点 {ys[0]:10.4g}  终点 {ys[-1]:10.4g}  最大 {max(ys):10.4g}")
    for ax in list(axes.flat)[len(tags):]:
        ax.axis("off")
    fig.suptitle(args.title or str(run_dir), fontsize=11)
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / f"curves_{run_dir.parent.name}_{run_dir.name}.png"
    fig.savefig(out, dpi=110)
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
