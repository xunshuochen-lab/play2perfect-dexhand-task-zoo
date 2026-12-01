"""方柱插墙 · 第 7 课：同一个观测，只换 SAPG 的组号，看确定性动作 mu 变不变（不启动 Isaac Sim，只用存档里的网络，几秒）。

运行：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\shape_sorter\\ss7_mu_by_block.py --checkpoint <.pth>

做法：造 256 个观测（训练时观测的平均值 + scale x 标准差 x 随机数，平均值和标准差取自存档里的观测归一化统计），
每个观测分别配上 6 个组号（50 / 40 / 30 / 20 / 10 / 0，0 是领头组），比较网络输出的 mu（截到 [-1, 1]）和领头组差多少。
LSTM 有记忆，所以分"只喂 1 步"和"同一个观测连喂 30 步"两种。网络结构和超参数从训练时 Hydra 存下的 config.yaml 读。
注意：观测是按每一维单独随机造的，不是真实回合里的状态，只用来说明"组号会不会改变动作"。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, r"D:\play2perfect\rl_games")
from rl_games.algos_torch.model_builder import ModelBuilder  # noqa: E402

BLOCK_IDS = (50.0, 40.0, 30.0, 20.0, 10.0, 0.0)  # a2c_common.py 第 333 行：linspace(50, 0, 6)，最后一个是领头组


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None,
                    help="训练时 Hydra 存下的 config.yaml（读网络结构）；不写就依次找本机第 7 课的训练输出、GitHub 包里的 configs")
    ap.add_argument("--scale", type=float, default=0.3, help="观测离平均值多远（单位：标准差）")
    ap.add_argument("--n", type=int, default=256)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    candidates = [Path(args.config)] if args.config else [
        Path(r"D:\play2perfect\outputs\2026-12-01\11-31-22\.hydra\config.yaml"),  # 本机第 7 课的训练输出
        here.parent.parent / "shape_sorter" / "configs" / "l7_catch_shelf_resume" / "config.yaml",  # GitHub 包里
    ]
    cfg_path = next((p for p in candidates if p.exists()), None)
    if cfg_path is None:
        sys.exit(f"找不到 config.yaml，试过：{[str(p) for p in candidates]}；用 --config 指定")
    print(f"[ss7] 网络结构读自 {cfg_path}")
    params = yaml.safe_load(open(cfg_path, encoding="utf-8"))["agent"]["params"]
    obs_dim = 140
    model = ModelBuilder().load(params).build({
        "actions_num": 29, "input_shape": (obs_dim + 1,), "num_seqs": args.n, "value_size": 1,
        "normalize_value": params["config"].get("normalize_value", False), "normalize_input": True,
        "type": "extra_param", "coef_ids": torch.tensor(BLOCK_IDS), "coef_id_idx": obs_dim})
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = (ck[0] if 0 in ck else ck)["model"]
    model.load_state_dict(sd, strict=True)
    model.eval()

    g = torch.Generator().manual_seed(0)
    mean, var = sd["running_mean_std.running_mean"].float(), sd["running_mean_std.running_var"].float()
    obs = mean + args.scale * var.sqrt() * torch.randn(args.n, obs_dim, generator=g)
    print(f"[ss7] {args.n} 个观测 = 平均值 + {args.scale} x 标准差 x 随机数")

    def mu_for(block_id: float, steps: int) -> torch.Tensor:
        x = torch.cat([obs, torch.full((args.n, 1), block_id)], 1)
        h = [s.clone() for s in model.get_default_rnn_state()]
        with torch.no_grad():
            for _ in range(steps):
                r = model({"is_train": False, "prev_actions": None, "obs": x.clone(), "rnn_states": h})
                h = r["rnn_states"]
        return r["mus"].clamp(-1, 1)

    for steps in (1, 30):
        mus = {b: mu_for(b, steps) for b in BLOCK_IDS}
        lead = mus[0.0]
        print(f"\n[ss7] 连喂 {steps} 步：领头组 mu 在不同观测之间的标准差（平均到每一维）{lead.std(0).mean():.2f}")
        for k, b in enumerate(BLOCK_IDS[:-1]):
            d = (mus[b] - lead).abs()
            print(f"[ss7]   第 {k} 组（组号 {b:2.0f}）和领头组：|mu 差| 平均 {d.mean():.2f}"
                  f"（手臂 7 维 {d[:, :7].mean():.2f}，手指 22 维 {d[:, 7:].mean():.2f}）")
        print(f"[ss7]   领头组和自己（对照）：{(mu_for(0.0, steps) - lead).abs().max():.1e}")


if __name__ == "__main__":
    main()
