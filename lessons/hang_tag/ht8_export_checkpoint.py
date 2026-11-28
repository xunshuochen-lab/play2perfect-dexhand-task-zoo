"""挂牌挂钩 · 第 8 课（发布用）：把 rl_games 的存档精简成只含网络权重的版本。

rl_games 每个存档约 131 MB，超过 GitHub 单个文件 100 MB 的上限。里面大部分是训练接着跑才要的东西：
优化器状态（约 63 MB）、LSTM 状态和上一步的观测（约 29 MB）。回放（train.py --test）和
"从它出发再微调"（--checkpoint_load_mode weights）只用到：
    model               策略网络和价值网络（含观测归一化），约 31 MB
    assymetric_vf_nets  训练用的中心价值网络（SAPG 的非对称 critic），约 8 MB
    scaler、central_val_stats、epoch、frame、last_mean_rewards   几个很小的数
精简后约 40 MB。注意：精简版不能用 --checkpoint_load_mode resume 原样续训（没有优化器状态）。

运行（Isaac Sim 环境的 Python，只用 CPU，几秒钟）：
    & D:\\play2perfect\\.venv_isaacsim\\Scripts\\python.exe D:\\robot_twin\\play2perfect_lessons\\hang_tag\\ht8_export_checkpoint.py <输入.pth> <输出.pth>
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

KEEP = ("model", "assymetric_vf_nets", "scaler", "central_val_stats", "epoch", "frame", "last_mean_rewards")


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    ck = torch.load(src, map_location="cpu", weights_only=False)
    ranked = isinstance(ck, dict) and 0 in ck  # rl_games 多卡格式：{0: {...}}
    inner = ck[0] if ranked else ck
    slim = {k: inner[k] for k in KEEP if k in inner}
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({0: slim} if ranked else slim, dst)
    print(f"{src.name}: {src.stat().st_size / 1e6:.1f} MB -> {dst.name}: {dst.stat().st_size / 1e6:.1f} MB，"
          f"保留 {', '.join(slim)}；epoch {inner.get('epoch')}")


if __name__ == "__main__":
    main()
