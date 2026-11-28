"""[hang_tag 课程] 挂牌挂钩任务的 gym 登记。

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
    id="Isaacsimenvs-HangTag-Direct-v0",
    entry_point="isaacsimenvs.tasks.precise_assembly.precise_assembly_env:PreciseAssemblyEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.precise_assembly.precise_assembly_env_cfg:PreciseAssemblyEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "HangTag.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PreciseAssemblyPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PreciseAssemblySAPG.yaml"),
    },
)
