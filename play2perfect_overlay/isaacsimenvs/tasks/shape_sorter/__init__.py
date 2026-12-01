"""[shape_sorter 课程] 方柱插墙任务的 gym 登记。
由 D:/robot_twin/play2perfect_lessons/shape_sorter/ss2_make_task.py 生成，不要手改。

和 Isaacsimenvs-PreciseAssembly-Direct-v0 用同一个环境类、同一个配置类、同一套训练超参数，
区别只在任务 YAML 换成了 cfg/task/ShapeSorter.yaml（problem = shape_sorter_square、桌子带三面墙、孔座随机贴墙）。
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym

_CFG_DIR = Path(__file__).resolve().parents[2] / "cfg"

gym.register(
    id="Isaacsimenvs-ShapeSorter-Direct-v0",
    entry_point="isaacsimenvs.tasks.precise_assembly.precise_assembly_env:PreciseAssemblyEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.precise_assembly.precise_assembly_env_cfg:PreciseAssemblyEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "ShapeSorter.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PreciseAssemblyPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PreciseAssemblySAPG.yaml"),
    },
)
