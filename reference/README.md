# 打好补丁后的完整文件（只供阅读）

下面三个文件，就是 Play2Perfect 上游的同名文件打上本仓库补丁之后的样子：

| 文件 | 对应补丁 | 看什么 |
|---|---|---|
| `isaacsimenvs/tasks/precise_assembly/precise_assembly_env.py` | `patches/02_precise_assembly_env.patch` | 精密装配环境。挂牌任务的撤离判据和奖励（`_get_dones`、`_get_rewards`、`_retract_*`）；形状配对的孔座位置（`hole_slots`）、对称目标（`_update_symmetric_goal`）、横向对准奖励（`_insertion_lateral*`） |
| `isaacsimenvs/tasks/precise_assembly/precise_assembly_env_cfg.py` | 同上 | 所有新配置项都在 `PreciseAssemblyCfg` 里，每项上面有注释 |
| `isaacsimenvs/tasks/play/utils/scene_utils.py` | `patches/03_scene_utils.patch` | `_urdf_box_size`：桌子 URDF 可以带多个碰撞体；`setup_scene`：先转换机器人、再转换物体 |

所有改动的地方都有 `local patch` 注释，写明是哪个任务、第几课加的。

补丁 04（Windows 兼容）和补丁 05（`rl_games/rl_games/common/player.py` 的 `player.sapg_block`，只有 9 行）改动很小，这里没有放完整文件，直接看补丁即可。

放在这里只是为了在 GitHub 上直接阅读。**安装时请用补丁**，不要用这几个文件覆盖上游，原因有两个：

1. 补丁只改那几十行，上游以后更新了别的地方，补丁大多还能打上；整个文件覆盖会把上游的更新冲掉。
2. 这几个文件是基于上游提交 `f67ef45` 改的，换了上游版本就不一定对得上。

这些文件的原作者是 Play2Perfect 的作者（MIT 许可证，见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)），本项目只加了补丁里的那部分。

各任务的奖励和判据说明见 [hang_tag/奖励函数与训练环境.md](../hang_tag/奖励函数与训练环境.md) 和 [shape_sorter/奖励函数与训练环境.md](../shape_sorter/奖励函数与训练环境.md)。
