# 打好补丁后的完整文件（只供阅读）

`isaacsimenvs/tasks/precise_assembly/` 下面这两个文件，就是 Play2Perfect 上游的同名文件打上 `patches/02_retract_check_and_reward.patch` 之后的样子：

- `precise_assembly_env.py`：精密装配环境。撤离判据在 `_get_dones`，撤离奖励在 `_get_rewards`，新加的 3 个函数 `_retract_axis_w`、`_retract_object_err`、`_retract_hand_dist` 在 `_get_dones` 前面。所有改动的地方都有 `local patch (hang_tag lesson 7/8)` 注释。
- `precise_assembly_env_cfg.py`：它的配置。新加的配置项在 `PreciseAssemblyCfg` 里，紧跟在 `retract_success_tolerance` 后面。

放在这里只是为了在 GitHub 上直接阅读。**安装时请用补丁**，不要用这两个文件覆盖上游，原因有两个：

1. 补丁只改那几十行，上游以后更新了别的地方，补丁大多还能打上；整个文件覆盖会把上游的更新冲掉。
2. 这两个文件是基于上游提交 `f67ef45` 改的，换了上游版本就不一定对得上。

这两个文件的原作者是 Play2Perfect 的作者（MIT 许可证，见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)），本项目只加了补丁里的那部分。

奖励和判据的完整说明见 [docs/奖励函数与训练环境.md](../docs/奖励函数与训练环境.md)。
