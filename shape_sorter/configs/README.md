# 形状配对：每轮训练的完整配置

每次训练开始时，Hydra 都会把实际生效的全部配置存到 `outputs\<日期>\<时间>\.hydra\` 下。这里原样复制了每轮的两个文件：

- `config.yaml`：完整配置。`env:` 是训练环境（任务、孔、奖励系数、对称目标、随机扰动……），`agent:` 是 SAPG 算法参数。
- `overrides.yaml`：这一轮在命令行上改了哪几项，其余的都来自 `ShapeSorter.yaml` 和上游的 `PreciseAssemblySAPG.yaml`。

## 最终策略是怎么一路训出来的

每一段从上一段的某个存档接着训（`--checkpoint_load_mode weights`，最后一段用 `resume`）。"成功率"一列是整个任务的成功率（插好、松手、撤开、保持 1 秒），按 8 个等价目标、确定性动作评。没有特别注明的，都是上游默认的评估方式，实际用的是 SAPG 第 0 组；最后两段另外用领头组补评过（见[总 README](../../README.md#评估用的是-sapg-的哪一组)）。

| 文件夹 | 教程 | 从哪个存档出发 | 孔 | 这一段改了什么 | 轮数 | 结果 |
|---|---|---|---|---|---|---|
| `l5_B_ch8_sym8/` | 第 5 课 B 组 | Play 预训练策略 | 8 mm 漏斗 | 8 个等价目标 | 1000 | 漏斗孔上 4.4% |
| `l6_r1_ch8_lownoise/` | 第 6 课第 1 轮 | B 组第 1000 轮 | 8 mm 漏斗 | 观测噪声 1 cm → 2 mm、5° → 2°，目标偏差关掉 | 868（中途断了，用第 800 轮） | 漏斗孔上 27.1% |
| `l6_r1b_ch8/` | 第 6 课第 1 轮（续） | 第 1 轮第 800 轮 | 8 mm 漏斗 | 接着训 | 1500 | 漏斗孔上 62.5%；原来的孔 16.7% |
| `l6_r2_ch4/` | 第 6 课第 2 轮 | 第 1 轮（续）第 1500 轮 | 4 mm 漏斗 | 漏斗变小 | 1500 | 原来的孔 22.3% |
| `l6_r3_ch2_lateral/` | 第 6 课第 3 轮 | 第 2 轮第 1125 轮 | 2 mm 漏斗 | 漏斗变小；加横向对准奖励 | 1500 | 原来的孔 36.1%（第 1125 轮） |
| `l6_r4_original_clean/` | 第 6 课第 4 轮 | 第 3 轮第 1125 轮 | 原来的孔 | 观测噪声、延迟全关 | 2000 | 74.8% |
| `l6_r5_original_clean/` | 第 6 课第 5 轮 | 第 4 轮第 2000 轮 | 原来的孔 | 接着训 | 2000 | 80.5%（3 个种子，SAPG 第 0 组）；领头组 94.6% |
| `l7_catch_shelf_resume/` | 第 7 课 | 第 5 轮第 2000 轮（resume） | 原来的孔 | x− 侧墙边加托板 | 第 2001–6000 轮，约 2 小时 14 分 | **第 4500 轮：领头组 96.6%**（3 个种子）= 最终策略；第 0 组 92.4% |

**对照组**（不在这条链上，留着是为了能复现教程里的对比）：

| 文件夹 | 教程 | 做了什么 | 结果 |
|---|---|---|---|
| `l5_B0_original_hole/` | 第 5 课 | 从 Play 出发，直接在原来的孔上训 1000 轮 | 到预插位 92%，插好约 1%：插入学不会，所以改做漏斗课程 |
| `l5_A_ch8_sym1/` | 第 5 课 A 组 | 和 B 组一样，只是关掉对称目标（`goal_symmetries=[]`） | 漏斗孔上 2.6%（B 组 4.4%）；侧墙差别最大 |

**有几个参数不是 Hydra 配置**，所以不在这些文件里，写在训练命令里（教程第 5–7 课）：

- `--checkpoint <从哪个存档出发>`
- `--checkpoint_load_mode weights`；第 7 课是 `resume`，连优化器、轮数、学习率一起接上，`max_epochs` 写总轮数 6000
- `--headless`

**几个容易看漏的地方：**

- 孔的版本看 `env.precise_assembly.problem`：`shape_sorter_square_ch8` / `_ch4` / `_ch2` 带漏斗，`shape_sorter_square`（`ShapeSorter.yaml` 的默认值，overrides 里不出现）是原来的孔。
- 第 7 课的场地看 `env.assets.table_urdf`：`table_three_walls_catch_xm` 是加了托板的。
- `goal_symmetries`、`hole_slots`、`retract_hold_steps` 等需要先打 `patches/02_precise_assembly_env.patch`，桌子带墙要打 `03_scene_utils.patch`，否则上游代码不认识。
- 每个 `config.yaml` 里 `env.scene.num_envs` 都是 3072，`agent.params.config.expl_coef_block_size` 都是 512。
