# 每轮训练的完整配置

每次训练开始时，Hydra 都会把实际生效的全部配置存到 `outputs\<日期>\<时间>\.hydra\` 下。这里原样复制了每轮的两个文件：

- `config.yaml`：完整配置。`env:` 是训练环境（任务、奖励系数、撤离判据、随机扰动……），`agent:` 是 SAPG 算法参数。
- `overrides.yaml`：这一轮在命令行上改了哪几项，其余的都来自 `HangTag.yaml` 和上游的 `PreciseAssemblySAPG.yaml`。

| 文件夹 | 教程 | 从哪个策略出发 | 轮数 / 用时 | 到挂好位 | 撤离成功（当时的判据） |
|---|---|---|---|---|---|
| `l5_hole4cm/` | 第 5 课：4 cm 孔 | Play 预训练策略 | 2000 / 约 66 分钟 | 88.3% | 65.9%（指尖 10 cm + 点误差） |
| `l6_hole3cm/` | 第 6 课：3 cm 孔 | Play 预训练策略 | 2000 / 约 59 分钟 | 92.6% | 75.1%（同上） |
| `l7_round1_retract20/` | 第 7 课第一轮：判据改成 20 cm | 第 6 课第 2000 轮 | 2000 / 约 61 分钟 | 93.8% | 71.5%（指尖 20 cm + 点误差） |
| `l7_round2_reward_cap/` | 第 7 课第二轮：引导奖励封顶 | 第 6 课第 2000 轮 | 3000 / 约 70 分钟 | 95.0% | 80.3%（同上） |
| `l8_final/` | 第 8 课：钩上一段 + 稳住 1 秒 + 往后退 | 第 7 课第二轮第 3000 轮 | 2000 / 约 66 分钟 | 91.9% | **90.9%**（往后退 12 cm + 钩上一段 + 1 秒） |

**最终策略 `checkpoints/hang_tag_l8_ep2000.pth` 的来路**，一路接着训下来：

Play 预训练策略 → `l6_hole3cm` → `l7_round2_reward_cap` → `l8_final`

第 5 课（4 cm 孔）和第 7 课第一轮不在这条链上。它们是对照实验，留着是为了能复现教程里的对比。

**有三个参数不是 Hydra 配置**，所以不在这些文件里，是写在训练命令里的：

- `--checkpoint <从哪个策略出发>`
- `--checkpoint_load_mode weights`：只加载网络权重，轮数和优化器从头开始
- `--headless`

完整的训练命令见 [挂牌挂钩任务的 README](../README.md#训练评估回放)。

**几个容易看漏的地方：**

- 撤离判据和奖励的配置项（`retract_*`）在 `config.yaml` 的 `env: precise_assembly:` 下面。第 8 课用的 5 个新配置项（`retract_axis` 等）需要先打 `patches/02_precise_assembly_env.patch`，否则上游代码不认识它们。
- 第 5、6 课只用了上游原有的配置项，没用到补丁里的任何开关。
- 每个 `config.yaml` 里 `env.scene.num_envs` 都是 3072，`agent.params.config.expl_coef_block_size` 都是 512（6 组 × 512）。
