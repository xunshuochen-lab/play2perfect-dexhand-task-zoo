# 任务一：挂牌挂钩

> **English.** Pick up a tag with a square hole, hang it on a wall hook, release it and back the hand away. Finetuned from Play2Perfect's Stage-1 play policy. Final policy: 90.9% full-task success (hung on the hook, stable for 1 s, hand backed off ≥ 12 cm).

![最终策略：抓起挂牌，套进挂钩，张开手往后、往上撤开，挂牌留在钩上](../lessons/hang_tag/figures/ht5_rollout_hang_tag_hole3_l8_seed1.png)

**最终结果**（第 8 课第 2000 轮，3 cm 孔，1024 个回合的确定性评估）：

- 到挂好位 91.9%；
- 撤离成功 **90.9%**：挂牌在钩上稳住 1 秒，手沿挂钩往后退开 12 cm 以上；
- 挂上以后，98.9% 的回合都能成功撤离。

这些数是用上游默认的评估方式评的，实际用的是 SAPG 的第 0 组（探索最多的跟随组），不是领头组，原因见[总 README](../README.md#评估用的是-sapg-的哪一组)。挂牌任务没有用领头组重评；形状配对重评后，领头组比第 0 组高 3 个点左右。

策略：[`../checkpoints/hang_tag_l8_ep2000.pth`](../checkpoints/hang_tag_l8_ep2000.pth)（精简版 39 MB）。
完整教程（8 课）：[`../lessons/hang_tag/挂牌挂钩_自定义任务教程.md`](../lessons/hang_tag/挂牌挂钩_自定义任务教程.md)（另有 `.pdf`）。

## 这是什么

机器人是 KUKA iiwa 14 机械臂加 Sharpa 五指手，要完成四步：

1. 从桌上抓起一个"挂牌"：一根手柄，头上一个带方孔的方框；
2. 把方孔套进墙板上伸出的方形挂钩；
3. 松手，把手往后撤开；
4. 挂牌要稳稳挂在钩上。

## 新任务和创新点

### 1. 新任务：挂牌挂钩

Play2Perfect 自带的 6 个任务都是"插进去"：销子插孔、梁插槽、拧螺丝、叉子插架子、插头插插座。挂牌挂钩是"挂上去"。

**零件。**

- 挂牌：手柄 15 × 2.5 × 2 cm，加一个 6 × 8 × 2 cm 的方框。方孔第 1–5 课是 4 × 4 cm，第 6 课起改成 3 × 3 cm。
- 墙板：12 × 2 × 40 cm，伸出一根 2 × 2 × 12 cm 的方挂钩。

尺寸、质量、惯量和两个目标位姿，全部从 `hang_tag_design.py` 这一个文件算出来。

**流程**分三段：

1. 先到预挂位：孔对准挂钩轴线，停在钩尖前 6 cm；
2. 再到挂好位：沿挂钩往里 11 cm，方框上梁压在钩顶上；
3. 最后松手撤离。

**动手训练之前，先在 MuJoCo 里检查两件事：**

- 放手以后，挂牌会不会自己挂正、会不会卡住。为此去掉了原先设计的 V 形槽。
- 每回合开局时，手会不会插进墙里。据此重新设计了挂钩位置的随机范围。

**和装配任务最大的物理区别：** 竖直方向，重力会把方框压在钩顶上；**沿挂钩方向却是自由的**，松手时挂牌停在哪，就一直停在哪。

### 2. 从零样本到微调的完整流程和诊断

- **零样本评估，加一个"隐形墙"对照实验。** 墙和挂钩看得见但没有碰撞时，Play 策略到挂好位的比例是 92.9%；换成真墙只有 47.4%。所以难点在接触，不在够不着。
- **每个回合都记录卡在哪一步、挂牌相对挂钩在哪**（挂钩下面 / 已穿进 / 钩尖前……），微调前后可以对比。
- **难度递进：** 4 cm 孔 → 3 cm 孔，间隙减半。

### 3. 撤离阶段的重新设计（`patches/02` 里的开关，默认全关）

上游的撤离设计在装配任务里是合理的：

- 判据：指尖离物体够远，加上物体离目标点 ≤ 7.5 mm，某一步满足就算成功；
- 引导奖励：指尖距离 × 物体在不在位。

用到挂钩上就出了问题。下表每一行都是先用数据找出来，再改掉的：

| 问题（怎么发现的） | 改法 | 配置项 |
|---|---|---|
| 物体差一点没到位时，引导奖励一下变成 0（奖励"悬崖"） | 软开关：超出门槛越多，奖励越少 | `retract_reward_gate_soft` |
| **奖励漏洞**：距离没封顶，策略学会把手甩到 1.5 m 外刷奖励（第 7 课第一轮） | 距离封顶 | `retract_reward_max_dist` |
| 失败的回合里，挂牌其实都挂在钩上，只是沿挂钩差 7 mm：**"一个点"的目标不适合挂钩** | 目标从一个点换成钩上的一段：沿挂钩 −6 ~ +3 cm 不算误差，其余方向和角度照量 | `retract_axis`、`retract_slide_min`、`retract_slide_max` |
| 成功只看一瞬间，挂牌晃着"路过"目标也算 | 条件要连续保持 1 秒 | `retract_hold_steps` |
| 撤离只认距离不认方向，99% 的回合手是往下滑出去的 | 撤离距离和引导奖励都改成"沿挂钩往后退了多远"。相对挂牌量，攥着挂牌往后拖不算 | `retract_back_along_axis` |

这几个开关不是只为这个任务写死的：凡是接收件有一根"自由轴"的（挂钩、横杆、滑轨），都能用。第二个任务（形状配对）就复用了其中的 `retract_hold_steps`。

完整的奖励函数和训练环境见 [奖励函数与训练环境.md](奖励函数与训练环境.md)。

### 4. 方法上的几个结论（教程里有完整数据）

- **先算奖励的上限，再上训练。** 每个状态最多能拿多少奖励，要在训练前算清楚（第 7 课）。
- **症状不是病因。** 堵住"甩手"这个漏洞以后，失败一个都没少，是一次干预实验（第 7 课）。
- **只看一瞬间的判据会多算成功。** 80.3%，对比要求稳住以后的 70.9%（第 7 课）。
- **判据要跟着任务走。** 同一个策略，按"一个点"判是 80.3%，按"挂在钩上 + 稳住 1 秒"判是 94.9%（第 8 课）。

## 结果

都是真墙，每次评估 1024 个回合，去掉开局不稳定的，有效约 945 个。每一课的"撤离成功"判据不一样，列在最后一列。

| 阶段 | 起点 | 训练 | 到挂好位 | 撤离成功 | 撤离判据 |
|---|---|---|---|---|---|
| 第 4 课：零样本（4 cm 孔） | Play 预训练 | 不训练 | 47.4% | 0% | 指尖 > 10 cm + 点误差 ≤ 7.5 mm |
| 第 5 课（4 cm 孔） | Play 预训练 | 2000 轮，约 66 分钟 | 88.3% | 65.9% | 同上 |
| 第 6 课（3 cm 孔） | Play 预训练 | 2000 轮，约 59 分钟 | 92.6% | 75.1% | 同上 |
| 第 7 课第一轮 | 第 6 课 | 2000 轮，约 61 分钟 | 93.8% | 71.5% | 指尖 > 20 cm + 点误差 |
| 第 7 课第二轮 | 第 6 课 | 3000 轮，约 70 分钟 | 95.0% | 80.3% | 同上 |
| 第 7 课第二轮，按"挂在钩上 + 稳住"重评 | — | — | 95.0% | 94.9% | 指尖 > 20 cm + 钩上一段 + 1 秒 |
| 第 7 课第二轮，按第 8 课完整判据重评 | — | — | 95.1% | 0.0% | 往后退 > 12 cm + 钩上一段 + 1 秒 |
| **第 8 课（最终）** | 第 7 课第二轮 | 2000 轮，约 66 分钟 | **91.9%** | **90.9%** | 往后退 > 12 cm + 钩上一段 + 1 秒 |

第 8 课的几个细节：

- **学得很快。** 训到第 125 轮，撤离成功就有 92.3%，之后一直在 91–93% 之间。
- **撤法变了。** 撤离时"手腕往下挪的比往后挪的多"的回合，从 99.1% 降到 0%。现在是张开手，往后、往上撤，用时 2.1 s，含 1 秒"稳住"。
- **代价是到挂好位少了一点。** 从 95.1% 降到 91.9%，多出来的是挂牌没推到子目标 2 的 15 mm 门槛。
- 完整数据见教程 8.7 节和 `lessons/hang_tag/logs/ht8_after_training.txt`。

## 本任务的文件

| 位置 | 内容 |
|---|---|
| `lessons/hang_tag/` | 8 课教程（md + pdf）、`hang_tag_design.py`（所有尺寸的唯一来源）、`ht1_*` … `ht8_*` 每课的脚本、图、评估结果 |
| `play2perfect_overlay/assets/urdf/hang_tag/` | 挂牌（4 cm / 3 cm 孔）、墙板 + 挂钩的 URDF（`ht1_make_parts.py` 生成） |
| `play2perfect_overlay/evaluation/problems/hang_tag/` | 登记物体和两个目标位姿（`ht2_register.py` 生成） |
| `play2perfect_overlay/isaacsimenvs/cfg/task/HangTag.yaml` | 任务配置：复制上游 `PreciseAssembly.yaml`，改了 8 行 |
| `play2perfect_overlay/isaacsimenvs/tasks/hang_tag/` | 注册任务 ID `Isaacsimenvs-HangTag-Direct-v0` |
| [`奖励函数与训练环境.md`](奖励函数与训练环境.md) | 环境、完整奖励函数、撤离判据的演变 |
| [`configs/`](configs/README.md) | 5 轮训练的完整配置 |
| `../checkpoints/hang_tag_l8_ep2000.pth` | 最终策略 |

## 训练、评估、回放

先按[总 README](../README.md#怎么复现) 装好 Play2Perfect、复制新文件、打补丁。下面的命令假设 Play2Perfect 在 `D:\play2perfect`，本仓库在 `D:\play2perfect-hang-tag`。

**训练。** 3 cm 孔，三段接力，每段从上一段最后一个存档接着训。存档在 `D:\play2perfect\outputs\<日期>\<时间>\<name>\nn\` 下。每次训练最后一个存档的文件名里，`rew` 后面是两个下划线。

第 6 课：从 Play 预训练策略出发，2000 轮：

```powershell
Set-Location D:\play2perfect; $env:PYTHONUTF8 = "1"; & D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect\isaacsimenvs\train.py --task Isaacsimenvs-HangTag-Direct-v0 --agent rl_games_sapg_cfg_entry_point --checkpoint D:\play2perfect\pretrained_policy\model.pth --checkpoint_load_mode weights --headless env.precise_assembly.problem=hang_tag_hole3 env.scene.num_envs=3072 agent.params.config.expl_coef_block_size=512 agent.params.config.minibatch_size=24576 agent.params.config.central_value_config.minibatch_size=24576 agent.params.config.save_frequency=250 agent.params.config.max_epochs=2000 agent.params.config.name=0_finetune_hangtag_hole3
```

第 7 课第二轮：从第 6 课第 2000 轮出发，3000 轮。把 `<第 6 课存档>` 换成上一步最后一个存档的完整路径：

```powershell
Set-Location D:\play2perfect; $env:PYTHONUTF8 = "1"; & D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect\isaacsimenvs\train.py --task Isaacsimenvs-HangTag-Direct-v0 --agent rl_games_sapg_cfg_entry_point --checkpoint <第 6 课存档> --checkpoint_load_mode weights --headless env.precise_assembly.problem=hang_tag_hole3 env.precise_assembly.retract_distance_threshold=0.2 env.precise_assembly.retract_reward_scale=50.0 env.precise_assembly.retract_reward_gate_soft=0.005 env.precise_assembly.retract_reward_max_dist=0.2 env.scene.num_envs=3072 agent.params.config.expl_coef_block_size=512 agent.params.config.minibatch_size=24576 agent.params.config.central_value_config.minibatch_size=24576 agent.params.config.save_frequency=125 agent.params.config.max_epochs=3000 agent.params.config.name=0_finetune_hangtag_retract20_cap
```

第 8 课：从第 7 课第二轮第 3000 轮出发，2000 轮：

```powershell
Set-Location D:\play2perfect; $env:PYTHONUTF8 = "1"; & D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect\isaacsimenvs\train.py --task Isaacsimenvs-HangTag-Direct-v0 --agent rl_games_sapg_cfg_entry_point --checkpoint <第 7 课第二轮存档> --checkpoint_load_mode weights --headless env.precise_assembly.problem=hang_tag_hole3 env.precise_assembly.retract_distance_threshold=0.12 env.precise_assembly.retract_reward_scale=50.0 env.precise_assembly.retract_reward_gate_soft=0.005 env.precise_assembly.retract_reward_max_dist=0.12 env.precise_assembly.retract_axis=y env.precise_assembly.retract_slide_min=-0.06 env.precise_assembly.retract_slide_max=0.03 env.precise_assembly.retract_back_along_axis=True env.precise_assembly.retract_hold_steps=60 env.scene.num_envs=3072 agent.params.config.expl_coef_block_size=512 agent.params.config.minibatch_size=24576 agent.params.config.central_value_config.minibatch_size=24576 agent.params.config.save_frequency=125 agent.params.config.max_epochs=2000 agent.params.config.name=0_finetune_hangtag_l8
```

**直接用训练好的策略。** `checkpoints/hang_tag_l8_ep2000.pth` 是第 8 课第 2000 轮的策略，只留了网络权重，用 `ht8_export_checkpoint.py` 导出。它和原始存档评估出来的结果一模一样。

在 Isaac Sim 窗口里回放（4 套桌子；后面几个 `env.precise_assembly.*` 参数要和训练时一样，回合才会在同样的时刻算成功、重开）：

```powershell
Set-Location D:\play2perfect; $env:PYTHONUTF8 = "1"; & D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect\isaacsimenvs\train.py --task Isaacsimenvs-HangTag-Direct-v0 --agent rl_games_sapg_cfg_entry_point --test --checkpoint D:\play2perfect-hang-tag\checkpoints\hang_tag_l8_ep2000.pth '--kit_args=--/app/vulkan=false' env.scene.num_envs=4 agent.params.config.player.deterministic=True env.precise_assembly.problem=hang_tag_hole3 env.precise_assembly.retract_distance_threshold=0.12 env.precise_assembly.retract_axis=y env.precise_assembly.retract_slide_min=-0.06 env.precise_assembly.retract_slide_max=0.03 env.precise_assembly.retract_back_along_axis=True env.precise_assembly.retract_hold_steps=60
```

想让 4 套桌子都用 SAPG 的领头组，在命令末尾加 `+agent.params.config.player.sapg_block=5`（要先打补丁 05）。不加的话，前 3 套是第 0 组，只有最后 1 套是领头组。

评估（1024 个回合，约 3 分钟，结果存到 `lessons\hang_tag\logs\`）：

```powershell
& D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect-hang-tag\lessons\hang_tag\ht4_zero_shot.py --variants wall --problem hang_tag_hole3 --retract_dist 0.12 --slide --back --hold 1 --checkpoint D:\play2perfect-hang-tag\checkpoints\hang_tag_l8_ep2000.pth --tag final
```

拍一组关键时刻的图（约 1 分钟，存到 `lessons\hang_tag\figures\`）：

```powershell
& D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect-hang-tag\lessons\hang_tag\ht4_zero_shot.py --film --problem hang_tag_hole3 --retract_dist 0.12 --slide --back --hold 1 --checkpoint D:\play2perfect-hang-tag\checkpoints\hang_tag_l8_ep2000.pth --tag final_seed1 --seed 1
```
