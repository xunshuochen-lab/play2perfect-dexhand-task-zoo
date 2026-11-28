# 挂牌挂钩：在 Play2Perfect 上微调的一个灵巧手新任务

> **English summary.** A new dexterous-manipulation task: *pick up a tag with a square hole, hang it on a wall hook, release it and back the hand away.* It is built on [Play2Perfect](https://github.com/kushal2000/play2perfect) (KUKA iiwa 14 + Sharpa hand, Isaac Lab) and finetuned from Play2Perfect's Stage-1 "play" policy. This repository contains:
>
> - the new task assets and their registration;
> - small opt-in patches to Play2Perfect's precise-assembly environment, which add a hook-appropriate retract check and reward;
> - the evaluation and diagnosis scripts, with all evaluation results;
> - an 8-lesson tutorial in Chinese that documents every design decision and experiment.

![最终策略：抓起挂牌，套进挂钩，张开手往后、往上撤开，挂牌留在钩上](lessons/hang_tag/figures/ht5_rollout_hang_tag_hole3_l8_seed1.png)

**最终结果**（第 8 课第 2000 轮，3 cm 孔，1024 个回合的确定性评估）：

- 到挂好位 91.9%；
- 撤离成功 **90.9%**：挂牌在钩上稳住 1 秒，手沿挂钩往后退开 12 cm 以上；
- 挂上以后，98.9% 的回合都能成功撤离。

## 这是什么

一个灵巧手任务。机器人是 KUKA iiwa 14 机械臂加 Sharpa 五指手，要完成四步：

1. 从桌上抓起一个"挂牌"：一根手柄，头上一个带方孔的方框；
2. 把方孔套进墙板上伸出的方形挂钩；
3. 松手，把手往后撤开；
4. 挂牌要稳稳挂在钩上。

任务和零件是我自己设计的。训练从 Play2Perfect 公开的 Stage-1 Play 预训练策略出发，在 Isaac Sim 里用 SAPG 微调。

## 基于哪个开源项目

**Play2Perfect**（MIT 许可证）

- 代码：https://github.com/kushal2000/play2perfect ，本项目基于提交 `f67ef45`（2026-11-10）
- 论文：Tyler Ga Wei Lum, Kushal Kedia, C. Karen Liu, Jeannette Bohg. *Play2Perfect: What Matters in Dexterous Play Pretraining for Precise Assembly?* arXiv:2606.26428, 2026
- 预训练策略：Hugging Face `Kushal20/play2perfect-checkpoints`

Play2Perfect 分两个阶段做强化学习：

1. **Play（预训练）**：让灵巧手和各种随机物体"玩"；
2. **微调**：在具体的精密装配任务上接着训。

本项目就是第二阶段的一个新任务。

```bibtex
@misc{lum2026play2perfectmattersdexterousplay,
      title={Play2Perfect: What Matters in Dexterous Play Pretraining for Precise Assembly?},
      author={Tyler Ga Wei Lum and Kushal Kedia and C. Karen Liu and Jeannette Bohg},
      year={2026},
      eprint={2606.26428},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2606.26428},
}
```

## 哪些来自开源，哪些是我做的

### 直接使用的开源部分（本仓库不包含，从原处获取）

| 内容 | 来源 |
|---|---|
| 训练框架：Play 环境、精密装配环境（PreciseAssembly）、奖励 / 观测 / 终止条件、训练入口 `train.py` | Play2Perfect `isaacsimenvs/` |
| 评估函数。`ht4_zero_shot.py` 直接调用它们，评估规则和官方一致 | Play2Perfect `evaluation/eval_isaacsim.py` |
| 机器人模型：KUKA iiwa 14 + Sharpa 手的 URDF 和网格 | Play2Perfect `assets/urdf/kuka_sharpa_description/` |
| Stage-1 Play 预训练策略（微调的起点） | Play2Perfect 发布的检查点 |
| PPO / SAPG 训练算法、SAPG 训练配置 `PreciseAssemblySAPG.yaml` | [rl_games](https://github.com/Denys88/rl_games)（MIT，Play2Perfect 内置）、[SAPG](https://sapg-rl.github.io/) |
| 物理仿真 | NVIDIA Isaac Sim 5.1、Isaac Lab 2.3.2 |
| 第 1、2 课的物理检查和"手够不够得着"的计算 | MuJoCo |

### 在开源代码上修改的部分（本仓库包含，标明出处）

| 文件 | 怎么来的 |
|---|---|
| `play2perfect_overlay/isaacsimenvs/cfg/task/HangTag.yaml` | 复制上游的 `PreciseAssembly.yaml`，改了 8 行：任务名、挂钩位置的随机范围、初始位置噪声、资产路径 |
| `play2perfect_overlay/isaacsimenvs/tasks/hang_tag/__init__.py` | 照上游 `precise_assembly` 的写法，注册新任务 ID `Isaacsimenvs-HangTag-Direct-v0`。环境类、配置类、训练配置都直接用上游的 |
| `play2perfect_overlay/evaluation/problems/hang_tag/*.py` | 按上游 problem registry 的格式登记新物体和新任务，由 `ht2_register.py` 生成 |
| `patches/01_register_hang_tag.patch` | 在上游的两个 `__init__.py` 里加 import，让新任务能被找到 |
| `patches/02_retract_check_and_reward.patch` | 在上游 `precise_assembly_env.py` / `precise_assembly_env_cfg.py` 上加 7 个配置开关（见下面"创新点 3"）。**默认全关**，关着的时候走的就是上游原来的代码。第 8 课用同一个策略验证过：加补丁前后评估结果完全一样 |
| `reference/isaacsimenvs/tasks/precise_assembly/*.py` | 上游的两个环境文件，打好 `patches/02` 以后的完整版本，只供阅读 |
| `configs/*/config.yaml` | 每轮训练时 Hydra 自动存下的完整配置：`HangTag.yaml` 加上游的 `PreciseAssemblySAPG.yaml`，再加命令行改的几项 |
| `patches/03_windows_fixes.patch` | Windows 兼容，可选：短文件名（避开 MAX_PATH 限制）；建符号链接失败时改用硬链接；先转换机器人 URDF、再转换物体（避开这台机器上 URDF 导入器偶发卡死） |

### 我自己做的部分（全部新写）

- **任务设计和零件：**
  - `lessons/hang_tag/hang_tag_design.py`：所有尺寸的唯一来源；
  - `ht1_*`：生成 URDF，在 MuJoCo 里做物理检查；
  - `ht2_*`：目标位姿、布局、登记；
  - `ht3_*`：注册任务、冒烟测试。
- **三个零件的 URDF：** `play2perfect_overlay/assets/urdf/hang_tag/`（`ht1_make_parts.py` 生成）。
- **评估和诊断工具：** `ht4_zero_shot.py`、`ht5_after_training.py`、`ht6_compare_curves.py`、`lessons/plot_training.py`。
- **发布工具：** `ht8_export_checkpoint.py`。把 131 MB 的 rl_games 存档精简到约 40 MB，只留网络权重，回放和接着微调都够用。
- **全部实验结果：** `lessons/hang_tag/logs/`，包括评估结果 JSON、每次评估的摘要，以及每次训练之前写下的预测。
- **8 课中文教程：** `lessons/hang_tag/挂牌挂钩_自定义任务教程.md`（另有 `.pdf`）。每个数字都是实际跑出来的。
- **奖励函数与训练环境说明：** [docs/奖励函数与训练环境.md](docs/奖励函数与训练环境.md)。把整个奖励函数（上游部分加本项目改的撤离部分）和训练环境写在一处，不用读代码就能看懂策略在学什么。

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

### 3. 撤离阶段的重新设计（`patches/02`，开关默认全关）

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

这几个开关不是只为这个任务写死的：凡是接收件有一根"自由轴"的（挂钩、横杆、滑轨），都能用。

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

硬件和软件：RTX 5070（12 GB）、Windows 11、Isaac Sim 5.1、Isaac Lab 2.3.2，3072 个并行环境。

## 文件结构

```
play2perfect-hang-tag/
├── README.md
├── LICENSE                         # MIT（本项目自己的代码）
├── THIRD_PARTY_NOTICES.md          # 上游许可证和来源
├── play2perfect_overlay/           # 新文件，按相对路径复制进 Play2Perfect 仓库
│   ├── assets/urdf/hang_tag/       #   挂牌（4 cm / 3 cm 孔）、墙板 + 挂钩的 URDF
│   ├── evaluation/problems/hang_tag/
│   └── isaacsimenvs/{cfg/task/HangTag.yaml, tasks/hang_tag/__init__.py}
├── patches/                        # 对上游文件的改动（git apply）
│   ├── 01_register_hang_tag.patch
│   ├── 02_retract_check_and_reward.patch
│   └── 03_windows_fixes.patch      #   可选，只在 Windows 上需要
├── docs/
│   └── 奖励函数与训练环境.md         # 环境、完整奖励函数、撤离判据的演变，每项标明出处
├── configs/                        # 每轮训练 Hydra 存下的完整配置（环境 + 算法参数）
│   ├── README.md                   #   哪个文件夹对应哪一课、从哪个策略出发、结果
│   └── l5_hole4cm/ … l8_final/     #   config.yaml + overrides.yaml
├── reference/                      # 打好 patches/02 的完整环境文件，只供阅读
│   └── isaacsimenvs/tasks/precise_assembly/{precise_assembly_env.py, precise_assembly_env_cfg.py}
├── checkpoints/
│   └── hang_tag_l8_ep2000.pth      # 最终策略（第 8 课第 2000 轮，精简版 39 MB）
└── lessons/
    ├── _p2p_import.py              # 不启动 Isaac Sim，按路径加载仓库里的纯 Python 模块
    ├── plot_training.py            # 画训练曲线
    ├── view_robot_mujoco.py        # 把机器人 URDF 转成 MuJoCo（第 1、2 课用）
    ├── figures/                    # 训练曲线
    └── hang_tag/
        ├── 挂牌挂钩_自定义任务教程.md / .pdf
        ├── hang_tag_design.py      # 所有尺寸的唯一来源
        ├── ht1_* … ht6_*.py        # 每课的脚本
        ├── *_output.txt            # 脚本的输出（第 1–4 课）
        ├── figures/                # 教程里的图
        └── logs/                   # 评估结果 JSON、摘要、训练前的预测
```

## 怎么复现

**先看你想做什么，需要准备的东西不一样：**

| 想做什么 | 上游 Play2Perfect 代码 | Isaac Sim / Isaac Lab | Play 预训练策略 |
|---|---|---|---|
| 看教程、奖励说明、评估数据、回放图 | 不需要 | 不需要 | 不需要 |
| 在 Isaac Sim 里回放最终策略、重新评估 | 需要（环境、机器人模型、训练入口都在上游） | 需要 | 不需要，用本仓库 `checkpoints/` 里的 |
| 从头复现训练 | 需要 | 需要 | 需要（训练的起点） |

本仓库只放本项目自己的东西，以及对上游的改动。上游的代码、机器人模型、Play 预训练策略、Isaac Sim 都不放进来，原因：

- **上游代码：** 放进来就变成一个分叉版本，以后上游更新了合不回去。现在固定在提交 `f67ef45` 上，配上补丁就能精确还原。
- **Play 预训练策略：** 由上游作者在 Hugging Face 发布。从原处下载，来源最清楚，也不会和他们的更新脱节。
- **Isaac Sim：** NVIDIA 的软件，有几十 GB，只能按 NVIDIA 的方式安装。

下面假设 Play2Perfect 在 `D:\play2perfect`，本仓库在 `D:\play2perfect-hang-tag`，用 PowerShell。只想回放的话，第 1 步可以跳过"下载 Play 预训练策略"那条命令，第 4 步训练也可以跳过。

**1. 装 Play2Perfect，切到本项目用的版本，下载 Play 预训练策略。** 安装 Isaac Sim / Isaac Lab，按上游的 [docs/isaacsim_installation.md](https://github.com/kushal2000/play2perfect/blob/main/docs/isaacsim_installation.md) 做，环境是 `.venv_isaacsim`。

```powershell
git clone https://github.com/kushal2000/play2perfect D:\play2perfect
```

```powershell
git -C D:\play2perfect checkout f67ef457e0929c3d0a87f597fbdf8ce583b9432b
```

```powershell
Set-Location D:\play2perfect; & D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect\download_checkpoints.py --what play
```

**2. 加入新任务。**

```powershell
Copy-Item -Recurse -Force D:\play2perfect-hang-tag\play2perfect_overlay\* D:\play2perfect\
```

```powershell
git -C D:\play2perfect apply D:\play2perfect-hang-tag\patches\01_register_hang_tag.patch D:\play2perfect-hang-tag\patches\02_retract_check_and_reward.patch
```

在 Windows 上再加上第 3 个补丁：

```powershell
git -C D:\play2perfect apply D:\play2perfect-hang-tag\patches\03_windows_fixes.patch
```

**3. 关于路径。** 脚本里写死了 `D:\play2perfect`。如果 Play2Perfect 放在别处，要把下面这些文件里的 `D:\play2perfect` 全部替换掉：

- `lessons/_p2p_import.py`、`plot_training.py`、`view_robot_mujoco.py`
- `lessons/hang_tag/` 下的 `ht1_make_parts.py`、`ht2_layout.py`、`ht2_poses.py`、`ht2_register.py`、`ht3_make_task.py`、`ht3_smoke_test.py`、`ht4_zero_shot.py`、`ht5_after_training.py`、`ht6_compare_curves.py`

`lessons` 文件夹本身放在哪都行。另外两点：

- 在 Windows 上运行要设 `PYTHONUTF8=1`，下面的命令里已经带上了。
- 第 1、2 课的 MuJoCo 脚本要用机器人的 MuJoCo 模型，先运行一次 `lessons\view_robot_mujoco.py --save` 生成。

**4. 训练。** 3 cm 孔，三段接力，每段从上一段最后一个存档接着训。存档在 `D:\play2perfect\outputs\<日期>\<时间>\<name>\nn\` 下，每次训练最后一个存档的文件名里，`rew` 后面是两个下划线。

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

**5. 评估。** 按第 8 课的判据评估，1024 个回合，约 3 分钟：

```powershell
& D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect-hang-tag\lessons\hang_tag\ht4_zero_shot.py --variants wall --problem hang_tag_hole3 --retract_dist 0.12 --slide --back --hold 1 --checkpoint <存档> --tag my_eval
```

**6. 直接用训练好的策略。** `checkpoints/hang_tag_l8_ep2000.pth` 是第 8 课第 2000 轮的策略，已精简到 39 MB（只留网络权重，用 `ht8_export_checkpoint.py` 导出）。它和原始存档评估出来的结果一模一样。

在 Isaac Sim 窗口里回放（4 套桌子；后面几个 `env.precise_assembly.*` 参数要和训练时一样，回合才会在同样的时刻算成功、重开）：

```powershell
Set-Location D:\play2perfect; $env:PYTHONUTF8 = "1"; & D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect\isaacsimenvs\train.py --task Isaacsimenvs-HangTag-Direct-v0 --agent rl_games_sapg_cfg_entry_point --test --checkpoint D:\play2perfect-hang-tag\checkpoints\hang_tag_l8_ep2000.pth '--kit_args=--/app/vulkan=false' env.scene.num_envs=4 agent.params.config.player.deterministic=True env.precise_assembly.problem=hang_tag_hole3 env.precise_assembly.retract_distance_threshold=0.12 env.precise_assembly.retract_axis=y env.precise_assembly.retract_slide_min=-0.06 env.precise_assembly.retract_slide_max=0.03 env.precise_assembly.retract_back_along_axis=True env.precise_assembly.retract_hold_steps=60
```

评估（1024 个回合，约 3 分钟，结果存到 `lessons\hang_tag\logs\`）：

```powershell
& D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect-hang-tag\lessons\hang_tag\ht4_zero_shot.py --variants wall --problem hang_tag_hole3 --retract_dist 0.12 --slide --back --hold 1 --checkpoint D:\play2perfect-hang-tag\checkpoints\hang_tag_l8_ep2000.pth --tag final
```

拍一组关键时刻的图（约 1 分钟，存到 `lessons\hang_tag\figures\`）：

```powershell
& D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect-hang-tag\lessons\hang_tag\ht4_zero_shot.py --film --problem hang_tag_hole3 --retract_dist 0.12 --slide --back --hold 1 --checkpoint D:\play2perfect-hang-tag\checkpoints\hang_tag_l8_ep2000.pth --tag final_seed1 --seed 1
```

## 已知问题

- **Isaac Sim 偶发卡死。** 在这台 Windows 机器上，Isaac Sim 导入机器人 URDF 时偶尔会卡死：Kit 日志不再更新，一个 CPU 核一直满载。`patches/03` 降低了出现的概率，但评估时还是遇到过一次，结束进程重跑就好。
- **窗口回放要换图形接口。** 显卡驱动 610.88 下，打开 Isaac Sim 窗口要加 `'--kit_args=--/app/vulkan=false'`，改用 D3D12。
- **存档路径写错不会报错。** `train.py --test` 的 `--checkpoint` 文件不存在时，rl_games 会悄悄跳过加载，手一动不动。正常加载时，终端会打印一行 `=> loading checkpoint`。

## 致谢

感谢 Play2Perfect 的作者公开代码、机器人模型和预训练策略，本项目的一切都建立在它之上。也感谢 rl_games、SAPG、SimToolReal（Play 预训练的前身），以及 NVIDIA Isaac Sim / Isaac Lab。

## 许可证

本项目自己的代码和文档用 [MIT](LICENSE) 许可证。上游 Play2Perfect 和 rl_games 也是 MIT，许可证原文和来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
