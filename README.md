# 灵巧手自定义任务：在 Play2Perfect 上微调

> **English summary.** Custom dexterous-manipulation tasks built on [Play2Perfect](https://github.com/kushal2000/play2perfect) (KUKA iiwa 14 + Sharpa hand, Isaac Lab), each finetuned from Play2Perfect's Stage-1 "play" policy. This is an unofficial extension, not affiliated with the Play2Perfect authors. It contains, for each task:
>
> - the task assets and their registration;
> - small opt-in patches to Play2Perfect's precise-assembly environment (all switches default off, verified bit-identical when off), plus an opt-in `player.sapg_block` switch for rl_games' player, so that evaluation and replay can use the SAPG leader block (the upstream player evaluates block 0 for all but one environment);
> - the evaluation scripts and all results;
> - the final policy;
> - a step-by-step tutorial in Chinese.
>
> | Task | Final success |
> |---|---|
> | **Hang tag:** hang a holed tag on a wall hook, release, back away | 90.9% (upstream default evaluation, i.e. SAPG block 0) |
> | **Shape sorter:** insert a square peg horizontally into a hole on one of three walls; uses symmetry-aware goals and a funnel curriculum | 96.6% (SAPG leader block; 92.4% with the upstream default) |

## 两个任务

### 任务一：[挂牌挂钩](hang_tag/README.md)

抓起一个带方孔的挂牌，套到墙上的挂钩上，松手、往后撤开，挂牌要稳稳挂在钩上。

<img src="lessons/hang_tag/figures/ht5_rollout_hang_tag_hole3_l8_seed1.png" width="720" alt="挂牌挂钩最终策略">

- **最终结果：** 撤离成功 **90.9%**。挂牌在钩上稳住 1 秒、手往后退开 12 cm 以上才算成功。
- **创新点：** 按"挂钩"这类任务重新设计撤离判据和奖励，开关都默认关闭：
    - 目标从"一个点"换成"钩上的一段"；
    - 要稳住 1 秒；
    - 按"往后退"的方向量撤离距离；
    - 奖励的软开关和封顶。
- **方法：** 用数据找出了一个奖励漏洞并修好；用干预实验区分症状和病因。

### 任务二：[形状配对](shape_sorter/README.md)

孔座随机贴在三面墙中的一面上，位置、高度也随机。手要把方柱水平插进去（每边间隙 1.5 mm，深 5 cm），再松手撤开。

<img src="lessons/shape_sorter/figures/ss6_film_R7_ep4500_leader.png" width="720" alt="形状配对最终策略">

- **最终结果：** 整个任务 **96.6%**（3 个随机种子，3070 局，用 SAPG 的领头组评估；用上游默认的评估方式是 92.4%，见下面"评估用的是 SAPG 的哪一组"）。
- **对称性：** 方柱有 8 个等价姿态，目标是一组姿态，不是一个姿态。
- **旋转角度的优化：** 按转角挑最近的等价目标，开局要转的角度中位数从 128° 降到 62°。不按关键点误差挑，因为 Play 的关键点共面，会把转 180° 当成很近。切换时有 10° 门槛，换目标不清零奖励记录，防止被刷分。
- **漏斗形引导：** 用孔口倒角（8 → 4 → 2 mm → 原来的孔）做课程学习，把稀疏的插入奖励变成连续奖励。
- **其他：**
    - 撤离门槛按插入后的物理下垂量来定；
    - 孔座在三面墙上随机出现；
    - 训练时的观测和评估保持一致。

## 基于哪个开源项目

**Play2Perfect**（MIT 许可证）

- 代码：https://github.com/kushal2000/play2perfect ，本项目基于提交 `f67ef45`（2026-11-10）
- 论文：Tyler Ga Wei Lum, Kushal Kedia, C. Karen Liu, Jeannette Bohg. *Play2Perfect: What Matters in Dexterous Play Pretraining for Precise Assembly?* arXiv:2606.26428, 2026
- 预训练策略：Hugging Face `Kushal20/play2perfect-checkpoints`

Play2Perfect 分两个阶段做强化学习：

1. **Play（预训练）**：让灵巧手和各种随机物体"玩"；
2. **微调**：在具体的精密装配任务上接着训。

本仓库的每个任务，都是第二阶段的一个新任务。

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
| 评估函数（两个任务的评估脚本都直接调用，评估规则和官方一致） | Play2Perfect `evaluation/eval_isaacsim.py` |
| 机器人模型：KUKA iiwa 14 + Sharpa 手的 URDF 和网格 | Play2Perfect `assets/urdf/kuka_sharpa_description/` |
| Stage-1 Play 预训练策略（两个任务微调的起点） | Play2Perfect 发布的检查点 |
| PPO / SAPG 训练算法、SAPG 训练配置 `PreciseAssemblySAPG.yaml` | [rl_games](https://github.com/Denys88/rl_games)（MIT，Play2Perfect 内置）、[SAPG](https://sapg-rl.github.io/) |
| 物理仿真 | NVIDIA Isaac Sim 5.1、Isaac Lab 2.3.2 |
| 两个任务第 1、2 课的物理检查、IK 可达性分析 | MuJoCo |

### 在开源代码上修改的部分（本仓库包含，标明出处）

| 文件 | 怎么来的 |
|---|---|
| `play2perfect_overlay/isaacsimenvs/cfg/task/HangTag.yaml`、`ShapeSorter.yaml` | 复制上游的 `PreciseAssembly.yaml`，分别改了 8 行和 11 处，每处都有注释 |
| `play2perfect_overlay/isaacsimenvs/tasks/{hang_tag,shape_sorter}/__init__.py` | 照上游 `precise_assembly` 的写法注册新任务 ID，环境类、配置类、训练配置都直接用上游的 |
| `play2perfect_overlay/evaluation/problems/{hang_tag,shape_sorter}/*.py` | 按上游 problem registry 的格式登记新物体和新任务（脚本生成） |
| `patches/01_register_tasks.patch` | 在上游的两个 `__init__.py` 里加 import，让两个新任务能被找到 |
| `patches/02_precise_assembly_env.patch` | 在上游 `precise_assembly_env.py` / `precise_assembly_env_cfg.py` 上加配置开关。**默认全关**，关着的时候走的就是上游原来的代码，两个任务各自验证过加补丁前后结果逐位相同。挂牌用到的开关见 [hang_tag/奖励函数与训练环境.md](hang_tag/奖励函数与训练环境.md)，形状配对用到的见 [shape_sorter/奖励函数与训练环境.md](shape_sorter/奖励函数与训练环境.md) |
| `patches/03_scene_utils.patch` | 上游 `scene_utils.py` 的两处改动：桌子 URDF 可以带多个碰撞体，取第一个当桌面（形状配对的"桌子 + 三面墙"需要）；先转换机器人 URDF、再转换物体（避开 Windows 上 URDF 导入器偶发卡死） |
| `patches/04_windows_fixes.patch` | Windows 兼容，可选：短文件名（避开 MAX_PATH 限制）；建符号链接失败时改用硬链接 |
| `patches/05_rl_games_player_sapg_block.patch` | 上游内置 rl_games 的 `common/player.py` 加一个设置 `player.sapg_block`：评估、回放时让所有环境都用 SAPG 的某一组（`5` = 领头组）。**默认关闭**，不设时和上游完全一样。为什么需要它，见下面的"评估用的是 SAPG 的哪一组" |
| `reference/isaacsimenvs/tasks/...` | 打好补丁 02、03 的完整文件，只供阅读 |
| `hang_tag/configs/`、`shape_sorter/configs/` | 每轮训练时 Hydra 自动存下的完整配置：任务 YAML 加上游的 `PreciseAssemblySAPG.yaml`，再加命令行改的几项 |

### 我自己做的部分（全部新写）

- **两个任务的设计和零件：** 各有一个"所有尺寸的唯一来源"（`lessons/hang_tag/hang_tag_design.py`、`lessons/shape_sorter/ss_design.py`），URDF 由脚本生成，放在 `play2perfect_overlay/assets/urdf/`。
- **每课的脚本：** 物理检查、登记任务、冒烟测试、评估和诊断、拍图（`lessons/hang_tag/ht*`、`lessons/shape_sorter/ss*`）。
- **全部实验结果：** 评估结果 JSON、每次评估的摘要、每次训练之前写下的预测（`lessons/*/logs/`）。
- **两份中文教程：** 挂牌 8 课、形状配对 7 课（`lessons/*/` 下的 `.md` 和 `.pdf`），每个数字都是实际跑出来的。
- **两个最终策略：** `checkpoints/`，用 `lessons/hang_tag/ht8_export_checkpoint.py` 从 131 MB 精简到 39 MB，评估结果和原始存档逐项相同。

## 仓库结构

```
├── README.md                       # 本文件：总览、来源、安装
├── LICENSE                         # MIT（本项目自己的代码）
├── THIRD_PARTY_NOTICES.md          # 上游许可证和来源
├── hang_tag/                       # 任务一：挂牌挂钩
│   ├── README.md                   #   任务说明、创新点、结果、训练/评估/回放命令
│   ├── 奖励函数与训练环境.md
│   └── configs/                    #   5 轮训练的完整配置
├── shape_sorter/                   # 任务二：形状配对
│   ├── README.md
│   ├── 奖励函数与训练环境.md
│   └── configs/                    #   10 轮训练的完整配置
├── checkpoints/
│   ├── hang_tag_l8_ep2000.pth      # 挂牌最终策略（39 MB）
│   └── shape_sorter_l7_ep4500.pth  # 形状配对最终策略（39 MB）
├── play2perfect_overlay/           # 新文件，按相对路径复制进 Play2Perfect 仓库（两个任务的 URDF、登记、配置、任务 ID）
├── patches/                        # 对上游文件的改动（git apply）
├── reference/                      # 打好补丁的完整文件，只供阅读
└── lessons/                        # 两个任务的教程、脚本、图、评估结果
    ├── _p2p_import.py、plot_training.py、view_robot_mujoco.py   # 两个任务共用的小工具
    ├── hang_tag/
    └── shape_sorter/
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
- **Play 预训练策略：** 由上游作者在 Hugging Face 发布，从原处下载来源最清楚。
- **Isaac Sim：** NVIDIA 的软件，有几十 GB，只能按 NVIDIA 的方式安装。

下面假设 Play2Perfect 在 `D:\play2perfect`，本仓库在 `D:\play2perfect-hang-tag`，用 PowerShell。只想回放的话，第 1 步可以跳过"下载 Play 预训练策略"那条命令。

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

**2. 加入两个新任务。**

```powershell
Copy-Item -Recurse -Force D:\play2perfect-hang-tag\play2perfect_overlay\* D:\play2perfect\
```

```powershell
git -C D:\play2perfect apply D:\play2perfect-hang-tag\patches\01_register_tasks.patch D:\play2perfect-hang-tag\patches\02_precise_assembly_env.patch D:\play2perfect-hang-tag\patches\03_scene_utils.patch D:\play2perfect-hang-tag\patches\05_rl_games_player_sapg_block.patch
```

在 Windows 上再加上第 4 个补丁：

```powershell
git -C D:\play2perfect apply D:\play2perfect-hang-tag\patches\04_windows_fixes.patch
```

**3. 关于路径。**

- `lessons/` 下的脚本里写死了 `D:\play2perfect`。Play2Perfect 放在别处的话，用编辑器在 `lessons/` 文件夹里把 `D:\play2perfect` 全部替换掉。`lessons` 文件夹本身放在哪都行。
- 在 Windows 上运行要设 `PYTHONUTF8=1`，各任务 README 里的命令已经带上了。
- 两个任务第 1、2 课有几个 MuJoCo 脚本（可达性、布局、预览）要用机器人的 MuJoCo 模型，先运行一次 `lessons\view_robot_mujoco.py --save` 生成。

**4. 各任务的训练、评估、回放命令**，见 [hang_tag/README.md](hang_tag/README.md) 和 [shape_sorter/README.md](shape_sorter/README.md)。

## 评估用的是 SAPG 的哪一组

Play2Perfect 用 SAPG 训练：3072 个环境分成 6 组，每组 512 个，共用一个网络，但每组有自己的"身份向量"（32 个数，接在观测后面送进网络）和自己的动作噪声大小。前 5 组是"跟随组"，带熵奖励，负责多探索；最后一组是"领头组"，没有熵奖励，还会拿跟随组的数据来训练。部署时该用的是领头组。

上游的评估和回放（`rl_games/common/player.py`）给每个环境分配的组号是 `linspace(50, 0, 环境数)`，而网络只认 50、40、30、20、10、0 这 6 个组号，对不上的一律退回第 0 组。结果 1024 个环境里，1023 个用的是**第 0 组**（探索最多的跟随组），只有最后 1 个是领头组。上游自带的 `eval_isaacsim.py` 和 `train.py --test` 都是这样。

- 补丁 05 加了 `player.sapg_block`：评估脚本里写 `--set agent.params.config.player.sapg_block=5`，`train.py --test` 里写 `+agent.params.config.player.sapg_block=5`（这是配置里原本没有的新键，Hydra 要求加 `+`）。启动时终端会打印 `[sapg_block] all N envs use SAPG block 5 (id 0.0)`。
- 形状配对的最终结果用领头组重新评过，见 [shape_sorter/README.md](shape_sorter/README.md)；评估时同样只用平均动作、不加噪声，两组的平均动作也不一样。
- 挂牌任务的 90.9% 是在发现这个问题之前评的，用的是第 0 组（也就是上游默认的评估方式），没有用领头组重评。

## 已知问题

- **Isaac Sim 偶发卡死。** 在这台 Windows 机器上，Isaac Sim 导入机器人 URDF 时偶尔会卡死：Kit 日志不再更新，一个 CPU 核一直满载。`patches/03` 降低了出现的概率，但评估时还是遇到过几次，结束进程重跑就好。
- **在线资源偶尔下载失败。** Isaac Lab 启动时要从 NVIDIA 服务器下载地面模型，网络不通时这一次评估会失败，重跑就好。
- **窗口回放要换图形接口。** 显卡驱动 610.88 下，打开 Isaac Sim 窗口要加 `'--kit_args=--/app/vulkan=false'`，改用 D3D12。
- **存档路径写错不会报错。** `train.py --test` 的 `--checkpoint` 文件不存在时，rl_games 会悄悄跳过加载，手一动不动。正常加载时，终端会打印一行 `=> loading checkpoint`。

## 致谢

感谢 Play2Perfect 的作者公开代码、机器人模型和预训练策略，本项目的一切都建立在它之上。也感谢 rl_games、SAPG、SimToolReal（Play 预训练的前身），以及 NVIDIA Isaac Sim / Isaac Lab。

## 许可证

本项目自己的代码和文档用 [MIT](LICENSE) 许可证。上游 Play2Perfect 和 rl_games 也是 MIT，许可证原文和来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
