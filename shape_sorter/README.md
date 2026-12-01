# 任务二：形状配对——把方柱水平插进墙上的方孔

> **English.** The plaque with a square hole is placed at random on one of three walls (the back wall or one of the two side walls), at a random position and height. The hand has to pick up a square peg lying on the table, insert it horizontally (1.5 mm clearance per side, 5 cm deep), release it and move away. Main ideas:
>
> - **symmetry-aware goals:** the peg has 8 equivalent poses, and the goal follows the nearest one by rotation angle, with no change to the pretrained network;
> - **a funnel (chamfer) curriculum** for the sparse insertion reward;
> - **a retract threshold measured from the physical sag** of the inserted peg.
>
> Final policy: **96.6%** full-task success over 3070 episodes (3 seeds), evaluated with the SAPG leader block (see the section "评估用的是 SAPG 的哪一组" in the root README; the upstream player evaluates SAPG block 0 for all but one environment, which gives 92.4% for the same checkpoint).

![最终策略（SAPG 领头组）：后墙、x− 侧墙、x+ 侧墙各一行，依次是举起、到预插位、插好、松手撤开](../lessons/shape_sorter/figures/ss6_film_R7_ep4500_leader.png)

**最终结果**（第 7 课第 4500 轮，原来的孔：间隙 1.5 mm/边、深 5 cm；带托板的场地；3 个随机种子，共 3070 局；确定性评估，用 SAPG 的领头组）：

- 整个任务（插好、松手、撤开、保持 1 秒）**96.6%**，95% 置信区间 95.9% ~ 97.2%；
- 分墙：后墙 92.0%、x− 侧墙 98.3%、x+ 侧墙 99.6%；
- 同一个存档用上游默认的评估方式（实际是 SAPG 第 0 组）是 92.4%，原因见[总 README](../README.md#评估用的是-sapg-的哪一组)；
- Play 原版不训练只有 0.3%。

策略：[`../checkpoints/shape_sorter_l7_ep4500.pth`](../checkpoints/shape_sorter_l7_ep4500.pth)（精简版 39 MB）。
完整教程（7 课）：[`../lessons/shape_sorter/形状配对盒_对称物体教程.md`](../lessons/shape_sorter/形状配对盒_对称物体教程.md)（另有 `.pdf`）。

## 这是什么

桌子三面（后面和左右两侧）立着墙，开口朝向机器人。每个回合，一块带方孔的"孔座"贴到其中一面墙的内侧：贴在哪面墙、什么位置、多高，都是随机的。灵巧手要做四件事：

1. 把桌上平躺的方柱（12 × 3 × 3 cm，43 g）拿起来；
2. 对准孔，**水平**插进去。每边间隙只有 1.5 mm，孔深 5 cm；
3. 松手，把手撤开；
4. 方柱要留在孔里。

比挂牌任务难在三处：

- **孔在三面不同的墙上**，要往三个方向插；
- **手握方柱的方式**要在拿起来的时候就按目标墙选好，半路换握法非常难；
- **间隙只有 1.5 mm**，偏 2 mm 就会顶在孔口上。

## 新任务和创新点

### 1. 物体的对称性：目标不是一个姿态，而是一组姿态

方柱绕自己的长轴转 90°，或者两头对调，看起来和原来一模一样，插进方孔也一样严丝合缝，一共有 **8 种等价的插法**。但 Play2Perfect 的奖励、成功判据和观测都只认**一个**目标姿态。同样插到底、松手：

![同样插到底：对准时判据误差 9 mm，绕长轴转 90° 是 44 mm，掉个头是 219 mm，后两种都被判成"没插好"](../lessons/shape_sorter/figures/ss1_equivalent_insertions.png)

上游没有处理对称物体。本项目加了一个补丁：**每一步从 8 个等价目标里挑离方柱当前姿态最近的那个，用它当目标。**

- **不用改网络。** 和目标有关的输入是"物体关键点减目标关键点"，一共 12 个数。补丁只是换了喂进去的目标，输入的个数和含义都没变，Play 预训练的网络原样能用。
- **A/B 对照实验：** 两组都从 Play 出发，在 8 mm 漏斗孔上各训 1000 轮，用同一把尺子评。8 个等价目标组全面领先：到预插位 90.4% 对 83.5%，整个任务 4.4% 对 2.6%。差别主要在侧墙：两面侧墙上，单目标组都只有 0.6%，8 目标组是 5.2% 和 3.7%。

### 2. 旋转角度的优化：按"要转多少度"挑目标

**按转角挑，不按关键点误差挑。** Play 用 4 个关键点量误差，这 4 个点在同一个平面上。于是绕平面里的对角线转 180°，关键点误差也只有 41 mm，比真正等价的"绕长轴转 90°"（43 mm）还小。按关键点误差挑，会挑中一个要转 180° 的目标。所以补丁按旋转角 `2·acos|q物体 · q目标|` 挑。

**要转的角度少了一半：**

| 开局时，方柱要转多少度才能到目标姿态（Isaac Sim 里实测） | 只认一个目标 | 8 个等价目标里挑最近 |
|---|---|---|
| 中位数 | 128° | 62° |
| 最坏情况 | 180° | 96° |

另外两个细节，都是先在仿真里试出问题再改的：

- **切换门槛 10°。** 在两个等价目标打平的地方（绕长轴拧 45°），手稍微一抖，目标就会来回跳。新目标要比当前目标少转 10° 以上才换过去：手在 45° 附近抖 ±4°，10 秒内一次都不跳。
- **换目标时，"历史最好"记录不清零。** 清零的话，策略可以在 0° 和 90° 之间来回拧来刷奖励：10 秒能刷 74.6 分，老老实实转过去只拿 5 分。不清零，一个回合的关键点奖励就有上限。

![上：4 个关键点共面带来的问题，和 45° 处的打平；下：切换门槛和"不清零"的作用](../lessons/shape_sorter/figures/ss3_symmetric_goal.png)

### 3. 漏斗形引导：用倒角做课程学习

直接在 1.5 mm 间隙的孔上训，插入学不会：1000 轮以后到预插位 92%，插好仍然只有约 1%。原因是奖励太稀疏：方柱偏了几毫米就顶在孔座正面上，关键点误差不再变小，"对准"这件事一分奖励都拿不到。

办法是**给孔口加一个漏斗**，即 45° 的倒角。偏几毫米的方柱碰到斜面会被导进去，越往里推误差越小，每一步都有奖励，稀疏奖励变成了连续奖励。漏斗只在孔口，底下还是原来的孔，所以下垂、撤离门槛都不用改。

![倒角 8 / 4 / 2 mm 的孔座和原来的孔](../lessons/shape_sorter/figures/ss6_chamfer_plaques.png)

先在 MuJoCo 里量过：**能接住的偏差 ≈ 间隙 1.5 mm + 倒角宽度**。课程是漏斗一级一级变小，最后去掉。下表前几列是训练当时用上游默认方式评的（SAPG 第 0 组），最后一列是后来用领头组补评的：

| 轮 | 孔 | 改了什么 | 原来的孔上整个任务成功（第 0 组） | 领头组 |
|---|---|---|---|---|
| 起点（第 5 课 8 目标组） | 8 mm 漏斗 | — | 0.1% | 没评 |
| 第 1 轮 | 8 mm 漏斗 | 训练时的观测噪声 1 cm → 2 mm | 16.7% | 没评 |
| 第 2 轮 | 4 mm 漏斗 | 漏斗变小 | 22.3% | 没评 |
| 第 3 轮 | 2 mm 漏斗 | 漏斗变小；加"横向对准"奖励 | 36.1% | 没评 |
| 第 4 轮 | 原来的孔 | 训练时的观测噪声、延迟全关 | 74.8% | 没评 |
| 第 5 轮 | 原来的孔 | 接着训 | 80.5% | 94.6%（3 个种子） |
| **第 7 课** | 原来的孔 | x− 侧墙边加托板；用 resume 再训 4000 轮 | 92.4%（新场地） | **96.6%**（新场地，3 个种子） |

前几轮没有用领头组补评，那几行的绝对数字偏低；不过同一列里用的是同一把尺子，"哪一轮比哪一轮好"的方向大概率不变。

### 4. 其他设计

- **孔座在三面墙上随机出现。** 加了补丁 `hole_slots`：每回合先随机选一面墙，再在墙上随机选位置和高度。开局前用连方向一起求解的 IK 检查过：后墙要"握笔式"握法，侧墙大多要"握锤式"，所以握法要在拿起时就按目标墙选。
- **撤离门槛按物理下垂来定。** 水平插进去的方柱，松手后会被重力压得往下垂。在 MuJoCo 和 Isaac Sim 里分别量了"插多深、松手后判据误差多大"：插进 3.5 cm 以上，误差在 24 mm 以内。所以把撤离门槛从上游的 7.5 mm 放到 24 mm，再要求连续保持 1 秒（复用挂牌任务的 `retract_hold_steps`）。
- **训练时的观测和评估一致。** 把训练时的观测噪声和延迟关掉（第 4 轮），整个任务成功率从 36% 一下涨到 75%，是精度提升最大的一步。代价是策略没见过噪声，上真机前要把噪声一点点加回去训。
- **x− 侧墙边加一块托板。** x− 侧墙和桌子之间有一条 11 cm 的空当，方柱掉进去就直接落地、回合结束。按默认评估（第 0 组），这面墙 19% 的回合是这样结束的，于是在空当处放了一块和桌面齐平的托板，方柱掉了还能捡起来重试。后来发现领头组在这面墙只掉 2.2%，所以托板对最终策略作用很小：领头组放回没有托板的原场地，也有 96.0%（种子 42）。
- **评估用 SAPG 的领头组。** 上游默认的评估实际用的是第 0 组（见[总 README](../README.md#评估用的是-sapg-的哪一组)）。同一个最终存档，第 0 组 92.4%、领头组 96.6%；第 6 课的终版，第 0 组 80.5%、领头组 94.6%。领头组掉落、卡在孔口都更少，掉了以后也能捡起来插回去（x− 侧墙上 18 局掉落里 10 局插回去）。
- **一个没起作用的尝试，如实写下：** 第 3 轮加的"横向对准"奖励，没有让孔口处的端头偏差变小（还是约 6 mm）。后面几轮保留了它，但精度的提升主要来自观测一致和接着训。

完整的奖励函数和训练环境见 [奖励函数与训练环境.md](奖励函数与训练环境.md)。

## 结果

| 阶段 | 到预插位 | 插好 | 整个任务 | 备注 |
|---|---|---|---|---|
| 第 4 课：Play 原版，不训练 | 70.1% | 0.7% | 0.3% | 卡在孔口，端头偏 6.6 mm |
| 第 5 课：直接在原来的孔上训 1000 轮 | 92% | 约 1% | — | 插入学不会，所以改做漏斗课程 |
| 第 5 课：8 mm 漏斗，8 个等价目标，1000 轮 | 90.4% | 8.0% | 4.4% | 在漏斗孔上评 |
| 第 6 课第 5 轮（原来的孔），第 0 组 | 98.3% | 80.5% | 80.5% | 3 个种子，3069 局 |
| 第 6 课第 5 轮（原来的孔），领头组 | — | — | 94.6% | 3 个种子，3069 局；后墙 90.0、x− 94.6、x+ 99.2 |
| 第 7 课第 4500 轮，第 0 组 | — | — | 92.4% | 3 个种子，3070 局；后墙 86.0、x− 92.6、x+ 98.8 |
| **第 7 课第 4500 轮，领头组（最终）** | 98.9% | 96.6% | **96.6%** | 3 个种子，3070 局；后墙 92.0、x− 98.3、x+ 99.6 |

## 本任务的文件

| 位置 | 内容 |
|---|---|
| `lessons/shape_sorter/` | 7 课教程（md + pdf）、`ss_design.py`（所有尺寸的唯一来源）、`ss1_*` … `ss7_*` 每课的脚本、图、评估结果 |
| `play2perfect_overlay/assets/urdf/shape_sorter/` | 方柱、孔座（原来的孔和 8/4/2 mm 漏斗）、桌子 + 三面墙（有托板和没托板两版）的 URDF |
| `play2perfect_overlay/evaluation/problems/shape_sorter/` | 登记物体和任务：`shape_sorter_square`（原来的孔）和 `_ch8` / `_ch4` / `_ch2` |
| `play2perfect_overlay/isaacsimenvs/cfg/task/ShapeSorter.yaml` | 任务配置：复制上游 `PreciseAssembly.yaml`，改了 11 处，每处都有注释 |
| `play2perfect_overlay/isaacsimenvs/tasks/shape_sorter/` | 注册任务 ID `Isaacsimenvs-ShapeSorter-Direct-v0` |
| [`奖励函数与训练环境.md`](奖励函数与训练环境.md) | 环境、奖励函数、对称目标、漏斗课程、撤离判据 |
| [`configs/`](configs/README.md) | 10 轮训练的完整配置，以及最终策略是怎么一路训出来的 |
| `../checkpoints/shape_sorter_l7_ep4500.pth` | 最终策略 |

## 评估、回放、训练

先按[总 README](../README.md#怎么复现) 装好 Play2Perfect、复制新文件、打补丁（这个任务必须打 `03_scene_utils.patch`：桌子带墙以后有多个碰撞体）。下面的命令假设 Play2Perfect 在 `D:\play2perfect`，本仓库在 `D:\play2perfect-hang-tag`。

下面三条命令都用 SAPG 的领头组（`sapg_block=5`），要先打补丁 05。去掉这一项，就是上游默认的评估方式（实际用第 0 组）。

**评估最终策略。** 带托板的场地，种子 42，1024 局，约 2 分钟。换种子加 `agent.params.seed=1`：

```powershell
& D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect-hang-tag\lessons\shape_sorter\ss4_eval.py --variants sym8 --checkpoint D:\play2perfect-hang-tag\checkpoints\shape_sorter_l7_ep4500.pth --tag final --set precise_assembly.goal_xy_obs_noise=0.0 assets.table_urdf=assets/urdf/shape_sorter/table_three_walls_catch_xm/table_three_walls_catch_xm.urdf agent.params.config.player.sapg_block=5
```

**拍图。** 三面墙各一行、每行 4 个时刻，约 2 分钟，存到 `lessons\shape_sorter\figures\`：

```powershell
& D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect-hang-tag\lessons\shape_sorter\ss6_film.py --checkpoint D:\play2perfect-hang-tag\checkpoints\shape_sorter_l7_ep4500.pth --tag final --set precise_assembly.goal_xy_obs_noise=0.0 assets.table_urdf=assets/urdf/shape_sorter/table_three_walls_catch_xm/table_three_walls_catch_xm.urdf agent.params.config.player.sapg_block=5
```

**在 Isaac Sim 窗口里回放。** 4 套桌子都用领头组，场地和观测设置和评估一样（随机推力也关掉）。注意 `sapg_block` 前面的 `+`：这是配置里原本没有的键，Hydra 要求加 `+`。启动后终端会打印 `[sapg_block] all 4 envs use SAPG block 5 (id 0.0)`：

```powershell
Set-Location D:\play2perfect; $env:PYTHONUTF8 = "1"; & D:\play2perfect\.venv_isaacsim\Scripts\python.exe D:\play2perfect\isaacsimenvs\train.py --task Isaacsimenvs-ShapeSorter-Direct-v0 --agent rl_games_sapg_cfg_entry_point --test --checkpoint D:\play2perfect-hang-tag\checkpoints\shape_sorter_l7_ep4500.pth '--kit_args=--/app/vulkan=false' env.scene.num_envs=4 agent.params.config.player.deterministic=True +agent.params.config.player.sapg_block=5 env.assets.table_urdf=assets/urdf/shape_sorter/table_three_walls_catch_xm/table_three_walls_catch_xm.urdf env.precise_assembly.goal_xy_obs_noise=0.0 env.domain_randomization.object_state_xyz_noise_std=0.0 env.domain_randomization.object_state_rotation_noise_degrees=0.0 env.domain_randomization.use_obs_delay=False env.domain_randomization.use_action_delay=False env.domain_randomization.use_object_state_delay_noise=False env.domain_randomization.joint_velocity_obs_noise_std=0.0 env.domain_randomization.force_scale=0.0 env.domain_randomization.torque_scale=0.0
```

**训练。** 从 Play 预训练策略到最终策略，一共接力了 8 段：

Play → 8 mm 漏斗 → 8 mm 漏斗（观测噪声调小）×2 → 4 mm → 2 mm → 原来的孔 ×2 → 加托板 resume

每段的完整配置在 [`configs/`](configs/README.md)，每段的训练命令在教程第 5–7 课。
