# Third-party notices

This project is a finetuning task built on top of the open-source projects below. It does **not**
redistribute their code, robot models or checkpoints; you get those from the original sources.
The files in `play2perfect_overlay/` and `patches/` add to or modify Play2Perfect files;
`reference/` holds three Play2Perfect files with this project's patches applied;
`hang_tag/configs/` and `shape_sorter/configs/` hold the training configurations Hydra resolved
from Play2Perfect's configs plus this project's `HangTag.yaml` / `ShapeSorter.yaml`. The Play2Perfect license applies to all of them as well.

## Play2Perfect (MIT)

- Repository: https://github.com/kushal2000/play2perfect (base commit `f67ef457e0929c3d0a87f597fbdf8ce583b9432b`)
- Paper: Tyler Ga Wei Lum, Kushal Kedia, C. Karen Liu, Jeannette Bohg.
  *Play2Perfect: What Matters in Dexterous Play Pretraining for Precise Assembly?* arXiv:2606.26428, 2026.
- Checkpoints: Hugging Face `Kushal20/play2perfect-checkpoints` (downloaded with the repository's `download_checkpoints.py`).

```
MIT License

Copyright (c) 2026 Kushal Kedia

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## rl_games (MIT)

Vendored inside Play2Perfect (`rl_games/`); `patches/03_windows_fixes.patch` touches one of its
files (`rl_games/algos_torch/torch_ext.py`).

- Repository: https://github.com/Denys88/rl_games
- Copyright (c) 2019 Denys88, MIT License (same text as above, with that copyright line).

## Other software used (not redistributed)

| Software | Used for | License |
|---|---|---|
| NVIDIA Isaac Sim 5.1 / Isaac Lab 2.3.2 | simulation, training, evaluation | NVIDIA Omniverse license / BSD-3-Clause |
| SAPG (Split and Aggregate Policy Gradients, https://sapg-rl.github.io/) | the PPO variant used for training, as implemented in Play2Perfect's rl_games | see the SAPG project |
| MuJoCo | physics checks of the parts and the reach / layout study (lessons 1–2) | Apache-2.0 |
| PyTorch, NumPy, Matplotlib, Pillow | scripts | BSD-style / HPND |

The KUKA iiwa 14 + Sharpa hand robot model comes with Play2Perfect (`assets/urdf/kuka_sharpa_description/`)
and is not included here. Lessons 1–2 need a MuJoCo version of it; `lessons/view_robot_mujoco.py --save`
converts the URDF from your own Play2Perfect checkout into `lessons/kuka_sharpa_mujoco.xml`.
