"""小工具：不启动 Isaac Sim，直接按文件路径加载仓库里的"纯 Python"模块。

为什么需要它？
    `import isaacsimenvs` 会顺带导入 isaaclab，而 isaaclab 的很多模块只有在
    Isaac Sim（Kit）启动之后才能导入（会报 No module named 'pxr'）。
    但仓库里有些文件故意写成"不依赖 Kit"的，比如：
      - isaacsimenvs/tasks/play/robots.py            （只用标准库）
      - isaacsimenvs/tasks/play/utils/reward_utils.py（只用 torch）
    用文件路径单独加载它们，就能在几秒内运行、调试、做实验。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(r"D:\play2perfect")


def load_module(rel_path: str, name: str):
    """按相对仓库根目录的路径加载一个 .py 文件，返回模块对象。"""
    path = REPO / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # dataclass 在定义时会去 sys.modules 里查自己的模块，所以先登记
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
