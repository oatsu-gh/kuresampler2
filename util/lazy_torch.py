"""PyTorch を最初に使うときに読み込む (kuresampler2 の追加。``import torch`` の代わり)。

kuresampler2 の LLSM と ONNX の処理は PyTorch を使わないので、読み込みの時間とメモリ (約 500 MB) を省ける。
"""

import importlib
from types import ModuleType
from typing import Any


class LazyModule(ModuleType):
    """属性を最初に参照したときに本体を import する module。"""

    def __getattr__(self, name: str) -> Any:
        return getattr(importlib.import_module(self.__name__), name)


torch: Any = LazyModule("torch")
F: Any = LazyModule("torch.nn.functional")
