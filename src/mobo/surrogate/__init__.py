"""代理模型子包：训练、统一接口与交叉验证评估。"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .interface import Doe_surrogateModel as Doe_surrogateModel

__all__ = ["Doe_surrogateModel"]


def __getattr__(name: str):
    if name == "Doe_surrogateModel":
        from .interface import Doe_surrogateModel

        globals()[name] = Doe_surrogateModel
        return Doe_surrogateModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
