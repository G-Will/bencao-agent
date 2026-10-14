"""外部医学文献检索抽象接口.

为后续接入知网(CNKI)/万方/PubMed 等真实 API 铺路.
本期不接真实 API,只把通道打通:
- 抽象接口 LiteratureClient 在 base.py
- 本地 stub 实现在 local.py(返回固定几条示例条目,确保离线 demo 仍可跑)
- 占位 remote_cnki.py 留作后续

启用方式:`Settings.enable_literature = True`(默认 False,不改变默认 UX)

注意:本期不做
- 真实 API 鉴权/调用
- 反爬与限流
- 元数据存到 Qdrant(运行时拉取即可)
"""

from .base import LiteratureClient, LiteratureDoc
from .local import LocalStubLiteratureClient

__all__ = ["LiteratureClient", "LiteratureDoc", "LocalStubLiteratureClient"]
