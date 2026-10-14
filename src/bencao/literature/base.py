"""LiteratureClient 抽象接口 + LiteratureDoc 数据类.

所有接入真实文献库的客户端(CNKI / 万方 / PubMed / 中国药典查询接口)
都应继承 `LiteratureClient`,并实现:
- `name`: 客户端名称(用于诊断输出)
- `search(query, k)`: 检索,返回 `list[LiteratureDoc]`
- `is_available()`: 是否可用(网络/凭证/配置是否就绪)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LiteratureDoc:
    """外部文献条目.

    Attributes:
        title: 文献标题.
        authors: 作者列表.
        year: 发表年份(可能未知 → None).
        source: 来源标识,如 "中国药典 2020"、"PubMed:33214567".
        abstract: 摘要正文(可空).
        url: 链接(可空).
        extra: 客户端特定扩展字段.
    """

    title: str
    source: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    abstract: str = ""
    url: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_langchain_document(self):
        """转成 langchain Document,接入 retriever 流程.

        metadata 字段名与 seed/BM25 一致:
        - type="literature"
        - title / authors / year / source / url / abstract 等
        """
        from langchain_core.documents import Document

        md = {
            "type": "literature",
            "title": self.title,
            "authors": self.authors,
            "year": self.year,
            "source": self.source,
            "url": self.url or "",
            # 不放 id(避免与种子条目 id 冲突)
        }
        page_content = (
            f"《{self.title}》"
            + (f"({', '.join(self.authors)})" if self.authors else "")
            + (f" [{self.year}]" if self.year else "")
            + f"\n来源:{self.source}\n\n{self.abstract}"
        )
        return Document(page_content=page_content, metadata=md)


class LiteratureClient(ABC):
    """外部文献检索客户端抽象接口."""

    name: str = "abstract"

    @abstractmethod
    def search(self, query: str, k: int = 3) -> list[LiteratureDoc]:
        """检索与 query 相关的文献.

        Args:
            query: 用户查询(可能包含中药名、方剂、症状等).
            k: 最多返回条数.

        Returns:
            `LiteratureDoc` 列表;若无可返回 [].
        """

    @abstractmethod
    def is_available(self) -> bool:
        """客户端是否可用(网络/凭证/配置等).False 时 retrieve_node 应跳过."""
