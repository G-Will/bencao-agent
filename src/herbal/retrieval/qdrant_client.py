"""Qdrant 客户端工厂.

支持两种模式:
1. Embedded: 纯本地,无外部服务,qdrant-client 把数据存到本地目录
2. Server: 连接已有 Qdrant 实例(用于生产)

Embedded 模式适合 demo 和单用户使用.
"""

from __future__ import annotations

from pathlib import Path

from qdrant_client import QdrantClient

from herbal.config import Settings, get_settings


def create_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    s = settings or get_settings()
    if s.qdrant_location:
        # Embedded 模式:数据存到本地目录
        path = Path(s.qdrant_location).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(path))
    # Server 模式
    return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None)
