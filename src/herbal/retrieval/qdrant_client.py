"""Qdrant 客户端工厂.

支持两种模式:
1. Embedded: 纯本地,无外部服务,qdrant-client 把数据存到本地目录
2. Server: 连接已有 Qdrant 实例(用于生产)

Embedded 模式适合 demo 和单用户使用.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from herbal.config import Settings, get_settings


def _detect_stale_lock(lock_path: Path) -> bool:
    """检测 lock 文件是否被已退出进程遗留(用 lsof 探测)."""
    if not lock_path.exists():
        return False
    try:
        import subprocess
        out = subprocess.run(
            ["lsof", str(lock_path)],
            capture_output=True, text=True, timeout=2,
        )
        return not out.stdout.strip()
    except Exception:
        return False


def _clear_stale_lock(path: Path) -> None:
    """如果 lock 文件是 stale 的,删掉它."""
    lock = path / ".lock"
    if not lock.exists():
        return
    if _detect_stale_lock(lock):
        sys.stderr.write(f"⚠️  检测到 Qdrant 残留锁文件,清理: {lock}\n")
        try:
            lock.unlink()
        except OSError:
            pass


def _format_lock_conflict_error(path: Path) -> str:
    """生成清晰的错误信息:用户知道怎么修."""
    msg = (
        "\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "❌ Qdrant embedded 存储目录被占用\n"
        f"   路径: {path.resolve()}\n"
        "\n"
        "原因:另一个 herbal 进程正在使用此目录(Qdrant embedded\n"
        "     不支持多进程并发访问)。\n"
        "\n"
        "解决方案(任选其一):\n"
        "\n"
        "  1️⃣  关闭另一个 herbal 进程\n"
        "     在另一个终端运行: pkill -f 'uv run herbal'\n"
        "\n"
        "  2️⃣  使用不同的 QDRANT_LOCATION(多副本并存)\n"
        "     export QDRANT_LOCATION=./.qdrant_data_2\n"
        "     uv run herbal chat\n"
        "\n"
        "  3️⃣  切换到 Qdrant server 模式(支持多进程)\n"
        "     docker run -d -p 6333:6333 qdrant/qdrant\n"
        "     然后在 .env 中:\n"
        "       # 注释掉 QDRANT_LOCATION\n"
        "       QDRANT_URL=http://localhost:6333\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    )
    return msg


# ===== 进程内单例缓存 =====
_default_client: QdrantClient | None = None
_default_client_key: str | None = None


def create_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    """创建或复用 Qdrant 客户端(进程内单例).

    同一进程多次调用返回同一个 client,避免不必要的资源占用.
    跨进程不能共享(embedded Qdrant 本身不支持).
    """
    global _default_client, _default_client_key
    s = settings or get_settings()

    if s.qdrant_location:
        # Embedded 模式
        path = Path(s.qdrant_location).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        key = f"local:{path.resolve()}"
        if _default_client is not None and _default_client_key == key:
            return _default_client
        # 启动时清理 stale lock(前一个进程异常退出残留)
        _clear_stale_lock(path)
        try:
            _default_client = QdrantClient(path=str(path))
        except RuntimeError as e:
            if "already accessed" in str(e):
                raise RuntimeError(_format_lock_conflict_error(path)) from e
            raise
        _default_client_key = key
        return _default_client

    # Server 模式
    key = f"server:{s.qdrant_url}"
    if _default_client is not None and _default_client_key == key:
        return _default_client
    _default_client = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None)
    _default_client_key = key
    return _default_client


