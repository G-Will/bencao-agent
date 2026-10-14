"""配置加载:统一管理 LLM、Embedding、Qdrant、Agent 参数"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """从 .env 加载;不传 env 也能用,只是 key 为空"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.2  # 偏低,确保稳定

    # Embedding
    # 默认用 bge-small-zh-v1.5(轻量、中文好,首次下载 ~100MB)
    # 高质量模式: BAAI/bge-m3(1024 维多语言,~2.3GB)
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_device: str = "cpu"
    embedding_dim: int = 512  # bge-small-zh-v1.5 = 512; bge-m3 = 1024

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "bencao_kb"
    # 设置 QDRANT_LOCATION 走本地 embedded 模式(空字符串走 server 模式)
    qdrant_location: str = "./.qdrant_data"

    # Agent
    max_retrieval_results: int = 8
    max_conversation_turns: int = 10

    # 外部文献通道(默认关闭,不改变默认 UX)
    # True 时 retrieve 节点会追加 LiteratureClient.search() 返回的文献
    # 到 retrieved_docs(不替换现有 BM25 + Dense 检索结果)
    enable_literature: bool = False

    # Logging
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
