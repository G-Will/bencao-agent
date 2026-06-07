"""Embedding 工厂:本地 BGE(默认 bge-small-zh-v1.5 / 可选 bge-m3)

包装为 LangChain Embeddings 接口,便于切换 retriever.
"""

from __future__ import annotations

import os
import sys

# ===== 网络处理(必须在 import sentence_transformers 之前) =====
# 国内常遇到 huggingface.co 不可达,默认走 hf-mirror.com 镜像;
# 模型已下完时再切到 offline 模式,避免每次启动都去验证最新版.

# 用户显式设了 HF_ENDPOINT 则尊重(可能指向私有部署)
# 否则用镜像
if not os.environ.get("HF_ENDPOINT"):
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# sentence-transformers 5.x 启动时若模型已缓存仍会发 HEAD 请求验证.
# 我们延迟到模型加载完成再切 offline,避免影响首次下载.
# 这里只设置 mirror,让首次下载走镜像;首次之后再切 offline.
# (单独函数 _go_offline_if_cached() 处理)

from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

from bencao.config import Settings, get_settings


def _is_model_cached(model_name: str) -> bool:
    """检测模型文件是否已完整下载到本地缓存."""
    try:
        from huggingface_hub import try_to_load_from_cache
        # 至少要能加载 config + 主权重
        for fn in ("config.json", "modules.json"):
            try:
                p = try_to_load_from_cache(model_name, fn)
                if not p or p is None:
                    return False
            except Exception:
                return False
        return True
    except Exception:
        return False


def _go_offline_if_cached(model_name: str) -> None:
    """如果模型已完整下载,切换到 offline 模式,避免任何网络请求."""
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        return  # 用户已显式设
    if _is_model_cached(model_name):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        sys.stderr.write("ℹ️  模型已缓存,启用离线模式(不再访问 HuggingFace)\n")


class BGEM3Embeddings(Embeddings):
    """BGE 嵌入包装(支持 bge-small-zh-v1.5 和 bge-m3)"""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        # macOS 下 torch + QdrantLocal 容易在线程上死锁,强制单线程
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        # 若模型已下载,启用 offline
        _go_offline_if_cached(model_name)
        self._model = SentenceTransformer(model_name, device=device)
        self._model.max_seq_length = 512
        # 兼容 sentence-transformers 5.x 的方法名变更
        if hasattr(self._model, "get_embedding_dimension"):
            self._dim = self._model.get_embedding_dimension()
        else:
            self._dim = self._model.get_sentence_embedding_dimension()
        # BGE 推荐在 query 端加 instruction prefix
        self._query_prefix = "为这个句子生成表示以用于检索相关文章:"

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        result = self._model.encode(
            texts,
            batch_size=8,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=False,
        )
        if isinstance(result, list):
            return [list(map(float, v)) for v in result]
        return result.tolist()

    def embed_query(self, text: str) -> list[float]:
        result = self._model.encode(
            self._query_prefix + text,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=False,
        )
        if isinstance(result, list):
            return [float(x) for x in result[0]]
        return result.tolist()


_DEFAULT_CACHE: dict[str, BGEM3Embeddings] = {}


def get_embeddings(settings: Settings | None = None) -> BGEM3Embeddings:
    s = settings or get_settings()
    key = f"{s.embedding_model}::{s.embedding_device}"
    if key not in _DEFAULT_CACHE:
        _DEFAULT_CACHE[key] = BGEM3Embeddings(
            model_name=s.embedding_model,
            device=s.embedding_device,
        )
    return _DEFAULT_CACHE[key]

