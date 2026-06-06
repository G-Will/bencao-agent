"""Embedding 工厂:本地 BGE-M3(1024 维,多语言强,中医术语友好)

包装为 LangChain Embeddings 接口,便于切换 retriever.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

from herbal.config import Settings, get_settings


class BGEM3Embeddings(Embeddings):
    """BAAI/bge-m3 嵌入包装;支持中英,1024 维"""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        # macOS 下 torch + QdrantLocal 容易在线程上死锁,强制单线程
        import os
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        self._model = SentenceTransformer(model_name, device=device)
        self._model.max_seq_length = 512
        self._dim = self._model.get_sentence_embedding_dimension()
        # BGE 推荐在 query 端加 instruction prefix;对中文影响小,这里加保险
        self._query_prefix = "为这个句子生成表示以用于检索相关文章:"

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # 文档侧不加 prefix(BGE-M3 训练时文档侧无 prefix)
        result = self._model.encode(
            texts,
            batch_size=8,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=False,
        )
        # sentence-transformers 5.x 默认返回 list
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
