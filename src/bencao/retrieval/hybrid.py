"""混合检索器:BM25 + Dense,RRF 融合.

数据流:
1. seed.jsonl -> Document (loader)
2. Document 写入 Qdrant(dense)
3. Document 写入进程内 BM25(bm25)
4. 查询 -> 两条通路同时检索 -> RRF 融合 -> top_k

支持元数据过滤:type=herb, herb=附子 等.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client.http import models as qmodels

from bencao.config import Settings, get_settings
from bencao.llm.embeddings import get_embeddings
from bencao.knowledge.loader import load_seed_documents
from bencao.retrieval.bm25 import BM25Retriever
from bencao.retrieval.qdrant_client import create_qdrant_client


@dataclass
class HybridResult:
    document: Document
    score: float  # RRF fused score
    sources: list[str]  # 命中通路, ["bm25", "dense"]


class HybridRetriever:
    """BM25 + Dense + RRF 的混合检索器

    一次性构建:加载 seed -> 嵌入 -> 写入 Qdrant + BM25 索引.
    """

    COLLECTION_NAME: str = ""  # 在 __init__ 中用 config 覆盖
    RRF_K = 60  # RRF 中的常数

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.COLLECTION_NAME = self.settings.qdrant_collection
        self._client = create_qdrant_client(self.settings)
        self._embeddings = get_embeddings(self.settings)
        self._docs: list[Document] = []
        self._bm25: BM25Retriever | None = None
        self._vector_store: QdrantVectorStore | None = None

    def ingest(
        self,
        *,
        force_recreate: bool = False,
        only_new: bool = True,
    ) -> tuple[int, int]:
        """从 seed 加载并写入 Qdrant + 构建 BM25 索引.

        Args:
            force_recreate: 是否强制重建 collection.
            only_new: True 时,只 upsert seed 中尚未出现在 collection 的 ID;
                False 时全量 upsert(覆盖语义).

        Returns:
            (written, skipped) — 实际写入的文档数,跳过(已存在)的文档数.
        """
        import sys
        docs = load_seed_documents()
        self._docs = docs

        # 处理 Qdrant collection
        collection_exists = self._client.collection_exists(self.COLLECTION_NAME)

        # 维度一致性检查:如果 collection 已存在,但 vector dim 与当前 embedding 模型不一致,必须重建
        # 否则后续 similarity_search 会因维度不一致而报错或静默失败
        existing_dim: int | None = None
        if collection_exists:
            try:
                info = self._client.get_collection(self.COLLECTION_NAME)
                vectors_cfg = getattr(info, "config", None)
                params = getattr(vectors_cfg, "params", None) if vectors_cfg else None
                if params is not None and getattr(params, "vectors", None) is not None:
                    existing_dim = params.vectors.size
                elif params is not None and getattr(params, "vectors_count", None) is not None:
                    # 多向量场景: 取第一个
                    existing_dim = params.vectors_count
            except Exception:
                # 取不到就不强求
                existing_dim = None

        if existing_dim is not None and existing_dim != self._embeddings.dim:
            sys.stderr.write(
                f"⚠️  集合 {self.COLLECTION_NAME} 已存在但维度是 {existing_dim},"
                f"当前 embedding 模型 {self._embeddings.dim} 维不匹配。"
                f"将自动重建(若要保留旧数据,请用 bencao ingest --force 或换回原模型)。\n"
            )
            sys.stderr.flush()
            self._client.delete_collection(self.COLLECTION_NAME)
            collection_exists = False

        if force_recreate and collection_exists:
            self._client.delete_collection(self.COLLECTION_NAME)
            collection_exists = False

        if not collection_exists:
            # 自己创建 collection,全量写入
            self._client.create_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=qmodels.VectorParams(
                    size=self._embeddings.dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            # 用我们自己的 client 实例化 vector store
            self._vector_store = QdrantVectorStore(
                client=self._client,
                collection_name=self.COLLECTION_NAME,
                embedding=self._embeddings,
                retrieval_mode=RetrievalMode.DENSE,
            )
            self._vector_store.add_documents(docs)
            written = len(docs)
            skipped = 0
        else:
            self._vector_store = QdrantVectorStore(
                client=self._client,
                collection_name=self.COLLECTION_NAME,
                embedding=self._embeddings,
                retrieval_mode=RetrievalMode.DENSE,
            )
            if only_new:
                # 增量路径:scroll 出已有 ID,只 upsert 新出现的
                existing_ids = self._fetch_existing_ids()
                new_docs = [
                    d for d in docs
                    if (d.metadata.get("id") or "") not in existing_ids
                ]
                written = len(new_docs)
                skipped = len(docs) - written
                if new_docs:
                    self._vector_store.add_documents(new_docs)
                if skipped:
                    sys.stderr.write(
                        f"⏭  跳过 {skipped} 条已存在文档,新增 {written} 条\n"
                    )
                    sys.stderr.flush()
            else:
                # 全量 upsert(覆盖语义)
                self._vector_store.add_documents(docs)
                written = len(docs)
                skipped = 0

        # BM25 索引:始终从 seed 重建(seed 是权威数据源,数据量小,毫秒级)
        self._bm25 = BM25Retriever(docs)
        return written, skipped

    def _fetch_existing_ids(self) -> set[str]:
        """从 Qdrant 拉取 collection 内全部文档的 metadata.id.

        LangChain QdrantVectorStore 把 Document.metadata 嵌套存到 payload["metadata"],
        所以要从 payload.metadata.id 读.
        """
        existing: set[str] = set()
        offset = None
        while True:
            points, next_offset = self._client.scroll(
                collection_name=self.COLLECTION_NAME,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                payload = getattr(p, "payload", None) or {}
                meta = payload.get("metadata") or {}
                doc_id = meta.get("id")
                if doc_id:
                    existing.add(doc_id)
            if next_offset is None:
                break
            offset = next_offset
        return existing

    def is_ready(self) -> bool:
        return self._bm25 is not None and self._vector_store is not None

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        filter_type: str | None = None,
        filter_herb: str | None = None,
    ) -> list[HybridResult]:
        """混合检索

        Args:
            query: 用户查询
            k: 最终返回的文档数
            filter_type: 按 type 过滤,如 "herb"/"formula"/"contrain"
            filter_herb: 按 herb 名过滤(精确匹配)
        """
        if not self.is_ready():
            raise RuntimeError("请先调用 ingest() 构建索引")

        # 候选:每路取 2*k
        candidate_k = max(2 * k, 10)
        bm25_docs = self._bm25.search(query, k=candidate_k)
        dense_docs = self._dense_search(query, k=candidate_k)

        # 元数据过滤
        if filter_type or filter_herb:
            def _ok(d: Document) -> bool:
                if filter_type and d.metadata.get("type") != filter_type:
                    return False
                if filter_herb and d.metadata.get("herb") != filter_herb:
                    return False
                return True
            bm25_docs = [d for d in bm25_docs if _ok(d)]
            dense_docs = [d for d in dense_docs if _ok(d)]

        # RRF 融合
        fused = self._rrf_fuse(bm25_docs, dense_docs, k=k)
        return fused

    def _dense_search(self, query: str, k: int) -> list[Document]:
        # 用 LangChain 1.x 的 QdrantVectorStore.similarity_search
        results = self._vector_store.similarity_search(query, k=k)
        return results

    def _rrf_fuse(
        self,
        bm25_docs: list[Document],
        dense_docs: list[Document],
        *,
        k: int,
    ) -> list[HybridResult]:
        """Reciprocal Rank Fusion"""
        scores: dict[str, float] = {}
        sources: dict[str, set[str]] = {}
        doc_map: dict[str, Document] = {}

        def _key(d: Document) -> str:
            return d.metadata.get("id") or d.page_content[:80]

        for rank, d in enumerate(bm25_docs, start=1):
            key = _key(d)
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.RRF_K + rank)
            sources.setdefault(key, set()).add("bm25")
            doc_map[key] = d

        for rank, d in enumerate(dense_docs, start=1):
            key = _key(d)
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.RRF_K + rank)
            sources.setdefault(key, set()).add("dense")
            doc_map[key] = d

        # 按 RRF 分数排序
        sorted_keys = sorted(scores.keys(), key=lambda k_: scores[k_], reverse=True)
        results: list[HybridResult] = []
        for key in sorted_keys[:k]:
            results.append(
                HybridResult(
                    document=doc_map[key],
                    score=scores[key],
                    sources=sorted(sources.get(key, set())),
                )
            )
        return results


# 单例
_default_retriever: HybridRetriever | None = None


def get_retriever(settings: Settings | None = None) -> HybridRetriever:
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = HybridRetriever(settings)
        _default_retriever.ingest()
    return _default_retriever
