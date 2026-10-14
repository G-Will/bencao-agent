"""增量入库行为测试.

覆盖:
- collection 不存在 → 全量写入
- collection 存在 + 所有 seed ID 都已存在 → 跳过全部(0 新增)
- collection 存在 + seed 含新 ID → 仅新 ID 被 upsert
- only_new=False → 仍走全量 upsert
- _fetch_existing_ids 正确从 Qdrant scroll 结果里提取 metadata.id
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from bencao.retrieval.hybrid import HybridRetriever


def _make_retriever(
    *,
    collection_exists: bool = True,
    existing_ids: set[str] | None = None,
    scroll_points: list | None = None,
):
    """构造一个最小可用的 HybridRetriever 不走 __init__.

    用 MagicMock 屏蔽真实的 Qdrant/QdrantVectorStore 构造,
    让我们只验证 ingest 内部的"增量/全量"分支.
    """
    r = HybridRetriever.__new__(HybridRetriever)
    r.settings = MagicMock(qdrant_collection="test_col")
    r.COLLECTION_NAME = "test_col"
    r._docs = []
    r._bm25 = None
    r._vector_store = None

    client = MagicMock()
    client.collection_exists.return_value = collection_exists

    # dim 检查:返回匹配 dim,避免触发自动重建
    info = MagicMock()
    info.config.params.vectors.size = 512
    client.get_collection.return_value = info
    r._client = client
    r._embeddings = MagicMock(dim=512)
    r._vector_store = MagicMock()

    # 给 _fetch_existing_ids 用的 scroll 数据
    if scroll_points is not None:
        client.scroll.return_value = (scroll_points, None)
    elif existing_ids is not None:
        # 把 existing_ids 包成 scroll 返回
        points = []
        for did in existing_ids:
            p = MagicMock()
            p.payload = {"metadata": {"id": did}}
            points.append(p)
        client.scroll.return_value = (points, None)
    else:
        client.scroll.return_value = ([], None)

    return r


def _doc(doc_id: str, content: str = "x") -> Document:
    return Document(page_content=content, metadata={"id": doc_id, "type": "concept"})


class TestIngestNoCollection:
    """collection 不存在 → 全量写入 + BM25 重建."""

    def test_no_collection_full_upload(self):
        r = _make_retriever(collection_exists=False)
        seed = [_doc("a"), _doc("b"), _doc("c")]
        with patch(
            "bencao.retrieval.hybrid.load_seed_documents",
            return_value=seed,
        ):
            with patch("bencao.retrieval.hybrid.QdrantVectorStore"):
                with patch("bencao.retrieval.hybrid.BM25Retriever") as bm25_mock:
                    written, skipped = r.ingest()
        # 全量:written = len(seed), skipped = 0
        assert written == 3
        assert skipped == 0
        # BM25 应被构建
        assert bm25_mock.called
        # _fetch_existing_ids 不应被调用
        r._client.scroll.assert_not_called()


class TestIngestExistingCollection:
    """collection 已存在,验证增量 vs 全量."""

    def test_all_present_skips_everything(self, capsys):
        """seed 中所有 ID 都已在 collection 中 → 全跳过."""
        r = _make_retriever(existing_ids={"a", "b", "c"})
        seed = [_doc("a"), _doc("b"), _doc("c")]
        with patch(
            "bencao.retrieval.hybrid.load_seed_documents",
            return_value=seed,
        ):
            with patch("bencao.retrieval.hybrid.QdrantVectorStore"):
                written, skipped = r.ingest()
        # 全部跳过
        assert written == 0
        assert skipped == 3
        # 不调用 add_documents(没新增)
        r._vector_store.add_documents.assert_not_called()
        captured = capsys.readouterr()
        assert "跳过" in captured.err

    def test_partial_new_upserts_only_new(self, capsys):
        """seed 部分 ID 已在 collection → 仅 upsert 新 ID."""
        r = _make_retriever(existing_ids={"a", "b"})
        seed = [_doc("a"), _doc("b"), _doc("c"), _doc("d")]
        with patch(
            "bencao.retrieval.hybrid.load_seed_documents",
            return_value=seed,
        ):
            with patch("bencao.retrieval.hybrid.QdrantVectorStore"):
                written, skipped = r.ingest()
        # 新增 c、d;跳过 a、b
        assert written == 2
        assert skipped == 2
        # 应只 upsert 2 篇
        r._vector_store.add_documents.assert_called_once()
        added = r._vector_store.add_documents.call_args[0][0]
        added_ids = sorted(d.metadata["id"] for d in added)
        assert added_ids == ["c", "d"]

    def test_only_new_false_does_full_upsert(self):
        """only_new=False → 全量 upsert,无视已有 ID."""
        r = _make_retriever(existing_ids={"a", "b"})
        seed = [_doc("a"), _doc("b"), _doc("c")]
        with patch(
            "bencao.retrieval.hybrid.load_seed_documents",
            return_value=seed,
        ):
            with patch("bencao.retrieval.hybrid.QdrantVectorStore"):
                written, skipped = r.ingest(only_new=False)
        # 全量
        assert written == 3
        assert skipped == 0
        # scroll 不应被调用(不需要查 existing)
        r._client.scroll.assert_not_called()

    def test_force_recreate_bypasses_incremental(self):
        """force=True → collection_exists 变 False,走全量路径."""
        # 关键:让 collection_exists 在 force 删除后返回 False
        r = _make_retriever(collection_exists=True, existing_ids={"a"})
        r._client.collection_exists.side_effect = [True, False]
        seed = [_doc("a"), _doc("b")]
        with patch(
            "bencao.retrieval.hybrid.load_seed_documents",
            return_value=seed,
        ):
            with patch("bencao.retrieval.hybrid.QdrantVectorStore"):
                written, skipped = r.ingest(force_recreate=True)
        # force 路径 = 全量
        assert written == 2
        assert skipped == 0
        # delete_collection 应被调用
        r._client.delete_collection.assert_called()


class TestFetchExistingIds:
    """_fetch_existing_ids 直接验证 scroll → set[id]."""

    def test_empty_collection(self):
        r = _make_retriever()
        # 直接传空 scroll 结果
        r._client.scroll.return_value = ([], None)
        assert r._fetch_existing_ids() == set()

    def test_extracts_ids_from_payload(self):
        points = []
        for did in ["x", "y", "z"]:
            p = MagicMock()
            p.payload = {"metadata": {"id": did}}
            points.append(p)
        r = _make_retriever()
        r._client.scroll.return_value = (points, None)
        assert r._fetch_existing_ids() == {"x", "y", "z"}

    def test_skips_points_without_id(self):
        p1 = MagicMock()
        p1.payload = {"metadata": {"id": "a"}}
        p2 = MagicMock()
        p2.payload = {"metadata": {}}  # 没有 id
        p3 = MagicMock()
        p3.payload = None  # 没 payload
        r = _make_retriever()
        r._client.scroll.return_value = ([p1, p2, p3], None)
        assert r._fetch_existing_ids() == {"a"}


class TestBm25AlwaysRebuilt:
    """BM25 永远从 seed 重建,不依赖 Qdrant."""

    def test_bm25_rebuilt_on_incremental_path(self):
        r = _make_retriever(existing_ids={"a"})
        seed = [_doc("a"), _doc("b")]
        with patch(
            "bencao.retrieval.hybrid.load_seed_documents",
            return_value=seed,
        ):
            with patch("bencao.retrieval.hybrid.QdrantVectorStore"):
                with patch("bencao.retrieval.hybrid.BM25Retriever") as bm25_mock:
                    r.ingest()
        # BM25 必须用 seed 重建(忽略 Qdrant 端是否已有 a)
        bm25_mock.assert_called_once_with(seed)
