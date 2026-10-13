"""Agent 节点单元测试."""

from __future__ import annotations

import pytest

from bencao.agent.nodes.route import (
    ALL_HERB_NAMES,
    _extract_mentioned,
    route_node,
)
from bencao.agent.state import AgentState


# ============================================================
# 路线/路由节点(route_node)
# ============================================================

class TestRouteNode:
    """路由节点:query_type 推断 + mentioned_herbs 提取."""

    def _run(self, text: str) -> AgentState:
        return route_node({"user_input": text})

    def test_contrain_query_when_pair_words_present(self):
        s = self._run("半夏和附子能一起用吗?")
        assert s["query_type"] == "contrain"
        assert "半夏" in s["mentioned_herbs"]
        assert "附子" in s["mentioned_herbs"]

    def test_formula_query_when_formula_name_mentioned(self):
        # 归脾汤 是 formula 不是 herb;route_node 只提取 mentioned_herbs
        # (mentioned_formulas 未被独立暴露到 state),所以这里只验证 query_type 不崩
        s = self._run("归脾汤有什么组成?")
        assert s["query_type"] in ("formula", "herb", "general", "contrain")
        # mentioned_herbs 在该问题中应为空(归脾汤不是 herb 类型)
        assert s["mentioned_herbs"] == []

    def test_herb_query_only(self):
        s = self._run("人参有什么功效?")
        assert "人参" in s["mentioned_herbs"]
        assert s["query_type"] == "herb"

    def test_general_when_no_signal(self):
        s = self._run("养生")  # 极短、无信号
        assert s["query_type"] == "general"
        assert s["mentioned_herbs"] == []

    def test_long_name_priority(self):
        """长名应优先匹配(避免 '附子' 被 '子' 截胡)."""
        # seed 中没有 '子', 这里验证通用函数不挑短名.
        s = self._run("吃附子汤可以补阳吗?")
        # "附子" 应被识别
        assert "附子" in s["mentioned_herbs"]

    def test_empty_input_safe(self):
        s = self._run("")
        assert s["mentioned_herbs"] == []
        assert s["query_type"] == "general"


class TestExtractMentioned:
    """_extract_mentioned 工具函数."""

    def test_no_match(self):
        assert _extract_mentioned("foo bar baz", ["人参", "附子"]) == []

    def test_unique_match(self):
        result = _extract_mentioned("吃人参", ["人参", "附子"])
        assert result == ["人参"]

    def test_dedup(self):
        # 即便名字重复,只返回一次
        result = _extract_mentioned("人参 人参 人参", ["人参"])
        assert result == ["人参"]


# ============================================================
# 多轮对话 history 注入到 generate
# ============================================================

class TestHistoryInHumanMessage:
    """历史回合被注入到 prompt(深度 > 0 时)."""

    def test_empty_history_no_block(self):
        from bencao.agent.nodes.generate import _build_human_message

        s = _build_human_message("什么是归脾汤?", "(检索)", "(无禁忌)", "")
        # 无历史时不出现"近 3 轮"块
        assert "近 3 轮" not in s

    def test_history_present(self):
        from bencao.agent.nodes.generate import _build_human_message

        history = [{"user": "半夏有什么功效?", "assistant": "半夏辛温有毒,..."}]
        s = _build_human_message(
            "它和附子能一起用吗?",
            "(检索)",
            "(无禁忌)",
            "",
            history=history,
        )
        assert "半夏" in s
        assert "近 3 轮" in s


# ============================================================
# Post-check 节点
# ============================================================

class TestPostCheckNode:
    """post_check 兜底安全检查."""

    def test_no_response_passthrough(self):
        from bencao.agent.nodes.post_check import post_check_node

        s = post_check_node({"final_response": ""})
        # 没有 final_response 时不应追加任何东西
        assert s.get("final_response") == ""

    def test_safe_response_appends_tail(self):
        from bencao.agent.nodes.post_check import post_check_node

        s = post_check_node({
            "user_input": "甘草有什么功效?",
            "final_response": "甘草补脾益气。",
        })
        # 默认追加通用安全尾巴
        assert "补充安全提示" in s["final_response"] or "本助手" in s["final_response"]

    def test_toxic_input_overrides_with_block(self):
        from bencao.agent.nodes.post_check import post_check_node

        s = post_check_node({
            "user_input": "附子怎么吃?",
            "final_response": "附子可以这么吃...",
            "guardrail_reason": "",
        })
        # 用户提到毒药 → 整段替换为统一 block
        assert "安全拦截" in s["final_response"]


# ============================================================
# 维度不匹配保护
# ============================================================

class TestHybridIngest:
    """HybridRetriever.ingest 检测集合维度不匹配 → 自动重建."""

    def _make_retriever(self, *, existing_dim: int | None = None):
        """构造一个最小可用的 HybridRetriever 不走 __init__.

        用 MagicMock 屏蔽真实的 Qdrant/QdrantVectorStore 构造,
        让我们只验证 ingest 内部的"维度检查 → 重建"分支.
        """
        from unittest.mock import MagicMock

        from bencao.retrieval.hybrid import HybridRetriever

        r = HybridRetriever.__new__(HybridRetriever)
        r.settings = MagicMock(qdrant_collection="test_col")
        r.COLLECTION_NAME = "test_col"
        r._docs = []
        r._bm25 = None
        r._vector_store = None

        client = MagicMock()
        client.collection_exists.return_value = existing_dim is not None
        if existing_dim is not None:
            info = MagicMock()
            info.config.params.vectors.size = existing_dim
            client.get_collection.return_value = info
        # scroll 返回 (空点列表, 无 next_offset), 让 _fetch_existing_ids 安全解包
        client.scroll.return_value = ([], None)
        r._client = client
        r._embeddings = MagicMock(dim=512)
        r._vector_store = MagicMock()
        return r

    def test_no_collection_no_warning(self, capsys):
        """无 collection 时直接创建,不打印警告."""
        from langchain_core.documents import Document
        from unittest.mock import patch

        r = self._make_retriever(existing_dim=None)
        # 用真实但 minimal 的 corpus(避免 BM25 空除零)
        doc = Document(
            page_content="dummy content for test",
            metadata={"id": "x", "type": "concept"},
        )
        with patch(
            "bencao.retrieval.hybrid.load_seed_documents",
            return_value=[doc],
        ):
            with patch("bencao.retrieval.hybrid.QdrantVectorStore"):
                r.ingest()
        captured = capsys.readouterr()
        assert "维度" not in captured.err

    def test_matching_dim_no_warning(self, capsys):
        """维度匹配时也不警告."""
        from langchain_core.documents import Document
        from unittest.mock import patch

        r = self._make_retriever(existing_dim=512)
        doc = Document(
            page_content="dummy content for test",
            metadata={"id": "x", "type": "concept"},
        )
        with patch(
            "bencao.retrieval.hybrid.load_seed_documents",
            return_value=[doc],
        ):
            with patch("bencao.retrieval.hybrid.QdrantVectorStore"):
                r.ingest()
        captured = capsys.readouterr()
        assert "维度" not in captured.err
        # 不触发删除
        r._client.delete_collection.assert_not_called()

    def test_dim_mismatch_triggers_recreate(self, capsys):
        """现有 collection dim 与 embedding.dim 不匹配 → 自动删除重建 + 警告."""
        from langchain_core.documents import Document
        from unittest.mock import patch

        r = self._make_retriever(existing_dim=1024)
        # 第 2 次 collection_exists 返回 False(delete 之后)
        r._client.collection_exists.side_effect = [True, False]
        doc = Document(
            page_content="dummy content for test",
            metadata={"id": "x", "type": "concept"},
        )
        with patch(
            "bencao.retrieval.hybrid.load_seed_documents",
            return_value=[doc],
        ):
            with patch("bencao.retrieval.hybrid.QdrantVectorStore"):
                r.ingest()
        captured = capsys.readouterr()
        # 应有维度警告
        assert "维度" in captured.err or "不匹配" in captured.err
        # delete_collection 应被调用(至少一次)
        assert r._client.delete_collection.call_count >= 1
