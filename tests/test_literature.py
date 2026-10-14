"""外部医学文献通道单元测试.

覆盖:
- LiteratureDoc / LiteratureClient 抽象接口契约
- LocalStubLiteratureClient:search 命中 / 顺序 / 兜底 / is_available
- LiteratureDoc.to_langchain_document metadata 字段
- retrieve_node 集成:enable=True 追加文献 / enable=False 不调客户端
- CLI literature {status|search} 端到端
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest


# ============================================================
# LiteratureDoc / LiteratureClient 接口契约
# ============================================================


class TestLiteratureDoc:
    def test_default_fields(self):
        from bencao.literature.base import LiteratureDoc

        d = LiteratureDoc(title="T", source="S")
        assert d.title == "T"
        assert d.source == "S"
        assert d.authors == []
        assert d.year is None
        assert d.abstract == ""
        assert d.url is None
        assert d.extra == {}

    def test_to_langchain_document_metadata(self):
        from bencao.literature.base import LiteratureDoc

        d = LiteratureDoc(
            title="附子毒理研究",
            authors=["张三"],
            year=2020,
            source="中国药典",
            abstract="附子含双酯型生物碱...",
            url="https://example.com/p1",
        )
        doc = d.to_langchain_document()
        md = doc.metadata
        assert md["type"] == "literature"
        assert md["title"] == "附子毒理研究"
        assert md["authors"] == ["张三"]
        assert md["year"] == 2020
        assert md["source"] == "中国药典"
        assert md["url"] == "https://example.com/p1"
        # page_content 应含 title / authors / abstract
        assert "附子毒理研究" in doc.page_content
        assert "张三" in doc.page_content
        assert "附子含双酯型生物碱" in doc.page_content


class TestLiteratureClientInterface:
    """LiteratureClient 是 ABC,要求实现 name / search / is_available."""

    def test_abstract_class_cannot_be_instantiated(self):
        from bencao.literature.base import LiteratureClient

        with pytest.raises(TypeError):
            LiteratureClient()  # type: ignore[abstract]

    def test_local_stub_implements_interface(self):
        from bencao.literature import LocalStubLiteratureClient

        client = LocalStubLiteratureClient()
        assert client.name == "local_stub"
        # 必须实现 search 和 is_available
        assert callable(client.search)
        assert callable(client.is_available)
        assert client.is_available() is True


# ============================================================
# LocalStubLiteratureClient
# ============================================================


class TestLocalStubClient:
    def test_returns_at_least_one_for_generic_query(self):
        from bencao.literature import LocalStubLiteratureClient

        c = LocalStubLiteratureClient()
        docs = c.search("随便问问", k=3)
        assert len(docs) >= 1

    def test_keyword_match_returns_relevant_entry(self):
        from bencao.literature import LocalStubLiteratureClient

        c = LocalStubLiteratureClient()
        docs = c.search("附子有什么功效?", k=3)
        # 至少应有 1 条"附子毒理"相关
        titles = [d.title for d in docs]
        assert any("附子" in t for t in titles)

    def test_top_k_respected(self):
        from bencao.literature import LocalStubLiteratureClient

        c = LocalStubLiteratureClient()
        docs = c.search("附子 半夏 大黄", k=2)
        assert len(docs) <= 2

    def test_no_keyword_hit_falls_back_to_generic(self):
        from bencao.literature import LocalStubLiteratureClient

        c = LocalStubLiteratureClient()
        # 极少见字串,所有关键词都不命中
        docs = c.search("xyzabc 没有命中", k=3)
        # 兜底:返回最后一条"通用条目"
        assert len(docs) >= 1
        # 通用条目标题特征:含"入门"
        assert any("入门" in d.title or "通用" in d.title for d in docs)

    def test_each_doc_has_required_fields(self):
        from bencao.literature import LocalStubLiteratureClient

        c = LocalStubLiteratureClient()
        docs = c.search("归脾汤", k=3)
        for d in docs:
            assert d.title
            assert d.source
            assert d.abstract  # stub 都填了摘要


# ============================================================
# retrieve_node 集成
# ============================================================


class TestRetrieveNodeLiteratureIntegration:
    """verify retrieve_node 在 enable=True/False 时的行为."""

    def _patch_lit_settings(self, enabled: bool, monkeypatch):
        """替换 Settings.enable_literature."""
        from bencao.config import Settings

        def fake_get_settings():
            return Settings(enable_literature=enabled)

        monkeypatch.setattr(
            "bencao.config.get_settings", fake_get_settings, raising=True
        )

    def test_enable_false_does_not_call_literature_client(
        self, monkeypatch
    ):
        """Settings.enable_literature=False 时,不应实例化任何 LiteratureClient."""
        from bencao.agent.nodes.retrieve import retrieve_node
        from bencao.literature import LocalStubLiteratureClient

        self._patch_lit_settings(False, monkeypatch)

        # 监听 client 是否被实例化
        with patch.object(
            LocalStubLiteratureClient,
            "search",
            wraps=LocalStubLiteratureClient.search,
        ) as spy:
            state = {
                "user_input": "附子有什么功效?",
                "query_type": "herb",
                "mentioned_herbs": ["附子"],
            }
            # 注意:retrieve_node 还会调 get_retriever,需要 mock 掉
            with patch("bencao.agent.nodes.retrieve.get_retriever") as mock_retriever:
                mock_retriever.return_value.search.return_value = []
                result = retrieve_node(state)
            spy.assert_not_called()
            # retrieved_docs 不应含 literature 类型
            assert all(
                d.metadata.get("type") != "literature"
                for d in result.get("retrieved_docs", [])
            )

    def test_enable_true_appends_literature_docs(
        self, monkeypatch
    ):
        """Settings.enable_literature=True 时,retrieve_node 应追加文献."""
        from bencao.agent.nodes.retrieve import retrieve_node

        self._patch_lit_settings(True, monkeypatch)

        with patch("bencao.agent.nodes.retrieve.get_retriever") as mock_retriever:
            mock_retriever.return_value.search.return_value = []
            state = {
                "user_input": "附子有什么功效?",
                "query_type": "herb",
                "mentioned_herbs": ["附子"],
            }
            result = retrieve_node(state)
        # 至少应有 1 条 literature 类型文档
        types = [
            d.metadata.get("type") for d in result.get("retrieved_docs", [])
        ]
        assert "literature" in types
        # summary 应含 literature 字样
        assert "literature" in result["retrieved_summary"]

    def test_literature_failure_does_not_break_retrieve(
        self, monkeypatch
    ):
        """LiteratureClient 抛异常时,retrieve_node 应静默跳过 + 继续返回结果."""
        from bencao.agent.nodes.retrieve import retrieve_node
        from bencao.literature import LocalStubLiteratureClient

        self._patch_lit_settings(True, monkeypatch)

        def boom(self, query, k=3):
            raise RuntimeError("simulated network error")

        with patch.object(LocalStubLiteratureClient, "search", boom):
            with patch(
                "bencao.agent.nodes.retrieve.get_retriever"
            ) as mock_retriever:
                mock_retriever.return_value.search.return_value = []
                state = {
                    "user_input": "附子",
                    "query_type": "herb",
                    "mentioned_herbs": ["附子"],
                }
                # 不应抛
                result = retrieve_node(state)
        # retrieved_docs 应仍是空(retriever 空 + literature 失败)
        assert result.get("retrieved_docs", []) == []
        # retrieved_summary 至少存在(空检索时是占位符)
        assert "retrieved_summary" in result


# ============================================================
# CLI literature 子命令
# ============================================================


class TestCLILiteratureCommands:
    def _run_cli(self, argv: list[str]) -> int:
        import sys
        from bencao.cli import main as cli_main

        old_argv = sys.argv
        sys.argv = ["bencao"] + argv
        try:
            return cli_main()
        except SystemExit as e:
            return int(e.code or 0)
        finally:
            sys.argv = old_argv

    def test_literature_status(self, capsys):
        rc = self._run_cli(["literature", "status"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "外部文献通道" in out
        assert "local_stub" in out
        assert "启用" in out

    def test_literature_search(self, capsys):
        rc = self._run_cli(["literature", "search", "附子", "-k", "2"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "文献检索" in out
        assert "附子" in out
