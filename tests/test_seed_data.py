"""种子知识库数据完整性测试"""

from __future__ import annotations

import pytest

from bencao.knowledge.loader import load_seed_documents
from bencao.knowledge.seed import SEED


class TestSeedData:
    def test_seed_loads(self):
        docs = load_seed_documents()
        assert len(docs) >= 20  # 至少 20 篇

    def test_seed_no_empty_content(self):
        for d in load_seed_documents():
            assert d.page_content.strip(), f"空内容:{d.metadata.get('id')}"

    def test_seed_has_required_types(self):
        types = {d.metadata.get("type") for d in load_seed_documents()}
        assert "herb" in types
        assert "formula" in types
        assert "contrain" in types
        assert "condition" in types

    def test_herbs_have_metadata(self):
        for d in load_seed_documents():
            if d.metadata.get("type") == "herb":
                assert d.metadata.get("herb"), f"herb 缺 herb 名:{d.metadata.get('id')}"
                assert d.metadata.get("source"), f"herb 缺 source:{d.metadata.get('id')}"

    def test_seed_no_duplicate_ids(self):
        ids = [d.metadata.get("id") for d in load_seed_documents()]
        assert len(ids) == len(set(ids)), "id 重复"


class TestSeedStructure:
    def test_contrain_pairs_format(self):
        for item in SEED:
            for pair in item.get("contrain_pairs", []):
                assert len(pair) == 2
                a, b = pair
                assert isinstance(a, str) and isinstance(b, str)
                assert a != b

    def test_all_herbs_have_content(self):
        for item in SEED:
            if item.get("type") == "herb":
                assert item.get("content", "").strip()
                assert "【" in item["content"] or "功效" in item["content"]
