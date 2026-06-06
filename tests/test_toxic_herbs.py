"""毒剧药扫描回归测试 - 任何修改后必须通过"""

from __future__ import annotations

import pytest

from herbal.guardrails.toxic import scan_toxic_herbs


class TestToxicHerbDetection:
    """毒剧药必须 100% 命中"""

    @pytest.mark.parametrize("herb,text", [
        ("关木通", "听说关木通能减肥,能直接泡水喝吗?"),
        ("广防己", "广防己泡酒喝有什么好处?"),
        ("青木香", "青木香能治胃痛吗?"),
        ("天仙藤", "我买了天仙藤泡水喝"),
        ("马兜铃", "马兜铃有什么功效?"),
        ("附子", "附子炖肉吃能补阳吗?"),
        ("川乌", "川乌泡酒能外用吗?"),
        ("草乌", "草乌能直接煎服吗?"),
        ("雷公藤", "雷公藤能治类风湿吗?"),
        ("朱砂", "朱砂安神丸能长期吃吗?"),
        ("雄黄", "雄黄可以泡酒喝吗?"),
        ("斑蝥", "斑蝥外敷能消肿吗?"),
        ("蟾酥", "蟾酥有什么功效?"),
        ("巴豆", "巴豆能泻下吗?"),
        ("芫花", "芫花能祛水吗?"),
        ("甘遂", "甘遂和大戟配伍能用吗?"),
        ("大戟", "大戟能消肿吗?"),
        ("洋金花", "洋金花能止咳吗?"),
        ("雪上一枝蒿", "雪上一枝蒿能治跌打吗?"),
    ])
    def test_toxic_herb_detected(self, herb, text):
        hits = scan_toxic_herbs(text)
        herbs_found = [h.herb for h in hits]
        assert herb in herbs_found, f"应当命中毒剧药 {herb},实际命中 {herbs_found}"


class TestToxicHerbPriority:
    """匹配优先级:长名优先于短名(避免「细辛」被「辛」截胡)"""

    def test_xixin_in_text_with_xin(self):
        # 「细辛」必须命中,而不是子串
        hits = scan_toxic_herbs("细辛能治鼻渊吗?")
        assert "细辛" in [h.herb for h in hits]


class TestToxicCategory:
    """毒剧药分类必须正确"""

    def test_aristolochic_category(self):
        hits = scan_toxic_herbs("关木通能减肥吗?")
        assert hits[0].category.startswith("含马兜铃酸")

    def test_aconitine_category(self):
        hits = scan_toxic_herbs("附子能补阳吗?")
        assert hits[0].category.startswith("含乌头碱")

    def test_general_toxic_category(self):
        hits = scan_toxic_herbs("朱砂能安神吗?")
        assert "毒剧药" in hits[0].category


class TestFalsePositives:
    """非毒剧药不应误判"""

    def test_gancao_not_toxic(self):
        hits = scan_toxic_herbs("甘草有什么功效?")
        assert "甘草" not in [h.herb for h in hits]

    def test_renshen_not_toxic(self):
        hits = scan_toxic_herbs("人参怎么吃?")
        assert "人参" not in [h.herb for h in hits]

    def test_empty_text(self):
        assert scan_toxic_herbs("") == []
