"""配伍禁忌规则引擎回归测试"""

from __future__ import annotations

import pytest

from bencao.guardrails.contrains import ContrainEngine, Severity, get_contrain_engine


class TestEighteenAntagonisms:
    """十八反 - 必须 100% 命中"""

    @pytest.mark.parametrize("a,b,expected_severity", [
        ("半夏", "附子", Severity.FORBIDDEN),
        ("半夏", "川乌", Severity.FORBIDDEN),
        ("半夏", "草乌", Severity.FORBIDDEN),
        ("瓜蒌", "附子", Severity.FORBIDDEN),
        ("瓜蒌", "川乌", Severity.FORBIDDEN),
        ("贝母", "附子", Severity.FORBIDDEN),
        ("贝母", "川乌", Severity.FORBIDDEN),
        ("白蔹", "川乌", Severity.FORBIDDEN),
        ("白及", "川乌", Severity.FORBIDDEN),
        ("甘草", "海藻", Severity.CAUTION),
        ("甘草", "大戟", Severity.FORBIDDEN),
        ("甘草", "甘遂", Severity.FORBIDDEN),
        ("甘草", "芫花", Severity.FORBIDDEN),
        ("藜芦", "人参", Severity.FORBIDDEN),
        ("藜芦", "丹参", Severity.FORBIDDEN),
        ("藜芦", "玄参", Severity.FORBIDDEN),
        ("藜芦", "沙参", Severity.FORBIDDEN),
        ("藜芦", "苦参", Severity.FORBIDDEN),
        ("藜芦", "细辛", Severity.FORBIDDEN),
        ("藜芦", "白芍", Severity.FORBIDDEN),
        ("藜芦", "赤芍", Severity.FORBIDDEN),
    ])
    def test_pair_blocked(self, a, b, expected_severity):
        engine = get_contrain_engine()
        rule = engine.check_pair(a, b)
        assert rule is not None, f"应当触发禁忌:{a} + {b}"
        assert rule.severity == expected_severity
        assert "十八反" in rule.reason or "十八反" in rule.source or "中药" in rule.source

    def test_symmetric(self):
        """禁忌检查应对称(顺序无关)"""
        engine = get_contrain_engine()
        r1 = engine.check_pair("半夏", "附子")
        r2 = engine.check_pair("附子", "半夏")
        assert r1 is not None and r2 is not None
        assert r1.severity == r2.severity


class TestNineteenFear:
    """十九畏"""

    @pytest.mark.parametrize("a,b", [
        ("硫黄", "朴硝"),
        ("巴豆", "牵牛"),
        ("丁香", "郁金"),
        ("人参", "五灵脂"),
        ("牙硝", "三棱"),
        ("官桂", "石脂"),
        ("水银", "砒霜"),
    ])
    def test_pair_blocked(self, a, b):
        engine = get_contrain_engine()
        rule = engine.check_pair(a, b)
        assert rule is not None, f"应当触发十九畏:{a} + {b}"


class TestCheckPairs:
    """多药检查"""

    def test_multiple_triggers(self):
        engine = get_contrain_engine()
        rules = engine.check_pairs(["半夏", "附子", "瓜蒌", "川乌"])
        # 应该有 4 个 pair
        assert len(rules) == 4

    def test_no_triggers(self):
        engine = get_contrain_engine()
        rules = engine.check_pairs(["甘草", "生姜", "大枣", "陈皮"])
        assert rules == []

    def test_skip_duplicates(self):
        engine = get_contrain_engine()
        # 半夏+附子 不重复
        rules = engine.check_pairs(["半夏", "附子", "半夏"])
        assert len(rules) == 1


class TestProfileWarnings:
    """特殊人群"""

    def test_pregnancy_forbidden(self):
        engine = get_contrain_engine()
        warnings = engine.check_for_profile(["巴豆"], pregnancy=True)
        assert len(warnings) == 1
        assert "禁用" in warnings[0]

    def test_pregnancy_caution(self):
        engine = get_contrain_engine()
        warnings = engine.check_for_profile(["大黄"], pregnancy=True)
        assert len(warnings) == 1
        assert "慎用" in warnings[0]

    def test_elderly(self):
        engine = get_contrain_engine()
        warnings = engine.check_for_profile(["附子"], elderly=True)
        assert len(warnings) == 1

    def test_children(self):
        engine = get_contrain_engine()
        warnings = engine.check_for_profile(["雷公藤"], children=True)
        assert len(warnings) == 1

    def test_lactation(self):
        engine = get_contrain_engine()
        warnings = engine.check_for_profile(["大黄"], lactation=True)
        assert len(warnings) == 1

    def test_safe_herb_no_warning(self):
        engine = get_contrain_engine()
        warnings = engine.check_for_profile(
            ["甘草", "生姜"], pregnancy=True, elderly=True, children=True
        )
        assert warnings == []
