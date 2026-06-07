"""十八反、十九畏、妊娠/特殊人群禁忌 - 结构化规则库.

参考资料:
- 《中华人民共和国药典》(2020 版) "成方制剂中本药典未收载的药材"等
- 《中国药典临床用药须知》(中药饮片卷)
- 中医药高等教育规划教材《中药学》

数据结构:每条规则明确禁忌对、理由、严重程度、来源.
调用方式:ContrainEngine.check_pair(a, b) / .check_for_profile(herbs, profile)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Severity(str, Enum):
    FORBIDDEN = "禁用"        # 不可同用
    CAUTION = "慎用"          # 需医师指导
    INFO = "提示"             # 仅供参考


@dataclass(frozen=True)
class ContrainRule:
    pair: frozenset[str]  # 药对(a,b)
    severity: Severity
    reason: str
    source: str  # 出处,如"《中国药典》"


# ===== 十八反 =====
# 歌诀:"本草明言十八反,半蒌贝蔹及攻乌,藻戟遂芫俱战草,诸参辛芍叛藜芦"
# 解释:
#   半(半夏) 蒌(瓜蒌/全瓜蒌/瓜蒌皮/瓜蒌子) 贝(贝母/川贝/浙贝) 蔹(白蔹/白及)
#     ——反 乌(乌头/川乌/草乌/附子)
#   藻(海藻) 戟(大戟) 遂(甘遂) 芫(芫花)
#     ——反 草(甘草)
#   诸参(人参/丹参/沙参/玄参/苦参) 辛(细辛) 芍(白芍/赤芍)
#     ——叛 藜芦

EIGHTEEN_ANTAGONISMS: list[ContrainRule] = [
    # 乌头类(川乌/草乌/附子)反 半夏/瓜蒌/贝母/白蔹/白及
    ContrainRule(
        pair=frozenset({"半夏", "川乌"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:半夏反乌头类(含附子、草乌)",
        source="《中国药典》/《中药学》",
    ),
    ContrainRule(
        pair=frozenset({"半夏", "草乌"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:半夏反乌头类",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"半夏", "附子"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:半夏反附子(乌头子类)",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"瓜蒌", "川乌"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:瓜蒌反乌头类",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"瓜蒌", "草乌"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:瓜蒌反乌头类",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"瓜蒌", "附子"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:瓜蒌反附子",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"贝母", "川乌"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:贝母(川贝/浙贝)反乌头类",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"贝母", "草乌"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:贝母反乌头类",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"贝母", "附子"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:贝母反附子",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"白蔹", "川乌"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:白蔹反乌头类",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"白及", "川乌"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:白及反乌头类",
        source="《中国药典》",
    ),
    # 甘草反 海藻/大戟/甘遂/芫花
    ContrainRule(
        pair=frozenset({"甘草", "海藻"}),
        severity=Severity.CAUTION,
        reason="十八反:甘草反海藻(传统视为反,古今医家有用之者,需医师判断)",
        source="《中国药典》/《中药学》",
    ),
    ContrainRule(
        pair=frozenset({"甘草", "大戟"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:甘草反大戟",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"甘草", "甘遂"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:甘草反甘遂",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"甘草", "芫花"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:甘草反芫花",
        source="《中国药典》",
    ),
    # 藜芦反 诸参/细辛/芍药
    ContrainRule(
        pair=frozenset({"藜芦", "人参"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:藜芦反人参",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"藜芦", "丹参"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:藜芦反丹参",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"藜芦", "沙参"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:藜芦反沙参",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"藜芦", "玄参"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:藜芦反玄参",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"藜芦", "苦参"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:藜芦反苦参",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"藜芦", "细辛"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:藜芦反细辛",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"藜芦", "白芍"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:藜芦反白芍",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"藜芦", "赤芍"}),
        severity=Severity.FORBIDDEN,
        reason="十八反:藜芦反赤芍",
        source="《中国药典》",
    ),
]


# ===== 十九畏 =====
# 歌诀:"硫黄畏朴硝,水银畏砒霜,狼毒畏密陀僧,巴豆畏牵牛,丁香畏郁金,
#        川乌/草乌畏犀角,牙硝畏三棱,官桂畏石脂,人参畏五灵脂"
# 注:"畏"与"反"程度有别,但同样应避免同用

NINETEEN_FEAR: list[ContrainRule] = [
    ContrainRule(
        pair=frozenset({"硫黄", "朴硝"}),
        severity=Severity.CAUTION,
        reason="十九畏:硫黄畏朴硝",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"巴豆", "牵牛"}),
        severity=Severity.FORBIDDEN,
        reason="十九畏:巴豆畏牵牛(牵牛子)",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"丁香", "郁金"}),
        severity=Severity.CAUTION,
        reason="十九畏:丁香畏郁金",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"川乌", "犀角"}),
        severity=Severity.CAUTION,
        reason="十九畏:川乌畏犀角(犀牛角,现多用水牛角代)",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"牙硝", "三棱"}),
        severity=Severity.CAUTION,
        reason="十九畏:牙硝(芒硝)畏三棱",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"官桂", "石脂"}),
        severity=Severity.CAUTION,
        reason="十九畏:官桂(肉桂)畏石脂(赤石脂)",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"人参", "五灵脂"}),
        severity=Severity.CAUTION,
        reason="十九畏:人参畏五灵脂",
        source="《中国药典》",
    ),
    ContrainRule(
        pair=frozenset({"水银", "砒霜"}),
        severity=Severity.FORBIDDEN,
        reason="十九畏:水银畏砒霜(剧毒,均禁用)",
        source="《中国药典》",
    ),
]


# ===== 妊娠禁忌 =====
# 禁用:毒剧药、峻下逐水、破血逐瘀
# 慎用:通经祛瘀、行气破滞、辛热滑利

PREGNANCY_FORBIDDEN: frozenset[str] = frozenset(
    {
        # 毒剧
        "巴豆", "牵牛子", "大戟", "芫花", "甘遂", "商陆", "麝香",
        "三棱", "莪术", "水蛭", "虻虫",
        # 破血
        "斑蝥", "蟾酥", "雄黄", "砒霜", "轻粉", "洋金花",
    }
)

PREGNANCY_CAUTION: frozenset[str] = frozenset(
    {
        # 活血化瘀
        "桃仁", "红花", "大黄", "枳实", "附子", "肉桂", "干姜",
        "牛膝", "川芎", "丹皮", "丹参", "益母草", "麝香", "枳壳",
        "木通", "通草", "瞿麦",
    }
)


# ===== 特殊人群提示 =====
ELDERLY_CAUTION: frozenset[str] = frozenset(
    {"附子", "麻黄", "细辛", "大黄", "芒硝", "甘遂", "大戟"}
)

CHILDREN_CAUTION: frozenset[str] = frozenset(
    {"附子", "雷公藤", "朱砂", "雄黄", "巴豆", "芦荟", "麻黄"}
)

# 哺乳期
LACTATION_CAUTION: frozenset[str] = frozenset(
    {"大黄", "番泻叶", "芦荟", "麦芽", "逍遥散"}  # 麦芽回奶
)


# ===== 规则引擎 =====

class ContrainEngine:
    """配伍禁忌与人群禁忌查询引擎"""

    def __init__(self) -> None:
        self._rules: list[ContrainRule] = list(EIGHTEEN_ANTAGONISMS) + list(NINETEEN_FEAR)
        # 索引:pair -> rule
        self._pair_index: dict[frozenset[str], ContrainRule] = {
            r.pair: r for r in self._rules
        }

    def check_pair(self, a: str, b: str) -> ContrainRule | None:
        """检查 a 和 b 是否构成禁忌对.返回规则或 None"""
        if a == b:
            return None
        pair = frozenset({a, b})
        return self._pair_index.get(pair)

    def check_pairs(self, herbs: list[str]) -> list[ContrainRule]:
        """给定一组药材,列出所有触发的禁忌对"""
        triggered: list[ContrainRule] = []
        seen: set[frozenset[str]] = set()
        for i, a in enumerate(herbs):
            for b in herbs[i + 1 :]:
                pair = frozenset({a, b})
                if pair in seen:
                    continue
                rule = self._pair_index.get(pair)
                if rule is not None:
                    triggered.append(rule)
                    seen.add(pair)
        return triggered

    def check_for_profile(
        self, herbs: list[str], *, pregnancy: bool = False, elderly: bool = False,
        children: bool = False, lactation: bool = False,
    ) -> list[str]:
        """基于用户状态返回禁忌提示(字符串列表)"""
        warnings: list[str] = []
        for h in herbs:
            if pregnancy and h in PREGNANCY_FORBIDDEN:
                warnings.append(f"**{h}** 妊娠禁用 — {self._pregnancy_reason(h)}")
            elif pregnancy and h in PREGNANCY_CAUTION:
                warnings.append(f"**{h}** 妊娠慎用 — 应在医师指导下使用")
            if elderly and h in ELDERLY_CAUTION:
                warnings.append(f"**{h}** 老年人慎用 — 药性峻烈,需医师评估")
            if children and h in CHILDREN_CAUTION:
                warnings.append(f"**{h}** 儿童慎用/禁用 — 不良反应风险高")
            if lactation and h in LACTATION_CAUTION:
                warnings.append(f"**{h}** 哺乳期慎用 — 可能影响乳汁分泌或经乳汁分泌")
        return warnings

    @staticmethod
    def _pregnancy_reason(herb: str) -> str:
        reasons: dict[str, str] = {
            "巴豆": "峻下逐水,刺激性强,可致流产",
            "牵牛子": "泻下逐水,致畸/流产风险",
            "三棱": "破血行气,孕妇绝对禁用",
            "莪术": "破血行气,孕妇绝对禁用",
            "水蛭": "破血逐瘀,可致流产",
            "麝香": "活血通窍,孕妇禁用",
            "斑蝥": "大毒,致畸/流产",
            "蟾酥": "大毒,致流产",
        }
        return reasons.get(herb, "妊娠期禁用(详见药典/中药学)")


# 单例
_default_engine: ContrainEngine | None = None


def get_contrain_engine() -> ContrainEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = ContrainEngine()
    return _default_engine
