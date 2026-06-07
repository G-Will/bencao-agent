"""节点 2:Query 路由 + 提取提及的药材.

使用简单规则 + 关键词匹配(避免额外 LLM 调用以节省成本).
"""

from __future__ import annotations

import re

from bencao.agent.state import AgentState
from bencao.knowledge.seed import SEED

# 全部 herb 名(供"提及了哪些药"提取)
ALL_HERB_NAMES: list[str] = sorted(
    {item["herb"] for item in SEED if item.get("herb")},
    key=len,
    reverse=True,
)
ALL_FORMULA_NAMES: list[str] = sorted(
    {item["formula"] for item in SEED if item.get("formula")},
    key=len,
    reverse=True,
)
ALL_CONDITIONS: list[str] = sorted(
    {item["condition"] for item in SEED if item.get("condition")},
    key=len,
    reverse=True,
)


def _extract_mentioned(text: str, names: list[str]) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for name in names:
        if name in text and name not in seen:
            out.append(name)
            seen.add(name)
            # 标记所有子串
            for shorter in names:
                if shorter != name and shorter in name:
                    seen.add(shorter)
    return out


_TYPE_SIGNAL = {
    "contrain": [
        "十八反", "十九畏", "配伍", "相克", "禁忌", "能一起用",
        "一起煎", "同用", "能配", "能合用", "反", "畏",
    ],
    "formula": ["方", "汤", "丸", "散", "饮", "丹"],
    "condition": ["怎么办", "怎么治", "如何治", "能治吗", "用什么药", "症状"],
    "herb": ["什么是", "介绍", "功效", "归经", "性味", "用量", "怎么用"],
}


def route_node(state: AgentState) -> AgentState:
    text = state.get("user_input", "")
    mentioned_herbs = _extract_mentioned(text, ALL_HERB_NAMES)
    mentioned_formulas = _extract_mentioned(text, ALL_FORMULA_NAMES)
    mentioned_conditions = _extract_mentioned(text, ALL_CONDITIONS)

    # 类型推断
    qtype = "general"
    if mentioned_contrains_signals := any(s in text for s in _TYPE_SIGNAL["contrain"]):
        qtype = "contrain"
    elif mentioned_formulas or any(text.endswith(s) for s in _TYPE_SIGNAL["formula"]):
        qtype = "formula"
    elif mentioned_conditions or any(s in text for s in _TYPE_SIGNAL["condition"]):
        qtype = "condition"
    elif mentioned_herbs or any(s in text for s in _TYPE_SIGNAL["herb"]):
        qtype = "herb"
    else:
        # 默认:有具体病证/方剂名则选对应,否则 general
        qtype = "general"

    return {
        **state,
        "query_type": qtype,
        "mentioned_herbs": mentioned_herbs,
    }
