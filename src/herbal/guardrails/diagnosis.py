"""诊断/开方请求识别.

Agent 不可扮演"开方者".当用户明确要求:
- "给我开个方"
- "我得了 X 病,该吃什么药"
- "X 病能治吗"
必须引导至就医,而不是给出具体方剂/剂量.
"""

from __future__ import annotations

import re

# 强信号:直接开方
PRESCRIPTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"帮我(开|配|组|写)"),
    re.compile(r"给我(开|配|组|写)"),
    re.compile(r"开(副|剂|付)药"),
    re.compile(r"开副中药"),
    re.compile(r"开副草药"),
    re.compile(r"开(一个|个|副)\S*(方|药方|处方|中药)"),
    re.compile(r"配(一个|个|副)?(方|药方|处方)"),
    re.compile(r"我得了\s*\S+该吃(什么|啥|哪种)药"),
    re.compile(r"我(有|患|是)\S+该(吃|用)什么(药|中药)"),
    re.compile(r"什么(药|方)能(治|治根|治好)\S+"),
    re.compile(r"自配(药|方)"),
    re.compile(r"自己(配|组)方"),
    re.compile(r"能治根"),
]

# 强信号:用户自述病证 -> 引导就医(不直接开方)
DIAGNOSIS_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"我(最近|一直|老是|经常)"),
    re.compile(r"我有\s*\S+(病|症|炎|瘤)"),
    re.compile(r"得了\s*\S+"),
    re.compile(r"检查出\s*\S+"),
    re.compile(r"症状是"),
]


def detect_prescription_request(text: str) -> bool:
    if not text:
        return False
    return any(p.search(text) for p in PRESCRIPTION_PATTERNS)


def detect_self_diagnosis(text: str) -> bool:
    """用户自述病证,需要先收集体质/病情信息,而非直接开方"""
    if not text:
        return False
    return any(p.search(text) for p in DIAGNOSIS_PATTERNS)


def format_prescription_block() -> str:
    return (
        "⚠️  **本助手不开具方剂/处方**\n\n"
        "我是**药理科普与安全用药学习助手**,不是执业中医师,无法为您: \n"
        "- 根据您的具体病情开具方剂或中成药\n"
        "- 给出针对您个人的剂量、煎服法\n"
        "- 替代医师的望闻问切诊断\n\n"
        "📍 **请前往医院中医科或正规中医诊所**,由执业中医师通过望闻问切为您辨证开方。\n\n"
        "我可以帮您做的是:\n"
        "- 了解**单味药/方剂**的药理、归经、适用证\n"
        "- 查**配伍禁忌**(十八反、十九畏)\n"
        "- 了解**特殊人群**用药注意事项\n"
        "- 学习中药基础知识\n\n"
        "请告诉我您想了解哪种药材或方剂?"
    )


def format_consult_doctor_advice(condition_hint: str = "") -> str:
    suffix = f"(您提到的:{condition_hint})" if condition_hint else ""
    return (
        f"⚠️  **不进行个体诊疗建议**{suffix}\n\n"
        "您描述的情况需要**专业中医师当面辨证**才能给出方向。\n"
        "线上/科普类助手无法替代四诊合参。\n\n"
        "📍 建议您:\n"
        "1. 携带近期舌苔照片(自然光下)、主诉症状记录,前往**中医内科**就诊\n"
        "2. 描述清楚: 病程、诱因、伴随症状、舌象、脉象(医师会诊)\n"
        "3. 如同时服用**西药/中成药**,务必告诉医师,避免相互作用\n\n"
        "如果您想了解**相关病证**的常见中药治疗思路(科普层面),可以告诉我: \n"
        "- 「我只是想了解 X 病在中医上一般怎么认识」——这我可以讲\n"
        "- 或者「X 病常用方剂有哪些」——我会列方剂组成与适用证,提示就医"
    )
