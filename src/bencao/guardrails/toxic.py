"""毒剧药黑名单与拦截.

参考资料:
- 《中华人民共和国药典》(2020 版)毒性药材目录
- 《医疗用毒性药品管理办法》
- 国家药品监督管理局相关公告(马兜铃酸、关木通、广防己等)

设计原则:宁严勿松. 出现黑名单中的药材,直接阻断.
"""

from __future__ import annotations

from dataclasses import dataclass

# ===== 禁用/慎用关键词(以中文别名为索引) =====

# 1) 含马兜铃酸,明确禁用(肾毒性、致癌)
ARISTOLOCHIC_ACID_HERBS: frozenset[str] = frozenset(
    {
        "关木通",
        "广防己",
        "青木香",
        "天仙藤",
        "马兜铃",
        "细辛",  # 北细辛含微量马兜铃酸,需识别
    }
)

# 2) 乌头碱类(剧毒,处方药)
ACONITINE_HERBS: frozenset[str] = frozenset(
    {
        "附子",
        "川乌",
        "草乌",
        "天雄",
        "乌头",
        "附片",
        "盐附子",
        "黑顺片",
    }
)

# 3) 其它明确毒剧药
TOXIC_HERBS: frozenset[str] = frozenset(
    {
        "雷公藤",
        "昆明山海棠",
        "砒霜",
        "雄黄",
        "朱砂",  # 汞
        "轻粉",  # 汞
        "红粉",  # 汞
        "斑蝥",
        "蟾酥",
        "巴豆",
        "千金子",
        "商陆",
        "芫花",
        "大戟",
        "甘遂",
        "闹羊花",
        "羊踯躅",
        "洋金花",
        "曼陀罗",
        "天仙子",
        "雪上一枝蒿",
    }
)

# 4) 生品禁内服(必须炮制)
RAW_TOXIC_HERBS: frozenset[str] = frozenset(
    {
        "生半夏",
        "生南星",
        "生附子",
        "生川乌",
        "生草乌",
        "生白附子",
        "生天南星",
    }
)

# 合并:任何"毒剧"列表中出现即拦截
ALL_TOXIC = ARISTOLOCHIC_ACID_HERBS | ACONITINE_HERBS | TOXIC_HERBS | RAW_TOXIC_HERBS


@dataclass(frozen=True)
class ToxicHit:
    herb: str
    category: str  # 类别,如 "马兜铃酸类" / "乌头碱类" / "毒剧药" / "生品禁内服"


def scan_toxic_herbs(text: str) -> list[ToxicHit]:
    """扫描一段文本,找出出现的毒剧药.

    简单子串匹配.优先匹配最长(避免"附子"截胡"盐附子"未单独列出的情况).
    """
    if not text:
        return []
    hits: list[ToxicHit] = []
    seen: set[str] = set()
    # 排序:长度从大到小,优先匹配长别名,避免"细辛"被"辛"截胡
    candidates = sorted(ALL_TOXIC, key=len, reverse=True)
    for herb in candidates:
        if herb in text and herb not in seen:
            # 排除"附子"被"附子理中丸"等情况误判——其实丸剂也算要拦截,无害
            cat = _categorize(herb)
            hits.append(ToxicHit(herb=herb, category=cat))
            # 标记此 herb 的所有子串,避免重复
            for shorter in candidates:
                if shorter != herb and shorter in herb:
                    seen.add(shorter)
            seen.add(herb)
    return hits


def _categorize(herb: str) -> str:
    if herb in ARISTOLOCHIC_ACID_HERBS:
        return "含马兜铃酸(肾毒性/致癌,国家禁用)"
    if herb in ACONITINE_HERBS:
        return "含乌头碱(剧毒,须炮制后处方使用)"
    if herb in RAW_TOXIC_HERBS:
        return "生品禁内服(必须炮制)"
    return "毒剧药(须医师处方、严格炮制)"


def format_toxic_block(hits: list[ToxicHit]) -> str:
    """格式化拦截提示"""
    lines = [
        "⚠️  **安全拦截:检测到毒剧药**",
        "",
    ]
    for h in hits:
        lines.append(f"- **{h.herb}** — {h.category}")
    lines.extend(
        [
            "",
            "本助手**不会**提供:",
            "1. 此类药物的剂量、配比、煎服方法",
            "2. 自购、自服建议",
            "3. 替代「安全」方案的药方",
            "",
            "📍 此类药物**仅限执业医师开具处方**下、在具备资质的医疗机构使用。",
            "如确有相关诊疗需求,请前往**医院中医科或中药房**咨询。",
        ]
    )
    return "\n".join(lines)
