"""BM25 检索器:用 jieba 分词 + rank_bm25 实现中文精确检索.

为什么需要 BM25:
- 用户搜"附子""半夏""归脾汤"这类专名,dense retrieval 经常不够准
- 十八反/十九畏这种"规则型"知识,关键词匹配比语义匹配更可靠
- 混合检索的两条腿之一

数据结构:预构建的 BM25 索引(进程内),在 ingest 时一次性建立.
"""

from __future__ import annotations

import jieba
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

# 注入一些中医药专有词到 jieba 词典,提升分词准确性
for word in [
    "十八反", "十九畏", "配伍禁忌", "归脾汤", "四君子汤", "四物汤",
    "理中丸", "四逆汤", "附子理中丸", "麻黄汤", "桂枝汤", "银翘散",
    "桑菊饮", "柴胡疏肝散", "黄芪建中汤", "龙胆泻肝汤", "玉女煎",
    "六味地黄丸", "金匮肾气丸", "天王补心丹", "黄连温胆汤",
    "安神定志丸", "良附丸", "保和丸", "一贯煎", "消渴方",
    "芍药甘草汤", "归脾丸", "玉屏风散", "参苓白术散",
    "附子", "川乌", "草乌", "半夏", "瓜蒌", "贝母", "白蔹", "白及",
    "海藻", "大戟", "甘遂", "芫花", "藜芦",
    "人参", "丹参", "沙参", "玄参", "苦参", "细辛", "白芍", "赤芍",
    "甘草", "麻黄", "大黄", "细辛", "生地黄", "熟地黄", "茯苓",
    "白术", "生姜", "干姜", "大枣", "当归", "川芎", "黄芩", "黄连",
    "桂枝", "白芍", "柴胡", "枳实", "枳壳", "陈皮", "半夏",
    "朱砂", "雄黄", "轻粉", "雷公藤", "斑蝥", "蟾酥", "巴豆",
    "关木通", "广防己", "青木香", "天仙藤", "马兜铃",
    "中草药", "中药", "中成药", "望闻问切", "四诊合参", "辨证论治",
    "道地药材", "炮制", "方剂", "君臣佐使", "气虚", "血虚", "阴虚", "阳虚",
    "脾胃虚寒", "心脾两虚", "肝郁", "心悸", "失眠", "不寐", "消渴",
]:
    jieba.add_word(word)


def tokenize(text: str) -> list[str]:
    """分词:用 jieba + 简单清洗"""
    import re
    text = re.sub(r"[\n\r\t]+", " ", text)
    tokens = jieba.lcut_for_search(text)
    # 过滤:只保留长度 >=1 的中文/数字/字母
    return [t.strip() for t in tokens if t.strip() and not all(c in " \t\n\r" for c in t)]


class BM25Retriever:
    """进程内 BM25 检索器.数据量小(几十~几千条)时足够,无需额外服务."""

    def __init__(self, documents: list[Document]) -> None:
        self.docs = documents
        self._corpus: list[list[str]] = [tokenize(d.page_content) for d in documents]
        self._bm25 = BM25Okapi(self._corpus)

    def search(self, query: str, k: int = 5) -> list[Document]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        # 取 top-k
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        # 过滤:分数 > 0
        return [self.docs[i] for i in top_indices if scores[i] > 0]
