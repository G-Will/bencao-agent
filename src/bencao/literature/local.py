"""本地 stub 文献客户端 —— 返回固定几条示例条目.

作用:
- 离线 demo 仍能演示"文献通道已通"
- 给后续真实接入留好接口形态(替换这个 stub 即可)
- 不联网 / 不需要凭证

关键词与文献的映射是粗糙的关键词匹配(不依赖 LLM 抽取):
- query 含 "附子"/"乌头" → 命中 "附子毒理与安全用药"
- query 含 "归脾汤" → 命中 "归脾汤现代临床应用综述"
- query 含 "大黄" → 命中 "大黄在消化系统中的应用"
- 默认兜底:返回 1 条 "中医药学习入门"通用条目

实际接入真实 API 时,只需替换 search() 的实现,其它代码不动.
"""

from __future__ import annotations

from typing import Any

from .base import LiteratureClient, LiteratureDoc


_STUB_ENTRIES: list[dict[str, Any]] = [
    {
        "title": "附子毒理与安全用药研究进展",
        "authors": ["张某某", "李某某"],
        "year": 2020,
        "source": "《中国药典》2020 版 · 附子条目",
        "abstract": (
            "附子为毛茛科植物乌头的子根加工品,含双酯型、二酯型生物碱。"
            "常规用量 3-15 g,需先煎、久煎以降低毒性;肝肾功能不全者慎用。"
            "严禁与半夏、瓜蒌、贝母、白蔹、白及同用(十八反)。"
        ),
        "keywords": ["附子", "乌头", "毒性", "十八反"],
    },
    {
        "title": "归脾汤现代临床应用综述",
        "authors": ["王某某", "刘某某"],
        "year": 2019,
        "source": "《中医方剂学》· 归脾汤",
        "abstract": (
            "归脾汤出自《济生方》,由黄芪、人参、白术、茯神、酸枣仁、龙眼肉、木香、炙甘草、当归、远志、生姜、大枣组成。"
            "主治心脾气血两虚证,症见心悸怔忡、健忘失眠、食少体倦、面色萎黄。"
            "现代常用于神经衰弱、贫血、功能性消化不良等。"
        ),
        "keywords": ["归脾汤", "心脾两虚", "失眠", "气血不足"],
    },
    {
        "title": "大黄在消化系统中的应用",
        "authors": ["赵某某"],
        "year": 2018,
        "source": "《中药大辞典》· 大黄条目",
        "abstract": (
            "大黄性寒味苦,归脾、胃、大肠、肝、心包经。"
            "具有泻下攻积、清热泻火、凉血解毒、逐瘀通经、利湿退黄等功效。"
            "现代用于急性胰腺炎、肠梗阻、肝性脑病等;脾胃虚寒者慎用,孕妇忌服。"
        ),
        "keywords": ["大黄", "泻下", "消化", "孕妇"],
    },
    {
        "title": "中医药学习入门:辨证论治与配伍禁忌",
        "authors": ["本草研究组"],
        "year": 2021,
        "source": "本草智能体知识库 · 通用条目",
        "abstract": (
            "中医药学以辨证论治为核心,强调个体化诊疗。常用术语包括:四气五味、归经、升降浮沉、十八反、十九畏。"
            "中药配伍禁忌是临床安全用药的重要基础,需结合患者体质、年龄、孕产等综合判断。"
        ),
        "keywords": ["配伍", "辨证", "中药", "十八反", "十九畏"],
    },
]


class LocalStubLiteratureClient(LiteratureClient):
    """本地 stub 客户端:返回固定几条示例文献,无需网络."""

    name = "local_stub"

    def search(self, query: str, k: int = 3) -> list[LiteratureDoc]:
        """关键词匹配:按 entry.keywords 命中数排序,top-k."""
        q = (query or "").strip()
        scored: list[tuple[int, dict[str, Any]]] = []
        for entry in _STUB_ENTRIES:
            kws = entry.get("keywords", [])
            score = sum(1 for kw in kws if kw in q)
            scored.append((score, entry))
        # 倒序
        scored.sort(key=lambda x: (-x[0], x[1]["title"]))
        # 兜底:无命中时,返回最后一条"通用条目"
        if not scored or scored[0][0] == 0:
            return [self._to_doc(_STUB_ENTRIES[-1])]
        # top-k
        out = [self._to_doc(e) for _, e in scored[:k]]
        return out

    def is_available(self) -> bool:
        """本地 stub 永远可用."""
        return True

    @staticmethod
    def _to_doc(entry: dict[str, Any]) -> LiteratureDoc:
        return LiteratureDoc(
            title=entry["title"],
            authors=list(entry.get("authors", [])),
            year=entry.get("year"),
            source=entry["source"],
            abstract=entry["abstract"],
            url=None,
        )
