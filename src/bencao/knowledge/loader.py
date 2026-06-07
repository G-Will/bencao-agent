"""种子知识库加载器:从 data/seed.py 加载结构化数据,转为 LangChain Document.

设计:
- 每条知识一个 Document
- metadata: {type, herb, source, contraindications:[...]}
- 适合 hybrid search(BM25 抓精确药名,dense 抓语义)
- 毒剧药不会被排除——它们仍可被检索到药理知识,只是 *不能* 给剂量/自服建议
"""

from __future__ import annotations

from langchain_core.documents import Document

from bencao.knowledge.seed import SEED


def load_seed_documents() -> list[Document]:
    """加载种子知识库,转为 LangChain Document 列表."""
    docs: list[Document] = []
    for raw in SEED:
        metadata: dict[str, str] = {
            "id": raw.get("id", ""),
            "type": raw.get("type", "general"),
            "herb": raw.get("herb", ""),
            "formula": raw.get("formula", ""),
            "condition": raw.get("condition", ""),
            "tags": ",".join(raw.get("tags", [])),
            "source": raw.get("source", ""),
        }
        # 提取禁忌对到 metadata(便于过滤)
        pairs = raw.get("contrain_pairs", [])
        if pairs:
            metadata["contrain_pairs"] = ",".join(
                sorted(p[0] + "|" + p[1] for p in pairs)
            )
        # 移除空值
        metadata = {k: v for k, v in metadata.items() if v}
        docs.append(
            Document(
                page_content=raw["content"],
                metadata=metadata,
            )
        )
    return docs


if __name__ == "__main__":
    docs = load_seed_documents()
    print(f"Loaded {len(docs)} documents")
    by_type: dict[str, int] = {}
    for d in docs:
        by_type[d.metadata.get("type", "?")] = by_type.get(d.metadata.get("type", "?"), 0) + 1
    for t, n in sorted(by_type.items()):
        print(f"  {t}: {n}")
