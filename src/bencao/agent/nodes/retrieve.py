"""节点 3:检索 + 配伍禁忌自检"""

from __future__ import annotations

from bencao.agent.state import AgentState
from bencao.guardrails.contrains import get_contrain_engine
from bencao.retrieval.hybrid import get_retriever


def retrieve_node(state: AgentState) -> AgentState:
    text = state.get("user_input", "")
    qtype = state.get("query_type", "general")
    mentioned = state.get("mentioned_herbs", [])

    retriever = get_retriever()

    # 1) 主检索:按类型过滤
    filter_type_map = {
        "herb": "herb",
        "formula": "formula",
        "contrain": "contrain",
        "condition": "condition",
        "general": None,
    }
    filter_type = filter_type_map.get(qtype)
    results = retriever.search(text, k=6, filter_type=filter_type)

    # 2) 若提到了具体药,但没匹配到该药,补一次精确检索
    if mentioned and not any(
        r.document.metadata.get("herb") in mentioned for r in results
    ):
        for herb in mentioned[:2]:
            extra = retriever.search(herb, k=3, filter_herb=herb)
            for r in extra:
                if r not in results:
                    results.append(r)

    # 3) 配伍禁忌自检(若提到 2+ 味药)
    triggered = []
    if len(mentioned) >= 2:
        engine = get_contrain_engine()
        for rule in engine.check_pairs(mentioned):
            triggered.append({
                "pair": sorted(rule.pair),
                "severity": rule.severity.value,
                "reason": rule.reason,
                "source": rule.source,
            })
        # 顺便检查 profile 警示(默认按"非孕、非老、非幼"处理,这里不入)
    elif len(mentioned) == 1:
        # 单味:查它的禁忌对
        engine = get_contrain_engine()
        # 通过它的 Document metadata 查
        for r in results:
            h = r.document.metadata.get("herb", "")
            if h and h != mentioned[0]:
                rule = engine.check_pair(mentioned[0], h)
                if rule is not None:
                    triggered.append({
                        "pair": sorted(rule.pair),
                        "severity": rule.severity.value,
                        "reason": rule.reason,
                        "source": rule.source,
                    })

    # 4) 外部文献通道(可选,默认关闭)
    #    - enable_literature=False 时:跳过,行为与今天完全一致
    #    - enable_literature=True 时:调用 LiteratureClient.search() 追加文献
    #      到 retrieved_docs 与 retrieved_summary(不替换现有 BM25 + Dense)
    literature_docs = _maybe_fetch_literature(text)
    if literature_docs:
        from dataclasses import dataclass
        # 包装为 HybridSearchResult 兼容结构,让后续摘要渲染逻辑复用
        @dataclass
        class _LitResult:
            document: any
        for d in literature_docs:
            results.append(_LitResult(document=d))

    # 5) 格式化检索摘要给 LLM
    parts: list[str] = []
    for i, r in enumerate(results, 1):
        md = r.document.metadata
        # 文献类条目特殊显示:title + source
        if md.get("type") == "literature":
            title = md.get("title", "")
            source = md.get("source", "")
            body = r.document.page_content.strip()
            parts.append(f"[{i}] literature - 《{title}》(source: {source})\n{body}\n")
            continue
        herb_or_formula = md.get("herb") or md.get("formula") or md.get("condition") or md.get("id", "")
        title = f"[{i}] {md.get('type', 'doc')} - {herb_or_formula} (source: {md.get('source', '')})"
        body = r.document.page_content.strip()
        parts.append(f"{title}\n{body}\n")

    summary = "\n---\n".join(parts) if parts else "(无相关知识库条目)"

    return {
        **state,
        "retrieved_docs": [r.document for r in results],
        "retrieved_summary": summary,
        "triggered_contrains": triggered,
    }


def _maybe_fetch_literature(query: str) -> list:
    """根据 Settings.enable_literature 决定是否调用 LiteratureClient.

    Returns:
        list of langchain Document(若有);否则 [].

    安全约束:
    - enable_literature=False → 不实例化任何客户端,行为与今天完全一致
    - 客户端不可用(is_available=False)→ 静默跳过,不报错
    - 客户端调用异常 → 静默跳过 + 打印警告到 stderr,不阻断主流程
    """
    import sys
    try:
        from bencao.config import get_settings
        s = get_settings()
    except Exception:
        return []
    if not s.enable_literature:
        return []

    try:
        from bencao.literature import LocalStubLiteratureClient
        client = LocalStubLiteratureClient()
    except Exception as e:
        sys.stderr.write(f"⚠️  LiteratureClient 初始化失败:{type(e).__name__}: {e}\n")
        sys.stderr.flush()
        return []

    if not client.is_available():
        return []

    try:
        docs = client.search(query, k=3)
        return [d.to_langchain_document() for d in docs]
    except Exception as e:
        sys.stderr.write(f"⚠️  LiteratureClient.search() 失败:{type(e).__name__}: {e}\n")
        sys.stderr.flush()
        return []
