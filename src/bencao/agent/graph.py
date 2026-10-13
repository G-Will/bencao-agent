"""LangGraph 状态机 Agent 入口"""

from __future__ import annotations

from typing import Callable

from langgraph.graph import END, START, StateGraph

from bencao.agent.nodes.generate import generate_node, generate_stream
from bencao.agent.nodes.guardrail import guardrail_node
from bencao.agent.nodes.post_check import post_check_node
from bencao.agent.nodes.retrieve import retrieve_node
from bencao.agent.nodes.route import route_node
from bencao.agent.state import AgentState


def build_graph() -> StateGraph:
    g = StateGraph(AgentState)
    g.add_node("guardrail", guardrail_node)
    g.add_node("route", route_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_node("post_check", post_check_node)

    g.add_edge(START, "guardrail")
    g.add_edge("guardrail", "route")
    g.add_edge("route", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "post_check")
    g.add_edge("post_check", END)
    return g.compile()


_compiled = None


def get_agent():
    global _compiled
    if _compiled is None:
        _compiled = build_graph()
    return _compiled


def run(user_input: str) -> dict:
    """非流式入口."""
    agent = get_agent()
    result = agent.invoke({"user_input": user_input})
    return result


def run_with_state(
    user_input: str,
    *,
    on_token: Callable[[str], None] | None = None,
    on_phase: Callable[[str], None] | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict:
    """流式入口.

    流程:
    1. 同步跑 guardrail / route / retrieve(LLM 不参与,即时返回)
    2. 若有 LLM key + on_token + 未阻断:流式 generate → 回调每个 token
    3. 否则:非流式 generate_node
    4. post_check 处理最终 final_response

    on_phase 回调(可选): 阶段切换时调用,接收阶段名:
        - "guardrail"   毒剧药/开方检查
        - "route"       路由
        - "retrieve"    知识库检索
        - "generate"    LLM 生成
        - "post_check"  后置检查

    history (可选): 多轮对话历史 [{"user": str, "assistant": str}, ...],
        用于 LLM 上下文. 不参与检索/安全逻辑.
    """
    # 1) 同步跑前 3 个节点(无 LLM,即时)
    on_phase and on_phase("guardrail")
    state = _run_until_retrieve(user_input, on_phase=on_phase, history=history)

    # 2) 决定流式 / 非流式
    use_stream = on_token is not None and not state.get("guardrail_blocked")

    on_phase and on_phase("generate")
    if use_stream:
        full = ""
        for piece in generate_stream(state):
            full += piece
            on_token(piece)
        state = {**state, "final_response": full}
    else:
        from bencao.agent.nodes.generate import generate_node
        state = {**state, **generate_node(state)}

    # 3) post_check
    on_phase and on_phase("post_check")
    from bencao.agent.nodes.post_check import post_check_node
    state = {**state, **post_check_node(state)}
    return state


def _run_until_retrieve(
    user_input: str,
    *,
    on_phase: Callable[[str], None] | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict:
    """同步跑前 3 个节点: guardrail -> route -> retrieve."""
    from bencao.agent.nodes.guardrail import guardrail_node
    from bencao.agent.nodes.route import route_node
    from bencao.agent.nodes.retrieve import retrieve_node

    state: dict = {"user_input": user_input, "history": history or []}
    state = {**state, **guardrail_node(state)}
    on_phase and on_phase("route")
    state = {**state, **route_node(state)}
    on_phase and on_phase("retrieve")
    state = {**state, **retrieve_node(state)}
    return state


def _has_llm_key() -> bool:
    try:
        from bencao.config import get_settings
        return bool(get_settings().llm_api_key)
    except Exception:
        return False
