"""LangGraph 状态机 Agent 入口"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from herbal.agent.nodes.generate import generate_node
from herbal.agent.nodes.guardrail import guardrail_node
from herbal.agent.nodes.post_check import post_check_node
from herbal.agent.nodes.retrieve import retrieve_node
from herbal.agent.nodes.route import route_node
from herbal.agent.state import AgentState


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
    agent = get_agent()
    result = agent.invoke({"user_input": user_input})
    return result
