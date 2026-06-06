"""节点 1:Guardrail 前置检查"""

from __future__ import annotations

from herbal.agent.state import AgentState
from herbal.guardrails.pipeline import run_guardrail


def guardrail_node(state: AgentState) -> AgentState:
    user_input = state.get("user_input", "")
    result = run_guardrail(user_input)
    return {
        **state,
        "guardrail_blocked": result.blocked,
        "guardrail_message": result.message,
        "guardrail_reason": result.reason,
    }
