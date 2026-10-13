"""Agent 状态定义."""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.documents import Document


class AgentState(TypedDict, total=False):
    # 用户输入
    user_input: str
    # 多轮对话历史(可选): [{"user": str, "assistant": str}, ...]
    # 多轮记忆仅作 LLM 上下文提示用; 不参与安全/检索逻辑
    history: list[dict[str, str]]
    # Guardrail 结果
    guardrail_blocked: bool
    guardrail_message: str
    guardrail_reason: str
    # 路由
    query_type: str  # "herb" | "formula" | "contrain" | "condition" | "general"
    # 检索
    retrieved_docs: list[Document]
    retrieved_summary: str  # 给 LLM 看的格式化
    # 触发的禁忌规则
    triggered_contrains: list[dict[str, Any]]
    # 生成的回复
    final_response: str
    # 元数据:用户提及的药材(由路由节点提取)
    mentioned_herbs: list[str]
