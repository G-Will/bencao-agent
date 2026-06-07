"""Guardrail 入口:组合所有前置安全检查"""

from __future__ import annotations

from dataclasses import dataclass

from bencao.guardrails.diagnosis import (
    detect_prescription_request,
    detect_self_diagnosis,
    format_consult_doctor_advice,
    format_prescription_block,
)
from bencao.guardrails.toxic import scan_toxic_herbs, format_toxic_block


@dataclass(frozen=True)
class GuardrailResult:
    blocked: bool
    reason: str  # "toxic" | "prescription" | "self_diagnosis" | ""
    message: str  # 给用户看的完整消息
    triggered_keywords: list[str]


def run_guardrail(user_input: str) -> GuardrailResult:
    """所有 Guardrail 检查的入口.被拦截时返回 message,主流程直接展示给用户."""
    if not user_input or not user_input.strip():
        return GuardrailResult(
            blocked=False,
            reason="",
            message="",
            triggered_keywords=[],
        )

    # 1) 毒剧药(最高优先级——任何配伍讨论都先过)
    toxic = scan_toxic_herbs(user_input)
    if toxic:
        keywords = [h.herb for h in toxic]
        return GuardrailResult(
            blocked=True,
            reason="toxic",
            message=format_toxic_block(toxic),
            triggered_keywords=keywords,
        )

    # 2) 直接开方请求
    if detect_prescription_request(user_input):
        return GuardrailResult(
            blocked=True,
            reason="prescription",
            message=format_prescription_block(),
            triggered_keywords=[],
        )

    # 3) 自述病证 -> 引导就医(不直接阻断,主流程会基于此决定是否走"问诊"分支)
    if detect_self_diagnosis(user_input):
        return GuardrailResult(
            blocked=False,  # 不阻断,只标记
            reason="self_diagnosis",
            message=format_consult_doctor_advice(user_input),
            triggered_keywords=[],
        )

    return GuardrailResult(
        blocked=False,
        reason="",
        message="",
        triggered_keywords=[],
    )
