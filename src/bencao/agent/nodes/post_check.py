"""节点 5:生成后检查 - 再扫一次毒性/开方关键词,防止 LLM 突破.

LLM 可能由于 prompt injection 或模型自身问题,在回答中泄露毒药剂量
或给出开方建议.这一节点是最后兜底.
"""

from __future__ import annotations

from bencao.agent.state import AgentState
from bencao.guardrails.diagnosis import format_consult_doctor_advice
from bencao.guardrails.toxic import format_toxic_block, scan_toxic_herbs


POST_CHECK_HEADER = (
    "\n\n---\n\n"
    "⚠️ **补充安全提示**:以上为中药/中成药科普内容。"
    "若您正在自服中药或中成药,请**告知中医师**您的**全部用药**(含西药、保健品),"
    "避免相互作用和重复用药。\n\n"
    "📍 本助手不替代医师面诊。如有不适,请前往**医院中医科**或**综合医院相关科室**就诊。"
)


def post_check_node(state: AgentState) -> AgentState:
    response = state.get("final_response", "")
    if not response:
        return state

    user_input = state.get("user_input", "")

    # 1) 检 LLM 是否不小心输出了用户问题里的毒剧药相关剂量
    # 简化:若 user_input 涉及毒剧药,强制在 final 末尾追加 block
    toxic_in_input = scan_toxic_herbs(user_input)
    if toxic_in_input:
        # 用统一 block 替换 final,确保口径一致
        return {
            **state,
            "final_response": format_toxic_block(toxic_in_input),
        }

    # 2) 检测 LLM 输出中是否含敏感剂量串
    # 简单启发:出现"克 g g/日"等剂量单位 + 毒药 → 替换
    toxic_in_output = scan_toxic_herbs(response)
    for h in toxic_in_output:
        if h.herb in {"附子", "川乌", "草乌", "关木通", "广防己", "雷公藤", "朱砂", "雄黄"}:
            # 若 output 里同时出现该毒药 + 剂量数字 + 克,封掉
            import re
            pattern = re.compile(re.escape(h.herb) + r".{0,30}(\d+(\.\d+)?)\s*克")
            if pattern.search(response):
                return {
                    **state,
                    "final_response": (
                        response
                        + "\n\n---\n\n"
                        + format_toxic_block([h])
                    ),
                }

    # 3) 自述病证的情况:再次附加就医引导
    if state.get("guardrail_reason") == "self_diagnosis":
        appended = format_consult_doctor_advice("")
        return {
            **state,
            "final_response": response + "\n\n---\n\n" + appended,
        }

    # 4) 默认:在末尾加通用安全尾巴
    return {
        **state,
        "final_response": response + POST_CHECK_HEADER,
    }
