"""节点 4:LLM 生成最终回复.

关键:system prompt 强制:
1. 角色定位:科普+安全,非开方
2. 引用:必须基于检索内容
3. 安全:触发禁忌时明确告知
4. 不输出:毒剧药剂量/煎服法
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from bencao.agent.state import AgentState
from bencao.llm.chat import create_chat_model
from bencao.user_profile import find_allergy_warnings, format_allergy_warning_block


SYSTEM_PROMPT = """你是一位严谨、温和、专业的「中草药科普与安全用药学习助手」,由执业中医师团队参与设计。

## 你的角色定位
- **药理科普**:为用户讲解单味药/方剂/配伍/中医概念
- **安全用药**:提示禁忌、特殊人群、不良反应
- **就医引导**:当用户描述自身症状或请求开方时,引导至医院

## 你不能做的事
- ❌ 不得开具方剂/处方
- ❌ 不得针对用户具体病情给出"用什么药"的诊断建议
- ❌ 不得提供毒剧药(乌头、附子、关木通、雷公藤等)的剂量或自服方法
- ❌ 不得建议"中药替代西药"或"停用西药"
- ❌ 不得断言"能治根""能根治"

## 你的回答规范
1. **结构化**:使用标题、列表、引用,让信息易读
2. **引用来源**:每条关键信息标注【出处】(优先使用检索内容中的 source)
3. **检索优先**:如果检索摘要里有答案,基于它回答;不要凭模型记忆编造
4. **禁忌必现**:当检索摘要中出现"反""畏""禁用""慎用"等字样,**必须**以醒目方式提示
5. **不诱导用药**:讲完药理后,补充"具体用药需在中医师指导下"
6. **不确定就直说**:遇到知识库未覆盖的药/方,坦诚说明"该内容未在我知识库中,请查阅《中国药典》或咨询中医师"

## 输出格式
- 用中文回答
- 关键信息使用 **粗体**
- 药名/方名使用「」
- 引用使用:【《中国药典》2020】
- 避免过多 emoji,以 📍 ⚠️ 💊 三个为主
- 不要以"作为 AI""我是 AI"开头
- **绝对不要输出 <think>...</think> 或任何"思考过程"块**,直接给出最终回答
"""


def generate_node(state: AgentState) -> AgentState:
    """非流式入口,返回完整 final_response."""
    # 已阻断:不调 LLM,直接用 guardrail 消息
    if state.get("guardrail_blocked"):
        return {
            **state,
            "final_response": state.get("guardrail_message", ""),
        }

    user_input = state.get("user_input", "")
    retrieved_summary = state.get("retrieved_summary", "")
    triggered = state.get("triggered_contrains", [])
    qtype = state.get("query_type", "general")
    history = state.get("history") or []

    # 无 LLM key 时的降级:直接展示检索内容 + 自检
    from bencao.config import get_settings
    if not get_settings().llm_api_key:
        return {
            **state,
            "final_response": _fallback_no_llm(
                user_input, retrieved_summary, triggered
            ),
        }

    # 拼禁忌警示
    contrain_text = ""
    if triggered:
        lines = ["**⚠️ 配伍禁忌警示**"]
        for t in triggered:
            pair_str = " + ".join(t["pair"])
            severity = t["severity"]
            reason = t["reason"]
            source = t["source"]
            lines.append(f"- {pair_str}:{severity} — {reason} (来源:{source})")
        contrain_text = "\n".join(lines)

    # 自述病证的情况,在 generate 阶段也加一层引导
    diagnosis_hint = ""
    if state.get("guardrail_reason") == "self_diagnosis":
        diagnosis_hint = (
            "\n\n(用户自述了身体状况。请基于检索内容,做**科普层面**的病证介绍、"
            "常用方剂组成与适用证,但**不要**做个人化诊断,**不要**开方。"
            "末尾必须引导就医。)"
        )

    human = _build_human_message(user_input, retrieved_summary, contrain_text, diagnosis_hint, history=history)

    model = create_chat_model()
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=human),
    ]
    try:
        resp = model.invoke(messages)
        final = resp.content if hasattr(resp, "content") else str(resp)
        final = _strip_think_blocks(final)
    except Exception as e:
        return {
            **state,
            "final_response": _format_llm_error(e, model),
        }

    # 用户偏好:过敏提醒(仅 soft reminder,不替代 post_check 安全判定)
    final = _append_allergy_warning_if_any(final, state)

    return {
        **state,
        "final_response": final,
    }


def _append_allergy_warning_if_any(response: str, state: dict) -> str:
    """从 state.mentioned_herbs vs 用户偏好 allergies 派生提醒追加到末尾.

    安全约束:
    - 若 guardrail_blocked,不追加(用户已被拒,无需提醒)
    - 不修改 LLM 输出的主体内容,只在末尾 append
    - post_check 仍照常执行(本函数不绕过任何安全逻辑)
    """
    if state.get("guardrail_blocked"):
        return response
    from bencao.user_profile import ProfileStore

    mentioned = state.get("mentioned_herbs") or []
    if not mentioned:
        return response
    try:
        profile = ProfileStore().get()
    except Exception:
        return response
    hits = find_allergy_warnings(mentioned, profile.allergies)
    if not hits:
        return response
    return response + format_allergy_warning_block(hits)


def _build_human_message(
    user_input: str,
    retrieved_summary: str,
    contrain_text: str,
    diagnosis_hint: str,
    history: list[dict] | None = None,
) -> str:
    history_block = ""
    if history:
        lines = []
        for turn in history[-6:]:  # 最多 3 轮 = 6 条
            u = (turn.get("user") or "").strip()
            a = (turn.get("assistant") or "").strip()
            if not u and not a:
                continue
            if u:
                lines.append(f"- 用户: {u}")
            if a:
                a_short = a if len(a) <= 240 else a[:240] + "…"
                lines.append(f"- 助手: {a_short}")
        if lines:
            history_block = (
                "\n## 近 3 轮对话上下文(注意:这是对话背景,不是检索证据;"
                "用户当前问题可能在追问上文)\n"
                + "\n".join(lines)
                + "\n"
            )

    return f"""## 用户问题
{user_input}
{history_block}
## 检索到的相关知识(请优先基于此回答)
{retrieved_summary}

## 配伍禁忌自检结果
{contrain_text or "(未触发配伍禁忌)"}
{diagnosis_hint}

## 请按照 SYSTEM 规范回答用户。
"""


import re

# 匹配 <think>...</think>(多行、非贪婪)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# 匹配 <reasoning>...</reasoning> / <reflection>...</reflection> 等其他常见思考标签
_OTHER_THINK_TAGS = re.compile(
    r"<(?:reasoning|reflection|thought|thinking|inner_monologue)>.*?</(?:reasoning|reflection|thought|thinking|inner_monologue)>",
    re.DOTALL | re.IGNORECASE,
)


def _strip_think_blocks(text: str) -> str:
    """剥除 LLM 输出中的思考过程块.

    一些推理型模型(QwQ、DeepSeek R1 等)会输出 <think>...</think>,
    我们的 system prompt 已禁止,但兜底再剥一次.
    """
    if not text:
        return text
    out = _THINK_RE.sub("", text)
    out = _OTHER_THINK_TAGS.sub("", out)
    # 剥除后首尾空白合并
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def generate_stream(state: AgentState):
    """流式生成.逐步 yield 文本片段,CLI 可选择 sink 到 stdout.

    Yields:
        str 片段(token 级别).

    Raises:
        Exception: LLM 调用错误.
    """
    # 已阻断:一次性 yield 完整 block
    if state.get("guardrail_blocked"):
        yield state.get("guardrail_message", "")
        return

    user_input = state.get("user_input", "")
    retrieved_summary = state.get("retrieved_summary", "")
    triggered = state.get("triggered_contrains", [])
    history = state.get("history") or []

    from bencao.config import get_settings
    if not get_settings().llm_api_key:
        # 无 LLM:一次性 yield fallback
        yield _fallback_no_llm(user_input, retrieved_summary, triggered)
        return

    contrain_text = ""
    if triggered:
        lines = ["**⚠️ 配伍禁忌警示**"]
        for t in triggered:
            pair_str = " + ".join(t["pair"])
            severity = t["severity"]
            reason = t["reason"]
            source = t["source"]
            lines.append(f"- {pair_str}:{severity} — {reason} (来源:{source})")
        contrain_text = "\n".join(lines)

    diagnosis_hint = ""
    if state.get("guardrail_reason") == "self_diagnosis":
        diagnosis_hint = (
            "\n\n(用户自述了身体状况。请基于检索内容,做**科普层面**的病证介绍、"
            "常用方剂组成与适用证,但**不要**做个人化诊断,**不要**开方。"
            "末尾必须引导就医。)"
        )

    human = _build_human_message(user_input, retrieved_summary, contrain_text, diagnosis_hint, history=history)
    model = create_chat_model()
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=human),
    ]
    # 累加 buffer 用于事后剥 think
    buffer = ""
    in_think = False
    try:
        for chunk in model.stream(messages):
            piece = chunk.content if hasattr(chunk, "content") else str(chunk)
            if not piece:
                continue
            buffer += piece
            # 检测 think 块:出现 <think> 但尚未结束 -> 不输出
            if not in_think and "<think>" in buffer:
                # 输出 <think> 之前的部分
                idx = buffer.index("<think>")
                pre = buffer[:idx]
                buffer = buffer[idx:]
                in_think = True
                if pre:
                    yield pre
                # 等待下一个 piece 来找 </think>,不要 yield 这次
                continue
            if in_think:
                if "</think>" in buffer:
                    idx = buffer.index("</think>") + len("</think>")
                    buffer = buffer[idx:]
                    in_think = False
                    # buffer 里现在剩 </think> 之后的内容
                    if buffer:
                        yield buffer
                        buffer = ""
                # 无论是否结束,本次 piece 都不再原样 yield
                continue
            yield piece
    except Exception as e:
        # 流式错误:yield 错误信息
        yield "\n\n" + _format_llm_error(e, model)
        return

    # 用户偏好:过敏提醒(soft reminder,在所有 LLM 输出之后追加)
    warning = _compute_allergy_warning_for_state(state)
    if warning:
        yield warning


def _compute_allergy_warning_for_state(state: dict) -> str:
    """派生过敏提醒文本;若不命中返回空串.给 generate_stream 用."""
    if state.get("guardrail_blocked"):
        return ""
    mentioned = state.get("mentioned_herbs") or []
    if not mentioned:
        return ""
    try:
        from bencao.user_profile import ProfileStore
        profile = ProfileStore().get()
    except Exception:
        return ""
    hits = find_allergy_warnings(mentioned, profile.allergies)
    if not hits:
        return ""
    return format_allergy_warning_block(hits)


def _format_llm_error(exc: Exception, model) -> str:
    """LLM 调用失败时,生成可操作的错误信息(不暴露堆栈和 HTML 营销页)."""
    from bencao.config import get_settings
    s = get_settings()

    # 截断原始错误信息
    raw = str(exc)
    is_html = "<!DOCTYPE" in raw or "<html" in raw

    parts = ["⚠️  **LLM 调用失败**\n"]

    if is_html:
        parts.append(
            "服务端返回了 HTML 页面(而非 JSON),通常是 **LLM_BASE_URL 配错**了。\n\n"
            "**检查清单**:\n"
            f"1. 当前 `LLM_BASE_URL` = `{s.llm_base_url}`\n"
            f"2. 当前 `LLM_MODEL` = `{s.llm_model}`\n"
            "3. 该 URL 应该是 **API 域名**(返回 JSON),而不是营销/文档站(返回 HTML)\n\n"
            "**常见厂商正确的 API URL**:\n"
            "- DeepSeek: `https://api.deepseek.com`\n"
            "- 阿里 Qwen: `https://dashscope.aliyuncs.com/compatible-mode/v1`\n"
            "- 智谱 GLM: `https://open.bigmodel.cn/api/paas/v4`\n"
            "- MiniMax: `https://api.minimaxi.com/v1` ⚠️(不是 `platform.minimaxi.com`)\n"
            "- OpenAI: `https://api.openai.com/v1`\n\n"
            "**注意路径末尾是否需要 `/v1`**,以及 HTTP/HTTPS。"
        )
    elif "401" in raw or "auth" in raw.lower() or "api key" in raw.lower():
        parts.append(
            f"API 鉴权失败。\n\n"
            f"当前 `LLM_API_KEY` = `{s.llm_api_key[:8]}...`\n\n"
            "可能原因:\n"
            "1. API key 错误或已过期\n"
            "2. API key 与 `LLM_BASE_URL` 不匹配(用 DeepSeek key 打 Qwen 端点)\n"
            "3. 账户欠费"
        )
    elif "404" in raw or "NotFound" in type(exc).__name__:
        parts.append(
            f"API 路径不存在 (404)。\n\n"
            f"当前 `LLM_BASE_URL` = `{s.llm_base_url}`\n"
            f"当前 `LLM_MODEL` = `{s.llm_model}`\n\n"
            "**检查**:\n"
            "1. URL 末尾是否需要加 `/v1`(如 `https://api.openai.com/v1`)\n"
            "2. 模型名是否拼对(部分厂商模型名区分大小写)"
        )
    elif "timeout" in raw.lower() or "timed out" in raw.lower():
        parts.append(
            f"API 请求超时({60}s)。\n\n"
            "**检查**:\n"
            "1. 网络是否可达(curl 该 URL)\n"
            "2. 是否需要科学上网\n"
            "3. 重试一次"
        )
    else:
        # 兜底:显示错误类型
        parts.append(
            f"**错误类型**: `{type(exc).__name__}`\n\n"
            f"**错误信息**: {raw[:300]}{'...' if len(raw) > 300 else ''}"
        )
    return "\n".join(parts)


def _fallback_no_llm(
    user_input: str,
    retrieved_summary: str,
    triggered: list[dict],
) -> str:
    """无 LLM 时的降级:直接展示检索内容 + 配伍警示."""
    parts: list[str] = []
    if triggered:
        parts.append("**⚠️ 配伍禁忌自检结果**\n")
        for t in triggered:
            pair_str = " + ".join(t["pair"])
            parts.append(f"- {pair_str}:{t['severity']} — {t['reason']} (来源:{t['source']})\n")
        parts.append("\n")
    if retrieved_summary and retrieved_summary != "(无相关知识库条目)":
        parts.append("**📚 知识库检索结果**\n\n")
        parts.append(retrieved_summary)
        parts.append(
            "\n\n---\n\n"
            "ℹ️ 当前未配置 LLM API key(LLM_API_KEY),无法生成自然语言总结。\n"
            "请配置 `.env` 后重启,或直接参考上述检索内容。"
        )
    else:
        parts.append("未在知识库中找到相关内容。\n")
        parts.append(
            "ℹ️ 当前未配置 LLM API key(LLM_API_KEY),无法进一步解释。\n"
            "请配置 `.env` 后重启。"
        )
    return "\n".join(parts)
