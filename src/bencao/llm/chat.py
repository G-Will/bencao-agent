"""LLM 工厂:统一封装 DeepSeek / Qwen / GLM 等 OpenAI 兼容端点"""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from bencao.config import Settings, get_settings


def create_chat_model(
    settings: Settings | None = None,
    *,
    temperature: float | None = None,
) -> ChatOpenAI:
    """创建 chat model. DeepSeek/Qwen/GLM 均使用 OpenAI 协议.

    Args:
        settings: 配置;None 则用全局 cached 配置.
        temperature: 覆盖默认温度(科普场景偏低,禁忌查询可设更低).
    """
    s = settings or get_settings()
    if not s.llm_api_key:
        raise ValueError(
            "LLM_API_KEY 未配置。请在 .env 中设置 LLM_API_KEY(或复制 .env.example 改)。"
        )
    return ChatOpenAI(
        base_url=s.llm_base_url,
        api_key=s.llm_api_key,
        model=s.llm_model,
        temperature=temperature if temperature is not None else s.llm_temperature,
        # 中医药查询普遍偏长,加到 4k 留余量;模型卡 8k+
        max_tokens=4096,
        timeout=60,
    )
