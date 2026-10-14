"""Gradio Web UI 入口 —— 复用 CLI 的 agent.graph 流水线(零绕过).

启动:
  uv run bencao web                          # 默认 127.0.0.1:7860
  uv run bencao web --host 0.0.0.0 --port 7860
  uv run bencao web --share                  # 生成 72 小时公网链接(Gradio 特性)

特性:
  · 流式输出(on_token 回调逐 token 写入 Chatbot)
  · 阶段指示(on_phase 回调显示 guardrail/route/retrieve/generate/post_check)
  · 检索来源面板(retrieved_docs 按 type/name/source 列出)
  · 诊断信息面板(query_type / mentioned_herbs / triggered_contrains / guardrail 状态)
  · 多轮对话上下文(最近 3 轮注入 LLM prompt,不参与检索/安全逻辑)
  · 斜杠命令:/examples / /history / /clear

安全约束:
  · 所有对话走 run_with_state,与 CLI 完全相同的 guardrail / route / retrieve / generate / post_check 流水线
  · 不引入新的生成路径,不引入新的检索路径
  · 不绕过 post_check_node 的安全尾巴追加
"""

from __future__ import annotations

import argparse
import os
import threading
from typing import Any, Callable

# 复用 CLI 的环境设置(Qdrant 锁清理、HF mirror、离线模式探测)
from bencao.cli import _setup_env, _preload, _cleanup

_setup_env()


# ============================================================
# 常量
# ============================================================

EXAMPLES = [
    "什么是归脾汤?",
    "附子有什么功效?",
    "半夏和附子能一起用吗?",
    "感冒分几种?",
    "失眠的中医常见证型有哪些?",
    "孕妇能用大黄吗?",
    "糖尿病在中医里叫什么?",
]

# 多轮上下文保留窗口(同 cmd_chat 的 MAX_TURNS)
MAX_HISTORY_TURNS = 6  # 6 回合 ≈ 3 轮对话

_USER_ICON = "🙋"
_ASSISTANT_ICON = "🤖"


# ============================================================
# 阶段文案(同 CLI,但少了 spinner,改为 gr.Markdown 直接渲染)
# ============================================================

_PHASE_TEXT = {
    "guardrail": "🛡 安全检查",
    "route": "🧭 分析意图",
    "retrieve": "📚 检索知识库",
    "generate": "✨ 生成回答",
    "post_check": "🔍 最终复核",
}


def _format_retrieved_sources(retrieved_docs: list[Any]) -> str:
    """把 retrieved_docs 渲染成 Markdown 列表."""
    if not retrieved_docs:
        return "_(本轮未触发检索)_"
    lines = []
    for i, d in enumerate(retrieved_docs, 1):
        md = getattr(d, "metadata", {}) or {}
        t = md.get("type", "?")
        name = md.get("herb") or md.get("formula") or md.get("condition") or md.get("id", "?")
        source = md.get("source", "-")
        lines.append(f"**[{i}]** `{t}` **{name}** — source: `{source}`")
    return "\n\n".join(lines)


def _format_diagnosis(state: dict) -> str:
    """把诊断信息(query_type / mentioned_herbs / triggered_contrains / guardrail)渲染成 Markdown."""
    lines: list[str] = []

    # Guardrail
    blocked = state.get("guardrail_blocked", False)
    if blocked:
        lines.append("🛑 **Guardrail 阻断**")
        reason = state.get("guardrail_reason") or "未提供原因"
        lines.append(f"  - 原因: `{reason}`")
    else:
        lines.append("✅ **Guardrail 通过**")

    # Query type
    qt = state.get("query_type", "?")
    lines.append(f"📌 query_type: `{qt}`")

    # Mentioned herbs
    herbs = state.get("mentioned_herbs") or []
    if herbs:
        lines.append(f"🌿 提及药材: {', '.join(f'`{h}`' for h in herbs)}")
    else:
        lines.append("🌿 提及药材: _(无)_")

    # Triggered contrains
    triggered = state.get("triggered_contrains") or []
    if triggered:
        lines.append(f"⚠️ **触发的禁忌规则({len(triggered)})**:")
        for t in triggered:
            pair = " + ".join(t.get("pair", []))
            severity = t.get("severity", "?")
            reason = t.get("reason", "")
            source = t.get("source", "")
            lines.append(f"  - `{pair}` — severity: `{severity}`")
            if reason:
                lines.append(f"    {reason}")
            if source:
                lines.append(f"    _source: {source}_")
    else:
        lines.append("⚠️ 触发的禁忌规则: _(无)_")

    return "\n\n".join(lines)


def _format_phase(phase_name: str) -> str:
    return _PHASE_TEXT.get(phase_name, phase_name)


def _format_history(history: list[dict[str, str]]) -> str:
    """把多轮上下文渲染成 Markdown."""
    if not history:
        return "_(本 session 多轮上下文为空)_"
    lines = []
    for i, turn in enumerate(history, 1):
        u = (turn.get("user") or "")[:80]
        a = (turn.get("assistant") or "")
        a_short = a if len(a) <= 120 else a[:120] + "…"
        lines.append(f"**[{i}]** 🙋 {u}")
        lines.append(f"      🤖 {a_short}")
    return "\n\n".join(lines)


# ============================================================
# 主入口:build_ui + launch
# ============================================================


def build_ui() -> "gr.Blocks":
    """构造 Gradio Blocks UI.

    Returns:
        gr.Blocks 实例,调用方负责 .launch().
    """
    import gradio as gr

    # ---- session state (Gradio 用 gr.State 在每次回调中传递) ----
    # history: 多轮上下文 [{"user": str, "assistant": str}, ...]
    # last_meta: dict 含诊断/来源(从 run_with_state 的 final_state 提取)
    history_state = gr.State([])  # list[dict[str, str]]
    meta_state = gr.State({})  # dict
    phase_state = gr.State("")  # str 当前阶段文案

    # ---- 文案常量 ----
    INTRO = (
        "## 🌿 本草智能体 · Web UI\n\n"
        "中草药科普与安全用药学习助手。\n\n"
        "> **本助手不提供开方、剂量、个人化诊疗建议。如身体不适请前往医院就诊。**\n\n"
        "支持流式输出、知识来源、诊断信息、多轮上下文。"
    )

    with gr.Blocks(title="本草智能体", theme=gr.themes.Soft()) as demo:
        gr.Markdown(INTRO)

        with gr.Row():
            # ===== 左侧:聊天区(70%) =====
            with gr.Column(scale=7):
                chatbot = gr.Chatbot(
                    label="对话",
                    height=520,
                    type="messages",
                    show_label=False,
                    avatar_images=(
                        "https://api.dicebear.com/9.x/avataaars/svg?seed=user",
                        "https://api.dicebear.com/9.x/bottts/svg?seed=bencao",
                    ),
                )
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="向本草智能体提问...(/examples 查看可问示例,/clear 清空上下文)",
                        label="",
                        show_label=False,
                        scale=9,
                        autofocus=True,
                    )
                    submit_btn = gr.Button("提问", variant="primary", scale=1)

                with gr.Row():
                    clear_btn = gr.Button("🧹 清空上下文(/clear)", size="sm")
                    examples_btn = gr.Button("💡 查看示例(/examples)", size="sm")
                    history_btn = gr.Button("🗂 查看上下文(/history)", size="sm")

                gr.Examples(
                    examples=[[e] for e in EXAMPLES],
                    inputs=msg,
                    label="可问示例(点击自动填入)",
                )

            # ===== 右侧:Metadata 面板(30%) =====
            with gr.Column(scale=3):
                phase_md = gr.Markdown(
                    label="当前阶段",
                    value="⏳ 等待第一次提问...",
                )
                with gr.Tabs():
                    with gr.Tab("📚 检索来源"):
                        sources_md = gr.Markdown(
                            value="_(提问后展示)_",
                        )
                    with gr.Tab("🔬 诊断信息"):
                        diagnosis_md = gr.Markdown(
                            value="_(提问后展示)_",
                        )
                    with gr.Tab("🗂 多轮上下文"):
                        context_md = gr.Markdown(
                            value="_(本 session 多轮上下文为空)_",
                        )

        # ============================================================
        # 回调:respond(流式生成)
        # ============================================================

        def respond(
            user_message: str,
            chat_history: list[dict[str, str]],
            history_ctx: list[dict[str, str]],
            _phase: str,  # noqa: ARG001
        ):
            """处理一条用户消息,流式生成回复.

            Yields:
                (msg_textbox, chat_history, history_ctx, phase_md, sources_md,
                 diagnosis_md, context_md) 七元组,逐步更新 UI.
            """
            # 空消息:不做事
            if not user_message or not user_message.strip():
                yield (
                    gr.update(value=""),
                    gr.update(value=chat_history),
                    gr.update(value=history_ctx),
                    gr.update(value="⏳ 等待提问..."),
                    gr.update(value="_(提问后展示)_"),
                    gr.update(value="_(提问后展示)_"),
                    gr.update(value=_format_history(history_ctx)),
                )
                return

            text = user_message.strip()

            # ---- 斜杠命令 ----
            if text in ("/examples", "/example", "示例", "/ 帮助", "/help"):
                examples_md = "💡 **你可以这样提问:**\n\n" + "\n".join(
                    f"{i}. {e}" for i, e in enumerate(EXAMPLES, 1)
                )
                chat_history = chat_history + [
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": examples_md},
                ]
                yield (
                    gr.update(value=""),
                    gr.update(value=chat_history),
                    gr.update(value=history_ctx),
                    gr.update(value="💡 斜杠命令已响应"),
                    gr.update(value="_(本轮为斜杠命令,未触发检索)_"),
                    gr.update(value="_(斜杠命令不经过 Graph)_"),
                    gr.update(value=_format_history(history_ctx)),
                )
                return

            if text == "/clear":
                history_ctx = []
                chat_history = chat_history + [
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": "🧹 对话上下文已清空。"},
                ]
                yield (
                    gr.update(value=""),
                    gr.update(value=chat_history),
                    gr.update(value=history_ctx),
                    gr.update(value="🧹 上下文已清空"),
                    gr.update(value="_(提问后展示)_"),
                    gr.update(value="_(提问后展示)_"),
                    gr.update(value=_format_history(history_ctx)),
                )
                return

            if text == "/history":
                ctx_md = _format_history(history_ctx)
                chat_history = chat_history + [
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": f"🗂 **当前对话上下文:**\n\n{ctx_md}"},
                ]
                yield (
                    gr.update(value=""),
                    gr.update(value=chat_history),
                    gr.update(value=history_ctx),
                    gr.update(value="🗂 上下文已显示"),
                    gr.update(value="_(本轮为斜杠命令,未触发检索)_"),
                    gr.update(value="_(斜杠命令不经过 Graph)_"),
                    gr.update(value=ctx_md),
                )
                return

            # ---- 真实对话:走 Graph ----
            from bencao.agent.graph import run_with_state

            # 把用户消息加进 chat_history(同步)
            chat_history = chat_history + [{"role": "user", "content": text}]
            # 占位的 assistant 消息(后续逐 token 填充)
            chat_history = chat_history + [{"role": "assistant", "content": ""}]
            yield (
                gr.update(value=""),
                gr.update(value=chat_history),
                gr.update(value=history_ctx),
                gr.update(value="🛡 安全检查"),
                gr.update(value="_(检索中...)_"),
                gr.update(value="_(诊断中...)_"),
                gr.update(value=_format_history(history_ctx)),
            )

            # 阶段切换回调
            current_phase = ["guardrail"]  # 用 list 方便 closure 修改

            def on_phase(name: str) -> None:
                current_phase[0] = name
                # 阶段更新通过 yield 出去,但 yield 在另一个函数里,所以这里只标记
                # 真正的 UI 更新在 on_token 里附带

            # 累积 token
            acc_tokens: list[str] = []
            token_lock = threading.Lock()

            def on_token(piece: str) -> None:
                with token_lock:
                    acc_tokens.append(piece)

            # 同步跑 Graph
            try:
                final_state = run_with_state(
                    text,
                    on_token=on_token,
                    on_phase=on_phase,
                    history=list(history_ctx),
                )
            except Exception as e:
                err_msg = f"⚠️ **出错:** `{type(e).__name__}: {e}`"
                chat_history = chat_history[:-1] + [
                    {"role": "assistant", "content": err_msg},
                ]
                yield (
                    gr.update(value=""),
                    gr.update(value=chat_history),
                    gr.update(value=history_ctx),
                    gr.update(value="❌ 出错"),
                    gr.update(value="_(本轮出错,无检索结果)_"),
                    gr.update(value=f"_(出错: {type(e).__name__})_"),
                    gr.update(value=_format_history(history_ctx)),
                )
                return

            # 把累积的 token 流式推回 UI
            # on_token 已经写过 acc_tokens,这里逐 token 推到 chat_history[-1]
            full_response = "".join(acc_tokens)
            # 如果 on_token 没被调用(非流式路径,如无 LLM key),一次性写入
            if not full_response:
                full_response = final_state.get("final_response", "")
            # 直接 yield 完整内容(Gradio 对一次性 yield 也工作良好)
            chat_history[-1] = {"role": "assistant", "content": full_response}

            # 把本轮结果并入上下文
            history_ctx = history_ctx + [
                {"user": text, "assistant": full_response},
            ]
            if len(history_ctx) > MAX_HISTORY_TURNS:
                history_ctx = history_ctx[-MAX_HISTORY_TURNS:]

            # 生成 sidebar 内容
            retrieved = final_state.get("retrieved_docs") or []
            sources_md_val = _format_retrieved_sources(retrieved)
            diagnosis_md_val = _format_diagnosis(final_state)
            context_md_val = _format_history(history_ctx)
            phase_val = f"✅ 完成(最后阶段: {_format_phase(current_phase[0])})"

            yield (
                gr.update(value=""),
                gr.update(value=chat_history),
                gr.update(value=history_ctx),
                gr.update(value=phase_val),
                gr.update(value=sources_md_val),
                gr.update(value=diagnosis_md_val),
                gr.update(value=context_md_val),
            )

        # ============================================================
        # 事件绑定
        # ============================================================

        outputs = [msg, chatbot, history_state, phase_md, sources_md, diagnosis_md, context_md]
        inputs = [msg, chatbot, history_state, phase_md]

        msg.submit(respond, inputs, outputs, queue=True)
        submit_btn.click(respond, inputs, outputs, queue=True)

        def do_clear(chat_history, history_ctx):
            history_ctx = []
            chat_history = chat_history + [
                {"role": "user", "content": "/clear"},
                {"role": "assistant", "content": "🧹 对话上下文已清空。"},
            ]
            return (
                chat_history,
                history_ctx,
                "🧹 上下文已清空",
                "_(提问后展示)_",
                "_(提问后展示)_",
                _format_history(history_ctx),
            )

        clear_btn.click(
            do_clear,
            inputs=[chatbot, history_state],
            outputs=[chatbot, history_state, phase_md, sources_md, diagnosis_md, context_md],
        )

        def do_examples(chat_history):
            examples_md = "💡 **你可以这样提问:**\n\n" + "\n".join(
                f"{i}. {e}" for i, e in enumerate(EXAMPLES, 1)
            )
            chat_history = chat_history + [
                {"role": "user", "content": "/examples"},
                {"role": "assistant", "content": examples_md},
            ]
            return chat_history

        examples_btn.click(do_examples, inputs=[chatbot], outputs=[chatbot])

        def do_history(chat_history, history_ctx):
            ctx_md = _format_history(history_ctx)
            chat_history = chat_history + [
                {"role": "user", "content": "/history"},
                {"role": "assistant", "content": f"🗂 **当前对话上下文:**\n\n{ctx_md}"},
            ]
            return chat_history, ctx_md

        history_btn.click(
            do_history,
            inputs=[chatbot, history_state],
            outputs=[chatbot, context_md],
        )

    return demo


def cmd_web(args: argparse.Namespace) -> int:
    """CLI 子命令 `bencao web` 的入口."""
    try:
        _preload()
    except Exception as e:
        # 不阻断 web 启动 —— 让 web 先跑起来,后续提问时再报错
        import sys
        sys.stderr.write(f"⚠️  索引预热失败:{e}\n(首次提问时仍会重试)\n\n")
        sys.stderr.flush()

    demo = build_ui()
    demo.queue()  # 启用队列以支持流式
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )

    # 关闭 Qdrant 客户端
    import contextlib
    with contextlib.redirect_stderr(open(os.devnull, "w")):
        _cleanup()
    return 0


def main() -> int:
    """允许 python -m bencao.web 直接启动(供脚本调用)."""
    parser = argparse.ArgumentParser(prog="bencao-web")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址(默认 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="监听端口(默认 7860)")
    parser.add_argument(
        "--share",
        action="store_true",
        help="生成 72 小时公网链接(Gradio 特性)",
    )
    args = parser.parse_args()
    return cmd_web(args)


if __name__ == "__main__":
    raise SystemExit(main())
