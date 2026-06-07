"""CLI 入口:交互式对话 + 单次问答

用法:
  uv run herbal chat                 # 交互式
  uv run herbal ask "什么是附子?"     # 单次
  uv run herbal ingest               # 重建知识库
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path
from typing import Callable

# 确保 src 在 path 上
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _setup_env() -> None:
    """启动时设置网络环境,避免 SSL/网络错误."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _try_clear_qdrant_lock()


def _try_clear_qdrant_lock() -> None:
    """启动时清理 Qdrant embedded 残留的 .lock 文件."""
    try:
        from herbal.config import get_settings
        from pathlib import Path
        s = get_settings()
        if not s.qdrant_location:
            return
        path = Path(s.qdrant_location).expanduser()
        lock = path / ".lock"
        if not lock.exists():
            return
        import subprocess
        out = subprocess.run(
            ["lsof", str(lock)],
            capture_output=True, text=True, timeout=2,
        )
        if not out.stdout.strip():
            sys.stderr.write(f"🧹 清理 Qdrant 残留锁: {lock}\n")
            sys.stderr.flush()
            lock.unlink()
    except Exception as e:
        sys.stderr.write(f"(stale lock 清理跳过:{e})\n")
        sys.stderr.flush()


_setup_env()


def _is_fully_cached() -> bool:
    """检查默认 Embedding 模型是否已完整下载."""
    try:
        from herbal.config import get_settings
        from huggingface_hub import try_to_load_from_cache
        model = get_settings().embedding_model
        for fn in ("config.json", "modules.json"):
            p = try_to_load_from_cache(model, fn)
            if not p or not os.path.exists(p):
                return False
        return True
    except Exception:
        return False


def _preload() -> None:
    """预热 retriever."""
    import time
    import io
    import contextlib

    if _is_fully_cached():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    sys.stderr.write("🔧 加载知识库索引(首次较慢,后续秒回)...\n")
    sys.stderr.flush()
    t0 = time.time()

    with contextlib.redirect_stderr(io.StringIO()):
        from herbal.retrieval.hybrid import get_retriever
        get_retriever()

    sys.stderr.write(f"✓ 索引就绪 ({time.time() - t0:.1f}s)\n\n")
    sys.stderr.flush()


# ===== 阶段文案 + 回调 =====
_PHASE_TEXT = {
    "guardrail": "安全检查中",
    "route": "分析查询意图",
    "retrieve": "检索知识库",
    "generate": "生成回答",
    "post_check": "最终检查",
}


def _make_phase_callback(spinner, first_token_event: threading.Event) -> Callable:
    """on_phase 回调:阶段切换时更新 spinner 文字."""
    def on_phase(name: str) -> None:
        text = _PHASE_TEXT.get(name, name)
        if name == "post_check":
            spinner.stop()
            first_token_event.set()
        else:
            spinner.update(text)
    return on_phase


def _make_token_callback(spinner, first_token_event: threading.Event) -> Callable:
    """on_token 回调:首 token 到达时关 spinner(并清行),然后把后续片段写到 stdout."""
    return _make_token_callback_with_prefix(spinner, first_token_event, prefix="")


def _make_token_callback_with_prefix(
    spinner, first_token_event: threading.Event, prefix: str
) -> Callable:
    """on_token 回调:首 token 到达时关 spinner,写 prefix(只写一次),然后写后续 token."""
    def on_token(piece: str) -> None:
        if not first_token_event.is_set():
            first_token_event.set()
            spinner.stop()
            # spinner.stop() 已经写了 "\r \r\n",光标已在新行;
            # 写 prefix 标识这是"助手"的回答
            if prefix:
                sys.stdout.write(prefix)
                sys.stdout.flush()
        sys.stdout.write(piece)
        sys.stdout.flush()
    return on_token


def _print_chunk(piece: str, *, newline: bool = False) -> None:
    """把 LLM 流式片段写到 stdout."""
    sys.stdout.write(piece)
    sys.stdout.flush()
    if newline:
        print()


def _cleanup() -> None:
    """退出前主动关闭 Qdrant 客户端,避免 __del__ 错误."""
    try:
        from herbal.retrieval.qdrant_client import _default_client
        if _default_client is not None:
            try:
                _default_client.close()
            except Exception:
                pass
    except Exception:
        pass


def cmd_ingest(args: argparse.Namespace) -> int:
    from herbal.retrieval.hybrid import HybridRetriever
    from herbal.config import get_settings
    print("开始构建知识库索引...")
    r = HybridRetriever(get_settings())
    n = r.ingest(force_recreate=args.force)
    print(f"✓ 索引完成,共写入 {n} 篇文档")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    try:
        _preload()
    except Exception as e:
        sys.stderr.write(f"⚠️  索引预热失败:{e}\n")
        sys.stderr.flush()
    from herbal.agent.graph import run_with_state
    from herbal.cli_loading import Spinner

    # 提问者 icon
    print(f"\n{USER_ICON}（你）: {args.question}")

    spinner = Spinner("思考中")
    first_token = threading.Event()
    spinner.start()
    try:
        # spinner 独占一行,token 来时 spinner 关闭并自动换行,内容接续
        # 用机器人 icon 标识助手回答
        run_with_state(
            args.question,
            on_token=_make_token_callback_with_prefix(spinner, first_token, f"{ASSISTANT_ICON} "),
            on_phase=_make_phase_callback(spinner, first_token),
        )
    except Exception as e:
        spinner.stop()
        sys.stderr.write(f"\n⚠️  出错:{type(e).__name__}: {e}\n")
        sys.stderr.flush()
        return 1
    finally:
        if not first_token.is_set():
            spinner.stop()
    print()
    if args.debug:
        print("\n[debug]")
        print("  query_type:", final.get("query_type"))
        print("  mentioned_herbs:", final.get("mentioned_herbs"))
        print("  triggered_contrains:", final.get("triggered_contrains"))
        print("  guardrail_blocked:", final.get("guardrail_blocked"))
        print("  guardrail_reason:", final.get("guardrail_reason"))
    # 清理 Qdrant(ask 模式没有 _cleanup,这里补一下,避免 traceback)
    import contextlib
    with contextlib.redirect_stderr(open(os.devnull, "w")):
        _cleanup()
    return 0


USER_ICON = "🙋"   # 举手的人
ASSISTANT_ICON = "🤖"  # 机器人


def _prompt_input(prompt: str = f"\n{USER_ICON}（你）: ") -> str | None:
    """用 prompt_toolkit 读一行,支持 ↑↓/←→/Home/End/Backspace 等键.

    Returns:
        用户输入的字符串,若 EOF/Ctrl-C 则返回 None.
    """
    try:
        from prompt_toolkit import prompt as pt_prompt
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
        from pathlib import Path

        history_path = Path.home() / ".herbal_history"
        text = pt_prompt(
            prompt,
            history=FileHistory(str(history_path)),
            auto_suggest=AutoSuggestFromHistory(),
        )
        return text
    except (EOFError, KeyboardInterrupt):
        return None
    except Exception as e:
        # prompt_toolkit 不可用时降级到普通 input
        sys.stderr.write(f"(回退到普通 input:{e})\n")
        sys.stderr.flush()
        try:
            return input(prompt)
        except (EOFError, KeyboardInterrupt):
            return None


def cmd_chat(args: argparse.Namespace) -> int:
    from herbal.cli_loading import Spinner

    try:
        _preload()
    except Exception as e:
        sys.stderr.write(f"⚠️  索引预热失败:{e}\n(首次提问时仍会重试)\n\n")
        sys.stderr.flush()

    print("=" * 60)
    print("🌿 中草药科普与安全用药学习助手")
    print("=" * 60)
    print("本助手不提供开方、剂量、个人化诊疗建议。")
    print("如身体不适请前往医院就诊。")
    print("输入 'q' / 'quit' / 'exit' 退出。")
    print("支持 ↑↓ 历史 / ←→ 光标 / Ctrl+C 中断")
    print("=" * 60)
    sys.stdout.flush()

    try:
        while True:
            user_input = _prompt_input()  # 用 _prompt_input 默认 prompt(含 USER_ICON)
            if user_input is None:
                # EOF 或 Ctrl-C
                print("\n再见。")
                break
            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input.lower() in {"q", "quit", "exit", "退出"}:
                print("再见。")
                break
            try:
                from herbal.agent.graph import run_with_state
                spinner = Spinner("思考中")
                first_token = threading.Event()
                spinner.start()
                try:
                    # spinner 独占一行,token 到达时自动清行续写
                    # 用机器人 icon 标识助手回答
                    run_with_state(
                        user_input,
                        on_token=_make_token_callback_with_prefix(spinner, first_token, f"{ASSISTANT_ICON} "),
                        on_phase=_make_phase_callback(spinner, first_token),
                    )
                finally:
                    if not first_token.is_set():
                        spinner.stop()
                print()
            except Exception as e:
                sys.stderr.write(f"\n⚠️  出错:{type(e).__name__}: {e}\n")
                sys.stderr.flush()
                continue
    finally:
        import contextlib
        with contextlib.redirect_stderr(open(os.devnull, "w")):
            _cleanup()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="herbal",
        description="中草药科普与安全用药学习助手",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="构建/重建知识库索引")
    p_ingest.add_argument("--force", action="store_true", help="强制重建")

    p_ask = sub.add_parser("ask", help="单次提问")
    p_ask.add_argument("question", help="问题")
    p_ask.add_argument("--debug", action="store_true", help="打印调试信息")

    sub.add_parser("chat", help="交互式对话")

    args = parser.parse_args()
    return {
        "ingest": cmd_ingest,
        "ask": cmd_ask,
        "chat": cmd_chat,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
