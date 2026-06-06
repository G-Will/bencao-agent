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
from pathlib import Path

# 确保 src 在 path 上
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _setup_env() -> None:
    """启动时设置网络环境,避免 SSL/网络错误."""
    # 1) 默认走镜像(用户可显式覆盖)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # 2) torch 线程
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    # 3) 启动时清理 Qdrant embedded 的 stale lock
    #    (前一个进程异常退出,锁文件残留)
    _try_clear_qdrant_lock()


def _try_clear_qdrant_lock() -> None:
    """尝试清理 Qdrant embedded 残留的 .lock 文件(若 lock 是 stale)."""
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
        # 用 lsof 看是否真有进程在用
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
        # 清理失败不阻塞启动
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
    """预热 retriever + chat model,避免首问卡住."""
    import time
    import io
    import contextlib

    # 模型已下完 → 提前切 offline,防止 sentence-transformers 启动时发 HEAD
    if _is_fully_cached():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    sys.stderr.write("🔧 加载知识库索引(首次较慢,后续秒回)...\n")
    sys.stderr.flush()
    t0 = time.time()

    # 抑制 jieba / sentence-transformers / torch 的初始化噪声
    with contextlib.redirect_stderr(io.StringIO()):
        from herbal.retrieval.hybrid import get_retriever
        get_retriever()  # 首次调用即构建索引

    sys.stderr.write(f"✓ 索引就绪 ({time.time() - t0:.1f}s)\n\n")
    sys.stderr.flush()


def cmd_ingest(args: argparse.Namespace) -> int:
    from herbal.retrieval.hybrid import HybridRetriever
    from herbal.config import get_settings
    print("开始构建知识库索引...")
    r = HybridRetriever(get_settings())
    n = r.ingest(force_recreate=args.force)
    print(f"✓ 索引完成,共写入 {n} 篇文档")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    # ask 模式也走 _preload,避免首次 SSL 错误
    try:
        _preload()
    except Exception as e:
        sys.stderr.write(f"⚠️  索引预热失败:{e}\n")
        sys.stderr.flush()
    from herbal.agent.graph import run
    result = run(args.question)
    print(result.get("final_response", ""))
    if args.debug:
        print("\n[debug]")
        print("  query_type:", result.get("query_type"))
        print("  mentioned_herbs:", result.get("mentioned_herbs"))
        print("  triggered_contrains:", result.get("triggered_contrains"))
        print("  guardrail_blocked:", result.get("guardrail_blocked"))
        print("  guardrail_reason:", result.get("guardrail_reason"))
    return 0


def _cleanup() -> None:
    """退出前主动关闭 Qdrant 客户端,避免 __del__ 在 Python 退出阶段报错.

    Qdrant embedded 的 __del__ -> close() -> 触发子模块 import,
    此时 sys.meta_path 已被销毁,会抛 ImportError. 主动 close 规避它.
    """
    try:
        from herbal.retrieval.qdrant_client import _default_client
        if _default_client is not None:
            try:
                # QdrantClient.close() 是 sync,会清理 portalocker
                _default_client.close()
            except Exception:
                pass
    except Exception:
        pass


def cmd_chat(args: argparse.Namespace) -> int:
    from herbal.agent.graph import run

    # 预热:让首次响应即时返回,而不是用户输入后才开始加载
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
    print("=" * 60)
    sys.stdout.flush()

    try:
        while True:
            try:
                user_input = input("\n你: ")
            except (EOFError, KeyboardInterrupt):
                print("\n再见。")
                break
            user_input = user_input.strip()
            if not user_input:
                # 用户直接回车:不重弹 prompt,继续等
                continue
            if user_input.lower() in {"q", "quit", "exit", "退出"}:
                print("再见。")
                break
            try:
                result = run(user_input)
            except Exception as e:
                sys.stderr.write(f"\n⚠️  出错:{type(e).__name__}: {e}\n")
                sys.stderr.flush()
                continue
            print("\n助手:", result.get("final_response", ""))
            sys.stdout.flush()
    finally:
        # 主动关 Qdrant 客户端,屏蔽退出阶段的 __del__ 异常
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
