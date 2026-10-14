"""CLI 入口:交互式对话 + 单次问答

用法:
  uv run bencao chat                 # 交互式
  uv run bencao ask "什么是附子?"     # 单次
  uv run bencao ingest               # 重建知识库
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
        from bencao.config import get_settings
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
        from bencao.config import get_settings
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
        from bencao.retrieval.hybrid import get_retriever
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
        from bencao.retrieval.qdrant_client import _default_client
        if _default_client is not None:
            try:
                _default_client.close()
            except Exception:
                pass
    except Exception:
        pass


def cmd_ingest(args: argparse.Namespace) -> int:
    from bencao.retrieval.hybrid import HybridRetriever
    from bencao.config import get_settings
    print("开始构建知识库索引...")
    r = HybridRetriever(get_settings())
    written, skipped = r.ingest(
        force_recreate=args.force,
        only_new=args.only_new,
    )
    if written and skipped:
        print(f"✓ 索引完成:新增 {written} 条,跳过 {skipped} 条(已存在)")
    elif written:
        print(f"✓ 索引完成,共写入 {written} 篇文档")
    elif skipped:
        print(f"✓ 索引已是最新,跳过 {skipped} 条已存在文档,无新增")
    else:
        print("✓ 索引完成(0 篇文档)")
    return 0


def cmd_status(args: argparse.Namespace) -> int:  # noqa: ARG001
    """查看索引与配置状态(轻量,只读,不发起 LLM 调用)."""
    from bencao.config import get_settings
    from bencao.knowledge.loader import load_seed_documents
    s = get_settings()

    print("=" * 60)
    print("📊 本草智能体 · 状态总览")
    print("=" * 60)

    # 1) LLM
    print("\n【LLM】")
    print(f"  provider    : {s.llm_base_url}")
    print(f"  model       : {s.llm_model}")
    has_key = bool(s.llm_api_key and not s.llm_api_key.startswith("sk-your"))
    print(f"  api key     : {'已配置 (' + s.llm_api_key[:6] + '...)' if has_key else '❌ 未配置(LLM_API_KEY 是占位符)'}")
    print(f"  temperature : {s.llm_temperature}")

    # 2) Embedding
    print("\n【Embedding】")
    print(f"  model       : {s.embedding_model}")
    print(f"  dim(配置)  : {s.embedding_dim}")
    print(f"  device      : {s.embedding_device}")

    # 3) Qdrant
    print("\n【Qdrant】")
    if s.qdrant_location:
        from pathlib import Path
        loc = Path(s.qdrant_location).expanduser()
        print(f"  mode        : embedded")
        print(f"  location    : {loc}")
        print(f"  collection  : {s.qdrant_collection}")
        print(f"  dir exists  : {'是' if loc.exists() else '否'}")
        # 询问 retriever 索引是否就绪
        try:
            from bencao.retrieval.hybrid import get_retriever
            r = get_retriever()
            ready = r.is_ready()
            print(f"  index ready : {'✓ 就绪' if ready else '❌ 未构建(请先跑 bencao ingest)'}")
            docs = load_seed_documents()
            print(f"  seed docs   : {len(docs)} 篇")
            by_type: dict[str, int] = {}
            for d in docs:
                t = (d.metadata or {}).get("type", "?")
                by_type[t] = by_type.get(t, 0) + 1
            if by_type:
                print(f"  by type     : {', '.join(f'{k}={v}' for k, v in sorted(by_type.items()))}")
        except Exception as e:
            print(f"  index ready : ⚠️  探测失败({type(e).__name__}: {e})")
    else:
        print(f"  mode        : server")
        print(f"  url         : {s.qdrant_url}")
        print(f"  collection  : {s.qdrant_collection}")

    # 主动关闭 Qdrant 客户端,避免 Python 关闭时的 __del__ ImportError
    import contextlib
    with contextlib.redirect_stderr(open(os.devnull, "w")):
        _cleanup()

    print()
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:  # noqa: ARG001
    """诊断环境:配置 → 网络 → 知识库 → LLM 连通性(轻量 ping)."""
    print("=" * 60)
    print("🩺 本草智能体 · 环境诊断")
    print("=" * 60)

    from bencao.config import get_settings
    s = get_settings()

    issues: list[str] = []

    # 1) .env 是否存在
    import os
    env_path = os.path.join(os.getcwd(), ".env")
    print(f"\n[1] .env 文件")
    if os.path.exists(env_path):
        print("  ✓ 已存在(.env 会覆盖默认配置)")
    else:
        print("  · 未找到 .env(将使用默认配置;若要切换 provider,复制 .env.example 为 .env)")

    # 2) LLM key
    print(f"\n[2] LLM_API_KEY")
    if not s.llm_api_key:
        print("  ❌ 未配置 — 将无法生成自然语言回答(只能展示知识库原始内容)")
        issues.append("LLM_API_KEY 未配置")
    elif s.llm_api_key.startswith("sk-your"):
        print(f"  ❌ 仍是占位符({s.llm_api_key})— 请填写真实 key")
        issues.append("LLM_API_KEY 是占位符")
    else:
        print(f"  ✓ 已配置(前缀 {s.llm_api_key[:6]}...)")

    # 3) LLM URL 合法性(粗判)
    print(f"\n[3] LLM_BASE_URL")
    if not s.llm_base_url.startswith(("http://", "https://")):
        print(f"  ❌ 不是合法 URL: {s.llm_base_url}")
        issues.append("LLM_BASE_URL 格式错")
    elif "platform.minimaxi" in s.llm_base_url or "minimaxi.com" in s.llm_base_url and "/v1" not in s.llm_base_url:
        # 简单提示:MiniMax 必须是 api.minimaxi.com/v1
        print(f"  ⚠️  URL: {s.llm_base_url}(检查 MiniMax 是否用了营销站)")
    else:
        print(f"  ✓ {s.llm_base_url}")

    # 4) Embedding 模型缓存
    print(f"\n[4] Embedding 模型 {s.embedding_model}")
    try:
        from bencao.llm.embeddings import _is_model_cached
        cached = _is_model_cached(s.embedding_model)
        print(f"  本地缓存:{'✓ 已有,可离线' if cached else '⚠️  未缓存,首次会下载 ~100MB-2GB'}")
    except Exception as e:
        print(f"  探测失败:{type(e).__name__}: {e}")

    # 5) Qdrant 索引
    print(f"\n[5] Qdrant 索引")
    try:
        from bencao.retrieval.hybrid import get_retriever
        r = get_retriever()
        if r.is_ready():
            print(f"  ✓ 就绪(collection={s.qdrant_collection})")
        else:
            print(f"  ❌ 未构建 — 请运行 bencao ingest")
            issues.append("知识库未构建")
    except Exception as e:
        err = str(e)
        if "already accessed" in err or "lock" in err.lower():
            print(f"  ⚠️  Qdrant lock 冲突 — 另一进程正在使用")
            issues.append("Qdrant 锁冲突")
        else:
            print(f"  ❌ 失败:{type(e).__name__}: {e[:200]}")
            issues.append(f"Qdrant 初始化失败: {type(e).__name__}")

    # 6) LLM 实际连通性(只 ping 一次)
    print(f"\n[6] LLM 连通性(轻量)")
    if not s.llm_api_key or s.llm_api_key.startswith("sk-your"):
        print("  · 跳过(未配置 key)")
    else:
        try:
            import httpx
            # OpenAI 兼容:GET /models(一些厂商也支持)
            with httpx.Client(timeout=8.0) as c:
                resp = c.get(
                    s.llm_base_url.rstrip("/") + "/models",
                    headers={"Authorization": f"Bearer {s.llm_api_key}"},
                )
                if resp.status_code == 200:
                    print(f"  ✓ 200 OK({s.llm_base_url})")
                elif resp.status_code == 401:
                    print(f"  ❌ 401 Unauthorized — API key 不正确")
                    issues.append("LLM 鉴权失败")
                elif resp.status_code == 404:
                    # 部分厂商没有 /models 端点 — 改 ping /v1/models 或 /
                    print(f"  ⚠️  404 — 该 provider 可能不暴露 /models(不代表 LLM 调用会失败)")
                else:
                    print(f"  ⚠️  HTTP {resp.status_code}")
        except Exception as e:
            err = str(e)
            if "ConnectError" in type(e).__name__ or "ConnectionError" in type(e).__name__:
                print(f"  ❌ 网络不通 — {s.llm_base_url}")
                issues.append("LLM 网络不通")
            elif "SSL" in err or "certificate" in err.lower():
                print(f"  ❌ SSL 错误 — {err[:120]}")
                issues.append("LLM SSL 错误")
            else:
                print(f"  ⚠️  {type(e).__name__}: {str(e)[:120]}")

    # 汇总
    print(f"\n{'=' * 60}")
    if issues:
        print(f"❌ 发现 {len(issues)} 个问题:")
        for i, it in enumerate(issues, 1):
            print(f"  {i}. {it}")
    else:
        print("✅ 健康检查通过")
    print("=" * 60)
    # 关闭 Qdrant 客户端,避免 Python 关闭时的 __del__ ImportError
    import contextlib
    with contextlib.redirect_stderr(open(os.devnull, "w")):
        _cleanup()
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    try:
        _preload()
    except Exception as e:
        sys.stderr.write(f"⚠️  索引预热失败:{e}\n")
        sys.stderr.flush()
    from bencao.agent.graph import run_with_state
    from bencao.cli_loading import Spinner

    # 提问者 icon
    print(f"\n{USER_ICON}（你）: {args.question}")

    spinner = Spinner("思考中")
    first_token = threading.Event()
    spinner.start()
    final_state: dict = {}
    try:
        # spinner 独占一行,token 来时 spinner 关闭并自动换行,内容接续
        # 用机器人 icon 标识助手回答
        final_state = run_with_state(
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
        print("  query_type:", final_state.get("query_type"))
        print("  mentioned_herbs:", final_state.get("mentioned_herbs"))
        print("  triggered_contrains:", final_state.get("triggered_contrains"))
        print("  guardrail_blocked:", final_state.get("guardrail_blocked"))
        print("  guardrail_reason:", final_state.get("guardrail_reason"))
        retrieved = final_state.get("retrieved_docs", []) or []
        print(f"  retrieved_docs_count: {len(retrieved)}")
        for i, d in enumerate(retrieved, 1):
            md = d.metadata or {}
            print(
                f"    [{i}] type={md.get('type','?')} "
                f"name={md.get('herb') or md.get('formula') or md.get('condition') or md.get('id','?')} "
                f"source={md.get('source','-')}"
            )
        if args.show_sources and retrieved:
            print("\n[source preview]")
            for i, d in enumerate(retrieved, 1):
                print(f"  [{i}] {(d.page_content or '').strip()[:200].replace(chr(10), ' ')}…")
    # 清理 Qdrant(ask 模式没有 _cleanup,这里补一下,避免 traceback)
    import contextlib
    with contextlib.redirect_stderr(open(os.devnull, "w")):
        _cleanup()
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    """启动 Gradio Web UI(单轮问答 + 流式输出 + 历史侧栏 + 检索来源 + 诊断信息).

    与 CLI chat 完全共享 agent.graph.run_with_state 流水线:
    guardrail / route / retrieve / generate / post_check 五节点不变,
    安全护栏与检索逻辑零绕过。
    """
    from bencao.web import cmd_web as _web_cmd_web
    return _web_cmd_web(args)


# ============================================================
# 用户偏好子命令(profile)
# ============================================================


def cmd_profile_show(args: argparse.Namespace) -> int:  # noqa: ARG001
    """`bencao profile show` —— 显示当前默认用户 profile."""
    from bencao.user_profile import ProfileStore

    p = ProfileStore().get()
    print("=" * 60)
    print("👤 本草智能体 · 用户偏好")
    print("=" * 60)
    print(f"  user_id      : {p.user_id}")
    print(f"  constitution : {p.constitution if p.constitution else '_(无)_'}")
    print(f"  allergies    : {p.allergies if p.allergies else '_(无)_'}")
    print(f"  notes        : {p.notes if p.notes else '_(无)_'}")
    print()
    print("  修改:bencao profile set --allergy \"附子\"")
    print("        bencao profile set --constitution \"阳虚\"")
    print("        bencao profile set --notes \"曾对何首乌过敏\"")
    print("  清空:bencao profile clear")
    print("=" * 60)
    return 0


def cmd_profile_set(args: argparse.Namespace) -> int:
    """`bencao profile set --allergy X --constitution Y --notes "..."`."""
    from bencao.user_profile import ProfileStore

    allergies = list(args.allergy or [])
    constitutions = list(args.constitution or [])
    notes = args.notes  # 可能是 None

    if not allergies and not constitutions and notes is None:
        print(
            "❌ 至少指定一项:--allergy / --constitution / --notes\n"
            "  示例:bencao profile set --allergy \"附子\""
        )
        return 1

    store = ProfileStore()
    p = store.get()

    # allergies / constitution:append 模式(避免覆盖;支持多次 --allergy 累加)
    if allergies:
        # 去重保留顺序
        seen = set(p.allergies)
        for a in allergies:
            a_clean = (a or "").strip()
            if a_clean and a_clean not in seen:
                p.allergies.append(a_clean)
                seen.add(a_clean)
    if constitutions:
        seen = set(p.constitution)
        for c in constitutions:
            c_clean = (c or "").strip()
            if c_clean and c_clean not in seen:
                p.constitution.append(c_clean)
                seen.add(c_clean)
    if notes is not None:
        # notes 是覆盖式
        p.notes = notes.strip()

    store.save(p)
    print("✓ 已保存:")
    print(f"  constitution : {p.constitution}")
    print(f"  allergies    : {p.allergies}")
    print(f"  notes        : {p.notes if p.notes else '_(无)_'}")
    return 0


def cmd_profile_unset(args: argparse.Namespace) -> int:
    """`bencao profile unset --allergy X --constitution Y` —— 移除指定偏好."""
    from bencao.user_profile import ProfileStore

    allergies = list(args.allergy or [])
    constitutions = list(args.constitution or [])
    notes_clear = args.notes  # bool flag

    if not allergies and not constitutions and not notes_clear:
        print(
            "❌ 至少指定一项:--allergy / --constitution / --notes\n"
            "  示例:bencao profile unset --allergy \"附子\""
        )
        return 1

    store = ProfileStore()
    p = store.get()

    changed = False
    if allergies:
        for a in allergies:
            a_clean = (a or "").strip()
            if a_clean in p.allergies:
                p.allergies.remove(a_clean)
                changed = True
    if constitutions:
        for c in constitutions:
            c_clean = (c or "").strip()
            if c_clean in p.constitution:
                p.constitution.remove(c_clean)
                changed = True
    if notes_clear:
        if p.notes:
            p.notes = ""
            changed = True

    if not changed:
        print("_(无任何匹配项被移除,profile 未变更)_")
        return 0

    store.save(p)
    print("✓ 已更新:")
    print(f"  constitution : {p.constitution}")
    print(f"  allergies    : {p.allergies}")
    print(f"  notes        : {p.notes if p.notes else '_(无)_'}")
    return 0


def cmd_profile_clear(args: argparse.Namespace) -> int:  # noqa: ARG001
    """`bencao profile clear` —— 清空默认用户 profile."""
    from bencao.user_profile import ProfileStore

    ProfileStore().clear()
    print("✓ 已清空用户偏好。")
    return 0


# ============================================================
# 外部文献通道子命令(literature)
# ============================================================


def cmd_literature_status(args: argparse.Namespace) -> int:  # noqa: ARG001
    """`bencao literature status` —— 显示当前启用状态 + 客户端."""
    from bencao.config import get_settings

    s = get_settings()
    print("=" * 60)
    print("📚 本草智能体 · 外部文献通道")
    print("=" * 60)
    print(f"  启用:{'✅ True' if s.enable_literature else '❌ False'}")
    print("  客户端:local_stub(本期固定;后续可接 CNKI / 万方 / PubMed)")
    print()
    print("  启用方法:")
    print("    1. 编辑 .env,设置 ENABLE_LITERATURE=true")
    print("    2. 重启 CLI / Web 即可")
    print()
    print("  说明:")
    print("    - 默认 False,不改变默认 UX")
    print("    - 启用后,retrieve 节点会追加本地 stub 客户端返回的文献")
    print("    - 不替换现有 BM25 + Dense 检索结果")
    print("=" * 60)
    return 0


def cmd_literature_search(args: argparse.Namespace) -> int:
    """`bencao literature search <query>` —— 测试本地 stub 客户端.

    不依赖 ENABLE_LITERATURE 配置,直接调用 local_stub.
    用于离线 demo 与调试.
    """
    from bencao.literature import LocalStubLiteratureClient

    client = LocalStubLiteratureClient()
    docs = client.search(args.query, k=args.k)
    print("=" * 60)
    print(f"📚 文献检索(本地 stub):{args.query!r}")
    print("=" * 60)
    if not docs:
        print("  (无结果)")
        return 0
    for i, d in enumerate(docs, 1):
        print(f"\n[{i}] 《{d.title}》")
        if d.authors:
            print(f"    作者:{', '.join(d.authors)}")
        if d.year:
            print(f"    年份:{d.year}")
        print(f"    来源:{d.source}")
        if d.url:
            print(f"    链接:{d.url}")
        if d.abstract:
            print(f"    摘要:{d.abstract}")
    print()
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

        history_path = Path.home() / ".bencao_history"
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
    from bencao.cli_loading import Spinner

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
    print()
    print("常用命令:")
    print("  /examples  显示可问示例")
    print("  /clear     清空本轮对话上下文(但保留历史)")
    print("  /history   显示当前对话上下文")
    print("  q / quit   退出")
    print()
    print("支持 ↑↓ 历史 / ←→ 光标 / Ctrl+C 中断")
    print("=" * 60)
    sys.stdout.flush()

    # 多轮对话上下文(只在本轮 session 中保留,不落盘到 ~/.bencao_history)
    conv: list[dict[str, str]] = []
    MAX_TURNS = 6  # 保留最近 6 个回合,折算 3 轮对话

    def _push_history(user: str, assistant: str) -> None:
        conv.append({"user": user, "assistant": assistant})
        # 截断,只保留最近 N 轮
        if len(conv) > MAX_TURNS:
            del conv[: len(conv) - MAX_TURNS]

    EXAMPLES = [
        "什么是归脾汤?",
        "附子有什么功效?",
        "半夏和附子能一起用吗?",
        "感冒分几种?",
        "失眠的中医常见证型有哪些?",
        "孕妇能用大黄吗?",
        "糖尿病在中医里叫什么?",
    ]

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
            low = user_input.lower()
            # ===== 斜杠命令 =====
            if user_input in ("/examples", "/example", "示例", "/ 帮助", "/help"):
                print()
                print("💡 你可以这样提问:")
                for i, ex in enumerate(EXAMPLES, 1):
                    print(f"  {i}. {ex}")
                print()
                continue
            if user_input == "/clear":
                conv.clear()
                print("🧹 对话上下文已清空。")
                continue
            if user_input == "/history":
                if not conv:
                    print("(当前对话上下文为空)")
                else:
                    print("\n🗂  当前对话上下文:")
                    for i, t in enumerate(conv, 1):
                        print(f"  [{i}] 用户: {t.get('user','')[:80]}")
                        a = t.get("assistant", "")
                        a_short = a if len(a) <= 120 else a[:120] + "…"
                        print(f"      助手: {a_short}")
                    print()
                continue
            if low in {"q", "quit", "exit", "退出"}:
                print("再见。")
                break
            try:
                from bencao.agent.graph import run_with_state
                spinner = Spinner("思考中")
                first_token = threading.Event()
                spinner.start()
                final_state: dict = {}
                try:
                    # spinner 独占一行,token 到达时自动清行续写
                    # 用机器人 icon 标识助手回答
                    final_state = run_with_state(
                        user_input,
                        on_token=_make_token_callback_with_prefix(spinner, first_token, f"{ASSISTANT_ICON} "),
                        on_phase=_make_phase_callback(spinner, first_token),
                        history=list(conv),  # 拷贝传入,内部不修改
                    )
                finally:
                    if not first_token.is_set():
                        spinner.stop()
                # 把本轮结果并入上下文
                _push_history(user_input, final_state.get("final_response", ""))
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
        prog="bencao",
        description="中草药科普与安全用药学习助手",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="构建/重建知识库索引(默认增量)")
    p_ingest.add_argument("--force", action="store_true", help="强制重建(忽略已有数据)")
    p_ingest.add_argument(
        "--only-new",
        dest="only_new",
        action="store_true",
        default=True,
        help="[默认] 只 upsert seed 中尚未存在的 ID(增量入库)",
    )
    p_ingest.add_argument(
        "--all",
        dest="only_new",
        action="store_false",
        help="全量 upsert(覆盖已存在的文档,与 --force 区别是不重建 collection)",
    )

    p_ask = sub.add_parser("ask", help="单次提问")
    p_ask.add_argument("question", help="问题")
    p_ask.add_argument("--debug", action="store_true", help="打印调试信息")
    p_ask.add_argument(
        "--show-sources",
        action="store_true",
        help="额外打印检索到的文档前 200 字(便于核对知识来源)",
    )

    sub.add_parser("chat", help="交互式对话")
    sub.add_parser("status", help="查看知识库索引与配置状态")
    sub.add_parser("doctor", help="诊断环境(配置、网络、知识库、LLM 连通性)")

    p_web = sub.add_parser(
        "web",
        help="启动 Gradio Web UI(127.0.0.1:7860,流式 + 历史侧栏 + 检索来源 + 诊断信息)",
    )
    p_web.add_argument("--host", default="127.0.0.1", help="监听地址(默认 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=7860, help="监听端口(默认 7860)")
    p_web.add_argument(
        "--share",
        action="store_true",
        help="生成 72 小时公网链接(Gradio 特性,需要外网)",
    )

    # profile 子命令(带子子命令)
    p_profile = sub.add_parser(
        "profile",
        help="用户偏好(过敏 + 体质 + 备注,本地 JSON 存储)",
    )
    profile_sub = p_profile.add_subparsers(dest="profile_cmd", required=True)

    p_profile_show = profile_sub.add_parser("show", help="显示当前 profile")
    p_profile_show.set_defaults(_profile_handler=cmd_profile_show)

    p_profile_set = profile_sub.add_parser("set", help="设置偏好(append 模式)")
    p_profile_set.add_argument(
        "--allergy",
        action="append",
        default=[],
        help="添加过敏药材(可多次指定,append)",
    )
    p_profile_set.add_argument(
        "--constitution",
        action="append",
        default=[],
        help="添加体质标签(可多次指定,append)",
    )
    p_profile_set.add_argument(
        "--notes",
        default=None,
        help="覆盖式设置备注文本",
    )
    p_profile_set.set_defaults(_profile_handler=cmd_profile_set)

    p_profile_unset = profile_sub.add_parser("unset", help="移除偏好项")
    p_profile_unset.add_argument(
        "--allergy",
        action="append",
        default=[],
        help="移除指定过敏药材(可多次)",
    )
    p_profile_unset.add_argument(
        "--constitution",
        action="append",
        default=[],
        help="移除指定体质标签(可多次)",
    )
    p_profile_unset.add_argument(
        "--notes",
        action="store_true",
        help="清空备注文本",
    )
    p_profile_unset.set_defaults(_profile_handler=cmd_profile_unset)

    p_profile_clear = profile_sub.add_parser("clear", help="清空整个 profile")
    p_profile_clear.set_defaults(_profile_handler=cmd_profile_clear)

    # literature 子命令
    p_lit = sub.add_parser(
        "literature",
        help="外部文献通道(本地 stub + 抽象接口,为后续知网/万方接入铺路)",
    )
    lit_sub = p_lit.add_subparsers(dest="lit_cmd", required=True)

    p_lit_status = lit_sub.add_parser("status", help="显示当前启用状态与客户端")
    p_lit_status.set_defaults(_lit_handler=cmd_literature_status)

    p_lit_search = lit_sub.add_parser("search", help="测试本地 stub 客户端检索")
    p_lit_search.add_argument("query", help="检索关键词")
    p_lit_search.add_argument(
        "-k", type=int, default=3, help="返回条数(默认 3)"
    )
    p_lit_search.set_defaults(_lit_handler=cmd_literature_search)

    args = parser.parse_args()
    cmd_map = {
        "ingest": cmd_ingest,
        "ask": cmd_ask,
        "chat": cmd_chat,
        "status": cmd_status,
        "doctor": cmd_doctor,
        "web": cmd_web,
    }
    if args.cmd == "profile":
        handler = getattr(args, "_profile_handler", None)
        if handler is None:
            parser.error("profile 需要子命令:show / set / unset / clear")
            return 2  # unreachable
        return handler(args)
    if args.cmd == "literature":
        handler = getattr(args, "_lit_handler", None)
        if handler is None:
            parser.error("literature 需要子命令:status / search")
            return 2  # unreachable
        return handler(args)
    return cmd_map[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
