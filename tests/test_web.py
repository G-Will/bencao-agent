"""Web UI (Gradio) 模块单元测试.

覆盖:
- 助手函数:EXAMPLES, _format_retrieved_sources, _format_diagnosis, _format_history
- build_ui() 构造无错
- /examples / /clear / /history 斜杠命令走 respond 不会触发 Graph
- 真实问题走 respond 会调 run_with_state(monkeypatch 后验证)

不依赖:
- 真实 LLM(全部 mock)
- 真实 Gradio 服务启动(只测 build_ui 构造,不 .launch)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


# ============================================================
# 助手函数
# ============================================================


class TestConstants:
    def test_examples_is_non_empty_list_of_questions(self):
        from bencao.web import EXAMPLES

        assert isinstance(EXAMPLES, list)
        assert len(EXAMPLES) >= 3
        for ex in EXAMPLES:
            assert isinstance(ex, str)
            assert len(ex) > 0
            # 大多数应该是中文问题(本项目是中文场景)
            assert any("一" <= ch <= "鿿" for ch in ex)

    def test_max_history_turns_is_six(self):
        from bencao.web import MAX_HISTORY_TURNS

        # 与 CLI cmd_chat 的 MAX_TURNS 对齐(6 回合 ≈ 3 轮对话)
        assert MAX_HISTORY_TURNS == 6


class TestFormatRetrievedSources:
    def test_empty_returns_placeholder(self):
        from bencao.web import _format_retrieved_sources

        out = _format_retrieved_sources([])
        assert "未触发检索" in out

    def test_with_docs_returns_markdown_list(self):
        from bencao.web import _format_retrieved_sources

        d1 = MagicMock()
        d1.metadata = {"type": "herb", "herb": "附子", "source": "seed"}
        d2 = MagicMock()
        d2.metadata = {"type": "formula", "formula": "归脾汤", "source": "external"}
        out = _format_retrieved_sources([d1, d2])
        assert "[1]" in out
        assert "[2]" in out
        assert "附子" in out
        assert "归脾汤" in out
        assert "herb" in out
        assert "formula" in out

    def test_with_missing_metadata_falls_back_to_id(self):
        from bencao.web import _format_retrieved_sources

        d = MagicMock()
        d.metadata = {"type": "unknown"}  # 无 herb/formula/condition
        out = _format_retrieved_sources([d])
        assert "id" in out or "?" in out  # 兜底


class TestFormatDiagnosis:
    def test_no_block_no_contrains(self):
        from bencao.web import _format_diagnosis

        state = {
            "guardrail_blocked": False,
            "query_type": "herb",
            "mentioned_herbs": ["人参"],
            "triggered_contrains": [],
        }
        out = _format_diagnosis(state)
        assert "通过" in out
        assert "herb" in out
        assert "人参" in out
        assert "无" in out  # triggered_contrains 为空

    def test_blocked_state_shows_block_marker(self):
        from bencao.web import _format_diagnosis

        state = {
            "guardrail_blocked": True,
            "guardrail_reason": "毒性药材: 砒霜",
            "query_type": "herb",
            "mentioned_herbs": [],
            "triggered_contrains": [],
        }
        out = _format_diagnosis(state)
        assert "阻断" in out
        assert "砒霜" in out

    def test_with_triggered_contrains(self):
        from bencao.web import _format_diagnosis

        state = {
            "guardrail_blocked": False,
            "query_type": "contrain",
            "mentioned_herbs": ["半夏", "附子"],
            "triggered_contrains": [
                {
                    "pair": ["半夏", "附子"],
                    "severity": "high",
                    "reason": "十八反",
                    "source": "本草纲目",
                },
            ],
        }
        out = _format_diagnosis(state)
        assert "十八反" in out
        assert "本草纲目" in out
        assert "high" in out
        assert "半夏" in out
        assert "附子" in out


class TestFormatHistory:
    def test_empty_returns_placeholder(self):
        from bencao.web import _format_history

        out = _format_history([])
        assert "为空" in out

    def test_with_turns_renders_user_assistant(self):
        from bencao.web import _format_history

        history = [
            {"user": "什么是归脾汤?", "assistant": "归脾汤是中医方剂..."},
            {"user": "它有什么功效?", "assistant": "益气补血,健脾养心。"},
        ]
        out = _format_history(history)
        assert "[1]" in out
        assert "[2]" in out
        assert "什么是归脾汤?" in out
        assert "益气补血" in out

    def test_long_assistant_truncated(self):
        from bencao.web import _format_history

        long_a = "x" * 500
        history = [{"user": "q", "assistant": long_a}]
        out = _format_history(history)
        # 应被截到 120 字 + …
        assert "…" in out
        assert long_a not in out


# ============================================================
# build_ui 构造
# ============================================================


class TestBuildUI:
    def test_build_ui_constructs(self):
        from bencao.web import build_ui

        demo = build_ui()
        # Gradio Blocks 实例
        assert demo is not None
        # 验证有 blocks
        assert hasattr(demo, "blocks") or hasattr(demo, "fns")


# ============================================================
# 斜杠命令行为(不调 Graph)
# ============================================================


class TestSlashCommands:
    """斜杠命令的 respond() 行为:必须**不**触发 run_with_state."""

    @staticmethod
    def _find_fn(demo, name: str):
        """从 Gradio Blocks 中找到名为 `name` 的回调函数."""
        for bf in demo.fns.values():
            fn = getattr(bf, "fn", None)
            if fn is not None and getattr(fn, "__name__", "") == name:
                return fn
        return None

    def test_examples_command_does_not_invoke_graph(self):
        """发送 /examples 不应触发 run_with_state."""
        with patch("bencao.agent.graph.run_with_state") as mock_run:
            from bencao.web import build_ui

            demo = build_ui()
            respond_fn = self._find_fn(demo, "respond")
            if respond_fn is None:
                pytest.skip("respond 函数未在 demo.fns 中暴露(Gradio API 变更)")

            chat_history = []
            history_ctx: list[dict[str, str]] = []
            phase = ""

            # collect generator yields
            outputs = list(
                respond_fn("/examples", chat_history, history_ctx, phase)
            )
            # 至少 yield 一次
            assert len(outputs) >= 1
            # Graph 未被调用
            mock_run.assert_not_called()

    def test_clear_command_does_not_invoke_graph(self):
        with patch("bencao.agent.graph.run_with_state") as mock_run:
            from bencao.web import build_ui

            demo = build_ui()
            respond_fn = self._find_fn(demo, "respond")
            if respond_fn is None:
                pytest.skip("respond 函数未在 demo.fns 中暴露(Gradio API 变更)")

            chat_history = []
            history_ctx = [{"user": "q", "assistant": "a"}]
            outputs = list(respond_fn("/clear", chat_history, history_ctx, ""))
            assert len(outputs) >= 1
            mock_run.assert_not_called()

    def test_history_command_does_not_invoke_graph(self):
        with patch("bencao.agent.graph.run_with_state") as mock_run:
            from bencao.web import build_ui

            demo = build_ui()
            respond_fn = self._find_fn(demo, "respond")
            if respond_fn is None:
                pytest.skip("respond 函数未在 demo.fns 中暴露(Gradio API 变更)")

            chat_history = []
            history_ctx = [{"user": "q", "assistant": "a"}]
            outputs = list(respond_fn("/history", chat_history, history_ctx, ""))
            assert len(outputs) >= 1
            mock_run.assert_not_called()


# ============================================================
# 真实问题走 Graph
# ============================================================


class TestRealQuestionInvokesGraph:
    @staticmethod
    def _find_fn(demo, name: str):
        for bf in demo.fns.values():
            fn = getattr(bf, "fn", None)
            if fn is not None and getattr(fn, "__name__", "") == name:
                return fn
        return None

    def test_real_question_calls_run_with_state(self):
        """真实问题必须调 run_with_state,且传入 history 上下文."""
        with patch("bencao.agent.graph.run_with_state") as mock_run:
            from bencao.web import build_ui

            mock_run.return_value = {
                "final_response": "归脾汤是中医方剂,主要用于心脾两虚。",
                "guardrail_blocked": False,
                "query_type": "formula",
                "mentioned_herbs": [],
                "triggered_contrains": [],
                "retrieved_docs": [],
            }

            demo = build_ui()
            respond_fn = self._find_fn(demo, "respond")
            if respond_fn is None:
                pytest.skip("respond 函数未在 demo.fns 中暴露(Gradio API 变更)")

            chat_history = []
            history_ctx = [{"user": "人参有什么功效?", "assistant": "大补元气。"}]
            outputs = list(respond_fn("什么是归脾汤?", chat_history, history_ctx, ""))
            assert len(outputs) >= 1
            # 真实问题必须触发 Graph
            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args.kwargs
            # history 必须传入(即使空也要传)
            assert "history" in call_kwargs
            # history 必须是传入的 history_ctx 拷贝(不是同一个引用,避免 respond 内部修改污染)
            assert call_kwargs["history"] == history_ctx
            # 第一参数是 user_input
            assert mock_run.call_args.args[0] == "什么是归脾汤?"
            # on_token / on_phase 回调必须传
            assert callable(call_kwargs.get("on_token"))
            assert callable(call_kwargs.get("on_phase"))


# ============================================================
# /clear 行为细节
# ============================================================


class TestClearBehavior:
    @staticmethod
    def _find_fn(demo, name: str):
        for bf in demo.fns.values():
            fn = getattr(bf, "fn", None)
            if fn is not None and getattr(fn, "__name__", "") == name:
                return fn
        return None

    def test_clear_does_not_reset_chat_history_only_context(self):
        """Web /clear 应该清空多轮上下文,但保留聊天历史(同 CLI 行为).

        Gradio 上 /clear 的实现是另注册一个 do_clear 回调(不是 respond 内的 /clear 分支).
        """
        with patch("bencao.agent.graph.run_with_state") as mock_run:
            from bencao.web import build_ui

            demo = build_ui()
            do_clear_fn = self._find_fn(demo, "do_clear")
            if do_clear_fn is None:
                pytest.skip("do_clear 未在 demo.fns 中暴露(Gradio API 变更)")

            chat_history = [{"role": "user", "content": "旧问题"}]
            history_ctx = [{"user": "q", "assistant": "a"}]
            # do_clear 接收 chat_history, history_ctx, 返回更新后的 (chat_history, history_ctx, phase, sources, diagnosis, context)
            new_chat, new_ctx, phase, sources, diagnosis, context = do_clear_fn(
                chat_history, history_ctx
            )
            # 聊天历史应保留并追加 /clear 标记(可视化给用户看)
            assert len(new_chat) >= len(chat_history)
            # 多轮上下文应被清空
            assert new_ctx == []
            # Graph 不应被调用
            mock_run.assert_not_called()
