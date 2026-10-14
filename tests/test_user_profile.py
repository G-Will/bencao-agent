"""用户偏好模块单元测试(UserProfile + ProfileStore + generate 节点集成).

覆盖:
- UserProfile dataclass 行为:默认值 / 字段归一化 / dict round-trip
- ProfileStore 行为:文件缺失 → 空 / round-trip save → load / clear / 多用户隔离
- find_allergy_warnings 命中逻辑
- format_allergy_warning_block 渲染
- generate_node / generate_stream 集成:命中时追加、未命中不追加、guardrail_blocked 时不追加
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest


# ============================================================
# UserProfile dataclass
# ============================================================


class TestUserProfileDefaults:
    def test_default_constructor(self):
        from bencao.user_profile import UserProfile

        p = UserProfile()
        assert p.user_id == "default"
        assert p.constitution == []
        assert p.allergies == []
        assert p.notes == ""
        assert p.is_empty()

    def test_field_assignment(self):
        from bencao.user_profile import UserProfile

        p = UserProfile(
            constitution=["阳虚"],
            allergies=["附子", "半夏"],
            notes="曾对何首乌过敏",
        )
        assert not p.is_empty()
        assert "阳虚" in p.constitution
        assert "附子" in p.allergies
        assert p.notes == "曾对何首乌过敏"


class TestUserProfileFromDict:
    def test_from_empty_dict(self):
        from bencao.user_profile import UserProfile

        p = UserProfile.from_dict({})
        assert p.user_id == "default"
        assert p.is_empty()

    def test_from_full_dict(self):
        from bencao.user_profile import UserProfile

        p = UserProfile.from_dict(
            {
                "user_id": "alice",
                "constitution": ["气虚", "阳虚"],
                "allergies": ["附子"],
                "notes": "test",
            }
        )
        assert p.user_id == "alice"
        assert p.constitution == ["气虚", "阳虚"]
        assert p.allergies == ["附子"]
        assert p.notes == "test"

    def test_from_partial_dict_fills_defaults(self):
        from bencao.user_profile import UserProfile

        p = UserProfile.from_dict({"allergies": ["附子"]})
        assert p.user_id == "default"
        assert p.constitution == []
        assert p.allergies == ["附子"]
        assert p.notes == ""

    def test_from_invalid_input_returns_empty(self):
        from bencao.user_profile import UserProfile

        # 非 dict 输入不应崩
        p = UserProfile.from_dict("not a dict")  # type: ignore[arg-type]
        assert p.is_empty()
        p2 = UserProfile.from_dict(None)  # type: ignore[arg-type]
        assert p2.is_empty()

    def test_from_dict_strips_whitespace_and_drops_empty(self):
        from bencao.user_profile import UserProfile

        p = UserProfile.from_dict(
            {"allergies": ["附子", "  ", "", "  半夏  "]}
        )
        assert p.allergies == ["附子", "半夏"]

    def test_to_dict_round_trip(self):
        from bencao.user_profile import UserProfile

        p1 = UserProfile(
            constitution=["气虚"],
            allergies=["附子"],
            notes="abc",
        )
        p2 = UserProfile.from_dict(p1.to_dict())
        assert p1.to_dict() == p2.to_dict()


# ============================================================
# ProfileStore
# ============================================================


class TestProfileStore:
    def test_get_when_file_missing_returns_empty(self, tmp_path: Path):
        from bencao.user_profile import ProfileStore

        store = ProfileStore(tmp_path / "profiles.json")
        p = store.get()
        assert p.is_empty()
        # get 不应自动创建文件
        assert not (tmp_path / "profiles.json").exists()

    def test_save_and_load_round_trip(self, tmp_path: Path):
        from bencao.user_profile import ProfileStore, UserProfile

        path = tmp_path / "profiles.json"
        store = ProfileStore(path)
        original = UserProfile(
            allergies=["附子"],
            constitution=["阳虚"],
            notes="曾对何首乌过敏",
        )
        store.save(original)

        # 文件已存在
        assert path.exists()
        # 内容是合法 JSON
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "default" in data

        # 新实例读回应一致
        reloaded = ProfileStore(path).get()
        assert reloaded.allergies == ["附子"]
        assert reloaded.constitution == ["阳虚"]
        assert reloaded.notes == "曾对何首乌过敏"

    def test_corrupted_file_returns_empty(self, tmp_path: Path):
        from bencao.user_profile import ProfileStore

        path = tmp_path / "profiles.json"
        path.write_text("not json {", encoding="utf-8")
        # 损坏的文件不应抛错,get 应返回空
        p = ProfileStore(path).get()
        assert p.is_empty()

    def test_clear_removes_user_slot(self, tmp_path: Path):
        from bencao.user_profile import ProfileStore, UserProfile

        path = tmp_path / "profiles.json"
        store = ProfileStore(path)
        store.save(UserProfile(allergies=["附子"]))
        assert path.exists()

        store.clear()
        # 文件被改写(可能删掉 user_id 槽位),但 get 应返回空
        p = ProfileStore(path).get()
        assert p.is_empty()

    def test_clear_when_no_file_is_noop(self, tmp_path: Path):
        from bencao.user_profile import ProfileStore

        store = ProfileStore(tmp_path / "nope.json")
        store.clear()  # 不应抛
        assert not (tmp_path / "nope.json").exists()

    def test_save_creates_parent_dir(self, tmp_path: Path):
        from bencao.user_profile import ProfileStore, UserProfile

        path = tmp_path / "deep" / "nested" / "profiles.json"
        ProfileStore(path).save(UserProfile(notes="hi"))
        assert path.exists()

    def test_save_is_atomic_no_leftover_tmp(self, tmp_path: Path):
        """save 后不应残留 .tmp 文件."""
        from bencao.user_profile import ProfileStore, UserProfile

        path = tmp_path / "profiles.json"
        ProfileStore(path).save(UserProfile(allergies=["附子"]))
        # 检查没有 .tmp 后缀文件残留
        leftovers = list(tmp_path.glob("*.tmp"))
        assert leftovers == []

    def test_multiple_user_ids_isolated(self, tmp_path: Path):
        from bencao.user_profile import ProfileStore, UserProfile

        path = tmp_path / "profiles.json"
        store = ProfileStore(path)
        store.save(UserProfile(user_id="alice", allergies=["附子"]))
        store.save(UserProfile(user_id="bob", allergies=["半夏"]))
        assert ProfileStore(path).get("alice").allergies == ["附子"]
        assert ProfileStore(path).get("bob").allergies == ["半夏"]
        assert ProfileStore(path).get("charlie").is_empty()


# ============================================================
# find_allergy_warnings
# ============================================================


class TestFindAllergyWarnings:
    def test_no_mentioned_returns_empty(self):
        from bencao.user_profile import find_allergy_warnings

        assert find_allergy_warnings([], ["附子"]) == []
        assert find_allergy_warnings(None, ["附子"]) == []

    def test_no_allergies_returns_empty(self):
        from bencao.user_profile import find_allergy_warnings

        assert find_allergy_warnings(["附子"], []) == []
        assert find_allergy_warnings(["附子"], None) == []

    def test_hit_returns_match(self):
        from bencao.user_profile import find_allergy_warnings

        assert find_allergy_warnings(["附子"], ["附子"]) == ["附子"]

    def test_preserves_mentioned_order(self):
        from bencao.user_profile import find_allergy_warnings

        # mentioned 顺序优先;allergies 顺序不重要
        hits = find_allergy_warnings(["半夏", "附子", "当归"], ["附子", "半夏"])
        assert hits == ["半夏", "附子"]

    def test_dedup_within_hits(self):
        from bencao.user_profile import find_allergy_warnings

        # mentioned 多次出现同一药材,只记一次
        hits = find_allergy_warnings(["附子", "附子", "半夏"], ["附子", "半夏"])
        assert hits == ["附子", "半夏"]


# ============================================================
# format_allergy_warning_block
# ============================================================


class TestFormatAllergyWarningBlock:
    def test_empty_returns_empty_string(self):
        from bencao.user_profile import format_allergy_warning_block

        assert format_allergy_warning_block([]) == ""

    def test_single_hit_renders_warning(self):
        from bencao.user_profile import format_allergy_warning_block

        out = format_allergy_warning_block(["附子"])
        assert "附子" in out
        assert "过敏" in out
        assert "偏好设置" in out

    def test_multiple_hits_joined(self):
        from bencao.user_profile import format_allergy_warning_block

        out = format_allergy_warning_block(["附子", "半夏"])
        assert "附子" in out
        assert "半夏" in out


# ============================================================
# generate_node 集成
# ============================================================


class TestGenerateNodeAllergyIntegration:
    """验证 generate_node 在 mentioned_herbs 命中 profile.allergies 时追加提醒."""

    def test_no_mention_no_warning_appended(self, tmp_path: Path):
        """未提及药材 → 不追加."""
        from bencao.user_profile import ProfileStore, UserProfile
        from bencao.agent.nodes.generate import generate_node

        # 设置 profile
        ProfileStore(tmp_path / "p.json").save(UserProfile(allergies=["附子"]))

        # mock LLM 返回固定文本
        from langchain_core.messages import AIMessage

        class _StubModel:
            def invoke(self, messages):
                return AIMessage(content="这是普通回答。")

        with patch(
            "bencao.agent.nodes.generate.create_chat_model",
            return_value=_StubModel(),
        ):
            with patch("bencao.user_profile.default_profile_path", return_value=tmp_path / "p.json"):
                state = {
                    "user_input": "什么是归脾汤?",
                    "retrieved_summary": "",
                    "triggered_contrains": [],
                    "query_type": "formula",
                    "history": [],
                    "mentioned_herbs": [],  # 无提及
                }
                result = generate_node(state)
        assert "过敏" not in result["final_response"]

    def test_mention_match_appends_warning(self, tmp_path: Path):
        """提及药材 + profile 含过敏 → 追加提醒."""
        from bencao.user_profile import ProfileStore, UserProfile
        from bencao.agent.nodes.generate import generate_node

        ProfileStore(tmp_path / "p.json").save(UserProfile(allergies=["附子"]))

        from langchain_core.messages import AIMessage

        class _StubModel:
            def invoke(self, messages):
                return AIMessage(content="附子有回阳救逆的功效。")

        with patch(
            "bencao.agent.nodes.generate.create_chat_model",
            return_value=_StubModel(),
        ):
            with patch("bencao.user_profile.default_profile_path", return_value=tmp_path / "p.json"):
                state = {
                    "user_input": "附子有什么功效?",
                    "retrieved_summary": "",
                    "triggered_contrains": [],
                    "query_type": "herb",
                    "history": [],
                    "mentioned_herbs": ["附子"],
                }
                result = generate_node(state)
        final = result["final_response"]
        assert "附子有回阳救逆的功效" in final
        assert "过敏" in final
        assert "「附子」" in final

    def test_no_match_no_warning_appended(self, tmp_path: Path):
        """profile 有过敏,但 mentioned_herbs 没命中 → 不追加."""
        from bencao.user_profile import ProfileStore, UserProfile
        from bencao.agent.nodes.generate import generate_node

        ProfileStore(tmp_path / "p.json").save(UserProfile(allergies=["附子"]))

        from langchain_core.messages import AIMessage

        class _StubModel:
            def invoke(self, messages):
                return AIMessage(content="人参是大补之品。")

        with patch(
            "bencao.agent.nodes.generate.create_chat_model",
            return_value=_StubModel(),
        ):
            with patch("bencao.user_profile.default_profile_path", return_value=tmp_path / "p.json"):
                state = {
                    "user_input": "人参有什么功效?",
                    "retrieved_summary": "",
                    "triggered_contrains": [],
                    "query_type": "herb",
                    "history": [],
                    "mentioned_herbs": ["人参"],
                }
                result = generate_node(state)
        assert "过敏" not in result["final_response"]

    def test_guardrail_blocked_does_not_append_warning(self, tmp_path: Path):
        """Guardrail 已阻断 → 不追加过敏提醒(用户已被拒)."""
        from bencao.user_profile import ProfileStore, UserProfile
        from bencao.agent.nodes.generate import generate_node

        ProfileStore(tmp_path / "p.json").save(UserProfile(allergies=["附子"]))

        state = {
            "user_input": "附子怎么吃?",
            "guardrail_blocked": True,
            "guardrail_message": "⛔ 毒剧药阻断",
            "mentioned_herbs": ["附子"],
        }
        with patch("bencao.user_profile.default_profile_path", return_value=tmp_path / "p.json"):
            result = generate_node(state)
        # final_response 是 guardrail_message,不应追加过敏提醒
        assert result["final_response"] == "⛔ 毒剧药阻断"
        assert "过敏" not in result["final_response"]


# ============================================================
# generate_stream 集成
# ============================================================


class TestGenerateStreamAllergyIntegration:
    def test_stream_appends_warning_after_llm(self, tmp_path: Path):
        """流式生成在 LLM 输出完后,追加过敏提醒."""
        from bencao.user_profile import ProfileStore, UserProfile
        from bencao.agent.nodes.generate import generate_stream

        ProfileStore(tmp_path / "p.json").save(UserProfile(allergies=["附子"]))

        class _StubChunk:
            def __init__(self, content):
                self.content = content

        class _StubModel:
            def stream(self, messages):
                yield _StubChunk("附子是回阳救逆的要药。")

        with patch(
            "bencao.agent.nodes.generate.create_chat_model",
            return_value=_StubModel(),
        ):
            with patch("bencao.user_profile.default_profile_path", return_value=tmp_path / "p.json"):
                state = {
                    "user_input": "附子有什么功效?",
                    "retrieved_summary": "",
                    "triggered_contrains": [],
                    "query_type": "herb",
                    "history": [],
                    "mentioned_herbs": ["附子"],
                }
                chunks = list(generate_stream(state))
        full = "".join(chunks)
        assert "回阳救逆" in full
        assert "过敏" in full

    def test_stream_no_warning_when_no_match(self, tmp_path: Path):
        from bencao.user_profile import ProfileStore, UserProfile
        from bencao.agent.nodes.generate import generate_stream

        ProfileStore(tmp_path / "p.json").save(UserProfile(allergies=["附子"]))

        class _StubChunk:
            def __init__(self, content):
                self.content = content

        class _StubModel:
            def stream(self, messages):
                yield _StubChunk("人参是大补之品。")

        with patch(
            "bencao.agent.nodes.generate.create_chat_model",
            return_value=_StubModel(),
        ):
            with patch("bencao.user_profile.default_profile_path", return_value=tmp_path / "p.json"):
                state = {
                    "user_input": "人参有什么功效?",
                    "retrieved_summary": "",
                    "triggered_contrains": [],
                    "query_type": "herb",
                    "history": [],
                    "mentioned_herbs": ["人参"],
                }
                chunks = list(generate_stream(state))
        full = "".join(chunks)
        assert "过敏" not in full


# ============================================================
# CLI profile 子命令
# ============================================================


class TestCLIProfileCommands:
    """端到端验证 CLI profile 子命令."""

    def _run_cli(self, argv: list[str], tmp_path: Path) -> int:
        import sys
        from bencao.cli import main as cli_main

        with patch(
            "bencao.user_profile.default_profile_path",
            return_value=tmp_path / "profiles.json",
        ):
            old_argv = sys.argv
            sys.argv = ["bencao"] + argv
            try:
                return cli_main()
            except SystemExit as e:
                return int(e.code or 0)
            finally:
                sys.argv = old_argv

    def test_profile_show_empty(self, tmp_path: Path, capsys):
        rc = self._run_cli(["profile", "show"], tmp_path)
        assert rc == 0
        out = capsys.readouterr().out
        assert "用户偏好" in out
        assert "_(无)_" in out

    def test_profile_set_allergy(self, tmp_path: Path, capsys):
        rc = self._run_cli(
            ["profile", "set", "--allergy", "附子"], tmp_path
        )
        assert rc == 0
        # 文件已写入
        from bencao.user_profile import ProfileStore

        p = ProfileStore(tmp_path / "profiles.json").get()
        assert "附子" in p.allergies

    def test_profile_set_multiple_allergies_dedup(self, tmp_path: Path, capsys):
        self._run_cli(
            ["profile", "set", "--allergy", "附子", "--allergy", "半夏"],
            tmp_path,
        )
        self._run_cli(
            ["profile", "set", "--allergy", "附子"],  # 重复
            tmp_path,
        )
        from bencao.user_profile import ProfileStore

        p = ProfileStore(tmp_path / "profiles.json").get()
        assert p.allergies == ["附子", "半夏"]

    def test_profile_unset_allergy(self, tmp_path: Path, capsys):
        self._run_cli(["profile", "set", "--allergy", "附子", "--allergy", "半夏"], tmp_path)
        self._run_cli(["profile", "unset", "--allergy", "附子"], tmp_path)
        from bencao.user_profile import ProfileStore

        p = ProfileStore(tmp_path / "profiles.json").get()
        assert p.allergies == ["半夏"]

    def test_profile_clear(self, tmp_path: Path, capsys):
        self._run_cli(["profile", "set", "--allergy", "附子", "--notes", "x"], tmp_path)
        self._run_cli(["profile", "clear"], tmp_path)
        from bencao.user_profile import ProfileStore

        p = ProfileStore(tmp_path / "profiles.json").get()
        assert p.is_empty()

    def test_profile_set_requires_at_least_one_arg(self, tmp_path: Path, capsys):
        rc = self._run_cli(["profile", "set"], tmp_path)
        # 至少需一个 → 退出码 1
        assert rc == 1
