"""用户偏好持久化(过敏 + 体质 + 备注).

设计目标:
- 本地 JSON 文件存储,无外部依赖
- 单进程 demo 足够(支持 future 多用户扩展)
- 加载失败/缺失文件 = 默认空 profile(永不让 CLI 启动失败)

存储路径:`~/.bencao/profiles.json`,结构:
{
  "default": {
    "constitution": ["阳虚", "气虚"],
    "allergies": ["附子"],
    "notes": "曾对何首乌过敏"
  }
}

安全约束:
- 本模块只读写本地 JSON,**不**做任何鉴权/加密/联网
- Profile 由 CLI 子命令显式写入,不自动从对话抽取(本期不做 NLP 抽取)
- Profile.allergies 只用于在 generate 节点追加**软提醒**,**不**降低
  post_check 的安全护栏(毒剧药阻断、开方拒绝仍 100% 生效)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


# ============================================================
# 默认路径
# ============================================================

DEFAULT_USER_ID = "default"


def default_profile_path() -> Path:
    """默认 profile 文件路径:`~/.bencao/profiles.json`."""
    return Path.home() / ".bencao" / "profiles.json"


# ============================================================
# DataClass
# ============================================================


@dataclass
class UserProfile:
    """用户偏好.

    Attributes:
        user_id: 用户标识(本期固定 'default';预留多用户扩展).
        constitution: 体质标签列表,如 ['阳虚', '气虚'].
        allergies: 过敏药材列表,如 ['附子', '半夏'].
        notes: 自由文本备注.
    """

    user_id: str = DEFAULT_USER_ID
    constitution: list[str] = field(default_factory=list)
    allergies: list[str] = field(default_factory=list)
    notes: str = ""

    def is_empty(self) -> bool:
        """profile 是否为空(没设置任何偏好)."""
        return not (self.constitution or self.allergies or self.notes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UserProfile":
        """从 dict 构造,允许缺字段/多字段.

        缺字段 → 默认值;多字段 → 忽略未知字段(防止老版本 profile 文件被新代码读坏).
        """
        if not isinstance(data, dict):
            return cls()
        return cls(
            user_id=str(data.get("user_id") or DEFAULT_USER_ID),
            constitution=_normalize_list(data.get("constitution")),
            allergies=_normalize_list(data.get("allergies")),
            notes=str(data.get("notes") or ""),
        )


def _normalize_list(v: Any) -> list[str]:
    """把任意输入归一为 list[str],丢掉空串与非字符串."""
    if v is None:
        return []
    if isinstance(v, str):
        # 单字符串拆成单元素
        v = [v]
    if not isinstance(v, list):
        return []
    out: list[str] = []
    for x in v:
        if isinstance(x, str):
            stripped = x.strip()
            if stripped:
                out.append(stripped)
    return out


# ============================================================
# Profile Store(读写本地 JSON)
# ============================================================


class ProfileStore:
    """本地 JSON profile 存储.

    单例进程内存储;多进程并发由 OS 文件锁保证(本期不实现,单用户 demo).
    """

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else default_profile_path()

    # ---- 内部:读 ----
    def _read_all(self) -> dict[str, dict[str, Any]]:
        """读取所有 profile;文件不存在/解析失败 → 返回空 dict."""
        if not self.path.exists():
            return {}
        try:
            with self.path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return {}
            # 过滤掉非 dict 的脏数据
            return {k: v for k, v in data.items() if isinstance(v, dict)}
        except (json.JSONDecodeError, OSError):
            return {}

    # ---- 内部:写 ----
    def _write_all(self, all_profiles: dict[str, dict[str, Any]]) -> None:
        """写整个 profiles.json;自动创建父目录."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # 原子写:先写 .tmp 再 rename(避免崩溃留半文件)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(all_profiles, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    # ---- 公共 API ----
    def get(self, user_id: str = DEFAULT_USER_ID) -> UserProfile:
        """读取单个 profile;不存在 → 空 profile(不创建文件)."""
        all_p = self._read_all()
        return UserProfile.from_dict(all_p.get(user_id, {}))

    def save(self, profile: UserProfile) -> None:
        """保存 profile 到磁盘(覆盖该 user_id 槽位)."""
        all_p = self._read_all()
        all_p[profile.user_id] = profile.to_dict()
        self._write_all(all_p)

    def clear(self, user_id: str = DEFAULT_USER_ID) -> None:
        """清空指定用户 profile;文件不存在则 no-op."""
        if not self.path.exists():
            return
        all_p = self._read_all()
        if user_id in all_p:
            all_p.pop(user_id)
            self._write_all(all_p)


# ============================================================
# Allergy 比对(generate 节点用)
# ============================================================


def find_allergy_warnings(
    mentioned_herbs: list[str] | None,
    profile_allergies: list[str] | None,
) -> list[str]:
    """取 mentioned_herbs ∩ profile_allergies,保留 mentioned 顺序.

    用于在生成回答末尾追加提醒;不参与安全判定.
    """
    if not mentioned_herbs or not profile_allergies:
        return []
    allergies_set = set(profile_allergies)
    seen: set[str] = set()
    hits: list[str] = []
    for h in mentioned_herbs:
        if h in allergies_set and h not in seen:
            hits.append(h)
            seen.add(h)
    return hits


def format_allergy_warning_block(hits: list[str]) -> str:
    """生成追加到回答末尾的过敏提醒 Markdown 块."""
    if not hits:
        return ""
    herb_list = "、".join(f"「{h}」" for h in hits)
    return (
        "\n\n---\n\n"
        "⚠️ **过敏提醒**:您登记对 {herbs} 过敏。本次回答涉及这些药材,请结合自身情况留意,"
        "如出现皮疹/呼吸困难等不适,请立即停用并就医。\n\n"
        "📍 本提醒由您的偏好设置自动追加,**不替代医师判断**。\n"
        "如需修改:`bencao profile set --allergy \"药材名\"` / `bencao profile unset --allergy \"药材名\"`。"
    ).format(herbs=herb_list)
