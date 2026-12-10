"""上下文治理：token 预算、优先级装填、自动压缩。

为什么需要这一层
----------------
模型的上下文窗口是有限资源，但大多数 Agent 把所有东西一股脑塞进去：
系统提示、全部 Skill 文档、完整历史、所有 tool 返回。结果是
「越跑越贵、越跑越笨」——噪声挤掉了真正重要的信息。

本模块把上下文当成显式的预算来管理：
  * 每条消息带优先级（system > skill > experience > user > assistant > tool）
  * compile() 按优先级贪心装填，装不下的低优先级旧消息自动压缩成摘要
  * 摘要里保留原始片段的引用，配合 trace 模块可以随时回放原文

零依赖设计：默认用启发式估算 token；安装 tiktoken 后自动切换为精确计数。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# tiktoken 是可选依赖：没装也能用，装了更精确。
try:
    import tiktoken  # type: ignore
except ImportError:  # pragma: no cover - 取决于用户环境
    tiktoken = None  # type: ignore


class Role(str, Enum):
    """消息角色。

    前三个是本库扩展的角色，输出到模型 API 时会被映射为 system，
    这样既能保留内部语义，又不需要模型供应商支持自定义 role。
    """

    SYSTEM = "system"
    SKILL = "skill"            # Skill 完整文档
    EXPERIENCE = "experience"  # 失败案例沉淀的经验条目
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


# 优先级数值越大越优先保留。这是上下文治理的核心策略。
DEFAULT_PRIORITY: dict[Role, int] = {
    Role.SYSTEM: 100,
    Role.SKILL: 85,
    Role.EXPERIENCE: 75,
    Role.USER: 60,
    Role.ASSISTANT: 40,
    Role.TOOL: 30,
}

# 输出时的自然顺序：system 类在前，工具结果在后。
ROLE_ORDER: dict[Role, int] = {
    Role.SYSTEM: 0,
    Role.SKILL: 1,
    Role.EXPERIENCE: 2,
    Role.USER: 3,
    Role.ASSISTANT: 4,
    Role.TOOL: 5,
}

# 中日韩字符在常见 BPE 词表里通常占 1~2 个 token，按 2 估算偏保守（更安全）。
_CJK_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """估算文本 token 数。

    参数为 model 是为了兼容 tiktoken 的分模型词表；无法识别时回退 cl100k。
    空字符串返回 0，避免下游出现 0/0 之类的边界问题。
    """
    if not text:
        return 0

    if tiktoken is not None:
        try:
            encoding = tiktoken.encoding_for_model(model)
        except Exception:
            try:
                encoding = tiktoken.get_encoding("cl100k_base")
            except Exception:
                encoding = None  # 极端情况下继续走启发式
        if encoding is not None:
            return len(encoding.encode(text))

    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return cjk * 2 + (other + 3) // 4


@dataclass
class Message:
    """一条上下文消息。

    priority 为 None 时按 role 取默认优先级；显式传入可覆盖，
    例如让某条关键 tool 结果临时升到 USER 级别。
    """

    role: Role
    content: str
    name: str | None = None
    priority: int | None = None
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    _tokens: int | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.priority is None:
            self.priority = DEFAULT_PRIORITY[self.role]

    @property
    def tokens(self) -> int:
        """token 数只计算一次并缓存，避免重复编码大段文本。"""
        if self._tokens is None:
            self._tokens = count_tokens(self.content)
        return self._tokens

    def to_api_format(self) -> dict[str, Any]:
        """转换为 OpenAI 风格消息。

        扩展角色 SKILL / EXPERIENCE 映射为 system，
        使输出能被绝大多数模型 API 直接接受。
        """
        role = "system" if self.role in (Role.SKILL, Role.EXPERIENCE) else self.role.value
        payload: dict[str, Any] = {"role": role, "content": self.content}
        if self.name:
            payload["name"] = self.name
        return payload


@dataclass
class CompilationResult:
    """一次上下文编译的结果，同时也是可观测性数据源。"""

    messages: list[Message]
    used_tokens: int
    limit: int
    dropped: list[Message] = field(default_factory=list)
    summary: Message | None = None

    @property
    def saved_tokens(self) -> int:
        """相比全量塞入节省的 token 数（近似）。"""
        return sum(m.tokens for m in self.dropped)

    def to_api_format(self) -> list[dict[str, Any]]:
        return [m.to_api_format() for m in self.messages]

    def report(self) -> str:
        return (
            f"上下文 {self.used_tokens}/{self.limit} tokens · "
            f"保留 {len(self.messages)} 条 · 压缩 {len(self.dropped)} 条 · "
            f"节省约 {self.saved_tokens} tokens"
        )


@dataclass
class ContextBudget:
    """上下文预算管理器。

    max_tokens 是模型总窗口；output_reserve 是给模型输出预留的比例。
    例如 8192 窗口、20% 预留 → 输入上限 6553 tokens。

    使用方式：
        budget = ContextBudget(max_tokens=8192)
        budget.add(Message(Role.SYSTEM, "你是一个助手"))
        budget.add(Message(Role.USER, user_input))
        compiled = budget.compile()
        messages = compiled.to_api_format()
    """

    max_tokens: int = 8192
    output_reserve: float = 0.2
    enable_compaction: bool = True
    messages: list[Message] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0 <= self.output_reserve < 1:
            raise ValueError("output_reserve 必须在 [0, 1) 区间")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens 必须为正整数")

    @property
    def input_limit(self) -> int:
        """实际可用于输入的 token 上限。"""
        return int(self.max_tokens * (1 - self.output_reserve))

    def add(self, message: Message) -> "ContextBudget":
        """追加消息，支持链式调用。"""
        self.messages.append(message)
        return self

    def add_text(self, role: Role, content: str, **kwargs: Any) -> "ContextBudget":
        """便捷方法：直接添加文本消息。"""
        return self.add(Message(role=role, content=content, **kwargs))

    def clear(self) -> "ContextBudget":
        self.messages.clear()
        return self

    def compile(self) -> CompilationResult:
        """按优先级装填上下文，超预算时压缩低优先级内容。

        算法两步：
          1. 按 (优先级降序, 时间升序) 排序，贪心装填直到放不下；
          2. 把放不下的消息压成一条摘要（如果开启 compaction），
             摘要本身也受预算约束，放不下就自动缩短。
        装填完成后恢复自然顺序，保证 system 在前、tool 结果在后。
        """
        limit = self.input_limit
        ranked = sorted(self.messages, key=lambda m: (-int(m.priority or 0), m.created_at))

        selected: list[Message] = []
        dropped: list[Message] = []
        used = 0

        for message in ranked:
            if used + message.tokens <= limit:
                selected.append(message)
                used += message.tokens
            else:
                dropped.append(message)

        summary: Message | None = None
        if dropped and self.enable_compaction:
            lines = [
                f"- [{m.role.value}] {m.content.replace(chr(10), ' ')[:80]}"
                for m in dropped
            ]
            text = "## 压缩的历史（原始记录可通过 trace 回放）\n" + "\n".join(lines)
            # 逐步折半，直到摘要能塞进剩余预算。空文本时退出循环。
            while text and used + count_tokens(text) > limit:
                text = text[: len(text) // 2]
            if text and used + count_tokens(text) <= limit:
                summary = Message(
                    role=Role.SYSTEM,
                    content=text,
                    priority=DEFAULT_PRIORITY[Role.SYSTEM] - 1,
                )
                selected.insert(0, summary)
                used += summary.tokens

        selected.sort(key=lambda m: (ROLE_ORDER[m.role], m.created_at))
        return CompilationResult(
            messages=selected,
            used_tokens=used,
            limit=limit,
            dropped=dropped,
            summary=summary,
        )
