"""上下文治理测试。"""

from self_upgrade_agent.core.context import (
    ContextBudget,
    Message,
    Role,
    count_tokens,
)


def test_count_tokens_basic():
    assert count_tokens("") == 0
    assert count_tokens("hello") > 0
    assert count_tokens("你好世界") >= 4


def test_message_default_priority():
    message = Message(Role.USER, "hi")
    assert message.priority == 60
    custom = Message(Role.TOOL, "x", priority=99)
    assert custom.priority == 99


def test_api_format_maps_extended_roles():
    assert Message(Role.SKILL, "doc").to_api_format()["role"] == "system"
    assert Message(Role.EXPERIENCE, "lesson").to_api_format()["role"] == "system"
    assert Message(Role.USER, "hi").to_api_format()["role"] == "user"


def test_input_limit_reserve():
    budget = ContextBudget(max_tokens=1000, output_reserve=0.2)
    assert budget.input_limit == 800


def test_compile_compacts_low_priority():
    budget = ContextBudget(max_tokens=140, output_reserve=0.0)
    budget.add_text(Role.SYSTEM, "s" * 20)
    budget.add_text(Role.USER, "u" * 200)
    budget.add_text(Role.TOOL, "t" * 400)

    compiled = budget.compile()

    assert compiled.dropped, "低优先级 tool 消息应被挤出预算"
    assert compiled.summary is not None, "应生成压缩摘要"
    assert compiled.used_tokens <= compiled.limit
    assert compiled.messages[0].role == Role.SYSTEM
    assert "压缩的历史" in compiled.summary.content


def test_compile_without_compaction():
    budget = ContextBudget(max_tokens=140, output_reserve=0.0, enable_compaction=False)
    budget.add_text(Role.SYSTEM, "s" * 20)
    budget.add_text(Role.TOOL, "t" * 800)

    compiled = budget.compile()

    assert compiled.dropped
    assert compiled.summary is None


def test_chain_api():
    budget = ContextBudget()
    assert budget.add(Message(Role.USER, "a")).add_text(Role.USER, "b") is budget
    assert len(budget.messages) == 2
    assert budget.clear().messages == []
