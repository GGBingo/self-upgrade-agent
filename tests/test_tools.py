"""tool calling 标准化测试。"""

from self_upgrade_agent.core.tools import ToolCall, ToolRegistry, ToolSpec


def make_registry():
    registry = ToolRegistry()

    def add(a: int, b: int) -> int:
        return a + b

    registry.register(
        ToolSpec(
            name="add",
            description="两数相加",
            parameters={
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
            handler=add,
        )
    )
    return registry


def test_decorator_registration():
    registry = ToolRegistry()

    @registry.tool("noop", "无操作")
    def noop():
        return "ok"

    assert "noop" in registry.names()
    assert noop() == "ok"


def test_render_both_providers():
    openai = make_registry().to_openai()[0]
    anthropic = make_registry().to_anthropic()[0]
    assert openai["type"] == "function"
    assert openai["function"]["name"] == "add"
    assert "input_schema" in anthropic


def test_parse_openai_call():
    response = {
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'},
            }
        ]
    }
    calls = make_registry().parse(response)
    assert len(calls) == 1
    assert calls[0].id == "call_1"
    assert calls[0].arguments == {"a": 1, "b": 2}


def test_parse_anthropic_call():
    response = {
        "content": [
            {"type": "text", "text": "先算一下"},
            {"type": "tool_use", "id": "tu_1", "name": "add", "input": {"a": 3, "b": 4}},
        ]
    }
    calls = make_registry().parse(response, "anthropic")
    assert calls[0].name == "add"
    assert calls[0].arguments == {"a": 3, "b": 4}


def test_parse_malformed_returns_empty():
    registry = make_registry()
    assert registry.parse({"content": "just text"}) == []
    assert registry.parse(None) == []


def test_execute_success_and_failure():
    registry = make_registry()
    success = registry.execute(ToolCall("1", "add", {"a": 1, "b": 2}))
    assert success.ok and success.content == 3
    assert "3" in success.as_text()

    failure = registry.execute(ToolCall("2", "add", {"a": "x", "b": 2}))
    assert not failure.ok
    assert "error" in failure.as_text().lower()

    unknown = registry.execute(ToolCall("3", "nope", {}))
    assert not unknown.ok
