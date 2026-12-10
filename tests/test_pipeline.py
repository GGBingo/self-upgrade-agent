"""统一管道端到端测试（用假 LLM，不依赖网络）。"""

import pytest

from self_upgrade_agent.core.context import Role
from self_upgrade_agent.core.pipeline import Harness


@pytest.fixture
def workspace(tmp_path):
    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo\ndescription: 演示技能用于测试\nversion: 0.1.0\n---\n\n# 流程\n按流程执行。\n",
        encoding="utf-8",
    )
    return tmp_path


def test_prepare_injects_skill_index(workspace):
    with Harness(workspace=workspace) as harness:
        context = harness.prepare("演示技能任务")
        assert "演示技能用于测试" in context.skill_index
        assert any(m["role"] == "system" for m in context.api_messages)
        assert context.used_tokens <= context.limit
        assert "openai" in context.tool_schemas


def test_explicit_skill_load(workspace):
    with Harness(workspace=workspace) as harness:
        harness.prepare("任务", load_skills=["demo"])
        assert any(m.role == Role.SKILL for m in harness.budget.messages)
        assert "按流程执行" in [m.content for m in harness.budget.messages if m.role == Role.SKILL][0]


def test_run_without_tools(workspace):
    with Harness(workspace=workspace) as harness:
        result = harness.run("你好", lambda messages, tools: {"content": "done"})
        assert result.text == "done"
        assert result.calls == []
        assert result.rounds == 1
        assert result.ok


def test_run_with_tool_call(workspace):
    with Harness(workspace=workspace) as harness:

        @harness.tools.tool(
            "add",
            "两数相加",
            {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        )
        def add(a: int, b: int) -> int:
            return a + b

        responses = iter(
            [
                {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'},
                        }
                    ]
                },
                {"content": "结果是3"},
            ]
        )

        result = harness.run("算一下 1+1", lambda messages, tools: next(responses), max_rounds=3)

        assert result.ok
        assert result.text == "结果是3"
        assert len(result.results) == 1
        assert result.results[0].content == 3
        assert result.rounds == 2
        assert len(harness.tracer.events(result.session_id, "tool_call")) == 1
