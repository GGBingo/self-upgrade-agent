"""最小示例：不接任何模型，也能跑通完整上下文管道。

运行方式（在项目根目录）:
    PYTHONPATH=src python examples/basic/quickstart.py

Windows PowerShell:
    $env:PYTHONPATH="src"; python examples/basic/quickstart.py
"""

from __future__ import annotations

import tempfile

from self_upgrade_agent import Harness


def fake_llm(messages, tools):
    """假模型：真实场景里换成 litellm / OpenAI SDK 调用即可。

    messages: OpenAI 风格的对话消息
    tools:    OpenAI 风格的工具定义
    """
    print(f"模型收到 {len(messages)} 条消息、{len(tools)} 个工具定义")
    return {"content": "你好，我是 Agent。"}


def main() -> None:
    # 用临时目录，避免在工作区留下运行数据
    with tempfile.TemporaryDirectory() as workspace:
        with Harness(workspace=workspace, max_tokens=4096) as harness:
            result = harness.run("你好", fake_llm)

            print(f"\n最终回答: {result.text}")
            print(f"运行轮数: {result.rounds}")
            print(f"工具调用: {len(result.calls)}")
            print("\n轨迹统计:")
            report = harness.tracer.report(result.session_id)
            for key in ("events", "tokens_in", "tokens_out", "tool_calls"):
                print(f"  {key}: {report[key]}")


if __name__ == "__main__":
    main()
