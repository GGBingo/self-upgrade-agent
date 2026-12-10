# self-upgrade-agent

**一个每次失败之后都会变得更聪明的轻量 Agent Harness。**

[![CI](https://github.com/GGBingo/self-upgrade-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/GGBingo/self-upgrade-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

大多数 Agent 框架帮你**搭**一个 Agent；`self-upgrade-agent` 帮你的 Agent **自己变强**：失败的测试用例会沉淀成经验、注入后续上下文、并被写回 Skill 文档，最后用回归报告验证改进确实发生了。

- **零强制依赖。** `pip install` 即用。不需要 LangChain、向量库，跑测试甚至不需要 API Key。
- **五个能力、一条上下文管道。** 模块之间不需要你写胶水代码。
- **不绑定模型供应商。** 传入你自己的 `llm_fn`；OpenAI、Anthropic、litellm 都行，测试时传个假函数也行。

[English README](README.md)

---

## 它解决什么问题

你改了一句 prompt、换了个模型、加了个工具——结果原本正常的能力悄悄坏了。没有 case、没有 trace，你只能靠猜。

| 痛点 | 常见做法 | 本项目的做法 |
|---|---|---|
| 上下文被噪声塞满 | 全量塞进去，听天由命 | 优先级装填，超额消息自动压缩 |
| Skill 文档撑爆系统提示 | 启动时加载全部 SKILL.md | 渐进式披露：先给索引，按需加载全文 |
| 各家 tool call 格式不同 | 每个模型写一套适配 | 一份 ToolSpec，双格式渲染 + 统一解析 |
| 「它当时到底看到了什么？」 | `print()` 大法 | 本地 SQLite 轨迹，CLI 一键回放 |
| 「我这次改完是不是变差了？」 | 凭感觉 | 回归测试 + 前后对比报告 |
| 同样的错误一直犯 | 没有机制 | 失败沉淀为经验，再变成 Skill 规则 |

## 架构

```mermaid
flowchart LR
    S[Skill 索引] --> C[上下文预算]
    E[历史经验] --> C
    U[用户任务] --> C
    C --> L[LLM 调用]
    L --> T[工具注册表]
    T --> R[SQLite 轨迹]
    R --> V[回归评测]
    V --> X[经验库]
    X --> E
    V --> O[Skill 优化器]
    O --> S
```

闭环的关键：每一次失败，都会改变下一次运行所看到的上下文。

## 五个模块，一条管道

| 模块 | 职责 |
|---|---|
| `context` | token 预算、优先级装填（`system > skill > experience > user > assistant > tool`）、超额消息自动压缩 |
| `skill` | 渐进式披露：解析 `SKILL.md` frontmatter，注入短索引，只在需要时加载全文 |
| `tools` | 一份 `ToolSpec` 同时渲染 OpenAI / Anthropic 格式，两家响应统一解析成 `ToolCall` |
| `trace` | SQLite 追加式记录每一步；`report()` 统计 token 与工具成功率，`replay()` 输出可读时间线 |
| `eval` + `upgrade` | 回归用例 → 通过率对比 → 失败教训 → 写回带版本号的 `SKILL.md` |

## 60 秒上手

```bash
pip install self-upgrade-agent

self-upgrade init                 # 生成工作区、示例 Skill、示例 Agent
self-upgrade skills               # 查看渐进式披露索引
self-upgrade eval --cases cases.json --agent agent:agent
self-upgrade trace --replay       # 回看发生了什么
self-upgrade upgrade --skill example --report .sua-data/report-latest.json --apply
```

`init` 生成的是自包含示例 Agent，上面命令不需要任何 API Key 就能跑通。准备好后把 `agent.py` 换成你的真实实现即可。

## Python API

```python
from self_upgrade_agent import Harness

def my_llm(messages, tools):
    # messages: OpenAI 风格消息列表
    # tools:    OpenAI 风格工具定义
    # 返回 ToolRegistry.parse() 能识别的任意对象
    return {"content": "done"}

with Harness(workspace="./my-agent") as h:
    result = h.run("算一下 1+1", my_llm)

    print(result.text)                         # 最终回答
    print(h.tracer.report(result.session_id))  # token、工具调用、成功率
```

单独使用各模块：

```python
from self_upgrade_agent.core import ContextBudget, Message, Role, SkillStore

budget = ContextBudget(max_tokens=8192)
budget.add_text(Role.SYSTEM, "你是一个谨慎的 Agent。")
compiled = budget.compile()
print(compiled.report())          # 1,204/6,553 tokens · 保留 3 条 · 压缩 1 条

index = SkillStore("./my-agent/skills").index()   # 只有元数据，不含全文
```

## 自升级到底是怎么发生的

1. **评测。** `EvalRunner` 跑一批 case，输出 JSON 报告。
2. **对比。** `EvalRunner.compare(before, after)` 给出修好了哪些、退化了哪些、哪些还在失败。
3. **学习。** `ExperienceStore.from_failure()` 从每条失败中提炼可执行教训，存在本地。
4. **注入。** `Harness.prepare()` 检索与当前任务相关的经验，作为 `experience` 消息注入上下文。
5. **重写。** `SkillOptimizer` 把失败与教训写进新的 `SKILL.md`（版本递增、保留原有内容），让规则跨会话存活。

默认规则式优化器是确定性、零成本的。给 `SkillOptimizer` 传 `llm_fn=lambda prompt: ...` 可以让模型生成更自然的文档；模型失败时自动回退到规则式。

可运行的完整演示见 [`examples/self_upgrade_demo/demo.py`](examples/self_upgrade_demo/demo.py)：先失败、再升级、后通过。

## 定位

这是**工具包**，不是 Agent 框架的替代品。

| | self-upgrade-agent | LangGraph / CrewAI | promptfoo |
|---|---|---|---|
| 主要目标 | 上下文治理 + 自升级闭环 | 多 Agent 编排 | Prompt 评测 |
| 强制依赖 | 无 | 多个 | 多个 |
| Skill 渐进式披露 | 内置 | 部分 / 手动 | 不适用 |
| 本地轨迹与回放 | 内置（SQLite） | 需额外配置 | 不适用 |
| 失败 → 经验 → Skill 重写 | 内置 | 无 | 无 |

你可以把它们一起用：唯一契约就是 `llm_fn(messages, tools)`。

## 路线图

- [ ] HTTP 轨迹查看器，浏览器里浏览会话
- [ ] 经验库变大后可选语义检索
- [ ] pytest 插件，把评测 case 写在测试旁边
- [ ] PyPI 发布自动化

## 贡献

欢迎 issue 和 PR。提交前请跑测试：

```bash
pip install -e ".[dev]"
pytest -q
```

请遵守零强制依赖的承诺：新功能放进 `optional-dependencies`。

## 许可

MIT — 见 [LICENSE](LICENSE)。
