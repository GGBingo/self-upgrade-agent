# self-upgrade-agent

**A lightweight agent harness that gets smarter after every failure.**

[![CI](https://github.com/GGBingo/self-upgrade-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/GGBingo/self-upgrade-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

Most agent frameworks help you *build* an agent. `self-upgrade-agent` helps your agent **improve itself**: failed eval cases become injected experience, get rewritten into Skill docs, and the improvement is verified by a regression report — automatically.

- **Zero mandatory dependencies.** `pip install` and go. No LangChain, no vector DB, no API key required to run the tests.
- **Five capabilities, one context pipeline** — no glue code between modules.
- **Provider-agnostic.** Bring your own `llm_fn`; OpenAI, Anthropic, litellm, or a fake function for tests.

[中文文档](README_zh.md)

---

## The problem

You tweak a prompt, swap a model, or add a tool — and something that used to work silently breaks. Without cases and traces, you are guessing.

| Pain | Typical approach | With self-upgrade-agent |
|---|---|---|
| Context window fills with noise | Append everything, hope for the best | Priority-based packing with automatic compaction |
| Skill docs bloat the system prompt | Load every SKILL.md up front | Progressive disclosure: index first, load on demand |
| Tool-call formats differ per provider | Rewrite adapters for each model | One registry, OpenAI + Anthropic renderers/parsers |
| "What did the agent actually see?" | `print()` debugging | Local SQLite trace, replayable from the CLI |
| "Did my change make things worse?" | Gut feeling | Regression runner with before/after diff |
| The same mistake repeats forever | Nothing | Failures become experience, then Skill rules |

## Architecture

```mermaid
flowchart LR
    S[Skill index] --> C[Context budget]
    E[Past experience] --> C
    U[User task] --> C
    C --> L[LLM call]
    L --> T[Tool registry]
    T --> R[SQLite trace]
    R --> V[Eval runner]
    V --> X[Experience store]
    X --> E
    V --> O[Skill optimizer]
    O --> S
```

The loop closes: every failure changes the context the next run sees.

## Five modules, one pipeline

| Module | What it does |
|---|---|
| `context` | Token budgeting, priority packing (`system > skill > experience > user > assistant > tool`), automatic compaction of dropped messages |
| `skill` | Progressive disclosure: scan `SKILL.md` frontmatter, inject a short index, load full documents only when needed |
| `tools` | One `ToolSpec` renders to OpenAI or Anthropic format; responses from either are parsed into a unified `ToolCall` |
| `trace` | Append-only SQLite log of every step; `report()` for token/tool stats, `replay()` for a human-readable timeline |
| `eval` + `upgrade` | Regression cases → pass-rate diff → failure lessons → rewritten `SKILL.md` with a bumped version |

## 60-second quick start

```bash
pip install self-upgrade-agent

self-upgrade init                 # workspace, example skill, example agent
self-upgrade skills               # see the progressive-disclosure index
self-upgrade eval --cases cases.json --agent agent:agent
self-upgrade trace --replay       # inspect what happened
self-upgrade upgrade --skill example --report .sua-data/report-latest.json --apply
```

`self-upgrade init` writes a self-contained example agent, so the commands above work without any API key. Replace `agent.py` with your real implementation when ready.

## Python API

```python
from self_upgrade_agent import Harness

def my_llm(messages, tools):
    # messages: OpenAI-style chat messages
    # tools:    OpenAI-style tool definitions
    # return anything ToolRegistry.parse() understands
    return {"content": "done"}

with Harness(workspace="./my-agent") as h:
    result = h.run("Calculate 1+1", my_llm)

    print(result.text)                       # final answer
    print(h.tracer.report(result.session_id))  # tokens, tool calls, success rate
```

Using the modules standalone:

```python
from self_upgrade_agent.core import ContextBudget, Message, Role, SkillStore, ToolRegistry

budget = ContextBudget(max_tokens=8192)
budget.add_text(Role.SYSTEM, "You are a careful agent.")
compiled = budget.compile()
print(compiled.report())          # 1,204/6,553 tokens · 3 kept · 1 compacted

index = SkillStore("./my-agent/skills").index()   # metadata only — no full documents
```

## How the self-upgrade actually works

1. **Evaluate.** `EvalRunner` runs a case set against your agent and writes a JSON report.
2. **Diff.** `EvalRunner.compare(before, after)` reports fixed / regressed / still-failing cases.
3. **Learn.** `ExperienceStore.from_failure()` derives an actionable lesson from each failure and stores it locally.
4. **Inject.** `Harness.prepare()` retrieves lessons matching the current task and injects them as `experience` messages.
5. **Rewrite.** `SkillOptimizer` turns failures + lessons into a new `SKILL.md` (version bumped, old content preserved), so the rule survives beyond a single session.

The rule-based optimizer is deterministic and free. Pass `llm_fn=lambda prompt: ...` to `SkillOptimizer` for natural-language rewrites; it falls back to rules if the model fails.

See [`examples/self_upgrade_demo/demo.py`](examples/self_upgrade_demo/demo.py) for a runnable before → fail → upgrade → pass demonstration.

## Positioning

This is a **harness toolkit**, not a replacement for agent frameworks.

| | self-upgrade-agent | LangGraph / CrewAI | promptfoo |
|---|---|---|---|
| Primary goal | Context + self-improvement loop | Multi-agent orchestration | Prompt evaluation |
| Mandatory dependencies | None | Several | Several |
| Progressive Skill disclosure | Built in | Partial / manual | N/A |
| Local trace + replay | Built in (SQLite) | Requires setup | N/A |
| Failure → experience → Skill rewrite | Built in | N/A | N/A |

You can use it alongside any of them: the only contract is `llm_fn(messages, tools)`.

## Roadmap

- [ ] HTTP trace viewer for browsing sessions in a browser
- [ ] Optional semantic retrieval for large experience stores
- [ ] pytest plugin for declaring eval cases next to tests
- [ ] PyPI release automation

## Contributing

Issues and PRs are welcome. Please run the tests before opening a PR:

```bash
pip install -e ".[dev]"
pytest -q
```

Keep the zero-mandatory-dependency promise: new features go in `optional-dependencies`.

## License

MIT — see [LICENSE](LICENSE).
