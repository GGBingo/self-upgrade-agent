"""统一上下文管道：把五个模块串成一个 Harness。

这是用户主要打交道的入口类。一次 run() 的完整链路：

    Skill 索引 → 经验注入 → 上下文编译 → LLM 调用
        → tool 解析 → tool 执行 → 结果回灌上下文 → 下一轮
        → 全部事件写入 trace

每一环都可单独使用：prepare() 只看上下文，run() 才调用模型。
因此没有 LLM 也能写测试——传一个假的 llm_fn 即可。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .context import ContextBudget, Message, Role
from .skill import Skill, SkillStore
from .tools import ToolCall, ToolRegistry, ToolResult
from .trace import TraceStore

# llm_fn 约定：接收 (OpenAI 格式消息, OpenAI 格式工具定义)，返回任意响应对象。
# 这样既支持 litellm / openai SDK，也支持一行 lambda 假模型。
LLMFn = Callable[[list[dict[str, Any]], list[dict[str, Any]]], Any]


@dataclass
class CompiledContext:
    """一次编译产出，可直接喂给模型 API。"""

    messages: list[Message]
    api_messages: list[dict[str, Any]]
    used_tokens: int
    limit: int
    skill_index: str
    tool_schemas: dict[str, Any] = field(default_factory=dict)
    report: str = ""
    session_id: str = ""


@dataclass
class RunResult:
    """一次 run() 的结果。"""

    text: str
    calls: list[ToolCall]
    results: list[ToolResult]
    rounds: int
    session_id: str
    context: CompiledContext | None = None

    @property
    def ok(self) -> bool:
        """所有工具调用都成功才算 ok。"""
        return all(r.ok for r in self.results)


def _extract_text(response: Any) -> str:
    """从各种形状的响应里抽取文本，尽力而为。"""
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        choices = response.get("choices")
        if choices:
            try:
                return choices[0]["message"].get("content") or ""
            except (KeyError, IndexError, TypeError, AttributeError):
                pass
        content = response.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                item.get("text", "") for item in content if isinstance(item, dict)
            )
        return ""
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    return str(response)[:500]


class Harness:
    """Agent Harness 主入口。

    参数：
        workspace: 工作目录，Skill 从 <workspace>/skills 加载，
                   数据库默认在 <workspace>/.sua-data/trace.db
        max_tokens: 模型总上下文窗口（默认 8192）
        include_experiences: 是否把历史失败经验注入上下文（默认开启）

    示例：
        harness = Harness(workspace="./demo")
        harness.tools.register(my_tool_spec)

        def fake_llm(messages, tools):
            return {"content": "done"}

        result = harness.run("算一下 1+1", fake_llm)
        print(result.text, harness.tracer.report(result.session_id))
    """

    def __init__(
        self,
        workspace: str | Path = ".",
        max_tokens: int = 8192,
        db_path: str | Path | None = None,
        name: str = "default",
        include_experiences: bool = True,
    ) -> None:
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.include_experiences = include_experiences

        self.skills = SkillStore(self.workspace / "skills")
        self.tools = ToolRegistry()
        self.budget = ContextBudget(max_tokens=max_tokens)
        db = db_path or (self.workspace / ".sua-data" / "trace.db")
        self.tracer = TraceStore(db)
        self.session_id = ""

    # ---------- 上下文构建 ----------

    def _system_prompt(self) -> str:
        """基础系统提示 = 行为约定 + Skill 索引（渐进式披露第一层）。"""
        parts = [
            "你是一个可靠的 Agent。按以下约定工作：",
            "1. 需要专业流程时，从下方技能索引中选择并调用 load_skill 加载完整文档。",
            "2. 不确定时调用工具获取事实，不要凭空猜测。",
            "3. 工具失败时读错误信息并修正参数后重试。",
        ]
        index = self.skills.index()
        if index:
            parts += ["", index]
        return "\n".join(parts)

    def _inject_experiences(self, task: str) -> int:
        """注入与当前任务相关的历史经验，返回注入条数。

        延迟导入避免 core 与 eval 包的循环依赖。
        经验存储不存在或读取失败时静默跳过——可观测性不应让主流程崩掉。
        """
        if not self.include_experiences:
            return 0
        try:
            from ..eval.experience import ExperienceStore  # 延迟导入

            store = ExperienceStore(self.workspace / ".sua-data" / "experience.json")
            experiences = store.relevant(task, top_k=3)
        except Exception:  # noqa: BLE001 - 经验层是增强项，失败不能阻断主流程
            return 0

        for exp in experiences:
            self.budget.add_text(Role.EXPERIENCE, exp.as_context(), name=exp.id)
        return len(experiences)

    def prepare(self, task: str, load_skills: list[str] | None = None) -> CompiledContext:
        """构建并编译上下文，不调用模型。

        load_skills 用于显式加载指定 Skill 全文（渐进式披露第二层）。
        不传时只给索引，由模型自己决定。
        """
        if not self.session_id:
            self.session_id = self.tracer.start_session(self.name, {"task": task[:200]})

        self.budget.clear()
        self.budget.add_text(Role.SYSTEM, self._system_prompt())

        loaded: list[Skill] = []
        for name in load_skills or []:
            skill = self.load_skill(name)
            loaded.append(skill)

        exp_count = self._inject_experiences(task)
        self.budget.add_text(Role.USER, task)

        compiled = self.budget.compile()
        self.tracer.log(
            self.session_id,
            "context_compiled",
            {
                "task": task[:200],
                "skills_loaded": [s.meta.name for s in loaded],
                "experiences_injected": exp_count,
                "messages_kept": len(compiled.messages),
                "messages_dropped": len(compiled.dropped),
            },
            tokens_in=compiled.used_tokens,
        )
        return CompiledContext(
            messages=compiled.messages,
            api_messages=compiled.to_api_format(),
            used_tokens=compiled.used_tokens,
            limit=compiled.limit,
            skill_index=self.skills.index(),
            tool_schemas={"openai": self.tools.to_openai(), "anthropic": self.tools.to_anthropic()},
            report=compiled.report(),
            session_id=self.session_id,
        )

    def load_skill(self, name: str) -> Skill:
        """按需加载 Skill 全文并加入当前上下文。"""
        skill = self.skills.load(name)
        self.budget.add_text(Role.SKILL, skill.full_text(), name=skill.meta.name)
        self.tracer.log(self.session_id or "none", "skill_loaded", {"name": name})
        return skill

    # ---------- 运行 ----------

    def run(self, task: str, llm_fn: LLMFn, max_rounds: int = 3) -> RunResult:
        """端到端运行：编译上下文 → 调用模型 → 执行工具 → 回灌结果。

        max_rounds 控制「模型调用 → 工具执行」循环次数。
        模型不再返回 tool call 时提前结束。
        """
        if max_rounds < 1:
            raise ValueError("max_rounds 必须 >= 1")

        context = self.prepare(task)
        last_text = ""
        all_calls: list[ToolCall] = []
        all_results: list[ToolResult] = []
        rounds = 0

        for round_index in range(1, max_rounds + 1):
            rounds = round_index
            # 每轮重新 compile：上一轮的工具结果已加入 budget
            compiled = self.budget.compile()
            api_messages = compiled.to_api_format()
            tool_schemas = self.tools.to_openai()

            started = time.perf_counter()
            response = llm_fn(api_messages, tool_schemas)
            duration_ms = int((time.perf_counter() - started) * 1000)

            last_text = _extract_text(response)
            calls = self.tools.parse(response)
            self.tracer.log(
                self.session_id,
                "llm_response",
                {"round": round_index, "text": last_text[:1000], "tool_calls": [c.name for c in calls]},
                tokens_in=compiled.used_tokens,
                duration_ms=duration_ms,
            )

            if not calls:
                break

            results = self.tools.execute_all(calls)
            for call, result in zip(calls, results):
                # 工具结果以 TOOL 角色回灌，优先级最低——历史工具输出不该挤掉新指令
                self.budget.add_text(Role.TOOL, result.as_text(), name=call.name)
                self.tracer.log(
                    self.session_id,
                    "tool_call",
                    {
                        "round": round_index,
                        "id": call.id,
                        "name": call.name,
                        "arguments": call.arguments,
                        "ok": result.ok,
                        "error": result.error,
                    },
                )
            all_calls.extend(calls)
            all_results.extend(results)

            # 记录 assistant 回合，保证对话结构完整
            self.budget.add_text(Role.ASSISTANT, last_text or f"调用工具: {[c.name for c in calls]}")

        self.finish()
        return RunResult(
            text=last_text,
            calls=all_calls,
            results=all_results,
            rounds=rounds,
            session_id=self.session_id,
            context=context,
        )

    def finish(self) -> None:
        """标记会话结束，为下一次 run 重置 session_id。"""
        if self.session_id:
            self.tracer.log(self.session_id, "session_end", {})
            self.session_id = ""

    def close(self) -> None:
        self.tracer.close()

    def __enter__(self) -> "Harness":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
