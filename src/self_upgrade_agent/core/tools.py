"""Tool calling 标准化层。

问题背景
--------
不同模型供应商的 tool calling 格式不一样：
  * OpenAI: message.tool_calls[].function.arguments 是 JSON 字符串
  * Anthropic: content[].type == "tool_use"，input 是 dict
  * 各种 Agent 框架又有自己的封装

本模块做两件事：
  1. to_openai() / to_anthropic() 把同一份 ToolSpec 渲染成各家格式；
  2. parse() 把各家的返回统一解析成 ToolCall，execute() 统一执行并捕获异常。

零依赖：只用 json / inspect / dataclasses。
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable

#  handler 签名形如 f(**kwargs) -> Any
Handler = Callable[..., Any]


@dataclass
class ToolSpec:
    """一个工具的完整定义。

    parameters 使用 JSON Schema 写法，例如：
        {
          "type": "object",
          "properties": {"query": {"type": "string"}},
          "required": ["query"],
        }
    """

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    handler: Handler | None = None

    def to_openai(self) -> dict[str, Any]:
        """渲染为 OpenAI function calling 格式。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic(self) -> dict[str, Any]:
        """渲染为 Anthropic tool_use 格式。"""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


@dataclass
class ToolCall:
    """统一后的工具调用请求。"""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw: Any = None


@dataclass
class ToolResult:
    """统一后的工具执行结果。ok=False 时 error 有值。"""

    call_id: str
    tool_name: str
    ok: bool
    content: Any = None
    error: str | None = None

    def as_text(self) -> str:
        """转成可放回上下文的文本；失败时也保留错误信息供模型自我修正。"""
        if self.ok:
            value = self.content
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        return f"工具调用失败 [{self.tool_name}]: {self.error}"


class ToolRegistry:
    """工具注册表。

    用法一：直接注册
        registry.register(ToolSpec(name="add", description="...", parameters={...}, handler=add))

    用法二：装饰器
        @registry.tool("add", "两数相加", {"type":"object", ...})
        def add(a: int, b: int): return a + b
    """

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> "ToolRegistry":
        self._specs[spec.name] = spec
        return self

    def tool(self, name: str, description: str, parameters: dict[str, Any] | None = None) -> Callable[[Handler], Handler]:
        """装饰器形式注册工具，保留原函数供直接调用。"""
        def decorator(fn: Handler) -> Handler:
            self.register(ToolSpec(name, description, parameters or {"type": "object", "properties": {}}, fn))
            return fn
        return decorator

    def get(self, name: str) -> ToolSpec:
        if name not in self._specs:
            raise KeyError(f"未注册工具: {name!r}；已注册: {list(self._specs)}")
        return self._specs[name]

    def names(self) -> list[str]:
        return sorted(self._specs)

    def to_openai(self) -> list[dict[str, Any]]:
        return [self._specs[n].to_openai() for n in self.names()]

    def to_anthropic(self) -> list[dict[str, Any]]:
        return [self._specs[n].to_anthropic() for n in self.names()]

    def parse(self, response: Any, provider: str = "auto") -> list[ToolCall]:
        """把模型响应解析为统一的 ToolCall 列表。

        provider="auto" 时自动识别：
          * 含 tool_calls 字段 → OpenAI 风格
          * content 列表里含 type=tool_use → Anthropic 风格
          * 直接是 list[dict] → 视为已标准化
        解析不出的返回空列表，不抛异常——让调用方决定如何处理。
        """
        if response is None:
            return []

        # 统一转成便于检查的 payload
        payload: Any = response
        if hasattr(response, "model_dump"):
            payload = response.model_dump()
        elif hasattr(response, "dict") and not isinstance(response, dict):
            try:
                payload = response.dict()
            except Exception:
                payload = response

        calls: list[ToolCall] = []

        if isinstance(payload, list):
            for item in payload:
                calls.extend(self._parse_one(item, provider))
            return calls

        if isinstance(payload, dict):
            if "tool_calls" in payload:
                for item in payload.get("tool_calls") or []:
                    calls.extend(self._parse_one(item, "openai"))
                return calls
            content = payload.get("content")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "tool_use":
                        calls.append(ToolCall(id=str(item.get("id", "")), name=item["name"], arguments=item.get("input") or {}, raw=item))
                return calls
            if "name" in payload and "arguments" in payload:
                return self._parse_one(payload, "openai")

        return calls

    def _parse_one(self, item: Any, provider: str) -> list[ToolCall]:
        """解析单条 tool call；格式异常时静默跳过。"""
        if not isinstance(item, dict):
            return []
        try:
            if provider == "anthropic" or item.get("type") == "tool_use":
                return [ToolCall(str(item.get("id", "")), item["name"], item.get("input") or {}, item)]

            function = item.get("function") or {}
            name = function.get("name") or item.get("name")
            if not name:
                return []
            raw_args = function.get("arguments", item.get("arguments", {}))
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            else:
                args = raw_args or {}
            return [ToolCall(str(item.get("id", "")), name, args, item)]
        except (KeyError, TypeError, ValueError):
            return []

    def execute(self, call: ToolCall) -> ToolResult:
        """执行一个工具调用，异常被捕获为 ToolResult(ok=False)。

        捕获异常而不是抛出，是为了让模型看到错误信息后自行修正参数，
        这是 Agent 自我恢复的关键——不要因为一次参数错误就中断整个 run。
        """
        try:
            spec = self.get(call.name)
            if spec.handler is None:
                return ToolResult(call.id, call.name, False, error=f"工具 {call.name!r} 未绑定 handler")
            result = spec.handler(**call.arguments)
            # 支持 async handler：如果返回 coroutine，调用方需自行 await。
            if inspect.iscoroutine(result):
                result.close()  # 避免 "coroutine never awaited" 警告
                return ToolResult(call.id, call.name, False, error="不支持 async handler，请使用同步函数")
            return ToolResult(call.id, call.name, True, result)
        except Exception as exc:  # noqa: BLE001 - 这里就是要兜住所有异常
            return ToolResult(call.id, call.name, False, error=f"{type(exc).__name__}: {exc}")

    def execute_all(self, calls: list[ToolCall]) -> list[ToolResult]:
        return [self.execute(call) for call in calls]
