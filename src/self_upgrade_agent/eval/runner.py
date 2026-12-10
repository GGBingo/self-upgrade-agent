"""回归测试执行器与对比报告。

为什么 Agent 需要回归测试
-------------------------
改一句 system prompt、换一个模型、调一次 Skill 文档，都可能悄悄破坏
原本正常的能力。没有 case 集，你只能靠「感觉」判断有没有变差。

本模块提供：
  * EvalCase / CaseResult / EvalReport 数据模型
  * EvalRunner.run() 跑一批 case
  * EvalRunner.compare() 输出「修好了哪些 / 退化了哪些」

agent_fn 签名统一为 `(input: str) -> Any`，返回字符串或 RunResult 均可。
因此它既能测真实 Agent，也能测一个函数——测试不依赖 LLM。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

AgentFn = Callable[[str], Any]
Checker = Callable[[str, Any], bool]


def _matches(expected: str, output: str) -> bool:
    """expected 的匹配策略：全等 → 子串 → JSON 结构相等。"""
    e, o = expected.strip(), output.strip()
    if not e:
        return True
    if e == o:
        return True
    if e in o:
        return True
    try:
        return json.loads(e) == json.loads(o)
    except (json.JSONDecodeError, TypeError):
        return False


@dataclass
class EvalCase:
    """一条测试用例。

    checker 优先于 expected；两者都没有时该 case 只记录不判定。
    checker 签名 `(output, extra) -> bool`，extra 通常是 RunResult，
    便于检查工具调用次数等结构化信息。
    """

    id: str
    input: str
    expected: str | None = None
    checker: Checker | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def check(self, output: str, extra: Any = None) -> bool:
        if self.checker is not None:
            return bool(self.checker(output, extra))
        if self.expected is None:
            return True
        return _matches(self.expected, output)


@dataclass
class CaseResult:
    """单条用例的执行结果。"""

    case_id: str
    passed: bool
    output: str
    error: str | None = None
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "output": self.output,
            "error": self.error,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CaseResult":
        return cls(
            case_id=data["case_id"],
            passed=bool(data["passed"]),
            output=data.get("output", ""),
            error=data.get("error"),
            duration_ms=data.get("duration_ms", 0),
        )


@dataclass
class EvalReport:
    """一次完整评测的报告，可序列化为 JSON 供跨版本对比。"""

    results: list[CaseResult] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    name: str = "default"

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return round(self.passed / self.total, 4) if self.total else 0.0

    def failed(self) -> list[CaseResult]:
        return [r for r in self.results if not r.passed]

    def by_id(self) -> dict[str, CaseResult]:
        return {r.case_id: r for r in self.results}

    def to_text(self) -> str:
        """终端可读的紧凑报告。"""
        lines = [f"评测 {self.name}: {self.passed}/{self.total} 通过 ({self.pass_rate:.0%})", ""]
        for result in self.results:
            mark = "PASS" if result.passed else "FAIL"
            detail = result.output.replace("\n", " ")[:60]
            lines.append(f"  [{mark}] {result.case_id}  {detail}")
            if result.error:
                lines.append(f"         error: {result.error[:100]}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "created_at": self.created_at,
            "pass_rate": self.pass_rate,
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalReport":
        return cls(
            results=[CaseResult.from_dict(r) for r in data.get("results", [])],
            created_at=data.get("created_at", time.time()),
            name=data.get("name", "default"),
        )


class EvalRunner:
    """回归测试执行器。"""

    def __init__(self, name: str = "default") -> None:
        self.name = name

    def run(self, cases: list[EvalCase], agent_fn: AgentFn) -> EvalReport:
        """逐条执行 case，异常被捕获为失败而不是中断整批。"""
        results: list[CaseResult] = []
        for case in cases:
            started = time.perf_counter()
            try:
                output = agent_fn(case.input)
                # 兼容 RunResult / 字符串 / 任意对象
                text = getattr(output, "text", None)
                text = text if isinstance(text, str) else (
                    output if isinstance(output, str) else str(output)
                )
                passed = case.check(text, output)
                error = None
            except Exception as exc:  # noqa: BLE001 - 用例失败不应中断整批
                text, passed, error = "", False, f"{type(exc).__name__}: {exc}"

            results.append(
                CaseResult(
                    case_id=case.id,
                    passed=passed,
                    output=text[:2000],
                    error=error,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )
            )
        return EvalReport(results=results, name=self.name)

    @staticmethod
    def save(report: EvalReport, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path

    @staticmethod
    def load(path: str | Path) -> EvalReport:
        return EvalReport.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @staticmethod
    def compare(baseline: EvalReport, current: EvalReport) -> dict[str, Any]:
        """对比两份报告，输出修复/退化/新增等差异。"""
        before = baseline.by_id()
        after = current.by_id()
        both = before.keys() & after.keys()

        fixed = [i for i in both if not before[i].passed and after[i].passed]
        regressed = [i for i in both if before[i].passed and not after[i].passed]
        still_failing = [i for i in both if not before[i].passed and not after[i].passed]
        still_passing = [i for i in both if before[i].passed and after[i].passed]

        return {
            "baseline": baseline.name,
            "current": current.name,
            "pass_rate_before": baseline.pass_rate,
            "pass_rate_after": current.pass_rate,
            "delta": round(current.pass_rate - baseline.pass_rate, 4),
            "fixed": sorted(fixed),
            "regressed": sorted(regressed),
            "still_failing": sorted(still_failing),
            "still_passing": sorted(still_passing),
            "added": sorted(after.keys() - before.keys()),
            "removed": sorted(before.keys() - after.keys()),
            "improved": len(fixed) > len(regressed),
        }


def load_cases(
    path: str | Path,
    checker_resolver: Callable[[str], Checker] | None = None,
) -> list[EvalCase]:
    """从 JSON 文件加载用例。

    JSON 格式：
        [{"id": "c1", "input": "...", "expected": "..."}]
    checker 可写成 "module:function" 字符串，由 checker_resolver 解析。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases: list[EvalCase] = []
    for item in data:
        checker = item.get("checker")
        if isinstance(checker, str):
            if checker_resolver is None:
                raise ValueError("用例包含 checker 字符串，但没有提供 checker_resolver")
            checker = checker_resolver(checker)
        cases.append(
            EvalCase(
                id=item["id"],
                input=item["input"],
                expected=item.get("expected"),
                checker=checker,
                metadata=item.get("metadata", {}),
            )
        )
    return cases
