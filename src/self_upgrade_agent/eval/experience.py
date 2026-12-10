"""失败经验沉淀：让 Agent 从自己的错误中学习。

闭环中的位置
-------------
    回归测试发现失败 → from_failure() 提炼经验 → 存入 JSON
        → Harness.prepare() 注入上下文 → 下次遇到相似任务时少踩坑

经验是「越用越聪明」的载体：它不是抽象的 prompt 技巧，而是
从这个项目自己的失败案例里提炼出的、可检索、可注入的具体教训。

零依赖：JSON 文件存储 + 规则式提炼；不需要向量库或外部服务。
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# tags 用可读的词组；检索用单字切分，避免中文长串无法命中。
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+")
_MATCH_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


@dataclass
class Experience:
    """一条可注入上下文的经验。"""

    id: str
    case_id: str
    task: str
    failure_reason: str
    lesson: str
    tags: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def as_context(self) -> str:
        """转成可注入上下文的文本块，控制在百字量级。"""
        lines = [
            f"## 历史经验 [{self.id}]",
            f"相似任务: {self.task[:120]}",
            f"上次失败: {self.failure_reason[:160]}",
            f"本次应对: {self.lesson}",
        ]
        if self.tags:
            lines.append(f"关联标签: {', '.join(self.tags)}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "case_id": self.case_id,
            "task": self.task,
            "failure_reason": self.failure_reason,
            "lesson": self.lesson,
            "tags": self.tags,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Experience":
        return cls(
            id=data.get("id", uuid.uuid4().hex[:8]),
            case_id=data.get("case_id", ""),
            task=data.get("task", ""),
            failure_reason=data.get("failure_reason", ""),
            lesson=data.get("lesson", ""),
            tags=data.get("tags", []),
            created_at=data.get("created_at", time.time()),
        )


def derive_lesson(reason: str, output: str = "") -> str:
    """从失败原因规则式提炼教训。

    这是「自动变聪明」的可解释版本：每条教训都能追溯到具体失败类型，
    不依赖 LLM 的不可控生成。规则命中顺序即优先级，越具体越靠前。
    """
    text = (reason + " " + output).lower()
    if any(k in text for k in ("handler", "tool", "工具", "参数", "schema")):
        return "调用工具前先核对工具名与参数 schema；失败后读取错误信息修正参数再重试，不要重复同样的调用。"
    if any(k in text for k in ("timeout", "超时", "timed out")):
        return "该任务耗时过长。拆成更小的子步骤，或先返回中间结果，避免单次调用超时。"
    if any(k in text for k in ("json", "schema", "格式")):
        return "严格按要求的格式输出，不要附加解释文字或 Markdown 包裹。"
    if any(k in text for k in ("expected", "输出", "answer", "empty", "空")) or not output.strip():
        return "上次输出未满足要求。回答前逐条对照任务要求自检，不要留空或答非所问。"
    if any(k in text for k in ("exception", "error", "错误", "异常")):
        return "执行中出现异常。先定位异常来源，再决定是否改用备选方案。"
    return "遇到相似任务时，先明确验收标准再执行，结束前做一次自检。"


class ExperienceStore:
    """经验的本地 JSON 存储与检索。

    用法：
        store = ExperienceStore(".sua-data/experience.json")
        exp = store.from_failure("c1", "算 1+1", "输出为空")
        store.add(exp)
        relevant = store.relevant("帮我算算 2+2")
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> list[Experience]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []  # 坏文件不应让主流程崩掉
        if isinstance(data, list):
            return [Experience.from_dict(item) for item in data]
        return []

    def _write(self, items: list[Experience]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps([e.to_dict() for e in items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def add(self, experience: Experience) -> Experience:
        items = self.load()
        # 同一 case 的旧经验被替换，避免经验库无限膨胀
        items = [e for e in items if e.case_id != experience.case_id]
        items.append(experience)
        self._write(items)
        return experience

    def from_failure(
        self,
        case_id: str,
        task: str,
        failure_reason: str,
        output: str = "",
    ) -> Experience:
        """从一条失败记录生成经验。

        tags 从任务文本中提取，用于后续关键词检索。
        """
        tags = list(dict.fromkeys(_WORD_RE.findall(task.lower())))[:8]
        return Experience(
            id=uuid.uuid4().hex[:8],
            case_id=case_id,
            task=task,
            failure_reason=failure_reason,
            lesson=derive_lesson(failure_reason, output),
            tags=tags,
        )

    def relevant(self, task: str, top_k: int = 3) -> list[Experience]:
        """按关键词交集检索相关经验，返回 top_k 条。

        简单但有效：经验条数通常在几十到几百量级，BM25 / 向量库是过度设计。
        """
        words = set(_MATCH_RE.findall(task.lower()))
        scored: list[tuple[int, float, Experience]] = []
        for exp in self.load():
            pool = set(_MATCH_RE.findall((exp.task + " " + " ".join(exp.tags)).lower()))
            overlap = len(words & pool)
            if overlap:
                scored.append((overlap, exp.created_at, exp))
        # 交集大的优先；同分时用新经验优先
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [exp for _, _, exp in scored[:top_k]]

    def all(self) -> list[Experience]:
        return self.load()

    def clear(self) -> None:
        self._write([])
