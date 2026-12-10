"""Skill 自动升级器：把失败案例变成下次会用的规则。

这是项目「self-upgrade」名字的落点，闭环如下：

    回归测试发现失败 case
        → ExperienceStore 沉淀教训
        → SkillOptimizer 把教训写回 SKILL.md（版本号递增）
        → 下次 Agent 加载 Skill 时自动带上这些规则

默认用纯规则生成，零依赖、可复现、可 diff。
若传入 llm_fn（签名 `(prompt: str) -> str`），可让模型生成更自然的文档。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..core.skill import SkillStore
from ..eval.experience import ExperienceStore, derive_lesson
from ..eval.runner import CaseResult, EvalReport

LLMFn = Callable[[str], str]


def _bump_version(version: str) -> str:
    """版本号补丁位 +1：0.1.0 → 0.1.1。无法解析时返回 0.1.1。"""
    parts = version.split(".")
    if len(parts) == 3:
        try:
            parts[-1] = str(int(parts[-1]) + 1)
            return ".".join(parts)
        except ValueError:
            pass
    return "0.1.1"


@dataclass
class OptimizationResult:
    """一次 Skill 优化的产出。"""

    skill_name: str
    description: str
    action: str  # "created" | "updated"
    version: str
    body: str
    rationale: str
    path: Path | None = None
    applied: bool = False


class SkillOptimizer:
    """根据评测报告生成并可选写回优化后的 Skill 文档。"""

    def __init__(
        self,
        skill_store: SkillStore,
        experience_store: ExperienceStore | None = None,
        llm_fn: LLMFn | None = None,
    ) -> None:
        self.skills = skill_store
        self.experiences = experience_store or ExperienceStore(
            skill_store.root.parent / ".sua-data" / "experience.json"
        )
        self.llm_fn = llm_fn

    def propose(
        self,
        skill_name: str,
        report: EvalReport,
        description: str | None = None,
    ) -> OptimizationResult:
        """生成优化提案，不写文件。先 review 再 apply 更安全。"""
        failures: list[CaseResult] = report.failed()
        exp_by_case = {e.case_id: e for e in self.experiences.all()}

        try:
            current = self.skills.load(skill_name)
            base_body = current.body
            base_description = current.meta.description
            version = _bump_version(current.meta.version)
            action = "updated"
        except FileNotFoundError:
            base_body = ""
            base_description = description or f"由自升级闭环自动生成的 {skill_name} 技能"
            version = "0.1.0"
            action = "created"

        description = description or base_description

        if self.llm_fn:
            body, rationale = self._propose_with_llm(
                skill_name, description, base_body, failures, exp_by_case
            )
        else:
            body, rationale = self._propose_with_rules(
                skill_name, base_body, failures, exp_by_case, version
            )

        return OptimizationResult(
            skill_name=skill_name,
            description=description,
            action=action,
            version=version,
            body=body,
            rationale=rationale,
        )

    def _propose_with_rules(
        self,
        skill_name: str,
        base_body: str,
        failures: list[CaseResult],
        exp_by_case: dict[str, Any],
        version: str,
    ) -> tuple[str, str]:
        """纯规则生成：把每条失败「翻译」成一条可执行规则。

        优点是可复现、可 unit test、无 API 成本；
        缺点是措辞模板化。需要更自然的文档时传 llm_fn。
        """
        lines = [base_body.strip() or f"# {skill_name} 处理流程", ""]
        lines.append(f"## 从失败中学到的规则（自动升级 v{version}）")
        lines.append("")
        lines.append(f"基于 {len(failures)} 个失败案例与 {len(exp_by_case)} 条历史经验生成。")
        lines.append("")

        if not failures:
            lines.append("- 本次评测无失败案例，保持现有规则不变。")
        else:
            for result in failures[:10]:  # 最多写 10 条，避免 Skill 文档膨胀
                exp = exp_by_case.get(result.case_id)
                lesson = exp.lesson if exp else derive_lesson(
                    result.error or "输出未达到预期", result.output
                )
                lines.append(f"### 案例 `{result.case_id}`")
                lines.append(f"- 失败表现：{(result.error or result.output or '空输出')[:160]}")
                lines.append(f"- 应对规则：{lesson}")
                lines.append("")

        lines += [
            "### 执行前检查清单",
            "- [ ] 已确认任务验收标准（expected）",
            "- [ ] 已核对工具名与参数 schema",
            "- [ ] 输出前已自检，未留下空回答",
            "",
            f"> 本节由 self-upgrade-agent 于 {time.strftime('%Y-%m-%d %H:%M')} 自动生成。",
        ]

        rationale = (
            f"规则式升级：从 {len(failures)} 个失败 case 提炼检查规则，"
            f"保留原有流程并追加可执行清单。"
        )
        return "\n".join(lines), rationale

    def _propose_with_llm(
        self,
        skill_name: str,
        description: str,
        base_body: str,
        failures: list[CaseResult],
        exp_by_case: dict[str, Any],
    ) -> tuple[str, str]:
        """可选增强：让模型重写文档。模型失败时回退到规则式。"""
        failure_text = "\n".join(
            f"- {r.case_id}: {(r.error or r.output)[:200]}\n  经验: "
            f"{exp_by_case[r.case_id].lesson if r.case_id in exp_by_case else derive_lesson(r.error or '', r.output)}"
            for r in failures[:10]
        ) or "(无失败案例)"
        prompt = (
            f"你是 Skill 文档优化器。请改进下面的 Skill 文档，使其能帮助 Agent 避免这些失败。\n"
            f"技能名: {skill_name}\n描述: {description}\n\n"
            f"当前文档:\n{base_body or '(空)'}\n\n"
            f"失败案例与教训:\n{failure_text}\n\n"
            "要求：直接输出完整 Markdown 文档，不要解释；保留原有有效内容；"
            "把教训写成可执行的检查步骤；总长度控制在 800 字以内。"
        )
        try:
            text = str(self.llm_fn(prompt)).strip()
            if not text:
                raise ValueError("llm_fn 返回空内容")
            # 去掉模型常见的 Markdown 代码围栏
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            return text, "LLM 重写：根据失败案例与教训重新组织 Skill 文档。"
        except Exception:  # noqa: BLE001 - 模型不可用时优雅降级
            # 新建 Skill 时 base_body 为空，必须给一个标题，否则产出空文档
            fallback_body = base_body.strip() or f"# {skill_name} 处理流程"
            fallback = "\n".join([fallback_body, "", "> LLM 优化失败，已回退到规则式升级。"])
            return fallback, "LLM 调用失败，已回退到规则式升级。"

    def apply(self, result: OptimizationResult) -> Path:
        """把提案写回 Skill 目录，写回后立即可被 SkillStore 发现。"""
        path = self.skills.create(
            name=result.skill_name,
            description=result.description,
            body=result.body,
            version=result.version,
        )
        result.path = path
        result.applied = True
        return path

    def optimize(
        self,
        skill_name: str,
        report: EvalReport,
        description: str | None = None,
        apply: bool = False,
    ) -> OptimizationResult:
        """一步完成 propose（+ 可选 apply）。"""
        result = self.propose(skill_name, report, description)
        if apply:
            self.apply(result)
        return result
