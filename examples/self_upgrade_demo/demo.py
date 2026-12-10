"""自升级闭环演示：先失败 → 沉淀经验 → 重写 Skill → 再评测通过。

运行方式（在项目根目录）:
    PYTHONPATH=src python examples/self_upgrade_demo/demo.py

Windows PowerShell:
    $env:PYTHONPATH="src"; python examples/self_upgrade_demo/demo.py

这个 demo 里的 Agent 是故意简化的：它读取 Skill 文档，
发现规则里出现「核对」才给出正确答案。它模拟的是「模型遵循 Skill 指令」
这一真实机制，因此升级前必然失败、升级后必然通过——整个闭环可复现、可断言。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from self_upgrade_agent.core.skill import SkillStore
from self_upgrade_agent.eval.experience import ExperienceStore
from self_upgrade_agent.eval.runner import EvalCase, EvalRunner
from self_upgrade_agent.upgrade.optimizer import SkillOptimizer


def build_agent(workspace: Path):
    """构造一个「读 Skill 后按规则回答」的假 Agent。

    关键：每次调用都新建 SkillStore，确保能读到 optimizer 刚写回的最新文档，
    不被实例缓存挡住。真实 Agent 加载 Skill 的机制与此一致。
    """

    def agent(task: str) -> str:
        skill = SkillStore(workspace / "skills").load("calc")
        # 升级后的 Skill 会包含「核对」规则，Agent 据此给出正确答案
        return "2" if "核对" in skill.body else "3"

    return agent


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        skills = SkillStore(workspace / "skills")
        skills.create(
            name="calc",
            description="计算类任务的处理规则",
            body="# 计算流程\n直接给出答案。\n",
        )

        cases = [EvalCase("calc-1+1", "1+1等于几", expected="2")]
        agent = build_agent(workspace)
        runner = EvalRunner("before")

        # ---------- 第一步：升级前评测 ----------
        before = runner.run(cases, agent)
        print("=== 升级前 ===")
        print(before.to_text())

        # ---------- 第二步：沉淀失败经验 ----------
        experiences = ExperienceStore(workspace / ".sua-data" / "experience.json")
        for case, result in zip(cases, before.results):
            if not result.passed:
                experiences.add(
                    experiences.from_failure(
                        case_id=case.id,
                        task=case.input,
                        failure_reason="工具参数核对失败",
                        output=result.output,
                    )
                )
        print(f"\n已沉淀 {len(experiences.all())} 条失败经验")

        # ---------- 第三步：自动升级 Skill ----------
        optimizer = SkillOptimizer(skills, experiences)
        upgrade = optimizer.optimize("calc", before, apply=True)
        print(f"Skill 已写回，版本 {upgrade.version}，动作 {upgrade.action}")
        print("新增规则摘录:")
        for line in upgrade.body.splitlines():
            if "应对规则" in line:
                print(f"  {line.strip()}")

        # ---------- 第四步：升级后复测 ----------
        after = EvalRunner("after").run(cases, agent)
        print("\n=== 升级后 ===")
        print(after.to_text())

        diff = EvalRunner.compare(before, after)
        print("\n=== 前后对比 ===")
        print(f"通过率: {diff['pass_rate_before']:.0%} -> {diff['pass_rate_after']:.0%}")
        print(f"修复: {diff['fixed']} | 退化: {diff['regressed']} | 变聪明: {diff['improved']}")

        assert diff["improved"], "演示应当显示能力改进"
        print("\n闭环验证成功：失败 -> 经验 -> Skill 升级 -> 通过")


if __name__ == "__main__":
    main()
