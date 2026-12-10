"""Skill 自动升级测试。"""

from self_upgrade_agent.core.skill import SkillStore
from self_upgrade_agent.eval.experience import ExperienceStore
from self_upgrade_agent.eval.runner import CaseResult, EvalReport
from self_upgrade_agent.upgrade.optimizer import SkillOptimizer, _bump_version


def test_bump_version():
    assert _bump_version("0.1.0") == "0.1.1"
    assert _bump_version("v1") == "0.1.1"


def test_propose_and_apply(tmp_path):
    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo\ndescription: 演示技能\nversion: 0.2.0\n---\n\n# 原流程\n保持原样。\n",
        encoding="utf-8",
    )

    exp_store = ExperienceStore(tmp_path / ".sua-data" / "experience.json")
    exp_store.add(exp_store.from_failure("c1", "演示任务", "输出为空", ""))
    report = EvalReport([CaseResult("c1", False, "", "输出为空")])

    optimizer = SkillOptimizer(SkillStore(tmp_path / "skills"), exp_store)
    result = optimizer.optimize("demo", report, apply=True)

    assert result.applied
    assert result.action == "updated"
    assert result.version == "0.2.1"
    content = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert "从失败中学到的规则" in content
    assert "保持原样" in content
    assert "输出为空" in content


def test_llm_failure_falls_back_to_rules(tmp_path):
    exp_store = ExperienceStore(tmp_path / ".sua-data" / "experience.json")
    optimizer = SkillOptimizer(
        SkillStore(tmp_path / "skills"),
        exp_store,
        llm_fn=lambda prompt: (_ for _ in ()).throw(RuntimeError("no api")),
    )
    report = EvalReport([CaseResult("c1", False, "", "输出超时")])
    result = optimizer.propose("new-skill", report)

    assert result.action == "created"
    assert "回退" in result.rationale
    assert "new-skill" in result.body
