"""Skill 渐进式披露测试。"""

import pytest

from self_upgrade_agent.core.skill import SkillStore


@pytest.fixture
def skill_root(tmp_path):
    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo\ndescription: 演示技能用于测试\nversion: 0.2.0\n---\n\n"
        "# 正文\n这是完整流程。\n",
        encoding="utf-8",
    )
    (skill_dir / "references").mkdir()
    (skill_dir / "references" / "extra.md").write_text("补充资料", encoding="utf-8")
    return tmp_path / "skills"


def test_discover_reads_frontmatter(skill_root):
    metas = SkillStore(skill_root).discover()
    assert len(metas) == 1
    assert metas[0].name == "demo"
    assert metas[0].description == "演示技能用于测试"
    assert metas[0].version == "0.2.0"


def test_index_excludes_body(skill_root):
    index = SkillStore(skill_root).index()
    assert "演示技能用于测试" in index
    assert "这是完整流程" not in index, "索引不能泄露正文（渐进式披露核心）"
    assert "load_skill" in index


def test_load_full_skill_and_resources(skill_root):
    skill = SkillStore(skill_root).load("demo")
    assert "这是完整流程" in skill.body
    assert len(skill.resources) == 1
    assert "references/extra.md" in skill.full_text()


def test_match_by_keyword(skill_root):
    matched = SkillStore(skill_root).match("演示技能")
    assert matched and matched[0].name == "demo"


def test_create_then_rediscover(tmp_path):
    store = SkillStore(tmp_path / "skills")
    store.create("newbie", "新技能", "流程内容")
    assert any(m.name == "newbie" for m in store.discover())
    assert "流程内容" in store.load("newbie").body


def test_path_traversal_rejected(skill_root):
    with pytest.raises(ValueError):
        SkillStore(skill_root).load("../evil")
