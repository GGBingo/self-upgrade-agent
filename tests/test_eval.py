"""回归测试与经验沉淀测试。"""

from self_upgrade_agent.eval.experience import ExperienceStore, derive_lesson
from self_upgrade_agent.eval.runner import EvalCase, EvalReport, EvalRunner, CaseResult


def test_expected_matching():
    case = EvalCase("1", "任务", expected="hello")
    assert case.check("say hello to me")
    assert not case.check("bye")
    assert not case.check("")


def test_checker_takes_priority():
    case = EvalCase("1", "任务", expected="hello", checker=lambda out, extra: len(out) > 10)
    assert case.check("0123456789abcdef")
    assert not case.check("hello")


def test_runner_and_compare():
    cases = [EvalCase("a", "", expected="ok"), EvalCase("b", "", expected="yes")]
    baseline = EvalRunner("baseline").run(cases, lambda task: "wrong")
    current = EvalRunner("current").run(cases, lambda task: "ok yes")

    assert baseline.pass_rate == 0.0
    assert current.pass_rate == 1.0
    diff = EvalRunner.compare(baseline, current)
    assert set(diff["fixed"]) == {"a", "b"}
    assert diff["regressed"] == []
    assert diff["improved"] is True


def test_save_and_load(tmp_path):
    report = EvalReport([CaseResult("c1", True, "ok")], name="run1")
    path = EvalRunner.save(report, tmp_path / "report.json")
    loaded = EvalRunner.load(path)
    assert loaded.name == "run1"
    assert loaded.results[0].output == "ok"


def test_experience_derive_and_store(tmp_path):
    assert "工具" in derive_lesson("工具参数错误")
    assert "拆" in derive_lesson("timeout")
    assert "自检" in derive_lesson("输出为空")

    store = ExperienceStore(tmp_path / "exp.json")
    exp = store.from_failure("c1", "算 1+1", "工具参数错误", "")
    store.add(exp)
    assert store.relevant("帮我算算 1+1")[0].id == exp.id

    # 同一 case 的旧经验被替换，避免无限膨胀
    newer = store.from_failure("c1", "算 1+1", "超时", "")
    store.add(newer)
    assert len(store.all()) == 1
    assert "拆" in store.all()[0].lesson
