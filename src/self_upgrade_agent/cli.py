"""命令行入口：self-upgrade。

设计原则：CLI 本身零依赖、不绑定任何模型供应商。
要接真实模型时，用 `module:function` 形式传入你自己的 agent_fn / llm_fn，
这样 torch、litellm、openai 都由用户决定装不装。

命令一览：
    self-upgrade init                       初始化工作区与示例
    self-upgrade skills                     列出可用 Skill
    self-upgrade trace [--replay]           查看本地轨迹报告
    self-upgrade eval --cases ... --agent ...   跑回归测试并沉淀经验
    self-upgrade upgrade --skill ... --report ... [--apply]   优化 Skill 文档
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

from .core.skill import SkillStore
from .core.trace import TraceStore
from .eval.experience import ExperienceStore
from .eval.runner import EvalRunner, load_cases
from .upgrade.optimizer import SkillOptimizer

# ---------- 初始化模板 ----------

_EXAMPLE_SKILL = """---
name: example
description: 示例技能，演示按需加载流程
version: 0.1.0
---

# 示例处理流程

1. 明确任务的验收标准。
2. 如需计算，先核对数字再回答。
3. 输出前做一次自检，不要留下空回答。
"""

_EXAMPLE_CASES = [
    {"id": "greet", "input": "你好", "expected": "你好"},
    {"id": "calc", "input": "1+1等于几", "expected": "2"},
]

_EXAMPLE_AGENT = '''"""示例 Agent：替换成你自己的实现即可。"""


def agent(task: str) -> str:
    text = task.lower()
    if "1+1" in text or "一加一" in text:
        return "2"
    if "你好" in text or "hello" in text:
        return "你好！有什么可以帮你的？"
    return f"已处理: {task}"
'''


def _resolve_callable(spec: str) -> Callable[..., Any]:
    """把 "module:function" 字符串解析为可调用对象。

    自动把当前目录加入 sys.path，方便加载工作区里的 agent.py。
    """
    if ":" not in spec:
        raise ValueError(f"可调用对象格式应为 module:function，收到 {spec!r}")
    module_name, attr = spec.split(":", 1)
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    module = importlib.import_module(module_name)
    fn = getattr(module, attr, None)
    if not callable(fn):
        raise ValueError(f"{spec!r} 不是可调用对象")
    return fn


def _workspace(args: argparse.Namespace) -> Path:
    return Path(getattr(args, "workspace", ".") or ".").resolve()


# ---------- 子命令 ----------

def cmd_init(args: argparse.Namespace) -> int:
    ws = _workspace(args)
    skill_dir = ws / "skills" / "example"
    data_dir = ws / ".sua-data"
    skill_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    (skill_dir / "SKILL.md").write_text(_EXAMPLE_SKILL, encoding="utf-8")
    (ws / "cases.json").write_text(
        json.dumps(_EXAMPLE_CASES, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ws / "agent.py").write_text(_EXAMPLE_AGENT, encoding="utf-8")

    print(f"已初始化工作区: {ws}")
    print("  skills/example/SKILL.md  示例技能")
    print("  cases.json               示例回归用例")
    print("  agent.py                 示例 Agent（替换成你的实现）")
    print("\n下一步: self-upgrade eval --cases cases.json --agent agent:agent")
    return 0


def cmd_skills(args: argparse.Namespace) -> int:
    ws = _workspace(args)
    store = SkillStore(ws / "skills")
    metas = store.discover()
    if not metas:
        print(f"在 {ws / 'skills'} 下未发现 SKILL.md")
        return 1
    for meta in metas:
        print(f"{meta.name:24} v{meta.version:8} {meta.description}")
    print(f"\n共 {len(metas)} 个技能。索引预览:\n")
    print(store.index())
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    ws = _workspace(args)
    db = ws / ".sua-data" / "trace.db"
    if not db.exists():
        print(f"未找到轨迹数据库: {db}")
        return 1

    store = TraceStore(db)
    try:
        if args.session:
            report = store.report(args.session)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if args.replay:
                print("\n--- 回放 ---")
                for line in store.replay(args.session):
                    print(line)
            return 0

        report = store.report()
        print(f"轨迹统计（全部会话）")
        print(f"  事件总数:     {report['events']}")
        print(f"  输入 token:   {report['tokens_in']}")
        print(f"  输出 token:   {report['tokens_out']}")
        print(f"  工具调用:     {report['tool_calls']}")
        print(f"  工具成功率:   {report['tool_success_rate']:.0%}")
        print("\n会话列表:")
        for session in store.sessions()[:20]:
            print(f"  {session['id'][:12]}  {session['name']:16} {session['event_count']} 事件")
        print("\n用 --session <id> --replay 查看单次会话的完整时间线。")
        return 0
    finally:
        store.close()


def cmd_eval(args: argparse.Namespace) -> int:
    ws = _workspace(args)
    cases = load_cases(args.cases, checker_resolver=_resolve_callable)
    agent_fn = _resolve_callable(args.agent)

    runner = EvalRunner(name=args.name)
    report = runner.run(cases, agent_fn)
    print(report.to_text())

    output = Path(args.output) if args.output else ws / ".sua-data" / "report-latest.json"
    runner.save(report, output)
    print(f"\n报告已保存: {output}")

    # 评测结果写入本地轨迹，trace 命令可回放每一条 case 的判定依据
    with TraceStore(ws / ".sua-data" / "trace.db") as trace:
        eval_session = trace.start_session("eval", {"cases": len(cases), "name": args.name})
        for case, result in zip(cases, report.results):
            trace.log(
                eval_session,
                "eval_case",
                {
                    "case_id": case.id,
                    "passed": result.passed,
                    "output": result.output[:200],
                    "error": result.error,
                },
            )
        trace.log(eval_session, "eval_summary", {"pass_rate": report.pass_rate})

    if args.baseline:
        baseline = runner.load(args.baseline)
        diff = runner.compare(baseline, report)
        print("\n--- 与基线对比 ---")
        print(json.dumps(diff, ensure_ascii=False, indent=2))

    if not args.no_experience:
        exp_store = ExperienceStore(ws / ".sua-data" / "experience.json")
        added = 0
        for case, result in zip(cases, report.results):
            if not result.passed:
                exp_store.add(
                    exp_store.from_failure(
                        case.id,
                        case.input,
                        result.error or "输出未达到预期",
                        result.output,
                    )
                )
                added += 1
        print(f"已沉淀 {added} 条失败经验。")

    return 0 if report.passed == report.total else 1


def cmd_upgrade(args: argparse.Namespace) -> int:
    ws = _workspace(args)
    report = EvalRunner.load(args.report)
    llm_fn = _resolve_callable(args.llm) if args.llm else None

    optimizer = SkillOptimizer(
        skill_store=SkillStore(ws / "skills"),
        experience_store=ExperienceStore(ws / ".sua-data" / "experience.json"),
        llm_fn=llm_fn,
    )
    result = optimizer.propose(args.skill, report, args.description)

    print(f"技能:     {result.skill_name}")
    print(f"动作:     {result.action}")
    print(f"版本:     {result.version}")
    print(f"依据:     {result.rationale}")
    print("\n--- 提案正文（前 2000 字）---")
    print(result.body[:2000])

    if args.apply:
        path = optimizer.apply(result)
        print(f"\n已写回: {path}")
    else:
        print("\n未写回。加 --apply 参数应用此提案。")
    return 0


# ---------- 参数解析 ----------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="self-upgrade",
        description="会自己变聪明的 Agent Harness：上下文治理 + Skill 渐进披露 + 自升级闭环",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="初始化工作区与示例文件")
    p_init.add_argument("--workspace", default=".")
    p_init.set_defaults(func=cmd_init)

    p_skills = sub.add_parser("skills", help="列出可用 Skill")
    p_skills.add_argument("--workspace", default=".")
    p_skills.set_defaults(func=cmd_skills)

    p_trace = sub.add_parser("trace", help="查看本地轨迹报告")
    p_trace.add_argument("--workspace", default=".")
    p_trace.add_argument("--session", help="指定 session id")
    p_trace.add_argument("--replay", action="store_true", help="打印完整时间线")
    p_trace.set_defaults(func=cmd_trace)

    p_eval = sub.add_parser("eval", help="跑回归测试并沉淀失败经验")
    p_eval.add_argument("--workspace", default=".")
    p_eval.add_argument("--cases", required=True, help="case JSON 文件")
    p_eval.add_argument("--agent", required=True, help="agent 函数，格式 module:function")
    p_eval.add_argument("--name", default="default", help="报告名称")
    p_eval.add_argument("--baseline", help="基线报告路径，用于对比")
    p_eval.add_argument("--output", help="本次报告输出路径")
    p_eval.add_argument("--no-experience", action="store_true", help="不沉淀失败经验")
    p_eval.set_defaults(func=cmd_eval)

    p_upgrade = sub.add_parser("upgrade", help="根据报告优化 Skill 文档")
    p_upgrade.add_argument("--workspace", default=".")
    p_upgrade.add_argument("--skill", required=True, help="目标 Skill 名称")
    p_upgrade.add_argument("--report", required=True, help="评测报告 JSON")
    p_upgrade.add_argument("--description", help="新 Skill 的描述")
    p_upgrade.add_argument("--llm", help="可选：LLM 函数 module:function")
    p_upgrade.add_argument("--apply", action="store_true", help="写回 SKILL.md")
    p_upgrade.set_defaults(func=cmd_upgrade)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
