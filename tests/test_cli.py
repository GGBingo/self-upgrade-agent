"""CLI 端到端测试：init → eval → trace → upgrade。"""

import sys

from self_upgrade_agent.cli import main


def test_full_cli_flow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("agent", None)  # 防止其他测试缓存了同名模块

    assert main(["init", "--workspace", str(tmp_path)]) == 0
    assert (tmp_path / "skills" / "example" / "SKILL.md").exists()
    assert (tmp_path / "cases.json").exists()

    assert main(["skills", "--workspace", str(tmp_path)]) == 0

    rc = main(
        [
            "eval",
            "--workspace", str(tmp_path),
            "--cases", str(tmp_path / "cases.json"),
            "--agent", "agent:agent",
        ]
    )
    assert rc == 0
    report_path = tmp_path / ".sua-data" / "report-latest.json"
    assert report_path.exists()

    assert main(["trace", "--workspace", str(tmp_path)]) == 0

    rc = main(
        [
            "upgrade",
            "--workspace", str(tmp_path),
            "--skill", "example",
            "--report", str(report_path),
            "--apply",
        ]
    )
    assert rc == 0
    content = (tmp_path / "skills" / "example" / "SKILL.md").read_text(encoding="utf-8")
    assert "自动升级" in content
