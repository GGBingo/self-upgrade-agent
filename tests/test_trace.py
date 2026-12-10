"""本地可观测性测试。"""

from self_upgrade_agent.core.trace import TraceStore


def test_trace_report_all_sessions():
    with TraceStore(":memory:") as store:
        sid = store.start_session("demo")
        store.log(sid, "tool_call", {"ok": True})
        store.log(sid, "tool_call", {"ok": False})
        store.log(sid, "llm_response", {"text": "hi"}, tokens_in=10, tokens_out=5)

        report = store.report()  # 覆盖 session_id=None 的统计分支
        assert report["events"] >= 4
        assert report["tokens_total"] == 15
        assert report["tool_calls"] == 2
        assert report["tool_success_rate"] == 0.5


def test_events_filter_and_replay():
    with TraceStore(":memory:") as store:
        sid = store.start_session("demo")
        store.log(sid, "custom_event", {"k": "v"})

        events = store.events(sid, "custom_event")
        assert len(events) == 1
        assert events[0].payload == {"k": "v"}
        assert any("custom_event" in line for line in store.replay(sid))
        assert store.sessions()[0]["name"] == "demo"
