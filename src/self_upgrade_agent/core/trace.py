"""本地可观测性：用 SQLite 记录 Agent 的每一步。

为什么存本地 SQLite
-------------------
Agent 调试最大的痛点是「它当时到底看到了什么」。云端 tracing 要账号、
要网络、要配置，而本地 SQLite 零依赖、随项目走、离线可查。

记录的事件类型（kind）是自由字符串，常用：
  session_start / context_compiled / llm_request / llm_response
  tool_call / eval_case / experience_added / skill_optimized / session_end

payload 是任意 dict，序列化为 JSON。report() 给出 token 与工具统计，
replay() 给出人类可读的时间线。
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass
class TraceEvent:
    """一条轨迹事件。"""

    session_id: str
    kind: str
    payload: dict[str, Any]
    ts: float
    tokens_in: int = 0
    tokens_out: int = 0
    duration_ms: int = 0
    id: int | None = None


class TraceStore:
    """SQLite 轨迹存储。

    用法：
        with TraceStore("trace.db") as store:
            sid = store.start_session("demo")
            store.log(sid, "tool_call", {"name": "add"})
            print(store.report(sid))
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False 让同一个 store 可在线程间传递（CLI 和 Web UI 会用）
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """建表；IF NOT EXISTS 保证重复打开不会破坏已有数据。"""
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                started_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                ts REAL NOT NULL,
                kind TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                tokens_in INTEGER NOT NULL DEFAULT 0,
                tokens_out INTEGER NOT NULL DEFAULT 0,
                duration_ms INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id, ts);
            CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind);
            """
        )
        self.conn.commit()

    def start_session(self, name: str = "default", metadata: dict[str, Any] | None = None) -> str:
        """开启一次会话，返回 session_id（UUID4）。"""
        session_id = uuid.uuid4().hex
        self.conn.execute(
            "INSERT INTO sessions(id, name, started_at, metadata) VALUES (?, ?, ?, ?)",
            (session_id, name, time.time(), json.dumps(metadata or {}, ensure_ascii=False)),
        )
        self.conn.commit()
        self.log(session_id, "session_start", {"name": name})
        return session_id

    def log(
        self,
        session_id: str,
        kind: str,
        payload: dict[str, Any] | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        duration_ms: int = 0,
    ) -> int:
        """记录一条事件，返回自增 id。"""
        cursor = self.conn.execute(
            "INSERT INTO events(session_id, ts, kind, payload, tokens_in, tokens_out, duration_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                time.time(),
                kind,
                json.dumps(payload or {}, ensure_ascii=False, default=str),
                tokens_in,
                tokens_out,
                duration_ms,
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def events(self, session_id: str | None = None, kind: str | None = None) -> list[TraceEvent]:
        """查询事件，可按 session 和 kind 过滤，按时间升序。"""
        sql = "SELECT * FROM events WHERE 1=1"
        params: list[Any] = []
        if session_id:
            sql += " AND session_id = ?"
            params.append(session_id)
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        sql += " ORDER BY id ASC"
        rows = self.conn.execute(sql, params).fetchall()
        return [
            TraceEvent(
                id=row["id"],
                session_id=row["session_id"],
                kind=row["kind"],
                payload=json.loads(row["payload"]),
                ts=row["ts"],
                tokens_in=row["tokens_in"],
                tokens_out=row["tokens_out"],
                duration_ms=row["duration_ms"],
            )
            for row in rows
        ]

    def sessions(self) -> list[dict[str, Any]]:
        """列出所有会话，附带事件数。"""
        rows = self.conn.execute(
            "SELECT s.id, s.name, s.started_at, s.metadata, COUNT(e.id) AS event_count "
            "FROM sessions s LEFT JOIN events e ON e.session_id = s.id "
            "GROUP BY s.id ORDER BY s.started_at DESC"
        ).fetchall()
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "started_at": row["started_at"],
                "metadata": json.loads(row["metadata"]),
                "event_count": row["event_count"],
            }
            for row in rows
        ]

    def report(self, session_id: str | None = None) -> dict[str, Any]:
        """统计 token、事件分布、工具成功率。

        session_id 为 None 时统计全部会话。这个数据结构供 CLI 直接渲染。
        """
        where = "WHERE session_id = ?" if session_id else ""
        params: tuple[Any, ...] = (session_id,) if session_id else ()

        totals = self.conn.execute(
            f"SELECT COUNT(*) AS n, COALESCE(SUM(tokens_in),0) AS tin, "
            f"COALESCE(SUM(tokens_out),0) AS tout, COALESCE(SUM(duration_ms),0) AS dur "
            f"FROM events {where}",
            params,
        ).fetchone()

        by_kind = self.conn.execute(
            f"SELECT kind, COUNT(*) AS n FROM events {where} GROUP BY kind ORDER BY n DESC",
            params,
        ).fetchall()

        if session_id:
            tool_events = self.conn.execute(
                "SELECT payload FROM events WHERE session_id = ? AND kind = 'tool_call'",
                (session_id,),
            ).fetchall()
        else:
            tool_events = self.conn.execute(
                "SELECT payload FROM events WHERE kind = 'tool_call'"
            ).fetchall()
        ok = sum(1 for row in tool_events if json.loads(row["payload"]).get("ok"))
        total_tools = len(tool_events)

        return {
            "session_id": session_id,
            "events": totals["n"],
            "tokens_in": totals["tin"],
            "tokens_out": totals["tout"],
            "tokens_total": totals["tin"] + totals["tout"],
            "duration_ms": totals["dur"],
            "by_kind": {row["kind"]: row["n"] for row in by_kind},
            "tool_calls": total_tools,
            "tool_success_rate": round(ok / total_tools, 4) if total_tools else 0.0,
        }

    def replay(self, session_id: str) -> list[str]:
        """生成人类可读的时间线，用于 CLI 展示和失败复盘。"""
        lines: list[str] = []
        for event in self.events(session_id):
            payload = json.dumps(event.payload, ensure_ascii=False)
            if len(payload) > 160:
                payload = payload[:160] + "..."
            detail = f" in={event.tokens_in} out={event.tokens_out}" if event.tokens_in or event.tokens_out else ""
            lines.append(f"[{event.ts:.3f}] {event.kind}{detail} {payload}")
        return lines

    def iter_events(self, session_id: str | None = None) -> Iterator[TraceEvent]:
        """生成器版本，适合大批量事件流式处理。"""
        yield from self.events(session_id)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "TraceStore":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
