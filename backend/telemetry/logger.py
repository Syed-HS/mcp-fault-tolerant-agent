from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class TelemetryEvent:
    timestamp: str
    run_id: str
    task_id: str
    model: str
    mode: str
    step: int
    attempt: int
    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    latency_ms: float
    error_code: str | None = None
    failure_category: str | None = None
    recovery_action: str = "none"
    repair_hint: str | None = None
    blocked_by_guardrail: bool = False
    output_summary: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.output_summary is None:
            self.output_summary = {}


def classify_failure(error_code: str | None, blocked_by_guardrail: bool = False) -> str | None:
    if not error_code:
        return None
    if blocked_by_guardrail or error_code in {"forbidden_operation", "approval_required"}:
        return "policy_guardrail_block"
    if error_code in {"timeout", "database_locked", "network_error"}:
        return "transient_timeout_or_lock"
    if error_code == "upstream_5xx":
        return "upstream_service_error"
    if error_code in {"malformed_response", "client_4xx"}:
        return "schema_or_protocol_error"
    if error_code == "bad_sql":
        return "sql_query_error"
    if error_code == "missing_file":
        return "missing_resource_error"
    if error_code == "empty_result":
        return "empty_retrieval_error"
    if error_code == "invalid_argument":
        return "invalid_argument_error"
    return "unclassified_error"


class TelemetryLogger:
    """Writes structured tool/recovery telemetry to JSONL and an audit SQLite database."""

    def __init__(
        self,
        jsonl_path: Path = Path("logs/agent_traces.jsonl"),
        sqlite_log_path: Path = Path("logs/telemetry.db"),
    ) -> None:
        self.jsonl_path = jsonl_path
        self.sqlite_log_path = sqlite_log_path
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.sqlite_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite()

    def _init_sqlite(self) -> None:
        conn = sqlite3.connect(self.sqlite_log_path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tool_call_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    attempt INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    ok INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    error_code TEXT,
                    failure_category TEXT,
                    recovery_action TEXT NOT NULL,
                    repair_hint TEXT,
                    blocked_by_guardrail INTEGER NOT NULL,
                    output_summary_json TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def log_event(self, event: TelemetryEvent) -> None:
        row_dict = asdict(event)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row_dict) + "\n")

        conn = sqlite3.connect(self.sqlite_log_path)
        try:
            conn.execute(
                """
                INSERT INTO tool_call_traces (
                    timestamp, run_id, task_id, model, mode, step, attempt,
                    tool_name, arguments_json, ok, latency_ms, error_code,
                    failure_category, recovery_action, repair_hint,
                    blocked_by_guardrail, output_summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.timestamp,
                    event.run_id,
                    event.task_id,
                    event.model,
                    event.mode,
                    event.step,
                    event.attempt,
                    event.tool_name,
                    json.dumps(event.arguments),
                    1 if event.ok else 0,
                    event.latency_ms,
                    event.error_code,
                    event.failure_category,
                    event.recovery_action,
                    event.repair_hint,
                    1 if event.blocked_by_guardrail else 0,
                    json.dumps(event.output_summary),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def build_event(
        *,
        run_id: str,
        task_id: str,
        model: str,
        mode: str,
        step: int,
        attempt: int,
        tool_name: str,
        arguments: dict[str, Any],
        ok: bool,
        latency_ms: float,
        error_code: str | None = None,
        recovery_action: str = "none",
        repair_hint: str | None = None,
        blocked_by_guardrail: bool = False,
        output_summary: dict[str, Any] | None = None,
    ) -> TelemetryEvent:
        return TelemetryEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            run_id=run_id,
            task_id=task_id,
            model=model,
            mode=mode,
            step=step,
            attempt=attempt,
            tool_name=tool_name,
            arguments=arguments,
            ok=ok,
            latency_ms=latency_ms,
            error_code=error_code,
            failure_category=classify_failure(error_code, blocked_by_guardrail=blocked_by_guardrail),
            recovery_action=recovery_action,
            repair_hint=repair_hint,
            blocked_by_guardrail=blocked_by_guardrail,
            output_summary=output_summary or {},
        )
