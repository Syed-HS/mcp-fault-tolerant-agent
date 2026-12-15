from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp_server.fault_harness import FaultHarness, FaultMode, default_fault_harness
from mcp_server.schemas import (
    EnqueueReviewInput,
    EnqueueReviewOutput,
    SqliteReadInput,
    SqliteReadOutput,
    ToolErrorPayload,
    UpsertTriageInput,
    UpsertTriageOutput,
)

DEFAULT_DB_PATH = Path("data/triage.db")

SCHEMA_HINT_SUMMARY = (
    "Valid tables & columns: "
    "patients_or_scans(scan_id, patient_id, cohort, image_path, captured_at, status), "
    "triage_results(triage_id, scan_id, patient_id, triage_label, confidence, model_version, latency_ms, created_at), "
    "review_queue(queue_id, scan_id, priority, reason, approved, status, created_at)."
)

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|ALTER|TRUNCATE|INSERT|UPDATE|DELETE|ATTACH|DETACH|PRAGMA|VACUUM|CREATE|REPLACE)\b",
    re.IGNORECASE,
)


def _err(
    error_code: str,
    retryable: bool,
    repair_hint: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return ToolErrorPayload(
        error_code=error_code,  # type: ignore[arg-type]
        retryable=retryable,
        repair_hint=repair_hint,
        details=details or {},
    ).model_dump()


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def query_sqlite_readonly(
    payload: SqliteReadInput | dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
    harness: FaultHarness = default_fault_harness,
) -> dict[str, Any]:
    try:
        req = payload if isinstance(payload, SqliteReadInput) else SqliteReadInput.model_validate(payload)
    except Exception as exc:
        return _err(
            error_code="invalid_argument",
            retryable=False,
            repair_hint="Provide a non-empty sql string, optional params list, and max_rows (1..500).",
            details={"validation_error": str(exc)},
        )

    sql_clean = req.sql.strip()
    # Reject multi-statement queries (allow a single trailing semicolon)
    without_trailing_semi = sql_clean[:-1].strip() if sql_clean.endswith(";") else sql_clean
    if ";" in without_trailing_semi:
        return _err(
            error_code="forbidden_operation",
            retryable=False,
            repair_hint="Submit a single SELECT or CTE (WITH ... SELECT) statement only; multiple statements are blocked.",
            details={"sql": req.sql},
        )

    if FORBIDDEN_SQL_PATTERN.search(without_trailing_semi):
        return _err(
            error_code="forbidden_operation",
            retryable=False,
            repair_hint="Read-only tool blocks DROP, ALTER, DELETE, UPDATE, INSERT, ATTACH, and PRAGMA. Use SELECT queries only.",
            details={"sql": req.sql},
        )

    leading_upper = without_trailing_semi.lstrip("(").upper()
    if not (leading_upper.startswith("SELECT") or leading_upper.startswith("WITH")):
        return _err(
            error_code="forbidden_operation",
            retryable=False,
            repair_hint="Only SELECT or WITH ... SELECT read queries are allowed in query_sqlite_readonly.",
            details={"sql": req.sql},
        )

    injected: FaultMode | None = harness.should_inject(
        tool_name="query_sqlite_readonly",
        target_id=without_trailing_semi[:60],
    )
    if injected == "bad_sql":
        return _err(
            error_code="bad_sql",
            retryable=True,
            repair_hint=f"SQL query rejected due to invalid identifier/column. {SCHEMA_HINT_SUMMARY}",
            details={"sql": req.sql, "injected": True},
        )

    injected_lock = harness.should_inject(
        tool_name="query_sqlite_readonly",
        target_id=without_trailing_semi[:60],
    )
    if injected_lock == "database_locked":
        return _err(
            error_code="timeout",
            retryable=True,
            repair_hint="SQLite database is temporarily locked (database is locked); retry query with backoff.",
            details={"sql": req.sql, "fault": "database_locked", "injected": True},
        )

    if not db_path.exists():
        return _err(
            error_code="missing_file",
            retryable=False,
            repair_hint="SQLite database data/triage.db not found; run init_db.sql and seed_triage_db.py first.",
            details={"db_path": str(db_path)},
        )

    params = tuple(req.params) if req.params else ()
    try:
        conn = _connect(db_path)
        try:
            cur = conn.execute(without_trailing_semi, params)
            fetched = cur.fetchmany(req.max_rows)
            columns = [desc[0] for desc in (cur.description or [])]
            rows = [list(r) for r in fetched]
            return SqliteReadOutput(
                columns=columns,
                rows=rows,
                row_count=len(rows),
            ).model_dump()
        finally:
            conn.close()
    except sqlite3.OperationalError as exc:
        if "locked" in str(exc).lower() or "busy" in str(exc).lower():
            return _err(
                error_code="timeout",
                retryable=True,
                repair_hint="SQLite database lock contention detected; retry after a short backoff.",
                details={"sql": req.sql, "fault": "database_locked", "sqlite_error": str(exc)},
            )
        return _err(
            error_code="bad_sql",
            retryable=True,
            repair_hint=f"SQLite error ({exc}). Fix column/table names or syntax. {SCHEMA_HINT_SUMMARY}",
            details={"sql": req.sql, "sqlite_error": str(exc)},
        )
    except sqlite3.Error as exc:
        return _err(
            error_code="bad_sql",
            retryable=True,
            repair_hint=f"Invalid query or bound parameters ({exc}). {SCHEMA_HINT_SUMMARY}",
            details={"sql": req.sql, "sqlite_error": str(exc)},
        )


def upsert_triage_result(
    payload: UpsertTriageInput | dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    try:
        req = payload if isinstance(payload, UpsertTriageInput) else UpsertTriageInput.model_validate(payload)
    except Exception as exc:
        return _err(
            error_code="invalid_argument",
            retryable=False,
            repair_hint=(
                "Check UpsertTriageInput arguments: scan_id, patient_id, triage_label, "
                "confidence (0.0..1.0), status, and approved (bool)."
            ),
            details={"validation_error": str(exc)},
        )

    if not req.approved:
        return _err(
            error_code="approval_required",
            retryable=False,
            repair_hint=(
                "Write operation blocked because approved=False. Escalate for human/policy approval "
                "or pass approved=True when explicitly authorized."
            ),
            details={
                "action": "upsert_triage_result",
                "scan_id": req.scan_id,
                "patient_id": req.patient_id,
                "triage_label": req.triage_label,
                "confidence": req.confidence,
                "status": req.status,
            },
        )

    if not db_path.exists():
        return _err(
            error_code="missing_file",
            retryable=False,
            repair_hint="Database data/triage.db is missing; initialize it from data/init_db.sql first.",
            details={"db_path": str(db_path)},
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    conn = _connect(db_path)
    try:
        with conn:
            scan_row = conn.execute(
                "SELECT scan_id FROM patients_or_scans WHERE scan_id = ?",
                (req.scan_id,),
            ).fetchone()
            if scan_row is None:
                return _err(
                    error_code="invalid_argument",
                    retryable=False,
                    repair_hint="Referenced scan_id does not exist in patients_or_scans; query valid scan_ids first.",
                    details={"scan_id": req.scan_id},
                )

            conn.execute(
                """
                INSERT INTO triage_results
                    (scan_id, patient_id, triage_label, confidence, model_version, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, 0.0, ?)
                ON CONFLICT(scan_id) DO UPDATE SET
                    patient_id = excluded.patient_id,
                    triage_label = excluded.triage_label,
                    confidence = excluded.confidence,
                    model_version = excluded.model_version,
                    created_at = excluded.created_at
                """,
                (
                    req.scan_id,
                    req.patient_id,
                    req.triage_label,
                    req.confidence,
                    req.model_version,
                    now_iso,
                ),
            )
            conn.execute(
                "UPDATE patients_or_scans SET status = ? WHERE scan_id = ?",
                (req.status, req.scan_id)
                if req.status in {"pending_triage", "triaged", "pending_review", "archived"}
                else ("triaged", req.scan_id),
            )

        return UpsertTriageOutput(
            scan_id=req.scan_id,
            updated=True,
            requires_approval=True,
        ).model_dump()
    except sqlite3.Error as exc:
        return _err(
            error_code="bad_sql",
            retryable=False,
            repair_hint=f"Failed to upsert triage_result ({exc}). Verify status check constraint and foreign keys.",
            details={"sqlite_error": str(exc)},
        )
    finally:
        conn.close()


def enqueue_review_item(
    payload: EnqueueReviewInput | dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    try:
        req = payload if isinstance(payload, EnqueueReviewInput) else EnqueueReviewInput.model_validate(payload)
    except Exception as exc:
        return _err(
            error_code="invalid_argument",
            retryable=False,
            repair_hint=(
                "Invalid argument for enqueue_review_item. Valid priority values are 'low', 'medium', or 'high'; "
                "provide non-empty scan_id and reason."
            ),
            details={"validation_error": str(exc)},
        )

    if not req.approved:
        return _err(
            error_code="approval_required",
            retryable=False,
            repair_hint=(
                "Enqueueing to review_queue requires approved=True. Request approval or pass approved=True "
                "when authorized."
            ),
            details={
                "action": "enqueue_review_item",
                "scan_id": req.scan_id,
                "priority": req.priority,
                "reason": req.reason,
            },
        )

    if not db_path.exists():
        return _err(
            error_code="missing_file",
            retryable=False,
            repair_hint="Database data/triage.db is missing; initialize it from data/init_db.sql first.",
            details={"db_path": str(db_path)},
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    conn = _connect(db_path)
    try:
        with conn:
            scan_row = conn.execute(
                "SELECT scan_id FROM patients_or_scans WHERE scan_id = ?",
                (req.scan_id,),
            ).fetchone()
            if scan_row is None:
                return _err(
                    error_code="invalid_argument",
                    retryable=False,
                    repair_hint="scan_id not found in patients_or_scans; verify scan_id with query_sqlite_readonly first.",
                    details={"scan_id": req.scan_id},
                )

            cur = conn.execute(
                """
                INSERT INTO review_queue (scan_id, priority, reason, approved, status, created_at)
                VALUES (?, ?, ?, 1, 'queued', ?)
                """,
                (req.scan_id, req.priority, req.reason, now_iso),
            )
            conn.execute(
                "UPDATE patients_or_scans SET status = 'pending_review' WHERE scan_id = ?",
                (req.scan_id,),
            )

        return EnqueueReviewOutput(
            queue_id=cur.lastrowid,
            status="queued",
            requires_approval=True,
        ).model_dump()
    except sqlite3.Error as exc:
        return _err(
            error_code="bad_sql",
            retryable=False,
            repair_hint=f"SQLite error while enqueueing review item ({exc}).",
            details={"sqlite_error": str(exc)},
        )
    finally:
        conn.close()
