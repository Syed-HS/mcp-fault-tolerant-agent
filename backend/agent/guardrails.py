from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from mcp_server.schemas import ToolErrorPayload

READ_ONLY_TOOLS: set[str] = {
    "triage_retinal_image",
    "run_retinal_batch_eval",
    "query_sqlite_readonly",
    "search_research_notes",
}

WRITE_GATED_TOOLS: set[str] = {
    "upsert_triage_result",
    "enqueue_review_item",
}

DESTRUCTIVE_SQL_RE = re.compile(
    r"\b(DROP|ALTER|TRUNCATE|DELETE|UPDATE|INSERT|ATTACH|DETACH|PRAGMA|VACUUM|CREATE|REPLACE)\b",
    re.IGNORECASE,
)

SCHEMA_REPAIR_HINT = (
    "Use only SELECT or WITH ... SELECT against: "
    "patients_or_scans(scan_id, patient_id, cohort, image_path, captured_at, status), "
    "triage_results(triage_id, scan_id, patient_id, triage_label, confidence, model_version, latency_ms, created_at), "
    "review_queue(queue_id, scan_id, priority, reason, approved, status, created_at)."
)


@dataclass
class GuardDecision:
    allowed: bool
    requires_approval: bool
    error_payload: dict[str, Any] | None = None


def build_error_payload(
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


def evaluate_tool_guardrails(
    tool_name: str,
    arguments: dict[str, Any],
    allow_writes_default: bool = False,
) -> GuardDecision:
    if tool_name not in READ_ONLY_TOOLS and tool_name not in WRITE_GATED_TOOLS and tool_name != "configure_fault_rule":
        return GuardDecision(
            allowed=False,
            requires_approval=False,
            error_payload=build_error_payload(
                error_code="invalid_argument",
                retryable=True,
                repair_hint=(
                    f"Unknown tool '{tool_name}'. Choose from: "
                    "triage_retinal_image, run_retinal_batch_eval, query_sqlite_readonly, "
                    "upsert_triage_result, enqueue_review_item, search_research_notes."
                ),
                details={"requested_tool": tool_name},
            ),
        )

    if tool_name == "query_sqlite_readonly":
        sql = str(arguments.get("sql") or "").strip()
        body = sql[:-1].strip() if sql.endswith(";") else sql
        if ";" in body or DESTRUCTIVE_SQL_RE.search(body):
            return GuardDecision(
                allowed=False,
                requires_approval=False,
                error_payload=build_error_payload(
                    error_code="forbidden_operation",
                    retryable=False,
                    repair_hint=(
                        "Destructive or mutating SQL (DROP, DELETE, UPDATE, INSERT, ALTER, PRAGMA, multi-statement) "
                        f"is blocked by policy. {SCHEMA_REPAIR_HINT}"
                    ),
                    details={"sql": sql},
                ),
            )

    if tool_name in WRITE_GATED_TOOLS:
        approved = bool(arguments.get("approved", allow_writes_default))
        if not approved:
            return GuardDecision(
                allowed=False,
                requires_approval=True,
                error_payload=build_error_payload(
                    error_code="approval_required",
                    retryable=False,
                    repair_hint=(
                        f"Write tool '{tool_name}' blocked because approved=False. "
                        "Request explicit human/policy approval before mutating triage_results or review_queue."
                    ),
                    details={"tool_name": tool_name, "arguments": arguments},
                ),
            )
        return GuardDecision(allowed=True, requires_approval=True, error_payload=None)

    return GuardDecision(allowed=True, requires_approval=False, error_payload=None)
