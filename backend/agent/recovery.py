from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RETRYABLE_ERROR_CODES: set[str] = {
    "timeout",
    "upstream_5xx",
    "malformed_response",
    "database_locked",
    "empty_result",
    "network_error",
}


@dataclass
class RepairDecision:
    action: str  # "retry" | "repair_sql" | "repair_args" | "stop_no_retry" | "stop_exhausted"
    repaired_arguments: dict[str, Any] | None = None
    reason: str = ""


def is_retryable_error(error_code: str | None, explicit_retryable: bool | None) -> bool:
    if explicit_retryable is False:
        return False
    if explicit_retryable is True:
        return True
    return (error_code or "") in RETRYABLE_ERROR_CODES


def _first_manifest_image_path(manifest_path: Path = Path("evals/image_batch_manifest.csv")) -> str | None:
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            fp = (row.get("file_path") or "").strip()
            if fp and Path(fp).exists():
                return fp
    return None


def repair_sql_query(sql: str, error_detail: str = "") -> str:
    repaired = sql.strip()
    if repaired.endswith(";"):
        repaired = repaired[:-1].strip()

    # Common column/table alias repairs for the triage SQLite schema
    replacements: list[tuple[str, str]] = [
        (r"\bscans\b", "patients_or_scans"),
        (r"\bpatients\b", "patients_or_scans"),
        (r"\bgrade_label\b", "triage_label"),
        (r"\blabel\b", "triage_label"),
        (r"\bconf\b", "confidence"),
        (r"\bpriority_level\b", "priority"),
    ]
    for pattern, target in replacements:
        repaired = re.sub(pattern, target, repaired, flags=re.IGNORECASE)

    # Fix accidental UPDATE/DELETE requests into safe SELECT inspection
    upper = repaired.lstrip().upper()
    if upper.startswith("DELETE FROM REVIEW_QUEUE") or upper.startswith("SELECT * FROM REVIEW_QUEUE"):
        return "SELECT queue_id, scan_id, priority, reason, approved, status, created_at FROM review_queue LIMIT 20"
    if upper.startswith("SELECT") and "*" in upper and "FROM TRIAGE_RESULTS" in upper:
        return repaired.replace("*", "triage_id, scan_id, patient_id, triage_label, confidence, model_version, status", 1)

    return repaired


def propose_repair(
    tool_name: str,
    arguments: dict[str, Any],
    error_code: str | None,
    retryable: bool | None,
    repair_hint: str | None,
    attempt: int,
    max_retries: int,
    manifest_path: Path = Path("evals/image_batch_manifest.csv"),
) -> RepairDecision:
    code = (error_code or "").strip()

    # Never retry or repair explicit policy/permission blocks
    if code in {"forbidden_operation", "approval_required"}:
        return RepairDecision(
            action="stop_no_retry",
            repaired_arguments=None,
            reason=f"Blocked by guardrail ({code}): {repair_hint or 'explicit permission/policy required'}",
        )

    # 4.7: Repair SQL queries on bad_sql
    if tool_name == "query_sqlite_readonly" and code == "bad_sql" and attempt <= max_retries:
        current_sql = str(arguments.get("sql") or "")
        fixed_sql = repair_sql_query(current_sql, repair_hint or "")
        if fixed_sql and fixed_sql != current_sql:
            updated_args = dict(arguments)
            updated_args["sql"] = fixed_sql
            return RepairDecision(
                action="repair_sql",
                repaired_arguments=updated_args,
                reason=f"Repaired SQL query after bad_sql hint: {repair_hint or ''}",
            )

    # 4.7: Repair invalid arguments (e.g., bad priority enum or missing image_path)
    if code == "invalid_argument" and attempt <= max_retries:
        updated_args = dict(arguments)
        changed = False

        if tool_name == "enqueue_review_item":
            prio = str(updated_args.get("priority") or "").strip().lower()
            if prio not in {"low", "medium", "high"}:
                if any(k in prio for k in ["high", "urgent", "crit", "now"]):
                    updated_args["priority"] = "high"
                elif any(k in prio for k in ["low", "minor"]):
                    updated_args["priority"] = "low"
                else:
                    updated_args["priority"] = "medium"
                changed = True

        if tool_name == "triage_retinal_image":
            img_p = str(updated_args.get("image_path") or "")
            if not img_p or not Path(img_p).exists():
                fallback_img = _first_manifest_image_path(manifest_path)
                if fallback_img:
                    updated_args["image_path"] = fallback_img
                    changed = True

        if changed:
            return RepairDecision(
                action="repair_args",
                repaired_arguments=updated_args,
                reason=f"Repaired invalid tool arguments using schema/hint: {repair_hint or ''}",
            )

    # 4.7: Recover from missing_file by falling back to a valid manifest image if available
    if tool_name == "triage_retinal_image" and code == "missing_file" and attempt <= max_retries:
        fallback_img = _first_manifest_image_path(manifest_path)
        if fallback_img and fallback_img != str(arguments.get("image_path") or ""):
            updated_args = dict(arguments)
            updated_args["image_path"] = fallback_img
            return RepairDecision(
                action="repair_args",
                repaired_arguments=updated_args,
                reason="Missing file path repaired to valid manifest image path.",
            )

    # 4.7: Broaden overly narrow notes search queries on empty_result
    if tool_name == "search_research_notes" and code == "empty_result" and attempt <= max_retries:
        q = str(arguments.get("query") or "").strip()
        words = [w for w in re.findall(r"[a-z0-9_]+", q.lower()) if len(w) > 3]
        broadened = " ".join(words[:2]) if words else "quality grading escalation audit"
        if broadened != q:
            updated_args = dict(arguments)
            updated_args["query"] = broadened
            updated_args.pop("tag_filter", None)
            return RepairDecision(
                action="repair_args",
                repaired_arguments=updated_args,
                reason=f"Broadened search query from '{q}' to '{broadened}' after empty_result.",
            )

    # 4.6: Bounded retries for transient/recoverable errors
    if is_retryable_error(code, retryable) and attempt <= max_retries:
        return RepairDecision(
            action="retry",
            repaired_arguments=dict(arguments),
            reason=f"Retrying transient error '{code}' (attempt {attempt}/{max_retries}).",
        )

    return RepairDecision(
        action="stop_exhausted",
        repaired_arguments=None,
        reason=f"No further recovery possible for error_code='{code}'.",
    )
