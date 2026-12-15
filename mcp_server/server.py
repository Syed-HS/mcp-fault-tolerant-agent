from __future__ import annotations

import argparse
import os
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from mcp_server.fault_harness import FaultMode, default_fault_harness
from mcp_server.schemas import (
    BatchEvalInput,
    EnqueueReviewInput,
    NotesSearchInput,
    SqliteReadInput,
    TriageImageInput,
    UpsertTriageInput,
)
from mcp_server.tools.notes_search import search_research_notes as _search_notes
from mcp_server.tools.retinal_triage import (
    run_retinal_batch_eval as _run_batch_eval,
    triage_retinal_image as _triage_image,
)
from mcp_server.tools.sqlite_db import (
    enqueue_review_item as _enqueue_review,
    query_sqlite_readonly as _query_sqlite,
    upsert_triage_result as _upsert_triage,
)

mcp = MCPServer(
    name="reliable-retinal-triage-mcp",
    instructions=(
        "Expose retinal image triage, batch evaluation, guarded SQLite operations "
        "(read-only queries and approval-gated writes), and citation-backed notes search. "
        "Always inspect error_code, retryable, and repair_hint on failed tool calls."
    ),
)


@mcp.tool()
def triage_retinal_image(
    image_path: str,
    timeout_sec: float = 10.0,
    fault_mode: Literal["timeout", "upstream_5xx", "malformed_response"] | None = None,
) -> dict[str, Any]:
    """Triage a single retinal image inside allowed directories and return label, confidence, and latency."""
    return _triage_image(
        TriageImageInput(
            image_path=image_path,
            timeout_sec=timeout_sec,
            fault_mode=fault_mode,
        ),
        harness=default_fault_harness,
    )


@mcp.tool()
def run_retinal_batch_eval(
    manifest_path: str = "evals/image_batch_manifest.csv",
    max_retries: int = 2,
    fault_mode: Literal["timeout", "upstream_5xx", "malformed_response"] | None = None,
) -> dict[str, Any]:
    """Run batch retinal evaluation across a manifest CSV/JSONL with bounded retries and JSONL telemetry."""
    return _run_batch_eval(
        BatchEvalInput(
            manifest_path=manifest_path,
            max_retries=max_retries,
            fault_mode=fault_mode,
        ),
        harness=default_fault_harness,
    )


@mcp.tool()
def query_sqlite_readonly(
    sql: str,
    params: list[Any] | None = None,
    max_rows: int = 100,
) -> dict[str, Any]:
    """Execute a single read-only SELECT or WITH ... SELECT query against data/triage.db."""
    return _query_sqlite(
        SqliteReadInput(
            sql=sql,
            params=params,
            max_rows=max_rows,
        ),
        harness=default_fault_harness,
    )


@mcp.tool()
def upsert_triage_result(
    scan_id: str,
    patient_id: str,
    triage_label: str,
    confidence: float,
    status: str,
    model_version: str = "triage-v1",
    approved: bool = False,
) -> dict[str, Any]:
    """Insert or update a triage_results row and scan status. Requires approved=True."""
    return _upsert_triage(
        UpsertTriageInput(
            scan_id=scan_id,
            patient_id=patient_id,
            triage_label=triage_label,
            confidence=confidence,
            status=status,
            model_version=model_version,
            approved=approved,
        )
    )


@mcp.tool()
def enqueue_review_item(
    scan_id: str,
    reason: str,
    priority: Literal["low", "medium", "high"],
    approved: bool = False,
) -> dict[str, Any]:
    """Enqueue a scan into review_queue with priority ('low'|'medium'|'high'). Requires approved=True."""
    return _enqueue_review(
        EnqueueReviewInput(
            scan_id=scan_id,
            reason=reason,
            priority=priority,
            approved=approved,
        )
    )


@mcp.tool()
def search_research_notes(
    query: str,
    top_k: int = 5,
    mode: Literal["keyword", "semantic", "hybrid"] = "hybrid",
    tag_filter: str | None = None,
) -> dict[str, Any]:
    """Search local Markdown research/protocol notes and return file, section, line citations, and snippets."""
    return _search_notes(
        NotesSearchInput(
            query=query,
            top_k=top_k,
            mode=mode,
            tag_filter=tag_filter,
        ),
        harness=default_fault_harness,
    )


@mcp.tool()
def configure_fault_rule(
    action: Literal["set", "clear"],
    tool_name: str = "triage_retinal_image",
    mode: FaultMode = "timeout",
    fail_attempts: int = 1,
    target_id: str | None = None,
) -> dict[str, Any]:
    """Configure or clear deterministic fault-injection rules for benchmark and recovery tests."""
    if action == "clear":
        default_fault_harness.clear_rules()
        return {"ok": True, "action": "cleared"}

    default_fault_harness.set_rule(
        tool_name=tool_name,
        mode=mode,
        fail_attempts=fail_attempts,
        target_id=target_id,
    )
    return {
        "ok": True,
        "action": "set",
        "tool_name": tool_name,
        "mode": mode,
        "fail_attempts": fail_attempts,
        "target_id": target_id,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Reliable Retinal Triage MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default=os.getenv("MCP_TRANSPORT", "stdio"),
        help="Transport protocol: stdio (default) or sse / streamable-http for EC2",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    mcp.run(transport=args.transport)
