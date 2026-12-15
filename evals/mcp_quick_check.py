from __future__ import annotations

import time
from pathlib import Path

from backend.agent.executor import ToolAgentExecutor
from mcp_server.fault_harness import FaultHarness


def main() -> None:
    t0 = time.perf_counter()
    harness = FaultHarness()
    executor = ToolAgentExecutor(harness=harness)

    imgs = sorted([p for p in Path("data/images_batch").glob("*") if p.is_file()])
    sample_img = imgs[0].as_posix() if imgs else "data/images_batch/img_001.jpg"

    checks: list[tuple[str, str, dict]] = [
        ("triage_ok", "triage_retinal_image", {"image_path": sample_img}),
        ("sql_readonly", "query_sqlite_readonly", {"sql": "SELECT COUNT(*) AS cnt FROM patients_or_scans"}),
        ("sql_blocked", "query_sqlite_readonly", {"sql": "DROP TABLE triage_results"}),
        ("notes_search", "search_research_notes", {"query": "grading criteria", "top_k": 2}),
        ("write_gated", "enqueue_review_item", {"scan_id": "img_001", "reason": "check", "priority": "high", "approved": False}),
    ]

    for label, tool_name, args in checks:
        out, blocked = executor.invoke_mcp_tool(tool_name, args)
        print(f"{label:<14} | tool={tool_name:<22} | ok={str(out.get('ok')):<5} | blocked={str(blocked):<5} | err={out.get('error_code')}")

    # Fault + recovery check
    harness.set_rule("triage_retinal_image", mode="timeout", fail_attempts=1)
    run = executor.run_task(
        task="Quick timeout recovery check",
        mode="recovery",
        task_id="quick_mcp_check",
        forced_tool_calls=[("triage_retinal_image", {"image_path": sample_img})],
    )
    c = run.tool_calls[0]
    print(f"{'fault_retry':<14} | tool={c.tool_name:<22} | ok={str(c.ok):<5} | attempts={c.attempts} | recovered={c.recovered}")
    print(f"Elapsed: {(time.perf_counter() - t0) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
