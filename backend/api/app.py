from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.agent.executor import OLLAMA_TOOLS_SPEC, ToolAgentExecutor
from backend.agent.guardrails import READ_ONLY_TOOLS, WRITE_GATED_TOOLS
from backend.config import default_config
from mcp_server.fault_harness import FaultMode, default_fault_harness

app = FastAPI(
    title="Reliable MCP Agent & Telemetry API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

executor = ToolAgentExecutor(config=default_config, harness=default_fault_harness)


class TaskRunRequest(BaseModel):
    task: str = Field(min_length=1)
    model: str | None = None
    mode: Literal["baseline", "recovery"] = "recovery"
    task_id: str = "ui_task"
    allow_writes_default: bool = False
    forced_tool_calls: list[list[Any]] | None = None
    fault_rule: dict[str, Any] | None = None


class DirectToolRequest(BaseModel):
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    allow_writes_default: bool = False


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "service": "reliable-mcp-agent-api",
        "primary_model": default_config.primary_model,
        "secondary_model": default_config.secondary_model,
        "db_path": str(default_config.db_path),
    }


@app.get("/tools")
def get_tools() -> dict[str, Any]:
    tools_info = []
    for spec in OLLAMA_TOOLS_SPEC:
        fn = spec.get("function", {})
        name = fn.get("name", "")
        access_tier = "write_gated" if name in WRITE_GATED_TOOLS else "read_only"
        tools_info.append(
            {
                "name": name,
                "description": fn.get("description", ""),
                "access_tier": access_tier,
                "requires_approval": name in WRITE_GATED_TOOLS,
                "parameters": fn.get("parameters", {}),
            }
        )
    return {"ok": True, "tools": tools_info, "read_only_tools": sorted(READ_ONLY_TOOLS), "write_gated_tools": sorted(WRITE_GATED_TOOLS)}


@app.post("/tools/call")
def call_tool_direct(req: DirectToolRequest) -> dict[str, Any]:
    output, blocked = executor.invoke_mcp_tool(
        tool_name=req.tool_name,
        arguments=req.arguments,
        allow_writes_default=req.allow_writes_default,
    )
    return {
        "ok": bool(output.get("ok")),
        "blocked_by_guardrail": blocked,
        "output": output,
    }


@app.post("/tasks/run")
def run_task_endpoint(req: TaskRunRequest) -> dict[str, Any]:
    if req.fault_rule:
        action = str(req.fault_rule.get("action") or "set")
        if action == "clear":
            default_fault_harness.clear_rules()
        else:
            mode_val: FaultMode = req.fault_rule.get("mode", "timeout")  # type: ignore[assignment]
            default_fault_harness.set_rule(
                tool_name=str(req.fault_rule.get("tool_name") or "triage_retinal_image"),
                mode=mode_val,
                fail_attempts=int(req.fault_rule.get("fail_attempts", 1)),
                target_id=req.fault_rule.get("target_id"),
            )

    forced: list[tuple[str, dict[str, Any]]] | None = None
    if req.forced_tool_calls:
        forced = [
            (str(item[0]), item[1] if len(item) > 1 and isinstance(item[1], dict) else {})
            for item in req.forced_tool_calls
            if isinstance(item, (list, tuple)) and len(item) >= 1
        ]

    res = executor.run_task(
        task=req.task,
        model=req.model,
        mode=req.mode,
        task_id=req.task_id,
        allow_writes_default=req.allow_writes_default,
        forced_tool_calls=forced,
    )

    return {
        "ok": True,
        "run_id": res.run_id,
        "task": res.task,
        "model": res.model,
        "mode": res.mode,
        "final_answer": res.final_answer,
        "steps_executed": res.steps_executed,
        "error_code": res.error_code,
        "repair_hint": res.repair_hint,
        "plan": [
            {
                "step_id": s.step_id,
                "description": s.description,
                "candidate_tools": s.candidate_tools,
                "is_write": s.is_write,
            }
            for s in res.plan.subtasks
        ],
        "tool_calls": [
            {
                "step": c.step,
                "tool_name": c.tool_name,
                "arguments": c.arguments,
                "ok": c.ok,
                "latency_ms": c.latency_ms,
                "attempts": c.attempts,
                "recovered": c.recovered,
                "recovery_action": c.recovery_action,
                "error_code": c.error_code,
                "retryable": c.retryable,
                "repair_hint": c.repair_hint,
                "blocked_by_guardrail": c.blocked_by_guardrail,
                "output_summary": c.output_summary,
            }
            for c in res.tool_calls
        ],
    }


def _read_jsonl_traces(jsonl_path: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not jsonl_path.exists():
        return []
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    parsed: list[dict[str, Any]] = []
    for line in reversed(lines[-limit:]):
        if line.strip():
            try:
                parsed.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return parsed


@app.get("/traces")
def get_traces(limit: int = 100) -> dict[str, Any]:
    jsonl_path = default_config.traces_dir / "agent_traces.jsonl"
    traces = _read_jsonl_traces(jsonl_path, limit=limit)
    return {"ok": True, "count": len(traces), "traces": traces}


@app.get("/benchmark/summary")
def get_benchmark_summary() -> dict[str, Any]:
    jsonl_path = default_config.traces_dir / "agent_traces.jsonl"
    traces = _read_jsonl_traces(jsonl_path, limit=1000)

    by_mode: dict[str, dict[str, Any]] = {
        "baseline": {"calls": 0, "ok_calls": 0, "failures": 0, "recovered": 0, "blocked": 0, "total_latency_ms": 0.0},
        "recovery": {"calls": 0, "ok_calls": 0, "failures": 0, "recovered": 0, "blocked": 0, "total_latency_ms": 0.0},
    }
    by_tool: dict[str, dict[str, Any]] = {}
    error_counts: dict[str, int] = {}

    for ev in traces:
        mode = ev.get("mode") if ev.get("mode") in {"baseline", "recovery"} else "recovery"
        tool = str(ev.get("tool_name") or "unknown")
        ok = bool(ev.get("ok"))
        blocked = bool(ev.get("blocked_by_guardrail"))
        action = str(ev.get("recovery_action") or "none")
        err = ev.get("error_code")
        lat = float(ev.get("latency_ms") or 0.0)

        m_stat = by_mode[mode]
        m_stat["calls"] += 1
        m_stat["total_latency_ms"] = round(m_stat["total_latency_ms"] + lat, 2)
        if ok:
            m_stat["ok_calls"] += 1
            if action in {"retry", "repair_sql", "repair_args"} or int(ev.get("attempt") or 1) > 1:
                m_stat["recovered"] += 1
        else:
            m_stat["failures"] += 1
            if blocked:
                m_stat["blocked"] += 1
            if err:
                error_counts[str(err)] = error_counts.get(str(err), 0) + 1

        t_stat = by_tool.setdefault(tool, {"tool_name": tool, "calls": 0, "ok_calls": 0, "failures": 0, "avg_latency_ms": 0.0, "_lat_sum": 0.0})
        t_stat["calls"] += 1
        t_stat["_lat_sum"] += lat
        if ok:
            t_stat["ok_calls"] += 1
        else:
            t_stat["failures"] += 1

    for t_stat in by_tool.values():
        calls = t_stat.pop("_lat_sum")
        t_stat["avg_latency_ms"] = round(calls / max(1, t_stat["calls"]), 2)

    for mode_key, stats in by_mode.items():
        denom = max(1, stats["calls"])
        stats["tool_success_rate"] = round(stats["ok_calls"] / denom, 4)
        stats["avg_latency_ms"] = round(stats["total_latency_ms"] / denom, 2)

    sqlite_db_path = default_config.traces_dir / "telemetry.db"
    sqlite_rows = 0
    if sqlite_db_path.exists():
        conn = sqlite3.connect(sqlite_db_path)
        try:
            sqlite_rows = conn.execute("SELECT COUNT(*) FROM tool_call_traces").fetchone()[0]
        finally:
            conn.close()

    return {
        "ok": True,
        "total_events": len(traces),
        "sqlite_trace_rows": sqlite_rows,
        "by_mode": by_mode,
        "by_tool": sorted(by_tool.values(), key=lambda x: x["calls"], reverse=True),
        "error_breakdown": [{"error_code": k, "count": v} for k, v in sorted(error_counts.items(), key=lambda x: -x[1])],
    }


@app.get("/mcp/health")
def mcp_health() -> dict[str, Any]:
    tool_names = [
        spec.get("function", {}).get("name", "")
        for spec in OLLAMA_TOOLS_SPEC
    ]
    db_exists = default_config.db_path.exists()
    notes_exists = default_config.notes_dir.exists()
    images_count = (
        len([f for f in Path("data/images_batch").glob("*") if f.is_file()])
        if Path("data/images_batch").exists()
        else 0
    )
    return {
        "ok": db_exists and notes_exists and len(tool_names) >= 6,
        "tools_count": len(tool_names),
        "tools": tool_names,
        "db_exists": db_exists,
        "notes_exists": notes_exists,
        "images_batch_count": images_count,
        "active_fault_rules": len(default_fault_harness._rules),
    }
