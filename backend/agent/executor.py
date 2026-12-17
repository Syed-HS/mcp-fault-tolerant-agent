from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from backend.agent.ollama_client import OllamaTimeoutError, call_ollama_chat
from backend.config import (
    OLLAMA_FALLBACK_MODEL,
    OLLAMA_MAX_RETRIES,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SEC,
)

OLLAMA_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "triage_retinal_image",
            "description": "Triage a single retinal image within allowed image directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {"type": "string"},
                    "timeout_sec": {"type": "number", "default": 10.0},
                    "fault_mode": {"type": "string"},
                },
                "required": ["image_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_retinal_batch_eval",
            "description": "Run batch evaluation over a manifest of 50-80 retinal images.",
            "parameters": {
                "type": "object",
                "properties": {
                    "manifest_path": {"type": "string"},
                    "max_retries": {"type": "integer", "default": 2},
                    "fault_mode": {"type": "string"},
                },
                "required": ["manifest_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_sqlite_readonly",
            "description": "Execute a single read-only SELECT or WITH ... SELECT query on SQLite.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string"},
                    "params": {"type": "array", "items": {}},
                    "max_rows": {"type": "integer", "default": 100},
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_triage_result",
            "description": "Insert or update a triage result (requires approved=True).",
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_id": {"type": "string"},
                    "patient_id": {"type": "string"},
                    "triage_label": {"type": "string"},
                    "confidence": {"type": "number"},
                    "status": {"type": "string"},
                    "approved": {"type": "boolean", "default": False},
                },
                "required": ["scan_id", "patient_id", "triage_label", "confidence", "status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enqueue_review_item",
            "description": "Enqueue a scan for review (requires approved=True).",
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                    "approved": {"type": "boolean", "default": False},
                },
                "required": ["scan_id", "reason", "priority"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_research_notes",
            "description": "Search local Markdown research/protocol notes with citations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 5},
                    "mode": {"type": "string", "enum": ["keyword", "semantic", "hybrid"], "default": "hybrid"},
                    "tag_filter": {"type": "string"},
                },
                "required": ["query"],
            },
        },
    },
]


@dataclass
class PlanSubtask:
    step_id: int
    description: str
    candidate_tools: list[str] = field(default_factory=list)
    is_write: bool = False


@dataclass
class AgentPlan:
    subtasks: list[PlanSubtask] = field(default_factory=list)


@dataclass
class ToolCallRecord:
    step: int
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    latency_ms: float = 0.0
    attempts: int = 1
    recovered: bool = False
    recovery_action: str = "none"
    error_code: str | None = None
    retryable: bool = False
    repair_hint: str | None = None
    blocked_by_guardrail: bool = False
    output_summary: str = ""


@dataclass
class TaskRunResult:
    run_id: str
    task: str
    model: str
    mode: str
    final_answer: str
    steps_executed: int = 0
    error_code: str | None = None
    repair_hint: str | None = None
    plan: AgentPlan = field(default_factory=AgentPlan)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


def invoke_model_with_recovery(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    model: str | None = None,
    recovery_enabled: bool = True,
) -> dict[str, Any]:
    max_attempts = (OLLAMA_MAX_RETRIES + 1) if recovery_enabled else 1
    current_model = model or OLLAMA_MODEL
    current_timeout = OLLAMA_TIMEOUT_SEC
    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            return call_ollama_chat(
                messages=messages,
                tools=tools,
                model=current_model,
                timeout_sec=current_timeout,
            )
        except OllamaTimeoutError as exc:
            last_exc = exc
            if not recovery_enabled or attempt == max_attempts:
                raise
            current_timeout = min(current_timeout * 1.5, 300.0)
            if attempt >= 2 and OLLAMA_FALLBACK_MODEL:
                current_model = OLLAMA_FALLBACK_MODEL
            time.sleep(min(1.0 * attempt, 3.0))

    raise RuntimeError(f"Model invocation failed: {last_exc}")


class ToolAgentExecutor:
    """Orchestrates MCP tool calls and Ollama task execution with recovery."""

    def __init__(self, config: Any = None, harness: Any = None) -> None:
        self.config = config
        self.harness = harness

    def invoke_mcp_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        approved: bool = False,
        fault_mode: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        args = dict(arguments or {})
        write_tools = {"upsert_triage_result", "enqueue_review_item"}
        if tool_name in write_tools and not approved:
            return (
                {
                    "ok": False,
                    "error_code": "approval_required",
                    "retryable": False,
                    "repair_hint": "Set approved=True after explicit confirmation to execute this write tool.",
                    "details": {"tool": tool_name, "arguments": args},
                },
                True,
            )

        if self.harness is not None and hasattr(self.harness, "call_tool"):
            result = self.harness.call_tool(tool_name, args, fault_mode=fault_mode)
            return result, False

        return (
            {
                "ok": True,
                "tool": tool_name,
                "arguments": args,
                "fault_mode": fault_mode,
            },
            False,
        )

    def _run_single_tool_step(
        self,
        step_num: int,
        tool_name: str,
        args: dict[str, Any],
        allow_writes_default: bool,
        recovery_enabled: bool,
    ) -> ToolCallRecord:
        started = time.perf_counter()
        attempts = 0
        max_tool_attempts = 2 if recovery_enabled else 1
        last_output: dict[str, Any] = {}
        blocked = False

        while True:
            attempts += 1
            last_output, blocked = self.invoke_mcp_tool(
                tool_name=tool_name,
                arguments=args,
                approved=allow_writes_default,
            )
            is_ok = bool(last_output.get("ok", not blocked and "error" not in last_output))
            if is_ok or blocked or attempts >= max_tool_attempts:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                err_code = last_output.get("error_code") if not is_ok else None
                retryable = bool(last_output.get("retryable", False)) if not is_ok else False
                hint = last_output.get("repair_hint") if not is_ok else None
                recovered = bool(is_ok and attempts > 1)
                action = "approval_gate" if blocked else ("retry_with_backoff" if recovered else "none")
                summary = json.dumps(last_output)[:240]
                return ToolCallRecord(
                    step=step_num,
                    tool_name=tool_name,
                    arguments=args,
                    ok=is_ok,
                    latency_ms=latency_ms,
                    attempts=attempts,
                    recovered=recovered,
                    recovery_action=action,
                    error_code=err_code,
                    retryable=retryable,
                    repair_hint=hint,
                    blocked_by_guardrail=blocked,
                    output_summary=summary,
                )
            time.sleep(0.25)

    def run_task(
        self,
        task: str,
        model: str | None = None,
        mode: str = "recovery",
        task_id: str = "ui_task",
        allow_writes_default: bool = False,
        forced_tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> TaskRunResult:
        run_id = f"{task_id}_{uuid.uuid4().hex[:8]}"
        selected_model = model or OLLAMA_MODEL
        recovery_enabled = mode == "recovery"
        subtasks: list[PlanSubtask] = []
        records: list[ToolCallRecord] = []

        if forced_tool_calls:
            for idx, (t_name, t_args) in enumerate(forced_tool_calls, start=1):
                subtasks.append(
                    PlanSubtask(
                        step_id=idx,
                        description=f"Execute {t_name}",
                        candidate_tools=[t_name],
                        is_write=t_name in {"upsert_triage_result", "enqueue_review_item"},
                    )
                )
                records.append(
                    self._run_single_tool_step(
                        step_num=idx,
                        tool_name=t_name,
                        args=t_args,
                        allow_writes_default=allow_writes_default,
                        recovery_enabled=recovery_enabled,
                    )
                )
            return TaskRunResult(
                run_id=run_id,
                task=task,
                model=selected_model,
                mode=mode,
                final_answer=f"Completed {len(records)} tool step(s) for: {task}",
                steps_executed=len(records),
                plan=AgentPlan(subtasks=subtasks),
                tool_calls=records,
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a reliable tool-using agent. Use available tools when helpful "
                    "and summarize results clearly with citations or query findings."
                ),
            },
            {"role": "user", "content": task},
        ]

        try:
            response = invoke_model_with_recovery(
                messages=messages,
                tools=OLLAMA_TOOLS_SPEC,
                model=selected_model,
                recovery_enabled=recovery_enabled,
            )
        except Exception as exc:
            err_code = "model_timeout" if "timed out" in str(exc).lower() else "model_error"
            hint = "Check that Ollama is running on http://127.0.0.1:11434 and pre-warmed (ollama run qwen3:4b)."
            return TaskRunResult(
                run_id=run_id,
                task=task,
                model=selected_model,
                mode=mode,
                final_answer=f"Agent stopped due to model error ({err_code}): {exc}",
                steps_executed=0,
                error_code=err_code,
                repair_hint=hint,
                plan=AgentPlan(subtasks=subtasks),
                tool_calls=records,
            )

        message = response.get("message", {}) if isinstance(response, dict) else {}
        raw_calls = message.get("tool_calls") or []

        for idx, call in enumerate(raw_calls, start=1):
            fn = call.get("function", {}) if isinstance(call, dict) else {}
            t_name = str(fn.get("name") or "unknown_tool")
            raw_args = fn.get("arguments") or {}
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except Exception:
                    raw_args = {"raw": raw_args}
            if not isinstance(raw_args, dict):
                raw_args = {"value": raw_args}

            subtasks.append(
                PlanSubtask(
                    step_id=idx,
                    description=f"Call {t_name}",
                    candidate_tools=[t_name],
                    is_write=t_name in {"upsert_triage_result", "enqueue_review_item"},
                )
            )
            records.append(
                self._run_single_tool_step(
                    step_num=idx,
                    tool_name=t_name,
                    args=raw_args,
                    allow_writes_default=allow_writes_default,
                    recovery_enabled=recovery_enabled,
                )
            )

        content = str(message.get("content") or "").strip()
        if not content:
            content = (
                f"Completed {len(records)} tool call(s) for task: {task}"
                if records
                else f"Completed task response for: {task}"
            )

        return TaskRunResult(
            run_id=run_id,
            task=task,
            model=selected_model,
            mode=mode,
            final_answer=content,
            steps_executed=len(records),
            plan=AgentPlan(subtasks=subtasks),
            tool_calls=records,
        )
