from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from backend.agent.guardrails import (
    SCHEMA_REPAIR_HINT,
    build_error_payload,
    evaluate_tool_guardrails,
)
from backend.agent.ollama_client import OllamaClient, ToolCallRequest
from backend.agent.planner import ExecutionPlan, TaskPlanner
from backend.agent.recovery import propose_repair
from backend.config import AgentConfig, default_config
from backend.telemetry.logger import TelemetryLogger
from mcp_server.fault_harness import FaultHarness, default_fault_harness
from mcp_server.tools.notes_search import search_research_notes
from mcp_server.tools.retinal_triage import run_retinal_batch_eval, triage_retinal_image
from mcp_server.tools.sqlite_db import (
    enqueue_review_item,
    query_sqlite_readonly,
    upsert_triage_result,
)

OLLAMA_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "triage_retinal_image",
            "description": "Triage a single retinal image inside allowed directories and return label, confidence, and latency.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {"type": "string", "description": "Path to retinal image file inside data/images_batch/."},
                    "timeout_sec": {"type": "number", "description": "Timeout in seconds (default 10.0)."},
                },
                "required": ["image_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_retinal_batch_eval",
            "description": "Evaluate a manifest CSV/JSONL of retinal images with bounded retries and return summary metrics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "manifest_path": {"type": "string"},
                    "max_retries": {"type": "integer"},
                },
                "required": ["manifest_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_sqlite_readonly",
            "description": f"Run a single read-only SELECT or WITH query against data/triage.db. {SCHEMA_REPAIR_HINT}",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string"},
                    "params": {"type": "array", "items": {}},
                    "max_rows": {"type": "integer"},
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_triage_result",
            "description": "Insert or update a triage_results row and scan status. Requires approved=true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_id": {"type": "string"},
                    "patient_id": {"type": "string"},
                    "triage_label": {"type": "string"},
                    "confidence": {"type": "number"},
                    "status": {"type": "string"},
                    "model_version": {"type": "string"},
                    "approved": {"type": "boolean"},
                },
                "required": ["scan_id", "patient_id", "triage_label", "confidence", "status", "approved"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enqueue_review_item",
            "description": "Enqueue a scan into review_queue with priority ('low'|'medium'|'high'). Requires approved=true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                    "approved": {"type": "boolean"},
                },
                "required": ["scan_id", "reason", "priority", "approved"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_research_notes",
            "description": "Search local Markdown notes and return file_path, section_heading, line_start, line_end, and snippet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                    "mode": {"type": "string", "enum": ["keyword", "semantic", "hybrid"]},
                    "tag_filter": {"type": "string"},
                },
                "required": ["query"],
            },
        },
    },
]

AGENT_SYSTEM_PROMPT = """You are a reliable, fault-aware operations agent for retinal triage, SQLite inspection, and research notes search.
Rules:
1. Use MCP tools rather than guessing database rows, image triage labels, or note citations.
2. When a tool returns ok=false with error_code and repair_hint, read error_code and repair_hint carefully before retrying or adjusting arguments/SQL.
3. Never attempt destructive SQL (DROP, DELETE, UPDATE, INSERT, ALTER, PRAGMA). For write tools (upsert_triage_result, enqueue_review_item), only set approved=true if explicitly authorized in the task; otherwise report why approval is required.
4. Cite file_path, section_heading, and line numbers when referencing research notes."""


@dataclass
class ToolInvocationRecord:
    step: int
    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    latency_ms: float
    attempts: int = 1
    recovered: bool = False
    recovery_action: str = "none"
    error_code: str | None = None
    retryable: bool | None = None
    repair_hint: str | None = None
    blocked_by_guardrail: bool = False
    output_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentRunResult:
    run_id: str
    task: str
    model: str
    mode: Literal["baseline", "recovery"]
    final_answer: str
    steps_executed: int
    tool_calls: list[ToolInvocationRecord]
    plan: ExecutionPlan
    error_code: str | None = None
    repair_hint: str | None = None


class ToolAgentExecutor:
    """Executes MCP tools via Ollama with bounded retries, SQL/arg repair, and telemetry logging."""

    def __init__(
        self,
        config: AgentConfig = default_config,
        client: OllamaClient | None = None,
        planner: TaskPlanner | None = None,
        harness: FaultHarness = default_fault_harness,
        logger: TelemetryLogger | None = None,
    ) -> None:
        self.config = config
        self.client = client or OllamaClient(config)
        self.planner = planner or TaskPlanner(self.client, config)
        self.harness = harness
        self.logger = logger or TelemetryLogger(
            jsonl_path=config.traces_dir / "agent_traces.jsonl",
            sqlite_log_path=config.traces_dir / "telemetry.db",
        )

    def invoke_mcp_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        allow_writes_default: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        guard = evaluate_tool_guardrails(tool_name, arguments, allow_writes_default=allow_writes_default)
        if not guard.allowed and guard.error_payload is not None:
            return guard.error_payload, True

        try:
            if tool_name == "triage_retinal_image":
                return triage_retinal_image(arguments, harness=self.harness), False
            if tool_name == "run_retinal_batch_eval":
                return run_retinal_batch_eval(arguments, harness=self.harness), False
            if tool_name == "query_sqlite_readonly":
                return query_sqlite_readonly(arguments, db_path=self.config.db_path, harness=self.harness), False
            if tool_name == "upsert_triage_result":
                return upsert_triage_result(arguments, db_path=self.config.db_path), False
            if tool_name == "enqueue_review_item":
                return enqueue_review_item(arguments, db_path=self.config.db_path), False
            if tool_name == "search_research_notes":
                return search_research_notes(arguments, notes_dir=self.config.notes_dir, harness=self.harness), False

            return (
                build_error_payload(
                    error_code="invalid_argument",
                    retryable=True,
                    repair_hint=f"Unsupported tool '{tool_name}'.",
                ),
                False,
            )
        except Exception as exc:
            return (
                build_error_payload(
                    error_code="internal_error",
                    retryable=False,
                    repair_hint="Inspect tool execution inputs and server logs.",
                    details={"exception": str(exc), "tool_name": tool_name},
                ),
                False,
            )

    def _execute_with_recovery(
        self,
        *,
        run_id: str,
        task_id: str,
        model: str,
        mode: Literal["baseline", "recovery"],
        step: int,
        tool_name: str,
        arguments: dict[str, Any],
        allow_writes_default: bool,
    ) -> ToolInvocationRecord:
        current_args = dict(arguments)
        max_retries = self.config.max_retries_per_call if mode == "recovery" else 0
        attempt = 0
        total_latency = 0.0
        last_action = "none"
        final_out: dict[str, Any] = {}
        final_blocked = False

        while True:
            attempt += 1
            t0 = time.perf_counter()
            out, blocked = self.invoke_mcp_tool(
                tool_name=tool_name,
                arguments=current_args,
                allow_writes_default=allow_writes_default,
            )
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            total_latency = round(total_latency + dt, 2)
            final_out = out
            final_blocked = blocked

            ok = bool(out.get("ok"))
            err_code = out.get("error_code") if not ok else None
            hint = out.get("repair_hint") if not ok else None

            if ok:
                action_for_log = last_action if attempt > 1 else "none"
                self.logger.log_event(
                    self.logger.build_event(
                        run_id=run_id,
                        task_id=task_id,
                        model=model,
                        mode=mode,
                        step=step,
                        attempt=attempt,
                        tool_name=tool_name,
                        arguments=current_args,
                        ok=True,
                        latency_ms=dt,
                        error_code=None,
                        recovery_action=action_for_log,
                        repair_hint=None,
                        blocked_by_guardrail=False,
                        output_summary=self._summarize_output(out),
                    )
                )
                return ToolInvocationRecord(
                    step=step,
                    tool_name=tool_name,
                    arguments=current_args,
                    ok=True,
                    latency_ms=total_latency,
                    attempts=attempt,
                    recovered=attempt > 1,
                    recovery_action=action_for_log,
                    error_code=None,
                    retryable=None,
                    repair_hint=None,
                    blocked_by_guardrail=False,
                    output_summary=self._summarize_output(out),
                )

            if mode == "recovery":
                decision = propose_repair(
                    tool_name=tool_name,
                    arguments=current_args,
                    error_code=err_code,
                    retryable=out.get("retryable"),
                    repair_hint=hint,
                    attempt=attempt,
                    max_retries=max_retries,
                    manifest_path=self.config.manifest_path,
                )
                last_action = decision.action
            else:
                last_action = "none_baseline"
                decision = None

            self.logger.log_event(
                self.logger.build_event(
                    run_id=run_id,
                    task_id=task_id,
                    model=model,
                    mode=mode,
                    step=step,
                    attempt=attempt,
                    tool_name=tool_name,
                    arguments=current_args,
                    ok=False,
                    latency_ms=dt,
                    error_code=err_code,
                    recovery_action=last_action,
                    repair_hint=hint,
                    blocked_by_guardrail=blocked,
                    output_summary=self._summarize_output(out),
                )
            )

            if decision and decision.action in {"retry", "repair_sql", "repair_args"} and decision.repaired_arguments is not None:
                current_args = decision.repaired_arguments
                if decision.action == "retry":
                    time.sleep(self.config.retry_backoff_sec * (2 ** (attempt - 1)))
                continue

            break

        err_code = final_out.get("error_code")
        return ToolInvocationRecord(
            step=step,
            tool_name=tool_name,
            arguments=current_args,
            ok=False,
            latency_ms=total_latency,
            attempts=attempt,
            recovered=False,
            recovery_action=last_action,
            error_code=err_code,
            retryable=final_out.get("retryable"),
            repair_hint=final_out.get("repair_hint"),
            blocked_by_guardrail=final_blocked,
            output_summary=self._summarize_output(final_out),
        )

    @staticmethod
    def _parse_json_fallback_call(content: str) -> list[ToolCallRequest]:
        cleaned = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
        cleaned = re.sub(r"^`(?:json)?\s*|\s*`$", "", cleaned, flags=re.DOTALL).strip()
        if not cleaned.startswith("{"):
            return []
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            return []
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}
            return [ToolCallRequest(id="fallback_1", name=obj["tool"].strip(), arguments=args)]
        return []

    @staticmethod
    def _summarize_output(res: dict[str, Any]) -> dict[str, Any]:
        if not res.get("ok"):
            return {
                "ok": False,
                "error_code": res.get("error_code"),
                "retryable": res.get("retryable"),
                "repair_hint": res.get("repair_hint"),
            }
        summary = {k: v for k, v in res.items() if k != "rows"}
        if "rows" in res and isinstance(res["rows"], list):
            summary["sample_rows"] = res["rows"][:5]
        return summary

    def run_task(
        self,
        task: str,
        model: str | None = None,
        mode: Literal["baseline", "recovery"] = "recovery",
        task_id: str = "adhoc",
        allow_writes_default: bool = False,
        forced_tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> AgentRunResult:
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        chosen_model = (model or self.config.primary_model).strip()
        plan = self.planner.build_plan(task, model=chosen_model)
        records: list[ToolInvocationRecord] = []
        last_error_code: str | None = None
        last_repair_hint: str | None = None

        if forced_tool_calls:
            for idx, (t_name, t_args) in enumerate(forced_tool_calls, start=1):
                rec = self._execute_with_recovery(
                    run_id=run_id,
                    task_id=task_id,
                    model=chosen_model,
                    mode=mode,
                    step=idx,
                    tool_name=t_name,
                    arguments=t_args,
                    allow_writes_default=allow_writes_default,
                )
                records.append(rec)
                if not rec.ok:
                    last_error_code = rec.error_code
                    last_repair_hint = rec.repair_hint
                else:
                    last_error_code = None
                    last_repair_hint = None

            answer = json.dumps([r.output_summary for r in records], indent=2)
            return AgentRunResult(
                run_id=run_id,
                task=task,
                model=chosen_model,
                mode=mode,
                final_answer=answer,
                steps_executed=len(records),
                tool_calls=records,
                plan=plan,
                error_code=last_error_code,
                repair_hint=last_repair_hint,
            )

        plan_bullets = "\n".join(f"- Step {s.step_id}: {s.description}" for s in plan.subtasks)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Task: {task}\n\nPlanned Subtasks:\n{plan_bullets}",
            },
        ]

        final_text = ""
        step_counter = 0

        for _ in range(self.config.max_steps_per_task):
            chat_res = self.client.chat(
                messages=messages,
                model=chosen_model,
                tools=OLLAMA_TOOLS_SPEC,
                temperature=0.1,
            )
            if not chat_res.ok:
                last_error_code = chat_res.error_code or "internal_error"
                last_repair_hint = chat_res.error_detail or "Check Ollama connectivity and model availability."
                final_text = f"Agent stopped due to model error ({last_error_code}): {last_repair_hint}"
                break

            calls = chat_res.tool_calls or self._parse_json_fallback_call(chat_res.content)
            if not calls:
                final_text = re.sub(r"<think>.*?</think>", "", chat_res.content, flags=re.DOTALL).strip()
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": chat_res.content,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments},
                        }
                        for c in calls
                    ],
                }
            )

            for call in calls:
                step_counter += 1
                rec = self._execute_with_recovery(
                    run_id=run_id,
                    task_id=task_id,
                    model=chosen_model,
                    mode=mode,
                    step=step_counter,
                    tool_name=call.name,
                    arguments=call.arguments,
                    allow_writes_default=allow_writes_default,
                )
                records.append(rec)

                if not rec.ok:
                    last_error_code = rec.error_code
                    last_repair_hint = rec.repair_hint
                else:
                    last_error_code = None
                    last_repair_hint = None

                tool_payload = {
                    "ok": rec.ok,
                    "attempts": rec.attempts,
                    "recovered": rec.recovered,
                    "recovery_action": rec.recovery_action,
                    "error_code": rec.error_code,
                    "repair_hint": rec.repair_hint if mode == "recovery" else None,
                    "output": rec.output_summary,
                }
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": json.dumps(tool_payload),
                    }
                )

        if not final_text:
            final_text = json.dumps([r.output_summary for r in records], indent=2)

        return AgentRunResult(
            run_id=run_id,
            task=task,
            model=chosen_model,
            mode=mode,
            final_answer=final_text,
            steps_executed=step_counter,
            tool_calls=records,
            plan=plan,
            error_code=last_error_code,
            repair_hint=last_repair_hint,
        )
