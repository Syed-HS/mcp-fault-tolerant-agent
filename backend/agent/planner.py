from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from backend.agent.ollama_client import OllamaClient
from backend.config import AgentConfig, default_config


@dataclass
class Subtask:
    step_id: int
    description: str
    candidate_tools: list[str] = field(default_factory=list)
    is_write: bool = False
    success_criteria: str = "Step returns a valid tool output or clear answer."


@dataclass
class ExecutionPlan:
    request: str
    model: str
    subtasks: list[Subtask]
    used_fallback_planner: bool = False


PLANNER_SYSTEM_PROMPT = """You are a task decomposition planner for a retinal triage & operations agent.
Break the user's request into 1 to 5 concise, ordered, executable subtasks using ONLY these MCP tools when applicable:
- triage_retinal_image (inspect/triage one image file)
- run_retinal_batch_eval (evaluate a batch manifest of images)
- query_sqlite_readonly (read-only SELECT/WITH queries on patients_or_scans, triage_results, review_queue)
- upsert_triage_result (write/update triage_results & scan status; requires approval)
- enqueue_review_item (write/enqueue scan into review_queue; requires approval)
- search_research_notes (search Markdown notes for grading, escalation, or audit rules with citations)

Return ONLY a JSON array of objects, each with:
{"step_id": 1, "description": "...", "candidate_tools": ["..."], "is_write": false, "success_criteria": "..."}
No markdown fences, no extra prose."""


def _heuristic_plan(request: str) -> list[Subtask]:
    text = request.lower()
    steps: list[Subtask] = []
    step_num = 1

    mentions_notes = any(k in text for k in ["note", "protocol", "guideline", "citation", "rule", "threshold", "blur", "audit"])
    mentions_sql = any(k in text for k in ["sql", "sqlite", "database", "table", "query", "patient", "scan", "queue", "confidence", "pending"])
    mentions_batch = any(k in text for k in ["batch", "manifest", "50", "80", "90", "eval"])
    mentions_image = any(k in text for k in ["triage", "image", "img_", ".jpg", ".png", "retinal", "gradable", "ungradable"])
    mentions_write = any(k in text for k in ["enqueue", "upsert", "update", "insert", "delete", "drop", "review_queue", "escalate"])

    if mentions_notes:
        steps.append(
            Subtask(
                step_id=step_num,
                description="Search research and protocol notes for relevant criteria or rules with citations.",
                candidate_tools=["search_research_notes"],
                is_write=False,
                success_criteria="Matching note sections with file path, heading, and line numbers are returned.",
            )
        )
        step_num += 1

    if mentions_sql and not mentions_write:
        steps.append(
            Subtask(
                step_id=step_num,
                description="Query SQLite tables (patients_or_scans, triage_results, review_queue) using a read-only SELECT query.",
                candidate_tools=["query_sqlite_readonly"],
                is_write=False,
                success_criteria="Read-only query returns matching columns and rows.",
            )
        )
        step_num += 1

    if mentions_batch:
        steps.append(
            Subtask(
                step_id=step_num,
                description="Run batch retinal evaluation over the manifest and collect completion/recovery metrics.",
                candidate_tools=["run_retinal_batch_eval"],
                is_write=False,
                success_criteria="Batch run completes with counts and log_path.",
            )
        )
        step_num += 1
    elif mentions_image:
        steps.append(
            Subtask(
                step_id=step_num,
                description="Triage the target retinal image and retrieve label, confidence, and latency.",
                candidate_tools=["triage_retinal_image"],
                is_write=False,
                success_criteria="Triage output returns triage_label and confidence.",
            )
        )
        step_num += 1

    if mentions_write:
        tools = ["enqueue_review_item"] if "queue" in text or "review" in text or "escalate" in text else ["upsert_triage_result", "enqueue_review_item"]
        steps.append(
            Subtask(
                step_id=step_num,
                description="Perform or evaluate guarded database write operation respecting approval rules.",
                candidate_tools=tools,
                is_write=True,
                success_criteria="Write succeeds if approved=True, or returns approval_required if unapproved.",
            )
        )
        step_num += 1

    if not steps:
        steps.append(
            Subtask(
                step_id=1,
                description=f"Analyze and fulfill request: {request.strip()}",
                candidate_tools=["query_sqlite_readonly", "search_research_notes", "triage_retinal_image"],
                is_write=False,
                success_criteria="Request is answered accurately using verified tool outputs.",
            )
        )

    return steps


def _extract_json_list(raw: str) -> list[dict[str, Any]] | None:
    cleaned = raw.strip()
    # Strip <think>...</think> blocks if emitted by reasoning models
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^`(?:json)?\s*|\s*`$", "", cleaned, flags=re.DOTALL).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except json.JSONDecodeError:
            return None
    return None


class TaskPlanner:
    """Converts a user request into structured, executable subtasks."""

    def __init__(
        self,
        client: OllamaClient | None = None,
        config: AgentConfig = default_config,
    ) -> None:
        self.config = config
        self.client = client or OllamaClient(config)

    def build_plan(self, request: str, model: str | None = None) -> ExecutionPlan:
        chosen_model = (model or self.config.primary_model).strip()
        resp = self.client.chat(
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": request},
            ],
            model=chosen_model,
            temperature=0.0,
        )

        raw_items = _extract_json_list(resp.content) if resp.ok else None
        if not raw_items:
            return ExecutionPlan(
                request=request,
                model=chosen_model,
                subtasks=_heuristic_plan(request),
                used_fallback_planner=True,
            )

        subtasks: list[Subtask] = []
        for idx, item in enumerate(raw_items[:6], start=1):
            desc = str(item.get("description") or "").strip()
            if not desc:
                continue
            raw_tools = item.get("candidate_tools")
            tools = [str(t).strip() for t in raw_tools if str(t).strip()] if isinstance(raw_tools, list) else []
            is_write = bool(item.get("is_write", False))
            criteria = str(item.get("success_criteria") or "Subtask completes cleanly.").strip()
            subtasks.append(
                Subtask(
                    step_id=idx,
                    description=desc,
                    candidate_tools=tools,
                    is_write=is_write,
                    success_criteria=criteria,
                )
            )

        if not subtasks:
            return ExecutionPlan(
                request=request,
                model=chosen_model,
                subtasks=_heuristic_plan(request),
                used_fallback_planner=True,
            )

        return ExecutionPlan(
            request=request,
            model=chosen_model,
            subtasks=subtasks,
            used_fallback_planner=False,
        )
